# Plotting — one convention, one workhorse

> `uacpy.plot` · 84 public plotters · every result and every drawable carrier
> renders itself with `.plot()`

There are two halves to the plotting surface. Anything that is a uacpy object
draws itself — `result.plot()`, `env.plot()`, `env.ssp.plot()` — so you never
have to remember which function goes with which type. Anything that is *not* an
object, because it is a pair of NumPy arrays coming out of a DSP routine, gets a
free plotter: `plot_spectrogram(f, t, Sxx)`.

Every plotter returns `(fig, ax)` — `(fig, axes)` for the multi-panel ones —
takes `title=`, and, if it draws on a single axes, takes `ax=`, so any of them
can be dropped into a panel of a figure you built yourself. (The exceptions:
`animate_field` returns a `FuncAnimation` and `save_animation` the path it
wrote; `shared_colorbar` returns the `Colorbar` it adds to your figure; the three
`draw_*` overlays annotate an axes you pass. §7 lists which plotters take no
`title=`, `ax=` or `figsize=`.)

---

## 1. The convention: everything plots itself

```python
import uacpy
```

`uacpy.plot` is the whole surface: a module re-exporting every plotter
`uacpy.visualization.plots` defines, so `uacpy.plot.plot_field(...)` after
`import uacpy` and `from uacpy.plot import plot_field` both work, and give the
same object. `import uacpy` does not load it (it pulls in matplotlib); the first
`uacpy.plot` access or an explicit import does. `uacpy.plot` is every
plotter's one public path: none is re-exported at the top level or on
`uacpy.visualization`.

![Carriers and results both plot themselves](figures/plot_dispatch.png)

```python
env, source, receiver = shallow_water()
tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
rays = Bellhop(n_beams=25, launch_angles_deg=(-12.0, 12.0)).run(
    env, source, receiver, run_mode=RunMode.RAYS)

fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4))
env.plot(ax=axes[0][0], title='env.plot()  —  Environment')
env.ssp.plot(ax=axes[0][1], title='env.ssp.plot()  —  SoundSpeedProfile')
tl.plot(env=env, ax=axes[1][0], title='tl.plot(env=env)  —  Field')
rays.plot(env=env, ax=axes[1][1], show_receivers=False, show_legend=False,
          title='rays.plot(env=env)  —  Rays')
```

### The contract

`result = compute(...)` then `fig, ax = result.plot()` holds for the
propagation results, the medium carriers, the spectral estimators and every
transform:

```
sig.welch(x, fs).plot()                       # SpectralEstimate
sig.spectrogram(x, fs).plot()                 # SpectrogramResult
sig.cwt(x, fs).plot()                         # CWTResult
sig.wigner_ville(x, fs).plot()                # WignerVilleResult
sig.complex_cepstrum(x).plot()                # ComplexCepstrum
sig.constant_q_transform(x, fs).plot()        # CQTResult
sig.ambiguity_function(x, fs).plot()          # AmbiguityResult
sig.fk_transform(panel, fs, dx).plot()        # FKResult
sig.taup_transform(panel, fs, dx).plot()      # TauPResult
sig.radon_transform(panel, fs, dx, moveout=q, kind='parabolic').plot()  # RadonResult
uacpy.Thorp().table(f).plot()                 # AbsorptionCoefficient
WenzNoise(f, wind_speed_kn=15).plot()         # WenzNoise
arrivals.channel_taps(...).plot()             # ChannelTaps
env.ssp.plot()                                # SoundSpeedProfile
uacpy.data.fetch_bathy_grid(lat_range, lon_range).plot()   # BathyGrid
```

Every one returns `(fig, ax)`, and every one takes `ax=` so it composes.
A few records have no `.plot()`: `Bottom` and `Surface` (a sub-bottom axis
needs the bathymetry, so `plot_bottom_properties(env)` draws the seabed),
`acoustic_signal.ChannelRegime`, `comms.LinkResult`,
and the data records other than `BathyGrid` and `SeaIceGrid` (`TSProfile`,
`ArgoProfile` …: what plots is the profile or seabed built from them).

`.plot()` is the one obvious way, not the only way. Each delegates to the free
plotter named in its docstring, and **that plotter takes either spelling** —
the carrier, or the bare arrays:

```
plot_spectrogram(result)                                  # the carrier
plot_spectrogram(result.frequencies, result.times, result.power)
```

Both draw the same thing, which `test_architecture.py` checks by comparing
what actually lands on the axes. The array form is what you want when the
numbers did not come from uacpy. The carrier form is recognised only when the
other positional arguments are left out, so passing arrays always means
arrays — with a carrier, `ax=` goes by keyword (`plot_spectrogram(result,
ax=ax)`; an Axes passed positionally after a carrier is refused, naming the
argument it landed in and `ax=`) — and an incomplete call is refused by name
rather than failing inside matplotlib:

```
plot_spectrogram(f, t)
ConfigurationError: plot_spectrogram: pass every array, or one
SpectrogramResult.
```

Carriers come in two shapes, chosen rather than defaulted. A result that *is*
a few arrays you would unpack stays a `namedtuple`, so `f, t, S =
spectrogram(x, fs)` keeps working; metadata a plot needs but an unpack should
not see rides as an attribute beside the tuple (`SpectralEstimate.scaling`,
`FKResult.scaling`), which is why the dB axis can label itself `Pa²/Hz` or
`Pa²` without being told. A result you would *ask something* is a full class —
`Field.at()`, `Rays.filter_by_bounces()`, `Modes.excitation()`.

A carrier that carries everything its plotter needs derives the rest rather
than asking: `ChannelTaps.plot()` works out its sample rate as
`symbol_rate * sps`.

`test_architecture.py` enforces this — a new result carrier cannot ship
without a `.plot()` unless it is recorded there as having no plotter at all.

### Results

`Result.plot(**kwargs)` forwards to **`plot_result`**, which dispatches on type
and forwards the rest of your keywords to the plotter it picked:

| Result | `.plot()` draws | Underlying plotter |
|---|---|---|
| `Field` | heatmap / line cut / stacked traces | `plot_field` (public) |
| `Field` over `source_depth` and `depth` (a multi-depth run) | one titled `depth`-by-`range` panel per source depth | `plot_source_depth_panels` |
| `Field` of kind `'difference'` (`uacpy.metrics.tl_difference`) | the signed residual on a diverging map symmetric about zero, ±max\|Δ\| (or `vmax=`), a cell with no difference grey | `plot_field_difference` |
| `Rays` | the ray fan, coloured by boundary interaction (`color=` paints it one colour; rays without bounce counts are grey, 'unclassified') | `plot_rays` |
| `Arrivals` | amplitude-vs-delay stems, coloured by boundary interaction (grey, 'unclassified', without bounce counts); `value='dB'` draws the level axis instead, bounded `dynamic_range_dB` dB (default 60) under the loudest arrival | `plot_arrivals` |
| `Modes` | the depth eigenfunctions ψ(z) | `plot_mode_shapes` |
| `ReflectionCoefficient` | \|R(θ)\| (and phase in radians with `show_phase=True`; `label=`/`color=`/line keywords overlay several tables, `mark_critical=True` rules a carried critical angle); `value='loss'` draws the decibel loss `-20·log10 \|R\|` instead (`rc.dB`, cut at 120 dB), `value='phase'` the phase (rad) as the line; broadband draws \|R(θ,f)\| as a heatmap, with `angle_on_x=True` to share an angle axis with a narrowband panel, `frequency_unit='Hz'`, `vmin`/`vmax`, `cmap` and `show_colorbar`. A knob of the other branch is refused, not ignored | `plot_reflection_coefficient` |
| `Covariance` | the CSDM as an image; `cmap`, `vmin`/`vmax` and `show_colorbar` style it | `plot_covariance` |
| `VectorField` (a particle velocity or an intensity) | by what it holds: a velocity on a (depth, range) section at one frequency or time sample as its arrows at phase 0 over its level, an intensity section as its vectors over its level, a record over `time` at four cells or fewer as stacked traces, anything else as one level panel per part | `plot_vector_field`, `plot_intensity`, `plot_vector_traces` |
| `Replicas` | one element's \|R\| over the candidate `(depth, range)` or `(depth, x)` grid, range in km and depth in m as `plot_matched_field` draws the surface; `frequency_index=`, `sensor_index=`, `y_index=` (all 0 by default) pick the frequency, element and, on an OASN grid, the y plane the title names; `cmap`, `vmin`/`vmax` and `show_colorbar` style it | `plot_replicas` |

Every plotter in that list is public, so `help(uacpy.plot.plot_rays)` lists
the keywords `rays.plot(...)` takes, and `plot_rays(rays)` draws the same
picture as `rays.plot()`. The *alternate* views of `Modes` that `.plot()` does
not give you — `plot_mode_wavenumbers`, `plot_mode_speeds` and
`plot_modes_heatmap` — are public too.

Every plotter whose picture is one kind of artist forwards the matplotlib
keywords it does not name (`linewidth=`, `alpha=` …) to it — the image, the
mesh, the curves, or the stems and their markers (a keyword `Axes.stem` does
not take is set on those). These take only their own keywords, and refuse any
other: the multi-panel `plot_bottom_properties`, `plot_overview`,
`plot_field_statistics`, `plot_lsfir_diagnostics` and `plot_time_snapshots`;
`plot_environment`, whose one panel holds the water, the seabed and the
profiles as different artists; and `animate_field`, which returns a
`FuncAnimation`. Style their artists through the axes they return.

### Carriers

Carriers are not results, but the drawable ones follow the same convention:

| Carrier | `.plot()` draws |
|---|---|
| `Environment` | water column + seafloor cross-section, with optional `source=` / `receiver=` |
| `SoundSpeedProfile` | c(z), one line per range column |
| `Bathymetry` | seafloor depth vs range (axis pointing down) |
| `Altimetry` | sea-surface height vs range (axis pointing up) |
| `AbsorptionCoefficient` | α(f) in dB/km, log-log — the carrier a law's `.table(f)` returns (`Thorp().table(f)`); it holds its own frequencies, so `.plot()` takes none. The laws themselves (`Thorp`, `FrancoisGarrison`, …) have no `.plot()`: a plotter draws data, so evaluate the law first. `plot_absorption(alpha, frequencies=f, depths=z)` also draws a bare dB/km array |

`Bottom.plot()` and `Surface.plot()` deliberately **do not exist**. A seabed
cross-section needs to know where the seafloor is, and that lives in
`env.bathymetry`, not in the `Bottom` — a `Bottom` on its own has nothing to
draw itself against. Use [`plot_bottom_properties(env)`](environment.md)
instead, which gives you a small-multiples panel per geoacoustic property
(cp, cs, ρ, αp, αs) — strictly more than `env.plot()`'s cp-only view.

`Source` and `Receiver` have no `.plot()` for the same reason: they are geometry
to be drawn *over* something. Pass them as `source=` / `receiver=` to a plotter
that has a cross-section (§3).

A source's *directivity*, though, does stand on its own — it is a table, not a
position — so it gets a named method rather than the bare one:
`source.plot_beam_pattern()`. The name says which of the two views you asked
for, which `.plot()` could not.

---

## 2. `plot_field` in depth

`plot_field` is the workhorse — every TL image, every range cut, every waterfall
in this documentation goes through it.

```python
plot_field(field, ax=None, *, env=None, source=None, receiver=None,
           seabed=None, value=None, vmin=None, vmax=None, cmap=None, title=None,
           label=None, figsize=(10, 5), stacked=False, stack_offset=None,
           normalize=None, show_colorbar=None, contours=None, **mpl_kw)
```

### 2.1 Three render branches, chosen from `coords`

`plot_field` does not ask what you want drawn; it reads `field.coords` and
picks:

| Surviving axes | Branch | Looks like |
|---|---|---|
| 2 | **heatmap** | `pcolormesh`; `(depth, range)` puts range on x and depth down the y axis |
| 1 | **line cut** | a `depth` axis goes on y pointing down; anything else on x, and a TL y axis is inverted so louder is up; a signal excess over range adds the SE = 0 dB line and shades the ranges where SE ≥ 0 (each `sonar.detection_annuli` interval), as Etter Fig. 11.10 marks detection ranges |
| 2, one of them `time`, `stacked=True` | **stacked traces** | the seismic waterfall: one offset trace per row, all in one colour; `normalize='trace'` (what the default draws) scales each trace to its own peak, so the moveout reads across a spreading field, and `normalize='global'` keeps the true amplitudes |

So the way to control the picture is to slice the field first —
`.at()` / `.isel()` / `.max()` drop an axis into `.pinned`, which is what the
[results page](results.md) is about. One field, three branches:

![One Field, three render branches](figures/plot_branches.png)

```python
def _time_series():
    """``p(depth, range, time)`` — the field every render branch is drawn from."""
    env, _, _ = shallow_water()
    # A Hann-shaded chirp, as a projector transmits it: the abrupt ends of an
    # unshaded one leave sinc skirts that stay above -40 dB out to 1.5 kHz.
    # Shaded, it is 40 dB down by 87 and 511 Hz, inside the 80-520 Hz band
    # H is computed over, so the band's edges cut nothing.
    _, chirp = lfm_chirp(150.0, 450.0, 0.04, sample_rate=4000.0)
    waveform = chirp * np.hanning(chirp.size)
    source = uacpy.Source(depths=25.0,
                          frequencies=np.arange(80.0, 520.1, 0.5))
    receiver = uacpy.Receiver(depths=CUT_DEPTH,
                              ranges=np.linspace(1000.0, 3000.0, 9))
    H = Bellhop(n_beams=3000).run(env, source, receiver,
                                  run_mode=RunMode.BROADBAND)
    # Δf = 0.5 Hz makes the record 1/Δf = 2 s long; opened at 0.5 s it holds
    # every arrival, from the first at 1 km (0.67 s) to the 3 km tail (2.29 s).
    return H.synthesize_time_series(source_waveform=waveform,
                                    sample_rate=4000.0, t_start=0.5)

series = _time_series()
panel = series.isel(depth=0)     # coords {range, time}

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
panel.plot(ax=axes[0],
           title="2 axes  →  heatmap")
panel.at(range=CUT_RANGE).plot(ax=axes[1],
                               title="1 axis  →  line cut")
panel.plot(stacked=True, ax=axes[2],
           title="stacked=True  →  offset traces")
```

A field with **three or more** surviving axes has no picture, and says so
(code `plot.too_many_axes`; a multi-source-depth field with two more axes of
several values each, drawn as one panel per source depth, is refused with the
same code):

```
ConfigurationError: Field.plot: cannot plot a 3-axis field (coords
['depth', 'range', 'frequency']); slice it first with .at(...) / .isel(...)
so 1 or 2 axes remain.
```

`stacked=True` on anything but a 2-D field carrying a `time` axis is rejected
the same way; a run's length-1 axes (one receiver depth) are dropped first, so a
single-depth TIME_SERIES run stacks its range traces. A handful of sparse
ranges reads better stacked than as the heatmap, whose cells stretch over the
gaps between them and whose ±RMS window saturates the near traces.

### 2.2 Keywords the selected branch cannot use are **rejected**

This is the part that surprises people, and it is deliberate.

```python
>>> tl.at(depth=60.0).plot(vmin=20)
ConfigurationError: Field.plot: vmin= has no effect on a 1-D line cut
(coords ['range']). vmin=, vmax=, cmap=, show_colorbar=, contours= apply to
the 2-D heatmap, env=, source=, receiver=, seabed= to a (depth, range)
cross-section, label= to the 1-D line cut, stack_offset= and normalize= to
stacked=True.
```

A colour limit on a line plot is not a harmless no-op — it means you believe you
are looking at a heatmap and you are not. Silently dropping it would let that
misunderstanding survive all the way into a figure you publish. So every knob is
owned by a branch, and passing one to a branch that cannot read it raises
`ConfigurationError` before any figure is created:

| Keyword | Valid on |
|---|---|
| `vmin`, `vmax`, `cmap`, `show_colorbar`, `contours` | the 2-D heatmap |
| `env`, `source`, `receiver`, `seabed` | a `(depth, range)` heatmap only — not *any* heatmap (`seabed` only with `env`) |
| `label` | the 1-D line cut (it is the legend entry) |
| `stack_offset`, `normalize` | `stacked=True` |
| `value`, `title`, `figsize`, `ax` | every branch |

`contours=` takes any sequence or array of levels and follows one rule on
every map plotter (`plot_field`, `compare_models`, `plot_signal_excess`,
`plot_detection_probability`, `plot_track_exposure`, `plot_sea_ice_map`, and
the explicit depths of `plot_bathymetry_map`): a level outside the map's
range is reported in one warning and the others are drawn, and a map held at
one sample on an axis draws no contour, with a warning, while the map itself
renders. `plot_bathymetry_map` also takes `contours=True` (its default
isobaths, 0–5800 m every 200 m); a number there is one isobath, as on every
map.

Note the second row. `env=` keys on the **axes**, not just on the branch: a
2-D heatmap of `(range, time)` is still a heatmap, but there is no depth axis to
hang a seafloor on, so it rejects too, with a message naming the distinction:

```
ConfigurationError: Field.plot: env= has no effect on a heatmap that is not a
(depth, range) cross-section (coords ['range', 'time']). …
```

### 2.3 `value=` — which number gets drawn

`value=` applies to every branch and picks what the field's complex pressure is
reduced to. It defaults to `'real'` for a time-series field and for every
real field whose unit is not dB (a pressure snapshot in Pa, a detection
probability), to `'magnitude'` for complex data of a kind with no dB unit
(ρc·v, a specific impedance), and to `'dB'` otherwise.

| `value` | Draws | Auto colour treatment (heatmap) |
|---|---|---|
| `'dB'` | the dB view (TL for a pressure field) | depends on the quantity: fitted to the map's levels (§4) for pressure, symmetric about 0 dB for signal excess, autoscaled for reverberation |
| `'level'` | the dB view counted up, so that more is louder: 20·log10\|H\| = −TL for a pressure field, the dB view itself where that is a level (a velocity re 1 nm/s, an intensity re 1 pW/m², a signal excess, a received spectrum); refused wherever `'dB'` is | for a loss kind (a pressure field, a reverberation) its dB colormap REVERSED (`jet`), autoscaled; for a level the `'dB'` treatment, under the `'dB'` caption |
| `'magnitude'` | \|p\|, linear (complex fields only) | the ordered map `'level'` takes (`jet` for pressure: quiet blue, loud red), anchored at zero |
| `'phase'` | arg(p), radians (complex fields only) | `twilight`, fixed ±π |
| `'real'`, `'imag'` | Re(p) / Im(p) (`'imag'` complex only) | linear colormap (`seismic`), symmetric about zero: ±max of the panel for one snapshot (`field.at(time=t)`), so the near field keeps its colour; ±RMS on a `(·, time)` slice, so peaks saturate and the moveout reads; `animate_field` and `plot_time_snapshots` share one window across frames, ±the 99.5th percentile of \|p\| over the whole record (per row), so a frame is comparable with the next — a single snapshot through them is scaled by its record, not by itself |
| `'envelope'`, `'envelope_dB'` | one time trace only (a Field over `time` alone, e.g. `record.at(range=r)`): \|analytic signal\| (`acoustic_signal.envelope`, in the trace's unit), or the same in dB re its peak floored 60 dB below it — the views `plot_waveform` draws of the samples | — (line only) |

The `'real'` view of what `VectorField.norm()`, `declination()`, `azimuth()`
and `energy_density()` return keeps a scale of its own: a length or an energy
density on `viridis` from 0 (the top is the data's largest), a declination on
`RdBu_r` fixed at ±90°, an azimuth on `twilight` fixed at ±180°, and a bearing
(the azimuth on north, east, down axes) on `twilight` fixed at [0°, 360°]. The
registry gives each kind its scale class and window
(`quantities.quantity(kind).scale`, `.limits`), and the plots map the class to
a colormap.
`value='dB'` draws a length's or an energy density's level instead.

The default view of a specific impedance (one `Field` per component of
`vf.specific_impedance()`, of kind `specific_impedance_radial` or
`specific_impedance_vertical`) is
`|p/v|` in Pa·s/m on a **logarithmic** colour scale, fitted to the 2nd and
98th percentiles of its finite, positive cells with an arrow at each end:
`p/v` is unbounded where `v` passes through zero, and a linear scale set by
those cells would leave the rest one colour. `vmin=` / `vmax=` replace a limit
and keep the log scale; NaN and inf cells are drawn blank. It is the quantity
itself, with no division by `ρc`. `plot(value='phase')` draws `arg(p/v)` in
rad over (−π, π] on `twilight`: 0 is resistive (energy carried), ±π/2
reactive (a near field or standing waves).
No phase-aliasing warning is given for the specific impedance, because the
propagation phase cancels in `p/v`: the plot, `compare()` and
`check_sampling('phase')` all pass it (the registry marks the kind
`carrier_phase=False`). A grid too coarse for the finite-difference derivative is flagged when
the velocity is derived (`particle_velocity`); a component much weaker than the
vector (`v_z`) can be off relative to its own size without a warning.

![The heatmap-only knobs](figures/plot_heatmap_knobs.png)

```python
env, source, receiver = deep_water()
model = Bellhop(n_beams=3000)
p = model.run(env, source, receiver)
incoherent = model.run(env, source, receiver,
                       run_mode=RunMode.INCOHERENT_TL)

p.plot(env=env, ax=axes[0][0],
       title='default — limits fitted to the map')
p.plot(env=env, ax=axes[0][1], vmin=70.0, vmax=110.0, cmap='viridis',
       title="vmin=70, vmax=110, cmap='viridis'")
p.plot(env=env, ax=axes[1][0], value='phase',
       title="value='phase' — twilight, ±π")
incoherent.plot(env=env, ax=axes[1][1], contours=(80.0, 90.0, 100.0),
                title='contours=(80, 90, 100) — on the incoherent run')
```

Two things worth reading off that figure. The default limits are fitted to
the map (§4); setting `vmin`/`vmax` yourself is how you zoom on
convergence-zone structure inside them, or hold two figures to one window. And
`contours=` is drawn on the **coherent** field only if you enjoy contouring
speckle: interference nulls put a 90 dB level everywhere. Contours read on a
smooth field, which in practice means an incoherent run, so that is the panel
they are shown on.

### The phase panel needs a grid the level panel does not

`value='phase'`, and equally `'real'` and `'imag'`, draw the **carrier**
rather than its envelope, and a wrapped phase resolves the carrier only while
it turns less than half a cycle between neighbouring samples. That is
Nyquist, so the bound is the half wavelength — on **both** spatial axes, and
at the highest frequency the field carries. Past it the panel does not go
noisy, it goes *smooth*: an aliased phase draws broad, confident-looking
bands that belong to the grid and not to the field, which is why uacpy warns
rather than trusting you to notice.

The bottom-left panel above is that trap, not an illustration of good
practice. At 50 Hz the half wavelength is 15 m, while that receiver grid is
42 m in depth and 331 m in range, so the carrier turns eleven times between
neighbouring samples:

```
Field.plot(value='phase'): depth samples are 42.0168 m apart and range samples
are 331.104 m apart, at or over the 15 m half wavelength at 50 Hz (nominal
c=1500 m/s), so the carrier turns up to 11.04 cycles between neighbouring
samples and this view is aliased. ...
```

The panel is kept because it is the honest shape of the mistake — a deep-water
field over 100 km simply has no readable phase map, since resolving it would
take some 6600 range samples and the fringes would still fall below a pixel.
Read phase on a window you can afford to sample, and read `dB` everywhere
else: `|p|` varies on the interference scale rather than on the carrier, so
the level panels on this same grid are coarse but honest, and they are left
unguarded for that reason.

This is a different bound from the one [`resample_to` and
`eval`](results.md) enforce. Those interpolate *between* stored samples, and
keeping the interpolant off the opposite-phase lobe takes a **quarter**
wavelength; this one asks only whether the stored samples resolve the carrier
at all. Between the two a phase map is coarse but unambiguous.

---

## 3. Overlays: `env=`, `source=`, `receiver=`

**A `Result` carries no `Environment`, `Source` or `Receiver`.** It knows its
model, its backend, its provenance and its frequencies, and nothing about the
water it ran through. That is a deliberate design choice — a result is a value,
not a scene graph — and it has one visible consequence: a TL plot with no `env=`
spans exactly the receiver grid and draws no seabed. That is correct, not a bug.

![What env= and the geometry add](figures/plot_overlays.png)

```python
env, source, _ = shallow_water()
receiver = uacpy.Receiver(depths=np.linspace(1.0, 60.0, 80),
                          ranges=np.linspace(50.0, 5000.0, 250))
tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()

tl.plot(ax=axes[0], show_colorbar=False,
        title='tl.plot()  —  depth axis spans the receiver grid')
tl.plot(env=env, ax=axes[1], show_colorbar=False,
        title='tl.plot(env=env)  —  seafloor drawn, axis extended')
tl.plot(env=env, source=source, receiver=receiver, ax=axes[2],
        show_colorbar=False,
        title='+ source=, receiver=  —  the run geometry')
```

The receiver grid stops at 60 m in a 100 m channel, which makes the difference
plain:

- **top** — the depth axis runs 1–60 m. Everything drawn is data.
- **`env=`** — the axis is extended past the seafloor (to 105 m, 5 % headroom
  below it), the seabed line is drawn and the sediment below it filled. A
  range-dependent bathymetry is clipped to the plotted range span, so a long
  environment does not stretch a short plot. `plot_field(tl, env=env,
  seabed='line')` (and `compare_models(..., seabed='line')`) draws the line
  alone, so the values a field holds below the seafloor stay visible.
- **`source=` / `receiver=`** — the run geometry. The receiver lattice is
  decimated (≤ 20 range dots × 10 depth dots, evenly spaced, the first and last
  receiver kept) so a dense grid does not paint the panel solid;
  `receiver_depth_decimation=n` / `receiver_range_decimation=m` mark every n-th
  depth / m-th range from the first instead, the rule the vector plotters'
  `arrow_depth_decimation` / `arrow_range_decimation` take. Every plotter that
  draws receivers takes the two (`plot_field`, `compare_models`, the sonar
  maps, `plot_environment`, `plot_overview`, `plot_rays`). With `env=`, a
  lattice point deeper than the seafloor at its
  range is left out, since it sits in the seabed. The source is drawn at **r = 0** by the package convention that
  range is measured from it, and the x axis widens by the marker's own half
  width to keep it whole on screen — which is why the last panel starts just
  left of 0 km while the data starts at 50 m.

All three apply to a `(depth, range)` cross-section only (§2.2). `env=` is
accepted by every view that has one — `plot_field`, `plot_signal_excess`,
`plot_detection_probability`, `compare_models`, `plot_field_difference`,
`plot_source_depth_panels`, `plot_vector_field`, `plot_intensity`,
`plot_overview`, `animate_field`, `plot_time_snapshots`,
`plot_matched_field`, `plot_rays` (behind `rays.plot()`), and `plot_result`,
which forwards it. `source=` /
`receiver=` are `plot_field`'s, `plot_signal_excess`'s,
`plot_detection_probability`'s, `plot_environment`'s (`env.plot()`),
`compare_models`'s and
`plot_overview`'s — `compare_models` draws the same markers on **every**
panel, so two models of one scene carry one geometry, while `plot_overview`
marks the receivers on its environment panel only: its TL heatmap's cells are
the receiver grid already. The ray plotter draws
both by default instead, and turns them off with `show_source=False` /
`show_receivers=False`. Ask for an overlay anywhere else —
`arrivals.plot(env=env)`, a `(range, time)` heatmap — and you get a
`ConfigurationError` saying so rather than a silently ignored keyword.

`env=` draws the environment it is given. An engine that cannot read part of
an environment runs on a collapsed copy of it (a `FallbackWarning` says
which part), and the field it returns fills that copy: Scooter handed a
sloping seafloor fills a flat one. To draw the seafloor the engine used, pass
`env=model.projected_environment(env, source, receiver)`, with the arguments
of the run; its own `.plot()` shows that environment alone
([environment §7](environment.md#7-collapse-policy)). Passing the environment
you described is still the right picture of the question you asked.

### Drawing the source somewhere other than the origin

The source marker sits at `r = 0`, because range in uacpy is measured *from*
the source. For a scene built around a fixed receive array that is the wrong
end to anchor: the array is the object that stays put, and the source is the
thing out at range. `env.plot()` therefore accepts
`source_marker_range=5000.0`, which moves the **star** and nothing else.

It is a drawing coordinate, not a property of the `Source` and not an input
to any model — no TL changes, no deck is rewritten. (It is named for the
marker for that reason: a parameter called "source range" would read as a
contradiction on a range axis that starts at the source.) The default `0.0`
is bit-identical to omitting it.

It matters most on a range-dependent bottom, where drawing the source at the
origin does not merely mislabel the picture but shows the mirror-image
geometry, with the array standing on the wrong part of the section — see
`example_43_which_end_carries_the_sources`, which measures what that costs.

---

## 4. The TL colour scale

A TL heatmap's colour limits are **fitted to the levels it draws**: their 1st
and 99th percentiles, rounded outward to a multiple of 10 dB. A shallow-water
map over 29–103 dB takes 30–80 dB, a deep one 60–110 dB, and each uses the
whole colormap; a few deep nulls or the cells beside the source do not set the
limits, and the cells a seabed fill covers take no part. `vmin=` and `vmax=`
(or `clim=(lo, hi)`) always win. With no `title=`, the map is titled by what
the field carries — `200 Hz · source 25 m` — and `title=''` draws none.

![One window against a window per map](figures/plot_tl_scale.png)

```python
env_s, src_s, rcv_s = shallow_water()
env_d, src_d, rcv_d = deep_water()
shallow = Bellhop(n_beams=3000).run(env_s, src_s, rcv_s).to_dB()
deep = Bellhop(n_beams=3000).run(env_d, src_d, rcv_d).to_dB()

for col, (field, env, name) in enumerate(
        [(shallow, env_s, 'Shallow, 200 Hz, 5 km'),
         (deep, env_d, 'Deep (Munk), 50 Hz, 100 km')]):
    field.plot(env=env, ax=axes[0][col], vmin=20.0, vmax=120.0,
               title=f'{name} — one window, vmin=20, vmax=120')
    field.plot(env=env, ax=axes[1][col],
               title=f'{name} — default, fitted to the map')
```

The bottom row is the default, each map fitted to its own levels: both panels
show their structure, and the level difference between them has vanished — the
two colourbars are the only sign of it. The top row holds both to one window
and says something the bottom cannot: the deep-water field at 100 km is roughly
28 dB quieter than the shallow-water field at 5 km, read straight off the
colour. A scale fitted per panel shows one map well; it does not compare two.

The corollaries:

- **Maps drawn to be compared share one scale.** `compare_models` puts its
  grid on the window that holds each panel's own fitted limits, under one
  colourbar, and warns if the fields' depth or range axes do not match, because
  a shared scale over different sample grids is misleading in a subtler way.
  `shared_colorbar` does the same for loss maps you drew one by one with no
  limits, and a multi-depth field's panels share theirs.
- **Two figures are comparable only on limits you set.** A TL image made a
  week apart, or at another frequency, has its own fitted window: pass the
  same `vmin`/`vmax` to both.
- **Narrow for structure, and say so.** Set the window when the variation you
  are after occupies a fraction of the fitted one, as in §2.3 — and then say
  so on the figure.
- **No-energy cells are grey, no-data cells blank, and a saturated colour
  carries an arrow.** A cell the model reported no energy for (a loss of
  `+inf`, e.g. a Bellhop cell no beam reached) is drawn in a flat
  grey (`uacpy.visualization.style.NO_ENERGY_COLOR`), never on the colour
  scale, and takes no part in the colour limits or the contours. A `NaN` cell
  (outside the modelled domain) renders as the axes background. A real level
  past the window takes the window's end colour, and the colourbar then ends
  in an arrow on that side, so the end colour reads as "this much or more".
  The dB line and bar plots (a 1-D cut of `plot_field`, `compare`, `plot_psd`,
  `plot_band_levels`, `plot_cumulative_exposure`)
  leave a no-energy sample out the same way: the line breaks there and the
  sample takes no part in the fitted axis. The result keeps its value.

---

## 5. Composition with `ax=`

Every single-axes plotter takes `ax=`. Hand it one and it draws into your axes
and returns `(fig, ax)` for that figure; hand it nothing and it makes its own of
`figsize=`.

![Composing carriers, results and comparisons](figures/plot_composition.png)

```python
env, source, receiver = shallow_water()
bellhop = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
kraken = Kraken().run(env, source, receiver).to_dB()

fig = plt.figure(figsize=(11.0, 6.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.2],
                      hspace=0.38, wspace=0.24)

env.ssp.plot(ax=fig.add_subplot(gs[:, 0]), title='env.ssp.plot()')
ax_tl = fig.add_subplot(gs[0, 1])
bellhop.plot(env=env, source=source, ax=ax_tl, title='Bellhop TL')
ax_tl.axhline(CUT_DEPTH, color='white', lw=1.2, ls='--')

ax_cut = fig.add_subplot(gs[1, 1])
uacpy.plot.compare(
    [bellhop.at(depth=CUT_DEPTH), kraken.at(depth=CUT_DEPTH)],
    labels=['Bellhop', 'Kraken'], ax=ax_cut,
    title=f'compare() — TL at {CUT_DEPTH:g} m')

# The cut is the map's own row, so the two range axes have to line up — and
# `bellhop.plot` took its colourbar out of the map's width alone.
fig.canvas.draw()
b_map, b_cut = ax_tl.get_position(), ax_cut.get_position()
ax_cut.set_position([b_map.x0, b_cut.y0, b_map.width, b_cut.height])
```

Four rules make this work:

**Depth-axis inversion is idempotent.** `Axes.invert_yaxis` *toggles*, so a
plotter that called it unconditionally would flip the axis back to
increasing-upward the second time you drew into the same axes. Every uacpy
plotter goes through one helper that inverts only if the axis is not already
inverted, so overlaying two fields — or a field and an SSP — on one `ax` is
safe in any order and any number of times.

**`figsize=` is ignored when you pass `ax=`.** The figure already exists. Size it
yourself in `plt.subplots(figsize=…)` or `plt.figure(figsize=…)`.

**A colourbar beside one axes has one width.** Every plotter that draws its bar
beside the axes it is handed takes the same share of that axes for it
(`uacpy.visualization.style.COLORBAR_FRACTION`, 4.6 % of its width, and
`COLORBAR_PAD`, 2 %), so a TL map, a spectrogram and a modes heatmap drawn side
by side keep plot areas of one size. A grid's bar, a bar shared by several
panels and a map's bar (sized to the map's drawn height) keep their own.

**Credits follow the result into any figure.** The grey provenance footnote —
`Model: Bellhop (fortran) — Michael B. Porter`, naming the
backend that ran (`result.backend`) beside the model, plus a `Data:` block
listing the sources of a fetched `env` or carrier the plotter draws — is written on the
figure the result is drawn in: the one the plotter creates, or yours when you
pass `ax=` or `fig=`. Each plotter adds what it drew, so the footnote of a
composed figure lists every model and data source in it once, in the order
drawn, several models one per line under `Model:` as `compare_models` lists
them (the figure above credits Bellhop and Kraken). A result derived from
several models (a `tl_difference`, `field_statistics`) adds each of them; one
that carries no model provenance (a `Field` built from your own arrays) and
bare arrays add nothing. Panels drawn into a `SubFigure` are credited in the
footnote of the figure it belongs to; `plot_overview` credits by its own
`show_data_credit=`. The footnote is the figure's `supxlabel`, the bottom label
matplotlib's layout engines lay out, so a `fig.tight_layout()` you call keeps
every label clear of it; on a figure with no layout engine the plotter raises
the subplot bottom until the labels drawn so far clear it (call
`shared_colorbar` after the last plotter). A `supxlabel` you wrote yourself is
kept, and a `ProvenanceWarning` hands you the credit text to place. Colorbars
are drawn per axes: pass `show_colorbar=False` on the panels that should share
one. The multi-panel plotters below open their figure with
`layout='constrained'`, which places their shared colorbar, title and footnote
itself. matplotlib refuses to switch
a figure holding a colorbar to the tight engine ("Colorbar layout of new
layout engine not compatible with old engine"), so on these figures
`fig.tight_layout()` and `plt.tight_layout()` re-run the constrained engine
instead and move nothing; their `pad` / `h_pad` / `w_pad` / `rect` settings
are not used and say so (`fig.get_layout_engine().set(w_pad=…, h_pad=…)` sets
this engine's padding).

A handful of plotters are **figure-level** and take no `ax=`, because one axes
is not enough to hold what they draw: the multi-panel `compare_models`,
`plot_field_statistics`, `plot_source_depth_panels`, `plot_bottom_properties`,
`plot_overview`, `plot_lsfir_diagnostics` and `plot_time_snapshots` (each
takes `fig=`, a `Figure` or `SubFigure` to draw into), and `save_animation`
(it writes a file). `plot_result` and
`plot_carrier` hand `ax=` on to the plotter they select. `plot_frf` takes a
**pair** of axes instead, being inherently two stacked panels;
`Field.plot_transfer_function` does the same via `ax=(ax_mag, ax_phase)`.
Every multi-panel plotter returns its panels as a numpy array of Axes, which
unpacks as `fig, (ax_mag, ax_phase) = plot_frf(...)`.

### `Field`'s two rendering shortcuts

Beyond `.plot()`, a broadband `Field` carries two methods that render a
reduce-then-plot view of one receiver cell:

| Method | Draws |
|---|---|
| `H.plot_transfer_function(ax=None, label=None, …)` | 20·log10\|H\| (autoscaled, a null on `plot_frf`'s 120 dB floor) over arg(H) in radians, two stacked panels sharing a log frequency axis — `plot_frf`'s convention, so a model and a measurement overlay on one pair (`label=` names each) |
| `ir.plot_impulse_response(ax=None, …)` | an impulse response `h(t)` (1/s) it is handed — `H.to_time_trace(depth=…, range=…, sample_rate=fs)`, or one cell of `H.impulse_response(sample_rate=fs)`; an `H(f)` is refused |

Both squeeze singleton axes and require the field to reduce to a single
`(depth, range)` cell — `H.at(depth=…, range=…).plot_transfer_function()`.
`plot_transfer_function(H)` and `plot_impulse_response(ir)` are the
function forms (§7).

---

## 5a. Vector fields: particle velocity, intensity and a vector sensor

A `VectorField` (the particle velocity `Field.particle_velocity` derives,
its pressure beside it, or the intensity of that velocity;
[results §6c](results.md#6c-particle-velocity-vector-sensor-output-and-intensity))
draws itself with three plotters, `vf.plot()` choosing among them by what the
vector holds: arrows on a (depth, range) section, a level map per part
otherwise, stacked traces for a record at four cells or fewer. The figures
below share one section, a 50 Hz tone in the 100 m channel, a quarter
wavelength between display cells in range and 3 m in depth, each cell on a
λ/50 stencil; a coarse single-frequency grid draws as noise, since the arrows
turn by a wavelength's worth of phase between cells.

```python
def _velocity_section():
    env, _, _ = shallow_water()
    source = uacpy.Source(depths=25.0, frequencies=50.0)
    wavelength = 1490.0 / 50.0                 # at the slowest water speed
    display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                             ranges=np.arange(300.0, 2100.0, wavelength / 4))
    grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                         range_spacing=wavelength / 50)
    kraken = Kraken()
    p = kraken.run(env, source, grid)
    env_run = kraken.projected_environment(env, source, grid)
    return p.particle_velocity(env_run, receiver=display), env_run
```

**Levels.** `style='levels'` draws one `plot_field` panel per part, the
pressure first: the coordinate axes are shared and the value axis never, so
the TL runs down and the velocity levels (dB re 1 nm/s) up.

![The pressure and both velocity components](figures/plot_velocity_levels.png)

```python
vf, env_run = _velocity_section()
fig, _ = uacpy.plot.plot_vector_field(vf, style='levels', env=env_run)
```

**Arrows.** A velocity on a section draws as the instantaneous vectors
`Re(V·exp(iφ))` at `phase_deg=φ` over its level; a sequence of phases draws
one panel each, on one arrow and colour scale. Over a cycle each cell's arrow
turns along an ellipse (Fahy, *Sound Intensity*, §3.7.3), so the four
instants below are not one picture shifted. Arrow length grows as the
fourth root of the magnitude (`arrow_scale='fourth_root'`), and the depth
axis runs down, so a `v_z` positive down is drawn down. Each arrow points along
the vector in the panel's own coordinates, km across and m down, so it carries
the section's vertical exaggeration: on a panel that stretches depth about 8×
against range, a velocity 16° off the horizontal is drawn near 67°; the level
maps of `style='levels'` give each component's size free of it. The arrows are
thinned by the receiver markers' rule, evenly spaced in sample order (evenly on
the page on an evenly sampled axis), at most 25 along each axis and one per 0.3
inch of the panel, inset so the outermost lie whole in the panel;
`arrow_depth_decimation=n` / `arrow_range_decimation=m` draw one on every n-th
computed depth / m-th computed range instead, on the samples themselves.

![The particle velocity at four instants](figures/plot_velocity_arrows.png)

```python
near = vf.window(range=(300.0, 900.0))
fig, _ = uacpy.plot.plot_vector_field(near, phase_deg=(0, 45, 90, 135),
                                      env=env_run)
```

**Intensity.** `plot_intensity` draws the active intensity, the mean power
flow, as arrows over its level, or over the TL of the velocity's pressure
with `background='tl'`. Handed a velocity it draws `vf.intensity()`; it takes
`ax=`, so the two views share one figure. A reactive intensity
(`vf.reactive_intensity()`) is drawn the same way: its arrows point down the
gradient of the mean-square pressure, toward the nulls, and carry no power on
average.

![Active intensity over its level and over TL](figures/plot_intensity_maps.png)

```python
fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), layout='constrained')
uacpy.plot.plot_intensity(vf, ax=axes[0], env=env_run,
                          title="background='level' (default)")
uacpy.plot.plot_intensity(vf, ax=axes[1], background='tl', env=env_run,
                          title="background='tl'")
```

**Streamlines over a band.** One frequency's intensity in a waveguide turns
in loops where the modes interfere. Averaged over a band
(`intensity(average='band')`, every bin weighing the same) it settles into an
outward flow, bending down into the seabed near the source, which
`style='streamlines'` draws as power-flux lines. A band needs a fine bin
spacing (1 Hz here) and a stencil at λ/50 of its top frequency; the mesh at
the band's foot then has to hold that stencil, and the `n_mesh` is the one
the derivation names when the default mesh is too coarse.

![Band-averaged intensity as streamlines](figures/plot_intensity_streamlines.png)

```python
band = np.arange(100.0, 301.0, 1.0)                    # 1 Hz bins
source = uacpy.Source(depths=25.0, frequencies=band)
display = uacpy.Receiver(depths=np.arange(5.0, 96.0, 5.0),
                         ranges=np.arange(250.0, 6001.0, 250.0))
h = 1490.0 / band[-1] / 50                             # λ/50 at the top
grid = display.with_gradient_stencil(depth_spacing=h, range_spacing=h)
kraken = Kraken(n_mesh=1131)
H = kraken.run(env, source, grid, RunMode.BROADBAND)
env_run = kraken.projected_environment(env, source, grid,
                                       RunMode.BROADBAND)
iv = H.particle_velocity(env_run, receiver=display).intensity(
    average='band')
fig, _ = uacpy.plot.plot_intensity(iv, style='streamlines', env=env_run)
```

**A vector sensor's record.** Synthesised from a source waveform and turned
to the sensor's axes (`to_sensor_axes`, here at a bearing of 30°), the record
draws as stacked traces, the pressure first; `show_hodograph=True` adds the
particle motion in the top, side and front planes. The top view is a line:
in this axisymmetric geometry the horizontal motion is along the bearing.
For a vector from `to_north_east_down` (its `orientation` is
`'north_east_down'`) the level panels are titled North, East and Down, the
traces are labelled `v_N`, `v_E`, `v_D` (`ρc·v_N` in Pa, `I_N` for
an intensity) and the hodograph views are titled north–east, north–down and
east–down; every other orientation keeps x, y and z. Each part is drawn as
it holds its values, the velocity in m/s on a value axis of its own; the
vector `in_pressure_units()` (ρc·v, from the medium the vector records) is
drawn in Pa, on the pressure's scale.

![A vector sensor's channels and hodographs](figures/plot_vector_traces.png)

```python
band = np.arange(100.0, 200.5, 0.5)
source = uacpy.Source(depths=25.0, frequencies=band)
sensor = uacpy.Receiver(depths=50.0, ranges=2000.0)
grid = sensor.with_gradient_stencil(depth_spacing=0.15,
                                    range_spacing=0.15)
kraken = Kraken(n_mesh=753)              # the count the derivation names
H = kraken.run(env, source, grid, RunMode.BROADBAND)
env_run = kraken.projected_environment(env, source, grid,
                                       RunMode.BROADBAND)
vs = H.particle_velocity(env_run, receiver=sensor)
_, chirp = lfm_chirp(110.0, 190.0, 0.08, sample_rate=2000.0)
traces = vs.synthesize_time_series(
    source_waveform=chirp * np.hanning(chirp.size), sample_rate=2000.0)
xyz = traces.to_sensor_axes(bearing_deg=30.0)
fig, _ = uacpy.plot.plot_vector_traces(xyz.window(time=(1.30, 1.55)),
                                       show_hodograph=True,
                                       figsize=(14.0, 7.0))
```

---

## 6. Free plotters: arrays in, no object

Most DSP, comms and noise routines return small named results that plot
themselves (`welch(x, fs).plot()`, §1); each `.plot()` calls a free plotter,
the array form of the same picture, which also draws arrays you computed
yourself. A few return a plain array (`envelope`, `auditory_weighting`,
`subcarrier_response`); those pictures have the free plotter alone
(`plot_waveform(x, fs, value='envelope')`, `plot_weighting`,
`plot_subcarriers`).

![Four free plotters](figures/plot_dsp.png)

```python
rng = np.random.default_rng(0)
sample_rate = 4000.0
trace = _time_series().isel(depth=0).at(range=1000.0)
# Model pressure is referenced to a unit source at 1 m; scale it to a
# 170 dB re 1 µPa² m² projector so the dB axes read physically.
p_t = 316.0 * np.asarray(trace.data, dtype=float)

# detrend=False on both: the synthesised pressure has no DC to remove,
# and taking each segment's mean off a segment holding part of the
# pulse leaves a Hann-shaped residue in the lowest bins.
f_s, t_s, S = spectrogram(p_t, sample_rate, nperseg=256, detrend=False)
t_s = t_s + float(trace.coords['time'][0])   # from the record's own start
f_p, P = welch(p_t, sample_rate, nperseg=1024, detrend=False)

mod = Modulator('16qam')
bits = rng.integers(0, 2, size=4 * 600)
symbols = awgn(mod.modulate(bits), 18.0, rng=rng)

uacpy.plot.plot_spectrogram(f_s, t_s, S, ax=axes[0][0], vmin=30, vmax=85,
                            freq_max=800.0,
                            title='plot_spectrogram — chirp at 1 km')
uacpy.plot.plot_psd(f_p, P, ax=axes[0][1], ymin=0, ymax=80,
                    title='plot_psd — same trace')
uacpy.plot.plot_constellation(constellation('16qam'), ax=axes[1][0],
                              scheme='16qam',
                              title='plot_constellation — 16-QAM map')
uacpy.plot.plot_received_symbols(symbols, ax=axes[1][1],
                                 ideal=constellation('16qam'),
                                 title='plot_received_symbols — received, 18 dB SNR')
```

The pairing is one-to-one and mechanical: `spectrogram` → `plot_spectrogram`,
`welch` → `plot_psd`, `cwt` → `plot_cwt`, `fk_transform` → `plot_fk`,
`ambiguity_function` → `plot_ambiguity`. Pass the result itself, or its
arrays (§1): the plotter takes either spelling.

The spectral estimators also carry the pairing themselves: a
`SpectralEstimate` or a `ProbabilisticSpectralEstimate` has `.plot()`, which
picks the plotter from the `method` the estimate was computed with and labels
the axis from its `scaling` and `ref` — see
[signal processing](signal.md#3-spectra-levels-and-bands). Like every plotter
here it returns `(fig, ax)`.

Two conventions to know before reading the levels:

- **dB references are the plotter's, not the data's.** The acoustic plotters
  take `ref=1e-6` (1 µPa). A model field is pressure for a *unit* source at
  1 m, not the pressure at a real projector — multiply by the source amplitude
  in Pa (above, 316 Pa ≈ 170 dB re 1 µPa² m²) before reading a dB axis as a
  received level. `plot_psd`, `plot_ppsd` and `plot_band_levels` fit their
  level window to what they draw; `plot_wenz` and `plot_weighting` keep a fixed
  one, under which a unit-source trace sits below `ymin`.
- **`draw_sound_cone`, `draw_slowness_line` and `draw_contours` are overlays,
  not plots.** They take an existing `ax` as their first positional argument
  and annotate an f-k or τ-p panel, or a map, you already drew.

The science behind these lives on the pages that own it:
[signal processing](signal.md) for the time-frequency and transform plotters,
[array processing](arrays.md) for `plot_beam_power`,
[communications](comms.md) for the constellation/eye/BER family,
[noise](noise.md) for Wenz and weighting, [sonar](sonar.md) for signal excess,
detection probability and the ROC.

---

## 7. Reference — every public plotter

All 84 plotters in `uacpy.plot.__all__`, plus the two coastline calls they
draw land with — `__all__` holds plotters and nothing else, so
`from uacpy.plot import *` binds no submodule name such as `signal` or
`noise`. **ax** marks a single-axes plotter you can
compose with. Every entry takes `title=` except `plot_result` and
`plot_carrier` (they forward yours), `shared_colorbar` (a colorbar on an
existing figure) and the three `draw_*` overlays; every entry takes
`figsize=` except `plot_result`, `plot_carrier`,
`shared_colorbar`, the three `draw_*` overlays and
`plot_time_snapshots`, which sizes itself from `figsize_per_panel=` instead.

### Fields and results

| Plotter | ax | Draws |
|---|---|---|
| `plot_result(result, env=None, **kw)` | — | type-dispatcher behind every `Result.plot()`; for a multi-depth run's field (`ncols=`), one TL panel per source depth, on a grid it builds itself, each marking **its own source** (pass `source=` to override); it warns when the `Source` carried weights other than 1, which the panels do not apply |
| `plot_carrier(carrier, **kw)` | — | type-dispatcher behind every carrier's `.plot()`: `plot_environment`, `plot_ssp`, `plot_range_profile` or `plot_absorption` |
| `plot_transfer_function(field, ax=None, *, title=None, label=None, figsize=(8, 6), dynamic_range_dB=None)` | — | a broadband field at one receiver cell: 20·log10\|H\| (autoscaled, a null on a floor `dynamic_range_dB` — 120 dB unless given — below the peak, as `plot_frf` draws it; a no-energy sample is a gap) over arg(H) in radians, captioned "Frequency response — <the cell>" by default, two stacked panels on a log frequency axis (`label=` names an overlay) (`ax=` takes the pair); `field.plot_transfer_function()` is the object form; the top panel is the field's `'level'` view (a velocity reads re 1 nm/s), and a specific impedance, which has none, is refused (`field.no_level`) |
| `plot_impulse_response(field, ax=None, *, title=None, figsize=(8, 4))` | ✓ | an impulse response `h(t)` (1/s) at one receiver cell, as `H.to_time_trace(depth=…, range=…, sample_rate=fs)` returns it (an `H(f)` is refused); `field.plot_impulse_response()` is the object form |
| `plot_field(field, ax=None, …)` | ✓ | the workhorse — §2 |
| `plot_source_depth_panels(field, *, env=None, ncols=None, title=None, figsize=None, fig=None, **kwargs)` | — | what `field.plot()` draws for a field over `source_depth` (a multi-depth run): one `plot_field` panel per source depth, titled by its depth, the source marked on each (depth, range) panel; `ncols` panels per row (up to 3 unset); `fig=` draws the grid into a subfigure; `**kwargs` go to `plot_field` for every panel |
| `plot_vector_field(vf, ax=None, *, style=None, phase_deg=0.0, arrow_scale='fourth_root', dynamic_range_dB=20.0, arrow_depth_decimation=None, arrow_range_decimation=None, env=None, title=None, figsize=None)` | — | what `vf.plot()` draws of a `VectorField` that is no intensity section and no record of traces, so the two calls draw one picture. `style=None` chooses the view by what `vf` holds: the arrows at phase 0 of a velocity on a (depth, range) section of several depths and ranges (its length-1 axes aside: one frequency, `vf.at(frequency=…)`, or one time sample, `vf.at(time=…)`; cylindrical frame, linear components), the levels of any other vector, a single receiver depth or range included; `'levels'` or `'arrows'` forces one, `'arrows'` refused where it cannot be drawn. Levels: one `plot_field` panel per part (the pressure, then the components), side by side, the coordinate axes shared and the value axis never (a loss runs down, a level up), each titled by what it holds (`Radial particle velocity`); `ax=` takes one Axes per part. Arrows: the vectors `Re(V·exp(iφ))` at `phase_deg=φ` over the level of the amplitude (dB re 1 nm/s); a sequence of phases draws a panel each on one arrow and colour scale, `(0, 45, …, 315)` Fahy's eight snapshots (*Sound Intensity*, Fig. 3.11); a time sample takes no phase; at most 25 arrows per axis and one per 0.3 in of the panel, evenly spaced in sample order as the receiver markers are, or on every n-th / m-th computed depth / range with `arrow_depth_decimation=` / `arrow_range_decimation=`, the lattice inset so no arrow is cut by the frame and none drawn below the `env=` seafloor; the longest arrow is 0.9 of the arrow spacing on the page; each points along the vector in the drawn coordinates (depth down, so `v_z` positive down is drawn down); length ∝ \|v\|^¼ (`'fourth_root'`), ^½ (`'sqrt'`), `'linear'`, or `'dB'`, linear in level over `dynamic_range_dB` below the longest; the scale and the longest arrow named in the colorbar. A keyword the view drawn does not read is refused at any value but its default, the refusal naming what reads it; `env=` draws the seabed; a new figure is 3.5 in a panel across (10 at least, one more for the colour scale) and 4 in a row unless `figsize=` is given (15 × 8 for eight phases) |
| `plot_intensity(iv, ax=None, *, style='arrows', arrow_scale='fourth_root', dynamic_range_dB=20.0, arrow_depth_decimation=None, arrow_range_decimation=None, background='level', env=None, title=None, figsize=(8, 5))` | ✓ | what `iv.plot()` draws of an active or reactive intensity `VectorField` on a (depth, range) section (a velocity with its pressure is drawn as `vf.intensity()`): its vectors, arrows as in `plot_vector_field`, or `style='streamlines'`, the power-flux streamlines (Fahy, *Sound Intensity*, Figs 4.13-4.16 and 10.15), over `background='level'` (dB re 1 pW/m²), `'tl'` (the TL of a velocity's pressure part; an intensity, holding none, is refused, `vector.no_pressure`) or `None` (the arrow scale in a legend); a band average (`vf.intensity(average='band')`) reads better than one frequency |
| `plot_vector_traces(vf, ax=None, *, show_hodograph=False, title=None, figsize=(10, 6))` | — | what `vf.plot()` draws of a `VectorField` over `time` at four cells or fewer: every part stacked on one time axis, the pressure first (one line per cell, a legend for several); `show_hodograph=True` adds the particle motion over the record, three views in the sensor frame — top (x across, y down), side (x across, z down), front (y across, z down), the layout of Akal & Berkson, *Ocean Seismo-Acoustics*, p.630, Fig. 2 — and the radial–vertical side view in the cylindrical frame, on one scale at equal aspect (for a `to_north_east_down` vector the top view is north across and east down); each part is drawn in its own unit, a velocity in m/s on a value axis of its own, a vector in pressure units (`in_pressure_units()`) in Pa on the pressure's scale; `ax=` takes one Axes per part, then per view; `env=` is refused |
| `compare(fields, labels=None, ax=None, *, value=None)` | ✓ | overlay several 1-D sliced fields on one axes; `fields` is a list or a `{label: field}` dict, as for `compare_models` and `uacpy.metrics.field_statistics`, and all three drop `None` entries (a model that did not run); each cut is `plot_field`'s line view (a one-sample cut's marker, a time trace's envelope views, a signal-excess cut's SE = 0 dB line, drawn once; the detected ranges are shaded for one cut only); untitled, it is captioned with the coordinate its cuts share (`Depth = 49 m` for `at(depth=50.0)` on a 49 m grid row), as `plot_field` captions one cut |
| `compare_models(fields, labels=None, *, env=None, seabed=None, ncols=None, contours=None, fig=None, **mpl_kw)` | — | side-by-side heatmap grid, one shared colourbar; `seabed='line'` draws each panel's seafloor as a line, as `plot_field` does; every field must be 2-D once its length-1 axes drop (1-D cuts go to `compare`); `fig=` draws into a `Figure`/`SubFigure` you lay out, `**mpl_kw` reaches every panel's `pcolormesh` |
| `plot_field_difference(difference, ax=None, *, env=None, vmax=None, cmap=None)` | ✓ | the difference map `d = uacpy.metrics.tl_difference(field, reference)` (`field - reference` in dB; `d.plot()` is the same picture) on a diverging map (`RdBu_r` unless `cmap=` is given), symmetric about zero; positive where `field` reads higher (more loss for TL). The window is `[-vmax, +vmax]`, by default the data's span ±max\|Δ\| — the window `plot_field(d)` and `compare_models` give it too; `vmin=` is refused, as on `plot_signal_excess`; a cell with no difference (no energy, or no number, in either field: NaN) is drawn in the no-energy grey, not the neutral colour of agreement |
| `plot_field_statistics(statistics, *, fig=None)` | — | the `FieldStatistics` `uacpy.metrics.field_statistics(fields, depth=…)` returns (`.plot()` is the same picture): two bars per field at one depth — its mean and, beside it, its standard deviation (separate bars, not error bars) — plus the pairwise RMS-difference matrix |
| `shared_colorbar(fig, axes, *, label=None, **kw)` | — | one colorbar for a row or grid of panels drawn with `show_colorbar=False`, taken from their own mappable. Loss maps drawn with no limits are put on the window that holds them all; panels whose limits or colormaps you set are refused when they are not on one colour scale — a single bar over two scales describes one and mislabels the rest |
| `plot_signal_excess(field, ax=None, *, env=None, source=None, receiver=None, contours=(0.0,), …)` | ✓ | diverging SE heatmap + labelled SE contours, by default the SE = 0 detection boundary; `plot_signal_excess(se, contours=(0.0, 10.0))` adds the SE = +10 dB line, `()` draws none → [sonar](sonar.md) |
| `plot_detection_probability(field, ax=None, *, env=None, source=None, receiver=None, contours=(0.1, 0.5, 0.9), …)` | ✓ | `P_D` on a fixed [0, 1] scale with labelled contours → [sonar](sonar.md). Both sonar panels take `source=`/`receiver=` like `plot_field`: a detection map answers "would this array hear that target", so the two things it is about belong on it |
| `draw_contours(ax, field, levels, *, value=None, label=None, color='black', ls='solid', lw=1.3)` | overlay | contour lines of a second `Field` over a map already drawn, read as `plot_field` reads it (its default view, range in km): `draw_contours(ax, pd, levels=[0.5], label='Pd = 0.5')` puts one budget's `P_D = 0.5` line over another's signal-excess map; `label=` makes the lines one legend entry, without it each line carries its level |
| `plot_track_exposure(field, ax=None, *, positions=None, depth=None, contours=None, …)` | ✓ | a moving source's cumulative SEL seen from above — along the line by distance from it, mirrored — with the line, a tick per event (up to 200) and labelled contours (an exposure criterion, say); each cell spans half a spacing around its own distance, so a strip the closest approach leaves around the line is blank (not computed); a cell no event reached is grey, outside the colour window (§4's rule); what `.plot()` draws for `Field.track_exposure(..., along=)` → [results](results.md#6b-weighted-accumulated-and-moving-source-exposure) |
| `animate_field(field, ax=None, *, env=None, fps=30, …)` | ✓ | a `FuncAnimation` sweeping the time axis |
| `save_animation(field, path, *, fps=30, figsize=(8, 4.5), …)` | — | render that animation to GIF/MP4 (writer from the suffix), with `animate_field`'s defaults |
| `plot_time_snapshots(fields, times, *, env=None, fig=None, …)` | — | per-model rows × per-time columns of `p(d, r, t)`, each cell at its own coordinates on any receiver grid |

### Rays and modes

| Plotter | ax | Draws |
|---|---|---|
| `plot_rays(rays, ax=None, *, env=None, …)` | ✓ | the ray fan of a `Rays` result, coloured by boundary interaction; `rays.plot()` is the same picture |
| `plot_arrivals(arrivals, ax=None, *, …)` | ✓ | amplitude-vs-delay stems of an `Arrivals` result; `arrivals.plot()` is the same picture |
| `plot_mode_shapes(modes, ax=None, *, n_modes=None, mode_numbers=None, label=None, color=None, …)` | ✓ | the mode shapes ψ_m(z) as overlaid curves (`modes.plot()` is the same picture); `mode_numbers=` draws chosen modes, 1-based (`np.flatnonzero(mask) + 1` for the modes a criterion picks); `color=` paints a set one colour and `label=` gives it one legend entry, so two sets overlay on one `ax=`; a mode that is not trapped (`modes.trapped` False, the continuous spectrum, JKPS §2.4.5.1) is dotted and labelled `(not trapped)`, and the seabed of the set's `modes.media` table is the dashed seafloor line |
| `plot_mode_wavenumbers(modes, ax=None)` | ✓ | `Re(k_m)` vs mode index, with `Im(k_m)` when non-zero → [Kraken](../models/kraken.md) |
| `plot_modes_heatmap(modes, ax=None, *, n_modes=None, mode_numbers=None, …)` | ✓ | ψ_m(z) as a (depth, mode index) image; chosen modes that do not run consecutively sit side by side, each column labelled with its number |
| `plot_mode_speeds(modes, ax=None, *, seabed_sound_speed=None, …)` | ✓ | phase speed per mode index, plus group speed when the result carries it; the trapped/leaky boundary and count at the seabed speed the result records (`modes.media.halfspace_sound_speed`, counted by `modes.trapped`), or at `seabed_sound_speed` when given |
| `plot_mode_attenuation(modes, ax=None, *, seabed_sound_speed=None, label=None, color=None, …)` | ✓ | modal attenuation `\|Im k_m\|` against phase speed, log-log, the seabed speed ruled (the result's, or `seabed_sound_speed`); `label=`/`color=`/`marker=` overlay a default and a `leaky_modes=True` set |
| `plot_dispersion(dispersion, ax=None, *, n_modes=None, mode_numbers=None, …)` | ✓ | phase and group speed vs frequency — the dispersion diagram of the `ModeDispersion` `uacpy.Modes.dispersion(modes_by_frequency)` returns (`.plot()` is the same picture); the first 3 modes unless `n_modes=` or `mode_numbers=` (not both) says otherwise |
| `plot_greens_function(greens_function, ax=None, *, frequency_index=0, depth=None, modes=None, dynamic_range_dB=None, …)` | ✓ | \|G(k_r, z)\| from a Scooter `.grn`; `modes=` marks the trapped eigenvalues on it; the dB window is 60 dB under the panel peak unless `dynamic_range_dB=` says otherwise |
| `plot_wavenumber_sampling(sampling, ax=None, *, …)` | ✓ | the k_r axis a Hankel transform is sampled on, with the wrap-around limit `rmax` implies: the `WavenumberSampling` record `acoustics.wavenumber_sampling(f, c_low=…, c_high=…, delta_k=…, rmax=…)` computes, whose `.plot()` is this call |
| `plot_reflection_coefficient(rc, ax=None, *, value='magnitude', show_phase=None, mark_critical=None, label=None, color=None, …)` | ✓ | a `ReflectionCoefficient` (`rc.plot()` is the same picture): the line \|R\|(θ) of a narrowband table (`value='loss'` for `-20·log10\|R\|`, `value='phase'` for the phase in radians; `show_phase=True` overlays the phase on a twin axis; `mark_critical=True` rules the critical angle the table carries; `label=`/`color=`/line keywords overlay several tables), or the map \|R\|(θ, f) of a broadband one (`ReflectionCoefficient.stack([...], angles_deg=…)` builds it from one table per frequency) |
| `plot_covariance(covariance, ax=None, *, …)` / `plot_replicas(replicas, ax=None, *, …)` | ✓ | a `Covariance` (CSDM image) / one element's replica magnitude over the candidate grid; each `.plot()` is the same picture |

`plot_dispersion` draws a record built from several results at once:
`uacpy.Modes.dispersion(modes_by_frequency)` takes a sequence of `Modes`, one
per frequency — sorted by each result's own `f0`, so the caller need not —
because a dispersion curve is not a property of any single run. Where a
backend reported no group speed it takes the finite difference
`Modes.group_speeds_between` of neighbouring frequencies, at their midpoint
frequency; the record holds both on their own frequency axes, and the mode
sets' `data_sources`, which its figure credits. `plot_mode_speeds`
draws the group speed only where the backend filled it — `krakenc` does,
`kraken` prints zeros (see [Kraken](../models/kraken.md)).

### Source

| Plotter | ax | Draws |
|---|---|---|
| `plot_mode_excitation(pattern, ax=None, *, show_array_factor=True, dynamic_range_dB=None)` (40 dB when unset) | ✓ | the `ExcitationPattern` `modes.excitation_pattern(source, sound_speed=…)` (or `env=…`) returns — one of the two is required: the angle axis is measured against that speed, so the call refuses to default it; `.plot()` is the same picture. What a source array drives, both ways on one angle axis: a stem per mode at its grazing angle, height `|Σₙ wₙ·φₘ(zₙ)|` (the waveguide's answer — Medwin & Clay §11.3.1, *mode filters*), over the free-field pattern of the same array — its **array beam pattern** `P(θ)=f(θ)·A(θ)` when the elements are directional, the bare array factor `A(θ)` when not (Butler & Sherman §7.1.1). They agree while the pattern is symmetric in ±θ and part company once steering breaks it, which is why both are drawn |
| `plot_beam_pattern(pattern=None, ax=None, *, polar=True, mirror=False, fill=True, rmin=None)` | ✓ | the `.sbp` directivity table, on polar axes oriented like the field: 0° along increasing range, positive angles downward. `source.plot_beam_pattern()` is the object form; `None` draws the flat 0 dB circle Bellhop substitutes for an omni source |
| `plot_beam_power(angles_deg, power=None, ax=None, *, at=None, reference='peak', value='dB', label=None, …)` | ✓ | a scanned beam's power against **look** angle, from the `BeamformedField` that `beamform_field` returns (or look angles and `power=` as arrays); `beams.plot()` is the object form. The receive dual of `plot_beam_pattern` — that one is a *launch* fan and labels itself so. `at=` picks the point when the beamformer ran over a grid, or the bin when it ran over a band — an index, or coordinates such as `at={'range': 4000.0}` read off its `grid_coords`; the title names the point |

The polar orientation is not cosmetic. The `.sbp` angle axis *is* Bellhop's
launch declination `alpha` — a Bellhop run refuses, angle for angle, a
pattern that does not span its `launch_angles_deg` fan — and `ray2D(1)%t = [COS(alpha), SIN(alpha)]/c`
(`Bellhop/bellhop.f90:453`) over a depth axis that is positive downward sends
`alpha > 0` deeper. A lobe drawn below the horizontal is therefore a lobe that
ensonifies the water below the source in the TL image beside it.

**The sector is always ±90°, in both renderings.** A launch steeper than
±90° has `COS(alpha) < 0`, so it traces to *negative* range and never enters
the `r > 0` the field is evaluated on — traced directly, `alpha = ±127.5°`
gives `r` in `[-6000, 0]` while `alpha = ±42.5°` reaches `+6000`. That makes
`[-90, 90]` the whole of what a `.sbp` has to say, so there is nothing to
choose between: every pattern lands on the same axes, and two of them can be
compared by eye. `polar=False` takes the identical limit as its `xlim`.

It is an axes limit, not a filter — the line always carries every row of the
table — and a table whose strongest level falls outside the fan says so,
because Bellhop would not launch into it either.

![Polar and rectilinear share one sector](figures/plot_beam_pattern.png)

`mirror=` is **off** by default: no engine mirrors a half-defined table.
`ReadPat` (`misc/beampattern.f90`) reads it verbatim, and `bellhop.f90:269-274`
interpolates with the index clamped but the weight unclamped, so the angles a
0-180° table omits are *extrapolated*, not reflected. A table that does not
cover ±90° warns, and `mirror=True` reflects it through 0° when you know it is
symmetric. `example_04_bellhop_advanced.py` runs a directional source
against an omni one.

### Environment

| Plotter | ax | Draws |
|---|---|---|
| `plot_environment(env, ax=None, *, source=None, receiver=None, receiver_depth_decimation=None, receiver_range_decimation=None, show_bottom_colorbar=True, …)` | ✓ | the water column (coloured by sound speed, from the profile's first depth, above z = 0 when it starts there) over the seabed cross-section, with `source=`/`receiver=` markers; an ice cover is hatched, a rough surface named with its RMS roughness; `env.plot()` is the object form |
| `plot_ssp(env_or_ssp, ax=None, *, depths=None, ranges=None, figsize=(5, 6), label=None, color=None, show_legend=None, …)` | ✓ | the sound-speed profile `c(z)`, one line per range column, from an `Environment`, a `SoundSpeedProfile`, or bare speeds (m/s) on `depths=` (and `ranges=` for a 2-D array); `ssp.plot()` is the object form |
| `plot_ssp_diagnostics(diagnostics, ax=None, *, title=None, figsize=(5, 6), show_legend=None)` | ✓ | the channel axis, sonic layer, critical depth, seafloor and depth excess of the `SSPDiagnostics` `ssp.diagnostics(seafloor_depth=…)` returns (`.plot()` is this call), each labelled with its value; pass the `ax=` of `ssp.plot()` to mark the profile; the duct cutoff (Hz) and the convergence-zone range (km) are legend entries only |
| `plot_range_profile(profile, ax=None, *, figsize=(10, 4), …)` | ✓ | a `Bathymetry` (axis down) or an `Altimetry` (axis up) against range; `bathymetry.plot()` is the object form |
| `plot_bottom_properties(env, *, properties=None, n_ranges=240, n_depths=200, fig=None)` | — | small-multiples seabed cross-sections, one panel per property → [environment](environment.md) |
| `uacpy.acoustics.bottom_loss_curve(material).plot(value='loss', ax=None, label=None, mark_critical=None, …)` (`plot_reflection_coefficient`) | ✓ | plane-wave bottom loss of a seabed against grazing angle — fluid, or elastic when it carries a shear speed (every preset by default; `from_preset(name, elastic=False)` for the fluid curve) — a preset name, a property dict, a seabed carrier (`BoundaryProperties`, or an unlayered range-independent `Bottom` such as `env.bottom`); one call per seabed, overlaid through `ax=` and `label=` on one water (`bottom_loss_curve(..., water_sound_speed=…)`: the critical angle is the ratio of the two speeds). `mark_critical=True` rules the critical angle the table carries, in the line's colour; a seabed slower than the water has none and gets no rule |
| `plot_absorption(coefficient, ax=None, *, frequencies=None, depths=None, label=None, title=None, …)` | ✓ | draws an `AbsorptionCoefficient`, or a bare dB/km array on `frequencies=` (and `depths=`): α(f) log-log, or α(f, z) as a heatmap. A law is refused — evaluate it first. `Thorp().table(f).plot()` is the object form |

### Maps

| Plotter | ax | Draws |
|---|---|---|
| `plot_bathymetry_map(grid, *, ax=None, …)` or `plot_bathymetry_map(lats, lons, depth, ax=None, *, transect=None, relief=True, …)` | ✓ | a fetched bathymetry grid as a geographic map; a `BathyGrid` passed whole credits its own source, and `grid.plot()` is this call → [external data](data.md) |
| `plot_overview(env, map_data, *, tl=None, source=None, receiver=None, sea_ice=None, fig=None, …)` | — | one-call composite: map + TL + environment cross-section; `sea_ice=` a concentration 0–1 (uniform along the section) or the `AlongTrack` `fetch_sea_ice_concentration_transect` returns |
| `plot_sea_ice_map(grid, ax=None, *, transect=None, …)` | ✓ | sea-ice concentration on a polar map: `grid` is the `SeaIceGrid` `fetch_sea_ice_grid(month, hemi=…)` returns, whose hemisphere places the graticule, transect and zoom on its NSIDC cells; it credits its own `provenance`, and `grid.plot()` is this call → [external data](data.md) |

Every map above draws land from the same source, and the two calls behind it
are public so a map of your own can use it. They live on `uacpy.visualization`
(`from uacpy.visualization import land_polygons`), not on the `uacpy.plot`
alias:

| Call | Returns |
|---|---|
| `land_polygons(resolution='50m', *, url=None, …)` | Natural Earth land rings as `(N, 2)` `(lon, lat)` arrays — the backdrop the map plotters draw, or `None` when no source is reachable (the map then renders sea only) |
| `download_coastline(cache_dir=None, *, url=None, resolutions=…)` | Caches those rings for offline use and returns the written paths — the coastline's counterpart to `uacpy.data`'s `download_*_db` fetchers, and it takes the same `url=` mirror override. The maps read only `<cache root>/coastline/`; to keep the cache elsewhere set `UACPY_DATA_CACHE=<root>` rather than `cache_dir=`, which (as for those fetchers) names the dataset directory itself. A resolution other than `'110m'`, `'50m'`, `'10m'` is refused before any download |

Natural Earth is public domain, so neither call carries an attribution
requirement. `./install.sh --data coastline` runs `download_coastline` for you.

### Signal processing

Every one consumes the output of the same-named routine in
`uacpy.acoustic_signal` → [signal processing](signal.md).

| Plotter | ax | Consumes |
|---|---|---|
| `plot_waveform(signal, sample_rate, ax=None, *, value='real', t_start=0.0, reference='peak', time_unit='s', …)` | ✓ | a bare 1-D waveform and its rate — the elementary time-domain view. `value='envelope'` draws `acoustic_signal.envelope` of the signal handed in (the plotter calls the public transform; call it yourself for the numbers) and `'envelope_dB'` the same in decibels — re the trace's peak with `reference='peak'` (default), the absolute level re 1 µPa² with `reference=None`, or re a positive amplitude given as a number in the trace's unit (the reference pressure the other level plotters take as `ref=`; the caption states it in Pa, the unit of a pressure trace: `2e-5` labels dB re (20 µPa)²) — floored `dynamic_range_dB` (default 60) below the trace's peak level because `20·log10` of a silence is `-inf`. `t_start` states the first sample's time, which a bare array cannot carry and a `Field` over `{'time'}` does. Overlay by handing the axis back. A gridded result plots itself instead — `Field({'time'}).plot()`, and `.plot(value='envelope')` / `'envelope_dB'` on one trace |
| `plot_psd(frequencies, psd_linear, ax=None, *, ref=1e-6, freq_scale='log', …)` | ✓ | a `SpectralEstimate` from `welch` or `constant_q` — the spectrum in dB, labelled from its own scaling (also `.plot()`) |
| `plot_ppsd(result, ax=None, *, statistics=('mean', 'std'), …)` | ✓ | a `ProbabilisticSpectralEstimate` from `probabilistic_welch`, `probabilistic_sound_exposure` or `probabilistic_constant_q` — 2-D histogram of levels on a log frequency axis (`statistics=` the mean / ±STD lines over it, `()` none), the title naming a constant-Q estimate (also `.plot()`) |
| `plot_band_levels(result, *, ax=None, …)` or `plot_band_levels(centers, levels_dB, ax=None, *, lower=None, upper=None, ref=None, band_type=None, ymin=None, ymax=None, …)` | ✓ | band levels as bars, each spanning its band's edges on a log frequency axis, the level window fitted to the bars (as `plot_psd`'s): a `BandLevels` (`band_levels`; levels in dB re `ref`², its edges, `ref` and `band_type`), a banded `SpectralEstimate` (`sound_exposure`; Pa² band power converted to dB re `ref`², labelled from its scaling — SEL, band power, band density), or arrays in dB with `lower=`/`upper=` edges; each record's `.plot()` is this call |
| `plot_spectrogram(frequencies, times, Sxx, ax=None, *, freq_min=1, vmin=None, vmax=None, dynamic_range_dB=None, cmap=None, …)` (60 dB, viridis when unset) | ✓ | `spectrogram`; `freq_min`/`freq_max` bound the frequency axis (the 1 Hz default is the low end of the spectral plotters' log axes, where DC cannot be drawn; on the spectrogram's linear axis it hides the 0 Hz row alone, which `freq_min=None` draws), `vmin`/`vmax` the level (colour) window, by default the panel's peak and 60 dB below it; drawn as an antialiased image, which blends every frequency row into the pixel row it shares, so a one-bin tonal stays visible when thousands of rows share a few hundred pixels (`freq_max=` or a taller figure shows it at its own level); an unevenly spaced grid is drawn as a mesh; `reference='peak'` draws the level in dB re the panel's peak (0 dB at the top of the window), for comparing shapes rather than levels |
| `plot_constant_q_transform(frequencies, coefficients, ax=None, *, label=None, …)` | ✓ | `constant_q_transform` — one frame's \|X_cq\|, linear |
| `plot_constant_q_spectrogram(frequencies, times, power, ax=None, *, scaling=None, reference=None, …)` | ✓ | `constant_q_spectrogram` (log frequency); `reference='peak'` draws dB re the panel's peak, as on `plot_spectrogram` |
| `plot_cwt(result, *, ax=None, reference=None, dynamic_range_dB=None, …)` or `plot_cwt(frequencies, W, sample_rate, ax=None, …)` | ✓ | `cwt` — scalogram \|W\| on the result's own `times`; `reference='peak'` draws it in dB re its peak on a `dynamic_range_dB` (default 60) window |
| `plot_wigner_ville(frequencies, times, W, ax=None, …)` | ✓ | `wigner_ville`; the distribution is signed (its cross-terms oscillate through negative values), so it is drawn on the diverging `seismic` map with limits ±max\|W\|, zero at its centre, unless `cmap=` / `vmin=` / `vmax=` / `norm=` are given |
| `plot_cepstrum(cepstrum, ax=None, *, sample_rate=None, …)` | ✓ | a `Cepstrum` on its own quefrencies, a `ComplexCepstrum`, or a bare cepstrum array vs quefrency |
| `plot_fk(frequencies, wavenumbers, power, ax=None, *, scaling=None, wavenumber_unit='rad/m', sound_speed=None, …)` | ✓ | `fk_transform` — f-k panel in dB, labelled from the result's scaling: `plot_fk(result)` draws a density (`scaling='density'`) as PSD in Pa²·m/(Hz·rad), or Pa²·m/Hz with `wavenumber_unit='cycles/m'` (axis `ν = k/2π`, panel ×2π), and the raw `|FK|²` as unnormalised power; bare arrays need `scaling='density'` or `'raw'`, and a `scaling=` that contradicts the result raises; the colour window spans `dynamic_range_dB` (60 dB unless given) below the panel's peak, as the spectrogram's does; `reference='peak'` draws dB re the panel's peak on the same window |
| `plot_taup(slownesses, taus, taup, ax=None, *, sound_speed=None, …)` | ✓ | `taup_transform` |
| `plot_radon(moveout, taus, R, ax=None, *, kind=None, …)` | ✓ | `radon_transform`; `kind` (`'parabolic'`/`'hyperbolic'`) names and scales the moveout axis, read from a `RadonResult`; bare arrays need `kind=`, anything else is refused, and the linear (slant-stack) panel is `plot_taup`'s |
| `draw_sound_cone(ax, freq_max, k_max, sound_speed, *, wavenumber_unit='rad/m', …)` | overlay | the `f = c·k/2π` cone on an f-k axis (`f = c·ν` over cycles/m) |
| `draw_slowness_line(ax, tau_max, sound_speed, …)` | overlay | `p = ±1/c` on a τ-p axis |
| `plot_ambiguity(delays, doppler_shifts, chi, ax=None, *, reference=None, dynamic_range_dB=None, …)` | ✓ | `ambiguity_function` — range-Doppler surface, linear `|χ|`; `reference='peak'` shows it in dB re its peak, where the sidelobes are, down to `dynamic_range_dB` (40 when unset) |
| `plot_matched_field(field, ax=None, *, dynamic_range_dB=None, true_position=None, …)` (20 dB when unset) | ✓ | the ambiguity `Field` a matched-field processor returns (`sonar.bartlett` / `sonar.mvdr` over a `replica_bank`, `Covariance.bartlett` / `.mvdr`, or `ambiguity_field`), already in dB re its peak. Draws one (depth, range) or (depth, x) plane: select a frequency or `y` plane with `field.at(...)` when either axis holds more than one value. Such a surface's `.plot()` draws here too; `env=` draws the seabed, and the colour window is `dynamic_range_dB=` (not `vmin=`/`vmax=`) |
| `plot_beam_power(angles_deg, power, ax=None, *, reference='peak', value='dB', label=None, …)` | ✓ | a Bartlett / MVDR / MUSIC angular spectrum as arrays, the same plotter as a `BeamformedField`'s → [arrays](arrays.md) |
| `plot_frf(result, *, ax=None, …)` or `plot_frf(frequencies, tf, ax=None, *, label=None, ymin=None, ymax=None, …)` | 2-tuple | an `FRFResult` (`.plot()` draws through it) — magnitude (dB, autoscaled unless `ymin=`/`ymax=`, a null on a floor `dynamic_range_dB` — 120 dB unless given — below the peak) over phase (radians, wrapped) on a log frequency axis, captioned "Frequency response" in an (8, 6) figure: `plot_transfer_function`'s convention |
| `plot_coherence(result, *, ax=None, …)` or `plot_coherence(frequencies, coherence, ax=None, …)` | ✓ | a `frf_welch` result's `.coherence` vs frequency |
| `plot_lsfir_diagnostics(result, *, fig=None, …)` or `plot_lsfir_diagnostics(information_matrix, information_vector, impulse_response, …)` | — | an `lsfir` result's `.information_matrix`, `.information_vector`, `.impulse_response`; `fig=` draws the three panels into a figure of yours |

### Communications

→ [communications](comms.md).

| Plotter | ax | Draws |
|---|---|---|
| `plot_channel(taps, *, ax=None, …)` or `plot_channel(h, sample_rate, ax=None, *, delays=None, …)` | ✓ | \|h[n]\| against delay (`taps.plot()` is the same picture). From a `ChannelTaps` the delay axis is its `delays`; bare arrays without `delays` get `arange(n)/fs`, which is right only for taps referenced to their own first sample |
| `plot_delay_profile(delays, powers, ax=None, *, energy_span=None, …)` | ✓ | a power delay profile, one stem of power per arrival against delay (ms), the input of `acoustic_signal.rms_delay_spread` / `energy_support` / `coherence_bandwidth` / `channel_regime`; `energy_span=` (s) shades a span you computed, from the first arrival, as `energy_support` measures it |
| `plot_channel_response(response, *, ax=None, dynamic_range_dB=None, …)` or `plot_channel_response(frequencies, response, …)` | ✓ | \|H(f)\| in dB, two-sided about 0 Hz, of the `ChannelResponse` `acoustic_signal.channel_response(h, fs)` (or `channel_response(taps)`, at `symbol_rate × sps`) returns; `.plot()` is the same picture; a null is drawn on a floor `dynamic_range_dB` (120 dB) below the peak |
| `plot_subcarriers(response, ax=None, *, dynamic_range_dB=None, …)` | ✓ | channel magnitude `\|H[k]\|` (dB) across the OFDM subcarriers, of the response `uacpy.comms.subcarrier_response(channel, n_subcarriers)` returns (or a channel estimate), unshifted so `k` is the subcarrier index |
| `plot_constellation(constellation, ax=None, *, scheme='', annotate=True, …)` | ✓ | the ideal Gray-labelled constellation, on a square I/Q plane centred on the origin (a real-only set such as BPSK included) |
| `plot_received_symbols(symbols, ax=None, *, ideal=None, …)` | ✓ | received symbols, optionally over the ideal points, on the same square I/Q plane |
| `plot_eye_diagram(signal, sps, ax=None, *, n_symbols=2, …)` | ✓ | overlaid symbol windows |
| `plot_convergence(mse, ax=None, *, label=None, …)` | ✓ | equaliser learning curve (MSE vs symbol, dB) |
| `plot_sync_metric(metric, ax=None, *, threshold=None, …)` | ✓ | synchronisation metric vs sample index, or the `JanusDetection` `comms.janus_detect` returns, its GO-CFAR statistic against its own time axis (s) |
| `plot_doppler_ambiguity(estimate, ax=None, …)` | ✓ | peak correlation vs Doppler scale of a `DopplerEstimate`, its `best_scale` marked |
| `plot_ber_curve(curve, *, ax=None, …)` or `plot_ber_curve(ebn0_dB, ber_measured, ax=None, *, n_bits=None, …)` | ✓ | measured BER vs Eb/N0 (a `BerCurve` passed whole supplies its `n_bits`), or a `BerTheory` from `comms.ber_theory_curve(scheme, ebn0_dB)` as a dashed black line; each `.plot()` is the same call, and `ax=` overlays them. A zero-error point measured no BER and is not drawn on the line; with `n_bits=` it is a hollow ▽ at `1/n_bits`, the smallest rate that run resolves. With a theory line on the axes, the BER axis stops one decade below the lowest rate any measured curve there resolved |

### Noise and sonar

| Plotter | ax | Draws |
|---|---|---|
| `plot_wenz(wenz, ax=None, *, show_components=True, …)` | ✓ | a Wenz ambient-noise spectrum and its components → [noise](noise.md) |
| `plot_weighting(frequencies, weighting_dB, ax=None, *, label=None, ymin=-40.0, ymax=5.0, …)` | ✓ | a marine-mammal auditory weighting curve, the values `uacpy.noise.auditory_weighting(f, group)` returns; `ax=` overlays several groups; `ymin=-120` shows the high-frequency groups' whole fall-off |
| `plot_source_level(frequencies, level_dB, ax=None, *, scaling='band', label=None, …)` | ✓ | a ship source-level spectrum: band levels (dB re 1 µPa² m² on band centres), or `scaling='density'` a spectral density (dB re 1 µPa² m²/Hz) such as `ship_source_level_wales_heitmeyer`'s |
| `plot_roc(curve, *, ax=None, label=None, …)` or `plot_roc(pfa, pd, ax=None, …)` | ✓ | the `RocCurve` `uacpy.sonar.roc_curve(d)` returns (`.plot()` is the same picture; the line is labelled by its deflection), `P_D` vs log `P_F`; `ax=` overlays several → [sonar](sonar.md) |
| `plot_sonar_budget(ranges, *, echo_level_dB=None, reverberation_level_dB=None, noise_background_dB=None, ax=None, …)` | ✓ | the active sonar equation's terms against range (km): the echo level, the reverberation (one array, or a `{label: levels}` mapping of components) and the noise background `NL − DI` dashed, each one level per range or one number, flat with range; it draws what it is handed (no sum, crossover or excess), on a "Level (dB)" axis whose band reference is the budget's → [sonar](sonar.md) |
| `plot_scattering_strength(grazing_deg, strength_dB, ax=None, *, label=None, …)` | ✓ | a boundary scattering law (`sonar.lambert_bottom`, `apl_uw_bottom_backscatter`, `chapman_harris_surface`) against grazing angle; `label=` overlays several → [sonar](sonar.md) |
| `plot_cumulative_exposure(exposure, ax=None, *, criterion_dB=None, criterion_label=None, label=None, …)` | ✓ | the running SEL of a record against time, the `CumulativeExposure` `uacpy.acoustics.cumulative_sound_exposure_level` returns (`.plot()` is the same picture); `criterion_dB=` rules an exposure criterion, crossed where the curve meets it |

---

## 8. Gotchas

**`uacpy.plot` is a module.** It re-exports every plotter of
`uacpy.visualization.plots` unchanged, so `uacpy.plot.plot_field(...)` after
`import uacpy`, `from uacpy.plot import plot_field` and
`import uacpy.plot as up` all reach the same function. `import uacpy` alone
does not load matplotlib; the first `uacpy.plot` access does.

**Slice, then plot.** There is no `depth=`/`range=` selection keyword on
`plot_field`. The field decides its own picture from `coords`, so the way to ask
for a cut is `field.at(depth=60.0).plot()`, not a plotter argument.

**A rejected keyword leaves no figure behind.** Branch validation happens before
anything is created, and the `plot_*` functions are wrapped in a guard that
closes any figure a failed call opened. Nothing half-drawn survives in
`plt.get_fignums()`.

**`ConfigurationError` is what a bad plot call raises**, including for degenerate
input (empty or mismatched-length arrays, wrong shapes, a missing arrival key)
that would otherwise leak a bare `IndexError`, `KeyError` or `ValueError` from
matplotlib. That same guard does the relabelling. A genuine wrong-type call still raises `TypeError` — that is a bug
in the caller, not bad input.

**Importing `uacpy.visualization` does not touch `matplotlib.rcParams`.** Your
own style sheet survives. Anything you want globally, set yourself.

**`env=` extends the depth axis, it does not clip the data.** If your receiver
grid reaches below the seafloor, those values are still drawn — the seabed fill
just covers them. They are the model's own answer there (the field the bottom
transmits, or `NaN` where an engine stops at the seafloor —
[source and receiver](source-receiver.md) lists which), not a plotting
artefact; `seabed='line'` draws the seafloor as a line over them, so they
show.

**Every figure on this page is generated by committed code.** It is
[`docs/figure_scripts/plotting.py`](../figure_scripts/plotting.py); the snippets
above are that code. Regenerate with:

```bash
python docs/generate_model_figures.py plotting
```

---

**See also:** [Results](results.md) — the slicing that produces each render
branch · [Environment](environment.md) · [Source and receiver](source-receiver.md) ·
[Signal processing](signal.md) · [Array processing](arrays.md) ·
[Communications](comms.md) · [Noise](noise.md) · [Sonar](sonar.md) ·
[External data](data.md) · [documentation index](../README.md)
