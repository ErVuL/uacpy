# Seabed

The seabed from data: raw records from the sample, map and model sources,
the grain-size relations that turn a ϕ into geoacoustics, and a bottom built
from samples of your own. `fetch_bottom` and `fetch_bottom_transect`, which
chain these sources into a model-ready seabed, are on the
[ocean data](index.md) page.

## Example

The conversions need no data; the fetchers read the cache
(`./install.sh --data sediment`, …) or the network.

```python
import uacpy

geo = uacpy.data.grain_size_to_geoacoustics(2.0)        # medium sand
print({name: round(value, 3) for name, value in geo.items()})
print(round(uacpy.data.grain_size_from_density(1.9), 3))
print(uacpy.data.pelagic_lithology(4800.0, 0.0, -140.0))

bottom = uacpy.data.bottom_from_samples(
    lats=[45.00, 45.01, 45.00], lons=[-6.00, -5.60, -5.10],
    phis=[1.5, 3.0, 7.5], start=(45.0, -6.0), end=(45.0, -5.0),
    n_points=5, max_distance_km=25.0)
print([column.halfspace.grain_size_phi for column in bottom.columns])
```

```text
record = uacpy.data.fetch_sediment_sample((45.6, -6.2))
column = uacpy.data.fetch_crust1_profile((45.6, -6.2))
```

## Gotchas

- **Two relations, and what `model` selects.** For attenuation at every ϕ,
  and for density and sound speed below 1 ϕ, it selects nothing: the two are
  one relation — the attenuation is literally one function both models call,
  and the speeds agree to 0.03 m/s, which is the rounding of TR 9407's
  printed coefficients. Above 1 ϕ it selects between **a measured bulk
  property and an effective scattering parameter**. TR 9407 says so itself,
  twice: its ratios "are surficial values derived from model fitting and
  tend to be smaller than the bulk values reported in the literature"
  (p. IV-5), and "the measured density ratios from these sites were
  **discarded** because of the large scatter and vertical variations in
  porosity ... Rather, the acoustic models were fit to data in order to
  determine the relationship between grain size and density" (p. IV-10). So
  at 4 ϕ its ρ = 1.224 is not a claim about silty sand's density — Hamilton
  & Bachman's silty-sand class (4.24 ϕ, 40 samples) averages 1.783, and
  their (T) regression over all 340 terrace samples gives 1.80 at 4 ϕ — it
  is the density that made APL-UW's reflection-loss and backscatter model
  match. That is also why the attenuations agree: attenuation was taken from
  Hamilton, only the ratios were refitted. Above 10 kHz the near-surface
  layer matters (Ainslie §4.4.1.3), which points to `'apl-uw'` for a field
  reading the top centimetres and `'hamilton'` where it penetrates metres;
  a study needing measured bulk properties takes `'hamilton'` whatever the
  band. Past -1 ϕ both stop: gravel is a material preset.
- **Hamilton states no rule for choosing a fit**: the environments are named
  for where the samples came from, so only the caller knows the site. A
  deep-ocean site wants an abyssal fit. The coefficients, published σ and
  ranges are in `uacpy.core.sediment.GRAIN_SIZE_ENVIRONMENTS`; the ϕ range
  of each quantity's source in `GRAIN_SIZE_SOURCE_RANGES`, their union in
  `GRAIN_SIZE_MODEL_RANGES`.
- **A held value is reported per quantity.** Under `'hamilton'` at
  ϕ = -0.5 the speed and density are the (T) regressions evaluated there,
  while the attenuation is $k_p$ held at its 0 ϕ start. `'apl-uw'`'s
  polynomials keep extrapolating, so its clamp moves the answer (at ϕ = 9.5
  by 1.8 m/s, at ϕ = -1.5 by 47 m/s); `'hamilton'`'s sources already hold
  ϕ at their edges. The attenuation in dB/λ, `α[dB/λ] = (α/f)·c/1000`, does not
  depend on frequency and peaks at 4.5 ϕ (coarse silt) for both models.
- **The water reference is uacpy's, not the laboratory's.** Hamilton &
  Bachman measured at 23 °C and 1 atm, and uacpy forms its Hamilton ratio
  against 1528 m/s (APL-UW TR 9407, p. IV-9); the default in-situ water is
  1500 m/s and 1.027 g/cm³. Pass `water_sound_speed=1500.0,
  water_density=1.0` to reproduce the Acoustics Toolbox `'G'` bottom.
- **An out-of-range grain size is answered by what each route is given.**
  `grain_size_to_geoacoustics` has only the ϕ, so it clamps and reports. A
  DECK41 lithology word (`'gravel'`, `'rock'`) has no measurement behind
  it, so it takes a material preset (`'gravel'`, `'limestone'`). A MARS
  sample (a measured ϕ, gravel/sand/mud percentages or a Folk class) is
  converted as given, with a warning naming the sample and route. An EMODnet
  Folk 5-class code converts through ϕ (class 3, "Coarse-grained sediment",
  at -1 ϕ, the sand/gravel boundary).
- **The density inverse often holds at its end.** The continental-terrace
  quadratic, evaluated over -1 to 9 ϕ, reaches no lower than its 9 ϕ end,
  1.448 g/cm³ in default water (the vertex, 1.418, lies at ϕ = 10.94), and
  59.9 % of the Graw grid's ocean cells (of 6.2 million finite cells) are
  below it, at 1.30-1.42 g/cm³: what Hamilton & Bachman's Table IV measures
  for abyssal clay (1.352 and 1.414); only 0.12 % fall below 1.2. In default
  water the abyssal-plain fit represents 65.7 % of the grid, the terrace fit
  40.1 %; the warning names the fit that covers the value.
- **Where this inverse comes from.** The continental-terrace inverse is the
  published one: for a measured bulk density ratio, APL-UW TR 9407
  (*APL-UW High-Frequency Ocean Environmental Acoustic Models Handbook*,
  1994), sect. IV.A.5, gives "the following inverted forms of the
  Hamilton-Bachman regression relations", Eq. (12)
  `M_z = 10.937 - sqrt(128.25 rho - 177.12)`, `1.22 < rho < 2.05`.
  Over -1 to 9 ϕ this function and Eq. (12) agree to 0.001 ϕ; Eq. (12)
  runs on to 10.94 ϕ (a ratio of 1.381, below which its square root has no
  real value), past Hamilton & Bachman's own 9 ϕ limit, where this
  function holds 9 ϕ and warns. The abyssal-hill and abyssal-plain
  inverses are uacpy guidance: the same algebraic inversion of Hamilton &
  Bachman's (H) and (P) relations, which TR 9407 does not print.
- **Read the inverse as an index.** Hamilton & Bachman's Appendix is
  directional by construction -- its equations "constitute the best indices
  (x) to obtain the desired properties (y)" (p. 1902), to be "used only
  between the limiting values of the index property", for (T) 1 to 9 ϕ --
  and a fit of rho on phi minimises residuals in rho, so reading it
  backwards compresses the spread in phi toward the middle of the range:
  treat what comes back as an index, not as a measurement. (The advice
  against reverse use that Ainslie, *Principles of Sonar Performance
  Modelling*, p. 177, relays from Bachman (1985) concerns Bachman's own
  medium-frequency correlations, Ainslie's Eq. 4.95, not Hamilton &
  Bachman's relations.)
- **The grain-size database's mean** is Folk & Ward's graphic mean
  $(\phi_{16} + \phi_{50} + \phi_{84})/3$, the statistic the relations were
  fitted on, with Hamilton & Bachman's $(\phi_{25} + \phi_{50} +
  \phi_{75})/3$ when $\phi_{84}$ lies in an open-ended fine class (Hamilton &
  Bachman 1982, §I.A). A sample is the archive's `(mggid, cruise, sample,
  device_code)`; its surficial distribution is the shallowest interval's,
  the lowest-numbered subcore and replicate.
- **A sample beats a class next door, not one far away.** The grain-size and
  DECK41 indices stay separate so that a marginally nearer class cannot beat
  a better sample, nor a sample a hundred times farther beat a class next
  door.
- **The pelagic rule describes the deep sea only.** Its belt test fires
  first, so an 80 m shelf point at 60° gets diatom ooze (ϕ 9.0), as a
  4800 m abyssal one does, with a warning. Without `lon` the subpolar North
  Atlantic, carbonate-dominated, counts as siliceous.

```{api-page}
```
