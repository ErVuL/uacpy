# Particle velocity and intensity: the physics behind the derivation

The docstrings of `Field.particle_velocity`, `Receiver.with_gradient_stencil`, `VectorField` and
`uacpy.acoustics.particle_velocity` state what each takes, returns and refuses. The reasoning behind them
lives here: the equations, the convention they are written in, the sources they follow, and the error budget
behind every warning the derivation gives. The books are cited by author and title with the section,
equation or figure, and a printed page only where one helps; their wording is not reproduced.

## Euler's equation in uacpy's time convention (`Field.particle_velocity`)

uacpy writes a harmonic field with the time dependence `exp(+iωt)` and outgoing waves as `exp(−ikr)`: a
unit point source is `p = exp(−ikR)/R` (`uacpy.analytic.free_field`), every engine's complex field is
brought to that form, `PhaseReference.TRAVELLING_WAVE` records it, and the synthesis of a transfer
function `H = exp(−iωr/c)` lands its arrival at `t = r/c`.

The linearised momentum equation of a fluid at rest, `ρ ∂v/∂t = −∇p`, becomes `iωρ·v = −∇p` for that
time dependence, so

```text
v = −∇p / (iωρ) = (i / (ωρ)) · ∇p
```

which is the form Fahy writes for the same convention (*Sound Intensity*, §4.4). Jensen et al. state the
relation for `exp(−iωt)` as `iωv = (1/ρ0)∇p` (*Computational Ocean Acoustics*, §10.8, eq. 10.63); the
two are complex conjugates of each other, as the fields of the two conventions are. Nothing in the
package uses the second one, and the Bellhop refusal of its native velocity output states the first.

Two closed forms pin the sign and the scale:

- **A plane wave** `p = exp(i(ωt − kx))` has `∂p/∂x = −ik·p`, so `v_x = (i/(ωρ))(−ik)p = p/(ρc)`: the
  water moves along the propagation, at the pressure over the characteristic impedance (Jensen et al.,
  eq. 10.64; Butler & Sherman, *Transducers and Arrays for Underwater Sound*, §6.5.7).
- **A point source** `p = exp(−ikR)/R` has `∂p/∂R = −(ik + 1/R)·p`, so
  `v_R = (p/(ρc))·(1 + 1/(ikR))`: the far-field impedance at long range, and a reactive near field that
  grows as `1/(kR)` inside a wavelength (Butler & Sherman, §13.3.5, in `exp(jωt)`, the same convention;
  Jacobsen & Juhl, *Fundamentals of General Linear Acoustics*, §3.3).

The density is the one of the cell's medium: `env.water_density` in the water and the seabed's layer or
half-space below the seafloor at that range, both held in g/cm³ as every density of the package and taken
×1000 into the equation.

## Components, signs and a sensor's axes (`VectorField.to_sensor_axes`)

In uacpy's axisymmetric (r, z) geometry the gradient has two components:

```text
v_r = (i / (ωρ)) · ∂p/∂r        positive away from the source
v_z = (i / (ωρ)) · ∂p/∂z        positive DOWN, like the depth axis
```

A sensor's frame has x and y horizontal and z down, right-handed with x north and y east. The bearing β
is the direction of horizontal propagation, source to sensor, measured from the sensor's x axis toward its
y axis, so with x north it is the compass bearing from the source to the sensor:

```text
v_x = v_r · cos β,    v_y = v_r · sin β,    v_z(sensor) = v_z
```

Every sample is scaled by the same real factor, so the rotation applies to complex spectra and real traces
alike; a level in dB has no sign to project and is refused.

## One angular frequency per bin, and the traces (`VectorField.synthesize_time_series`)

A narrowband field takes `ω = 2πf` from its one frequency. A transfer function `H(f)` is differentiated
bin by bin, each with its own `ω`, giving the velocity's transfer function

```text
H_v(f) = (i / (2πf·ρ)) · ∇H(f)
```

so a bin at `f ≤ 0` has no velocity and is refused. The synthesis that turns `H(f)` into a pressure trace
reads only the spectrum, its phase reference and the stated speeds; given `H_v(f)` it returns the velocity
trace, in m/s for a source waveform in Pa at 1 m. Deriving the velocity of a trace directly, by integrating
the pressure gradient in time, is not provided: a time-domain engine (SPARC) gives no velocity, and every
engine with a `BROADBAND` mode gives it through synthesis.

A delay `remove_delay` took out, `H·exp(+2πif·τ(r))` with `τ` depending on range, would add the derivative
of its own phase to `∂/∂r`. The derivation therefore puts the delay back before the gradient and takes the
same delay out of the velocity afterwards, so the pressure and the velocity carry one removed delay.

## Complex, active and reactive intensity (`VectorField.intensity`)

For harmonic amplitudes `p` and `v` of one component, the complex intensity is

```text
C = ½ · p · v*,       active I = Re C,       reactive J = Im C
```

(Bruneau, *Fundamentals of Acoustics*, §1.4.3; Fahy, §4.5 and §4.6.1; Butler & Sherman, §13.3.3). The ½ reads
the phasors as **peak** amplitudes: a unit source is 1 Pa of amplitude at 1 m, and the time average of
`p(t)·v(t)` for `p(t) = Re(P·exp(iωt))`, `v(t) = Re(V·exp(iωt))` is `½·Re(P·V*)`, which is what a
synthesised tone's traces give back.

Writing the pressure as `p = |p|·exp(iφ)` and using `v = (i/(ωρ))∇p`,

```text
½ · p · v*  =  − |p|² ∇φ / (2ωρ)  −  i · ∇|p|² / (4ωρ)
```

so the active intensity is `I = −|p|²∇φ/(2ωρ)`, along the gradient of the pressure's phase, and the
reactive intensity `J = −∇|p|²/(4ωρ)`, down the gradient of the mean-square pressure; it carries no power
on average (Fahy, §4.4 and §4.6.1). The form of `I` is written for `exp(+iωt)`: an outgoing wave has
`φ = −kr`, so `I = |p|²/(2ρc)` points outward. In `exp(−iωt)` the phase gradient changes sign and so would
`½·Im(p·v*)`, while the gradient form of `J` holds in either convention; this is why the convention of the
first section matters for the reactive part. The tests use both pressure-only forms as oracles against
`½·p·v*`.

The closed forms behind the tests:

- **A plane wave** carries `I = |p|²/(2ρc)` along its propagation (Butler & Sherman, §6.5.7) and no
  reactive part (§13.3.5).
- **A unit point source** carries `I_R = 1/(2ρcR²)` and `J_R = 1/(2ρωR³)`, both outward; Butler & Sherman
  give the reactive product of an amplitude-`P` source as `P²/(ρωr³)` (§13.3.5), twice `J_R` for `P = 1`.
- **A lossless waveguide** carries the same power at every range. Brekhovskikh shows it for one adiabatic
  mode in plane geometry: its energy flux integrated over the waveguide's cross-section is conserved along
  the guide (*Waves in Layered Media*, §52.1). About a point source the statement the tests check is the
  cylindrical one, `2πr ∫ I_r dz` the same at every range, and it follows from two facts: the modes are
  orthogonal with the density as weight, so their cross terms vanish from the depth integral (Medwin &
  Clay, *Fundamentals of Acoustical Oceanography*, §11.1.3), and the Wronskian of the Hankel functions
  makes each trapped mode's share of `2πr·Re(½·p·v_r*)` exactly independent of range in the exact Hankel
  form (Williams, *Fourier Acoustics*, §4.2.1).

**On traces** the instantaneous intensity is `I(t) = p(t)·v(t)`, and its mean over a record or a window is
the mean intensity (Fahy, §4.7; Abraham, *Underwater Acoustic Signal Processing*, §3.2.1.3).
The reactive part of `p(t)·v(t)` is an oscillation at twice the frequency whose mean is zero, so it has no
value of its own at an instant and the reactive intensity of traces is refused. A complex record (an
analytic or a baseband signal) would multiply two signals whose product is no power flow, so the
instantaneous intensity takes real traces only.

**Over a band**, `average='band'` gives every bin the same weight: the mean intensity of a source with equal
amplitude in every bin, a band-limited white noise when the bins are evenly spaced. Fahy's maps of a point
source in a rigid duct show how much more legible a band-averaged intensity is than a single frequency's
(Fig. 4.16); an ocean waveguide is not rigid-walled, but its modes interfere in the same way.

**Between sources**, intensity does not add: the intensity of two sources driven together holds their cross
terms, `½·Re(p₁·v₂* + p₂·v₁*)`, which no sum of their own intensities contains. The velocity, linear in
the pressure, adds coherently, and the intensity is taken of the sum.

## Units and level references

| Quantity | Linear unit | Level |
|---|---|---|
| particle velocity | m/s | `20·log10(\|v\| / 1 nm/s)` (Jacobsen & Juhl, §4.3; some fish audiograms are given in it, Erbe & Thomas, *Exploring Animal Behavior Through Sound*, vol. 1, §10.2) |
| intensity, active or reactive | W/m² | `10·log10(\|I\| / 1 pW/m²)` (Kim, *Sound Propagation: An Impedance Based Approach*, Table 2.5, after ANSI S1.8 and ISO 1683) |

The two references are consistent with the underwater pressure reference: a plane wave of 1.5 mPa RMS in
water of impedance 1.5 MPa·s/m moves the water at `1.5e-3 / 1.5e6 = 1e-9` m/s and carries
`(1.5e-3)² / 1.5e6 = 1.5e-12` W/m² (Ainslie, *Principles of Sonar Performance Modelling*, §10.2.2.1).

Both are **levels**, not losses: more is louder, a 1-D cut reads upward and `.max()` picks the largest
magnitude. A run's field is per unit source, so a velocity level on it is the level a 1 Pa source at 1 m
drives. The velocity is linear in the pressure, so that holds whether the pascal is RMS or peak; the
intensity is quadratic, which is why the amplitude convention of `½·p·v*` is fixed.

## Media and boundaries: a difference never spans two media

Across a fluid–fluid interface the pressure and the normal particle velocity are continuous, and so
`∂p/∂z = −iωρ·v_z` jumps by the density ratio (Jensen et al., §4.2.5; §5.12.2,
eq. 5.290). A difference taken across the interface would mix two slopes, so the derivation uses, at each
cell and along each axis, only samples in the cell's own medium, at their own range:

- **central**, where the nearest samples on both sides are in the cell's medium: the three-point
  second-order difference, any spacing;
- **one-sided second order**, at the sea surface, the seafloor, a layer interface or the grid's edge, on
  the next two samples on the medium's side;
- **two-point first order**, where only one neighbour is left, with a warning;
- **none**, where no neighbour is left: NaN.

A cell on an interface belongs to the upper medium, the convention of `uacpy.acoustics.medium_density_at`,
so the water's `v_z` is the one reported at the seafloor; it is continuous there. A cell in no medium holds
no field and gets NaN: below a vacuum, rigid or reflection-table basement, and above the sea surface
(`depth < −η(r)` under an altimetry `η`, positive up). In an elastic medium the stress is not a scalar
pressure and the fluid relation does not hold, so a cell holding a pressure there is refused.

## The finite difference and its error (`Receiver.with_gradient_stencil`)

The centred difference `(f(x + h) − f(x − h)) / (2h)` has the truncation error `h²·f'''/6` (Sauer,
*Numerical Analysis*, §5.1); on uneven spacing `h1`, `h2` the same Taylor expansion gives the three-point
formula's error `h1·h2·f'''/6`. On a
wave component `exp(ikx)` along the axis it is exactly `ik·sin(kh)/(kh)`, an algebraic identity, so the
gradient is read low by

| h | error |
|---|---|
| λ/10 | −0.58 dB |
| λ/20 | −0.14 dB |
| λ/50 | −0.02 dB |

The one-sided difference `(−f(x + 2h) + 4f(x + h) − 3f(x)) / (2h)` is second order too (Sauer, §5.1,
Exercise 8), and the Taylor expansion gives its error term, `h²·f'''/3`, twice the centred one's; the
two-point difference is first order, an error of about `kh/2`. Jensen et al. describe a velocity sensor as
exactly such a pressure difference (§10.8).

**The target.** Every check holds the velocity to one worst-case error of 0.5 dB either way,
`max(20·log10(1 + e), −20·log10(1 − e)) ≤ 0.5`, a relative error `e` of 5.6 %, measured against the
local velocity scale: the magnitude of the velocity vector, about `|p|/(ρc)`, which is `k·|p|/(ωρ)` and
is not zero where `p` is not. Each bound takes the field's curvature at most `k²·|p|` and states its error
on a component relative to `k·|p|`, so every check holds one measure. A component much weaker than the
vector, `v_z` in near-horizontal propagation, can carry a larger error relative to its own size; no check
reports that, and the engine margins of the results guide give both figures. The centred difference
meets it while `kh ≤ 0.584`, about `h ≤ λ/11` at the slowest speed and the highest frequency of the cells;
the check evaluates each formula's own error rather than one fixed fraction, so the one-sided cells are
held to their tighter limit.

**Why five points.** `with_gradient_stencil` lays `{x − 2h, x − h, x, x + h, x + 2h}` on each axis, the
centred difference's samples and the two a one-sided difference needs on either side, so a sensor on the
sea surface, the seafloor or an interface, or near the source axis, still gets a second-order difference
without the helper knowing where the boundaries are. Two sensors closer than `4h` would have overlapping
stencils and are refused. The recommended `h ≈ λ/50` puts the centred error near 0.02 dB and the one-sided
one near 0.05 dB, leaving the rest of the target to the engine. Ranges reach the decks at 1 mm
(`DECK_RANGE_RESOLUTION`) and depths at 1 µm, which bounds the smallest spacing.

## What an engine's interpolation costs

Several engines interpolate their complex field linearly between samples they computed: Kraken and
Scooter in depth, between the nodes of their mesh (`Kraken/kraken.f90:269` takes the eigenvectors from the
first, coarsest mesh, `misc/calculateweights.f90:49` interpolates them; `Scooter/scooter.f90:667`), and
every RAM backend in depth, between the depths it keeps. Inside one interpolation cell of size `H` any
stencil reads the chord slope of the interpolant, whatever its spacing.

The error of a linear interpolant at a position `u` inside its cell is `−(f''/2)·u·(H − u)` (Sauer,
§3.2.1). A stencil of weights `w_i` at offsets `o_i` reads `Σ w_i` of that error on top of its
own, and since `Σ w_i = 0` the quadratic terms cancel: the sum is linear in where the samples fall, so its
largest value is where a sample meets a stencil point, `u_ij = (o_i − o_j) mod H`. Against `k·|p|`, the
local velocity scale times `ωρ`, with the curvature at most `k²·|p|`, the bound is

```text
(k / 2) · max_j | Σ_i w_i · u_ij · (H − u_ij) |
```

It tends to `k·H/2` for a vanishing stencil. For the centred formula it is `(k/2)(H − 2h)` while
`2h ≤ H`, and for the one-sided `(−3, 4, −1)/(2h)` it is `k(H − h)`, whose limit is `k·H`: twice the
centred one.

The consequences for the Acoustics-Toolbox mesh of 20 points per wavelength
(`misc/ReadEnvironmentMod.f90:103`): its vanishing-stencil limit `π/20` is about 16 %, 1.5 dB, but a
λ/50 centred stencil is bounded at 0.28–0.35 dB on it and measured at 0.19 dB on Kraken at the worst
placement, so an interior sensor is within the target. A sensor where the difference is one-sided, a
seabed vector sensor among them, needs about twice the mesh. The remedy is sized for any stencil of the
formula that warned: `H ≤ 2e/k` for the centred one, about 56 points per wavelength at the slowest speed of
the medium, and `H ≤ e/k`, about 112, for the one-sided one. A band deck meshes each bin on the count
scaled by `f/freq0` (`Kraken/kraken.f90:75`), so each bin is checked with its own cell and its own
wavenumber. The mesh keeps 20 points per wavelength at every bin while a stencil sized at the top bin
`f_max` is a smaller fraction of a lower bin's wavelength, and the centred bound
`π(1/20 − f/(25·f_max))` passes the target only for `f ≳ 0.8·f_max`: a band on the default mesh warns
at its lower bins. The remedy names the count at the deck's frequency line that meets the target at
every bin.

**A resampled axis.** RAM's Collins backends write the field every `dr × ndr` in range, and uacpy
resamples it onto the receiver ranges with the carrier divided out, interpolating the envelope's modulus
and its unit phasor apart, so that a TL map does not average across lobes of opposite phase (interpolating
the complex field in range roughly doubles the median TL error at their output steps). That resampling is
not linear in the field. Near a pressure minimum, where the modulus turns sharply and `v_z` peaks, its
error in the derivative depends on the field's local structure, and no figure computed from the run's
record holds there. The derivation therefore states none and reads the axis by an exact-node rule. A cell
whose own range, and every range its stencil reads with a nonzero weight, lie on the written ranges (whole
multiples of the step, within a millionth of a step) reads the binary's own samples and carries no error
from the resampling. Any other cell is flagged, in one warning with no figure: for its pressure and `v_z`
when the cell itself lies off them, and for its `v_r` when its range stencil reads off them. The way round
is mpiramS, which marches to every requested range, or a stride that puts every receiver on a written
range: the binaries write at a stride dividing the receivers' common step when every receiver range is a
whole number of `dr`, so `RAM(dr=h)` with every receiver range on multiples of `h` does it, while the
farthest receiver lies within the written ranges a run may hold (`max_output_ranges`, 20 000 by default;
past it the warning names the value that holds them).

**A labelled position.** mpiramS stops short of a requested range when less than 0.1 m of the way is left,
so its field at a labelled range was computed up to `δ` short of it, never past it. A stencil whose samples
are displaced by `ε_i` reads `Σ w_i·ε_i` of the gradient in error, at most `δ·max(Σw⁺, Σ|w⁻|)` for
displacements of one sign; the derivation replays the march over the run's recorded ranges to find each
`δ`.

## Rounding of stored delays: a minimum spacing (Bellhop `BROADBAND`)

The single precision of a `.shd` field is harmless to the gradient: its rounding is relative to each value.
Bellhop's `BROADBAND`, though, is synthesised from the arrival delays of the `.arr` file, stored in single
precision (`Bellhop/ArrMod.f90:54,64`). A delay `τ` is rounded by `ε·τ`, unit roundoff `ε = 2⁻²⁴ ≈ 6·10⁻⁸`,
a phase error of about `ε·k·R` at range `R`, which grows with range. Rounding error in a difference
grows as `ε/h` (Sauer, §5.1, Example 5.3). Taken at its worst on every sample, the stencil reads the
phase errors as a gradient error of up to `ε·k·R·Σ|w_i|·|p|` against `k·|p|`: `ε·R·Σ|w_i|`, which is
`ε·R/h` for the centred weights `(−1, 0, 1)/(2h)` and `4ε·R/h` for the one-sided `(−3, 4, −1)/(2h)`.
For the 0.5 dB target the centred spacing must stay above `ε·R/e`, about 1.6 cm at 15 km and 5 cm at
50 km: a **minimum** spacing, under which the warning names the
smallest one that meets the target at the farthest range, or a `COHERENT_TL` run per frequency, whose field
carries no such rounding.

## What each engine limits

| Engine | ∂/∂r | ∂/∂z |
|---|---|---|
| Bellhop | the output grid; for `BROADBAND`, the minimum spacing above | the output grid, the same floor |
| Kraken | the output grid (the modal sum at any range) | the mode mesh, `n_mesh` |
| Scooter | the output grid (the Hankel transform at any range) | the finite-element mesh, `n_mesh` |
| RAM | mpiramS: the requested ranges, at least 0.1 m apart, and the position error above; Collins: exact on the written ranges, flagged with no figure off them | `dz` × `depth_decimation`, the complex field interpolated linearly |
| OASP | a uniform range axis only, the one the receiver gives | exact at any depth |
| OAST, SPARC | no velocity: OAST's TL has no phase, SPARC returns traces | — |

The derivation checks each of these where the field's run record states it, and the
[results guide §6c](../guide/results.md#6c-particle-velocity-vector-sensor-output-and-intensity) gives the
margins measured against the analytic Pekeris velocity. `v_z` is the small part of the velocity in a
waveguide, where an engine's own error in the vertical structure of its field weighs most. Against that
benchmark at 5 km every engine's two components were within the target of the velocity scale past its own
pressure error, but against its own size Bellhop's `v_z`, from a beam sum smooth and converged in depth,
was 4.7 to 9 dB off in level (9.6 to 10.3 dB in complex terms at 400 Hz) and RAM's 1.3 to 2.5 dB in complex
terms, where Kraken's, Scooter's and OASP's were within 0.2 dB; the vertical velocity is better taken from a
normal-mode or wavenumber engine. Bellhop's limit is its beams': they interpolate the field across the ray
fan, a hat beam linearly between neighbouring rays and a Gaussian one over a width the ray spacing sets
(Jensen et al., *Computational Ocean Acoustics*, §3.3.5.5), so the structure across the rays, mostly
vertical, is an interpolant's, and so is its depth derivative. Its record states that limit, and the
derivation warns once on every Bellhop field.

## How the books draw these quantities (the plotters)

The arrow, streamline and trace views are those the acoustics literature draws for these quantities;
each part is also drawn as a level map, as any `Field` is (`plot_vector_field(style='levels')`):

| Quantity | View | Source |
|---|---|---|
| active intensity | vectors on a grid over a level map, arrow length compressed (∝ \|I\|^¼ or \|I\|^½, or linear in level over 20–25 dB); `plot_intensity`, `arrow_scale=` | Fahy, Figs 4.13–4.16, 4.24, 9.2, 10.8–10.12; Williams, Figs 5.14, 5.16; Rossing, Figs 25.21, 25.23 |
| power flow | streamlines over the vectors; `plot_intensity(style='streamlines')` | Fahy, Fig. 10.15 |
| reactive intensity | vectors; `plot_intensity` of a reactive vector | Fahy, Figs 4.13b, 4.22 |
| particle velocity of a harmonic field | the instantaneous vectors at phase snapshots, eight panels 45° apart, length ∝ \|v\|^¼; `plot_vector_field(style='arrows', phase_deg=…)` | Fahy, Fig. 3.11 |
| a vector sensor's record | stacked pressure and velocity traces, with the particle motion in three planes; `plot_vector_traces(show_hodograph=True)` | Akal & Berkson, *Ocean Seismo-Acoustics*, p.630, Fig. 2 |

In an interference field the particle velocity turns over a cycle, an elliptical motion (Fahy, §3.7.3),
which the hodographs of a record show. None of the books above draws a map of particle-motion ellipses,
and no plotter draws one.
