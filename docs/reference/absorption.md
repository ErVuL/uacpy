# Volume absorption

The laws of sound absorption in the water column, and the table they
evaluate to; an `Environment` takes a law as `absorption`.

## Example

Francois-Garrison absorption of 12 °C water at three frequencies and two
depths, then the same law given to an environment.

```python
import uacpy

law = uacpy.FrancoisGarrison(temperature=12.0, salinity=35.0, pH=8.0)
alpha = law.table([1000.0, 10000.0, 50000.0], depths=[0.0, 500.0])
print(alpha.data.shape, alpha.units)

env = uacpy.Environment(bathymetry=500.0, ssp=1500.0, absorption=law)
print(env.absorption)
```

## Theory

Francois-Garrison sums a boric-acid relaxation, a magnesium-sulfate
relaxation and the viscous loss of pure water [1]:

$$
\alpha = \frac{A_1 P_1 f_1 f^2}{f^2 + f_1^2}
+ \frac{A_2 P_2 f_2 f^2}{f^2 + f_2^2} + A_3 P_3 f^2 \quad \text{dB/km},
$$

where, among the coefficients, $f_1 = 2.8\sqrt{S/35}\;10^{\,4 - 1245/(T + 273)}$
kHz and every term divides by $c = 1412 + 3.21\,T + 1.19\,S + 0.0167\,z$ m/s
($T$ in °C, $S$ in PSU, $z$ in m). The square root has no value below
$S = 0$ and the exponent is singular at $T = -273$ °C: those are the water
`FrancoisGarrison` refuses. Neither `misc/AttenMod.f90` (`Franc_Garr`) nor
`Matlab/Misc/franc_garr.m`, the two implementations it follows, checks a
validity envelope.

A biological layer adds, between its depths, the resonance the Acoustics
Toolbox writes (`misc/AttenMod.f90:105-106`):

$$
\alpha = \frac{a_0}{(1 - f_0^2/f^2)^2 + 1/Q^2} \quad \text{dB/km},
$$

$a_0 Q^2$ at $f = f_0$. The solvers turn the loss into an imaginary sound
speed $\alpha c^2/\omega$ (`misc/AttenMod.f90:113`) and abort where it passes
$c$ (`misc/AttenMod.f90:116`): above $8685.8896 \cdot 2\pi f / c$ dB/km,
3638 dB/km at 100 Hz in 1500 m/s water.

[1] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
Academic Press, 1998, §3.4.2, eqs. (3.4.29)-(3.4.33), after Francois and
Garrison (1982).

## Gotchas

- **An environment takes the law, not its table.**
  `Environment(absorption=law.table(f))` is refused. A measured
  `AbsorptionCoefficient` (`model=None`, as `from_pairs` builds it) is taken
  as tabulated: linear in depth between its rows and in $\log f$ between its
  frequencies, the end rows held beyond them with a `ValidityWarning`, a
  run frequency outside it refused. `env.absorption` is the environment's
  own copy.
- **Francois-Garrison outside its fit warns and is used as given.**
  Francois & Garrison (1982, Part II, §III) fitted the boric-acid term to
  measurements at 34-41 ‰ and 2-22 °C to 1500 m, tabulate the equation
  (Table IV) for -1.8 to 30 °C, 0.4-1000 kHz, at 30 and 35 ‰, and state
  that it "may not hold below 200 Hz, where the boric acid contribution may
  be exceeded by a scattering loss"; the MgSO4 term comes from field data at
  30-35 ‰ and 2-22 °C (APL-UW TR 9407 §I.B). So salinity warns outside
  30-41, the union (a Mediterranean 38.5 ‰ is inside, a Baltic 7 ‰ outside
  both), and pH outside 7.7-8.3, the seawater range (Mellen et al. 1987;
  TR 9407 §I.B: a pH-8 table used for waters under 7.7 or over 8.2 is off
  by "as high as 40% below 1 kHz"); depths past 5000 m warn too (Part II,
  §IV). The authors quote 5 % accuracy inside the measured range and about
  10 % outside their frequencies; TR 9407 §I.B adds that the absorption in
  a particular area "may vary by ±10 % from the given equation". A
  temperature in kelvin is refused when the law is evaluated: the formula
  turns negative there, a gain, and absorption turns sound into heat
  (JKPS §1.5.2).
- **pH has a scale.** GLODAP and the Copernicus BGC field report the total
  scale, about 0.1 below NBS for the same water: pass `ph_scale='total'`
  and `ph_to_nbs` moves it (Takahashi 1982 `fH`: +0.10 at 4 °C, +0.15 at
  25 °C at S = 35). That raises the absorption below 1 kHz by about 20 %:
  1 dB per 100 km at 1 kHz, 5-6 dB over a 3000 km basin path at 300 Hz,
  under 2 dB per 100 km at any frequency. Francois & Garrison took their pH
  from Lovett's (1980) charts of the Gorshkov (1978) atlas, whose scale is
  not reported; Brewer & Hester (Oceanography 22(4), 2009, p. 91-92) judge
  it "probably" NBS and state that "the sound absorption equations are
  based on the old NBS scale". A typed `pH=8.0` stays on NBS.
- **One row does not stand for a column.** `collapse_to_depth` keeps the
  row nearest it; on a mid-latitude column (22 °C surface, 4 °C at 2 km)
  that moves the absorption by tens of percent against the profile at the
  ends of the column.
- **A broadband Acoustics-Toolbox deck freezes Francois-Garrison in depth.**
  Every engine otherwise sees the same α(z): the AT decks in every water
  SSP row's `alphaI` at the deck frequency, RAM in its water block (at every
  depth of `profile_depths`), OASES averaged over each water layer. A deck
  of several frequencies (Kraken or Scooter broadband, `TopOpt(6)='B'`)
  carries one water row as AT's `'F'`, exact in frequency, evaluated at
  mid-water and applied at every depth and in the sediment too
  (`misc/AttenMod.f90:84-110,148-160`); the writer warns when that depth
  departs from the formula.
- **`ConstantAbsorption` is exact in a deck, not in dB/m.** The solver
  converts dB/wavelength at each row's own speed (`misc/AttenMod.f90:73`,
  the `'W'` branch), but the law's dB/m form, which the modal perturbation
  (`Modes.with_attenuation`) reads, converts at 1500 m/s: a ±3.3 % spread
  over 1450-1550 m/s. `table(f, units='dB/wavelength', sound_speed=c)`
  returns the value exactly at any `c`.
- **A biological layer past the ceiling warns rather than raises:** its
  peak is reached only when the run frequency sits on `f0`, and the ceiling
  scales with the true $c(z)$ over the layer, which a layer does not carry;
  the check uses 1500 m/s. The warning names the caller's line, whether the
  layer is built directly, from a tuple in `Biological` or by an
  assignment.

```{api-page}
```
