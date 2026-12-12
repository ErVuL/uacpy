# Volume absorption

The laws of sound absorption in the water column, and the table they
evaluate to; an `Environment` takes a law as `absorption`.

## Theory

Francois-Garrison sums a boric-acid relaxation, a magnesium-sulfate
relaxation and the viscous loss of pure water [1]:

$$
\alpha = \frac{A_1 P_1 f_1 f^2}{f^2 + f_1^2}
+ \frac{A_2 P_2 f_2 f^2}{f^2 + f_2^2} + A_3 P_3 f^2 \quad \text{dB/km},
$$

where, among the coefficients, $f_1 = 2.8\sqrt{S/35}\;10^{\,4 - 1245/(T + 273)}$
kHz and both relaxation terms divide by
$c = 1412 + 3.21\,T + 1.19\,S + 0.0167\,z$ m/s
($T$ in °C, $S$ in PSU, $z$ in m). The square root has no value below
$S = 0$ and the exponent is singular at $T = -273$ °C: those are the water
`FrancoisGarrison` refuses. Neither of the two implementations it follows,
the Acoustics Toolbox's Fortran and Matlab ones, checks a validity envelope.

A biological layer adds, between its depths, the resonance the Acoustics
Toolbox writes:

$$
\alpha = \frac{a_0}{(1 - f_0^2/f^2)^2 + 1/Q^2} \quad \text{dB/km},
$$

$a_0 Q^2$ at $f = f_0$. The solvers turn the loss into an imaginary sound
speed $\alpha c^2/\omega$. Where it passes $c$ the Fortran solvers abort and
the C++ Bellhop warns and goes on: above $8685.8896 \cdot 2\pi f / c$ dB/km,
3638 dB/km at 100 Hz in 1500 m/s water.

[1] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
Academic Press, 1998, §3.4.2, eqs. (3.4.29)-(3.4.33), after Francois and
Garrison (1982).

## API

```{api-page}
```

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

## Pitfalls

- **pH has a scale.** The formula takes its pH on the NBS scale, and a
  typed `pH` stays on it. GLODAP and the Copernicus BGC field report the
  total scale, 0.10 to 0.15 below NBS for the same water: pass
  `ph_scale='total'` with their values.
