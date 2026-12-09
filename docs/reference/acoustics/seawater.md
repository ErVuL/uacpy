# Seawater

The sound speed, density and pressure of seawater from its temperature and
salinity, the equations an environment's profile is built with.

## Example

One cast, given as `(depth, °C)` pairs, under the four sound-speed equations.

```python
import numpy as np
from uacpy.acoustics import density, sound_speed_at_depth

depths = np.array([0.0, 500.0, 1000.0, 4000.0])
temperature = [[0.0, 18.0], [500.0, 10.0], [1000.0, 5.0], [4000.0, 2.0]]
for formula in ('teos10', 'unesco', 'delgrosso', 'mackenzie'):
    c = sound_speed_at_depth(temperature, 35.0, depths, formula=formula)
    print(f'{formula:9s}', np.round(c, 1))
print(round(float(density(10.0, 35.0)), 4), 'g/cm³')
```

## Theory

Mackenzie's equation is stated in depth $D$ (m), with $T$ in °C and $S$ in
PSU [1]:

$$
\begin{aligned}
c ={}& 1448.96 + 4.591\,T - 5.304\times10^{-2}\,T^2 + 2.374\times10^{-4}\,T^3
+ 1.340\,(S - 35) \\
&+ 1.630\times10^{-2}\,D + 1.675\times10^{-7}\,D^2
- 1.025\times10^{-2}\,T\,(S - 35) - 7.139\times10^{-13}\,T\,D^3 .
\end{aligned}
$$

TEOS-10 takes the sound speed from the Gibbs function $g(S_A, t, p)$ of
seawater, $c = g_P\sqrt{g_{TT}/(g_{TP}^2 - g_{TT}\,g_{PP})}$ (TEOS-10
manual, IOC Manuals and Guides 56, eq. 2.17.1), with $S_A = (35.16504/35)\,S$,
exact for seawater of Reference Composition (eq. 2.4.1); the
Intergovernmental Oceanographic Commission adopted it in 2009 "replacing
EOS-80 as the official description of seawater and ice properties in
marine science" (TEOS-10 Manual, Foreword). UNESCO (Chen & Millero 1977,
UNESCO 1983 eqs. 33-37) and Del Grosso (1974) are polynomials in pressure;
Del Grosso's domain is "The temperatures considered range from 0° to 35 °C
… salinity ranges from 29 to 43 ppt … Pressure ranges from 0 to 1000
kg/cm² gauge". `depth_to_pressure_dbar` is Leroy & Parthiot (JASA 103(3),
1998, eqs. 8-11), and `density` the one-atmosphere EOS-80 of Fofonoff (1985).

`doppler_shifted_frequency` is the one-way shift $f\,(1 + v/c)$, the
first-order form of the Doppler scale for $v \ll c$ [2].

[1] D. N. MacLennan and E. J. Simmonds, *Fisheries Acoustics*, eq. (A2.10),
after K. V. Mackenzie, JASA 70(3), 807-812 (1981).
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*, §2.2.5.

## Gotchas

- **Pressure is in decibars**, about 1 dbar per metre, not bar. Each
  equation is evaluated at `depth` (converted at `latitude`, default 45°)
  or at `pressure_dbar`, never both; Mackenzie alone is stated in depth.
- **Which equation.** TEOS-10 fits the laboratory sound-speed data to
  0.035 m/s rms and reproduces Del Grosso within a few cm/s; the
  Chen-Millero polynomial of UNESCO carries pressure-dependent biases of
  about 0.6 m/s (APL-UW TR 9407 §I.A.1, "Chen-Millero-Li Equation"),
  over-predicting at depth.
  TEOS-10 leaves out the Absolute Salinity anomaly, at most about
  0.025 g/kg (0.03 m/s). Del Grosso was built on "realistic triads"
  and 29 ppt is the lowest it covers: for brackish water use UNESCO,
  fitted down to S = 0.
- **The cold-end warning starts at −3 °C** for UNESCO and Del Grosso, not
  at their fitted 0 °C: polar water lives between, and at S = 34.7 the two
  extrapolations still agree within 0.05 m/s at −3 °C.
- **A water value is never broadcast.** Temperature and salinity are each
  a number, an array of exactly the coordinate's shape, or `(depth,
  value)` pairs interpolated onto `depth` (refused beside `pressure_dbar`).
  Values come first: `M` pairs on a coordinate of shape `(M, 2)` are read
  as values.
- **Potential is not in-situ temperature.** Ocean models report potential
  temperature; at S = 34.7 using it as in-situ costs +0.64 m/s at 2000 m,
  +1.97 m/s at 5000 m and +4.98 m/s at 10000 m. Climatologies (WOA23
  `t_an`) and Argo `TEMP` are in-situ already. `insitu_from_potential` is
  keyword-only: a positional swap of salinity and temperature returns
  36.1 °C for a 2 °C parcel.
- **The standard ocean.** The depth-pressure conversion (±500 Pa) leaves
  out Leroy & Parthiot's regional term, so a strongly non-standard basin
  (Mediterranean, Baltic, Black Sea) carries that residual.
- `density` is the surface density, in g/cm³, the unit every density
  argument of the package takes.

```{api-page}
```
