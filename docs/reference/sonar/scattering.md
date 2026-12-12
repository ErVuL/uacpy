# Scattering, reverberation and targets

The terms of an active sonar's echo and of the reverberation it competes
with: boundary and volume scattering strengths, reverberation level against
range, and the target strength of simple rigid shapes.

## Theory

A randomly rough interface of RMS height $\sigma$ lowers the coherent
reflection by its Rayleigh roughness parameter [1, §1.7, eq. (1.79)]:

$$
\mathcal R'(\theta) = \mathcal R(\theta)\,e^{-0.5\,\Gamma^2},
\qquad \Gamma = 2k\sigma\sin\theta ,
$$

$\theta$ the grazing angle, "if the roughness is small with respect to the
acoustic wavelength". Lambert's law gives the bottom backscattering
strength $S_B = 10\log_{10}\mu + 10\log_{10}\sin^2\theta$; energy
conservation caps $\mu$ at $1/\pi$, $S_B = -5 + 10\log\sin^2\theta$ [1,
§1.7.2, eq. (1.85)]. Chapman and Harris fit the surface's [1, §1.7.1,
eq. (1.83)]:

$$
S_S = 3.3\,\beta\log\frac{\theta}{30} - 42.4\log\beta + 2.6,
\qquad \beta = 107\,(w f^{1/3})^{-0.58} ,
$$

$w$ in m/s; `chapman_harris_surface` writes it with the original 158 and
the wind in knots, the same curve. A boundary cell at slant range $r$ of
area $A = \Phi r\,c\tau/2$ reverberates at [2, §3.5.3, eq. (3.237)]

$$
\text{RL} = \text{SL} - 2\,\text{PL} + S_a + 10\log_{10}A ,
$$

and a volume cell $\Psi r^2\,c\tau/2$ with $S_v$ [2, eqs. (3.235)-(3.236)].
In the geometric regime a smooth convex body of principal radii $a_1, a_2$
has $\sigma = a_1a_2/4$ and a rigid cylinder $\frac{aL^2}{2\lambda}
\left[\frac{\sin\beta}{\beta}\right]^2\cos^2\theta$ [2, §3.4.3.2, eqs.
(3.217), (3.221)], after Urick's Table 9.1, which also gives the plate's
$(A/\lambda)^2$. The APL-UW models follow the *APL-UW High-Frequency Ocean
Environmental Acoustic Models Handbook*, TR 9407 (1994): the surface's
§II.B (eqs. 1-16), the bottom's loss §IV.B (eqs. 29-33) and backscatter
§IV.C (eqs. 34-66).

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*, 2019.

## API

```{api-page}
```

## Example

A 30 kHz sonar 50 m above a sandy-silt seabed: the bottom backscatter of
the APL-UW model and of Lambert's law, then the echo of a 1 m sphere
against the bottom reverberation.

```python
import numpy as np
from uacpy.sonar import (BottomParameters, apl_uw_bottom_backscatter,
                         boundary_reverberation, echo_level, lambert_bottom,
                         ts_sphere)

x = np.array([200.0, 500.0, 1000.0])          # horizontal range, m
r = np.hypot(x, 50.0)                         # slant range, m
grazing = np.degrees(np.arctan2(50.0, x))
seabed = BottomParameters.from_sediment('sandy silt')
s_apl = apl_uw_bottom_backscatter(grazing, 30e3, seabed)
print('S_b APL-UW ', s_apl.round(1), 'dB')
print('S_b Lambert', lambert_bottom(grazing).round(1), 'dB')

rl = boundary_reverberation(r, 210.0, s_apl, pulse_length=0.01,
                            horizontal_beamwidth=0.1)
el = echo_level(210.0, 20 * np.log10(r), ts_sphere(1.0))
print('echo - reverberation', (el - rl).round(1), 'dB')
```

## Pitfalls

- **Reverberation takes slant range.** Pass $\sqrt{x^2 + h^2}$ for a sonar
  at height $h$ above the boundary, not the horizontal range $x$. Each cell
  scatters at the one grazing angle of its strength, and a waveguide is
  ignored: `tl_dB` brings a modelled loss, not the angles.
- **A seabed gives two parameter sets.** By default
  `BottomParameters.from_bottom` reads the speed, density and attenuation
  the engines use. With `method='grain-size'` all six come from the
  handbook's relations, and they reproduce its curves. Those relations are
  fitted to acoustic data: on fine sediments they give a lower speed and
  density than geoacoustic regressions (Jackson & Richardson,
  *High-Frequency Seafloor Acoustics*, §11.2.1). The two routes can then
  give very different losses.
