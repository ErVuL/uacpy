# RAM grid selection

These functions score and choose the march grid of the parabolic equation,
the one RAM picks when `dr` and `dz` are left unset, so a pinned grid can be
checked before a run.

## Example

100 m of 1500 m/s water over 1600 m/s sand at 200 Hz, out to 5 km: the
reference speed, then the error of two depth steps at RAM's range step.

```python
from uacpy.models import grid_error, optimal_c0, optimize_grid

c0 = optimal_c0(1500.0, 1500.0, 30.0, c_max_all=1600.0)
water = dict(frequency=200.0, c_min=1500.0, c_max=c0, rmax=5000.0, c0=c0,
             c_max_all=1600.0)
print(round(c0), 'm/s')
print(round(grid_error(dr=38.23, dz=0.5, **water), 2))    # dz = λ/15
print(round(grid_error(dr=38.23, dz=0.366, **water), 2))  # dz = λ/20
choice = optimize_grid(**water)
print(round(choice.dr, 1), 'm', choice.predicted_error < 1e-3)
```

## Theory

Over a range step $\Delta r$ in which the medium does not change, the
split-step Padé solution advances the field as
$p(r + \Delta r) = \exp\big(i k_0 \Delta r \sqrt{1 + X}\big)\, p(r)$ with
the exponential replaced by a rational function of the depth operator $X$
[1, §2.4, eqs. (2.27)-(2.28)]. With $e^{i k_0 r}$ factored out,
$k_0 = \omega / c_0$, a component of horizontal wavenumber $k_r$ sees
$X = \xi = (k_r/k_0)^2 - 1$ and the factor

$$
f(\xi) = \exp\Big[i k_0 \Delta r \big(\sqrt{1 + \xi} - 1\big)\Big] .
$$

`combined_error` scores a $[p/p]$ Padé approximant $P/Q$ of $f$ as Lytaev
does [2]: the worst error over the accuracy band, widened by the spread
$\Delta\xi = h(\Delta z)/k_0^2$ the depth operator adds,

$$
\tau(\Delta r, \Delta z) = \max_{\xi_1 \in [\xi_{min}, \xi_{max}],\;
|\xi_2 - \xi_1| \le \Delta\xi}
\left| f(\xi_1) - \frac{P(\xi_2)}{Q(\xi_2)} \right| ,
$$

where $h$ is `numerov_error`, the largest gap between the depth operator's
symbol, $-4\sin^2(k_z\Delta z/2)/\Delta z^2$ for the three-point one, and
$-k_z^2$ [2, eq. (13)]. `optimize_grid` keeps $\tau \lceil r_{max}/\Delta r
\rceil$ under $\varepsilon$. The band runs from
$\xi_{min} = (c_0/c_{max})^2 - 1 - \sin^2\theta_{max}$ to
$\xi_{max} = (c_0/c_{min})^2 - 1$, and `optimal_c0` centres it,
$\xi_{min} = -\xi_{max}$ [2, eq. (15)]:

$$
c_0 = c_{min}\, c_{max} \sqrt{\frac{2 + \sin^2\theta_{max}}
{c_{min}^2 + c_{max}^2}} .
$$

rams0.5 marches the Padé series of the square root instead [3, §6.2.3],
$\sqrt{1+q} \simeq 1 + \sum_{j=1}^{m} a_j q / (1 + b_j q)$ with
$a_j = \frac{2}{2m+1}\sin^2\frac{j\pi}{2m+1}$ and
$b_j = \cos^2\frac{j\pi}{2m+1}$, its branch cut rotated and one
Crank-Nicolson step taken per term (``rams0.5.f:859-892``); the `rams_*`
functions score that step.

[1] M. D. Collins and W. L. Siegmann, *Parabolic Wave Equations with
Applications*, Springer, 2019.
[2] M. S. Lytaev, "Mesh Optimization for the Acoustic Parabolic
Equation", *J. Mar. Sci. Eng.* 11(3), 496, 2023,
doi:10.3390/jmse11030496.
[3] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **`c0` is an input, not a medium speed.** It is the expansion point
  factored out as $e^{ik_0 r}$; `optimize_grid` and `grid_error` use the
  value given. Eq. (15) gives 1591 m/s on 1500 m/s water over sand and
  2047 m/s over hard rock (5500 m/s), where the trapped end binds.
- **Two bands.** The accuracy band holds the water's components out to the
  wider of the aperture and the seabed's critical angle (that end is uacpy
  guidance); the rest of the medium's speed hull is a stability band, held
  non-amplifying only. Scored on the aperture alone, a rock seabed (critical
  angle 51°) read better than sand while measuring 3 dB rms worse at
  1-5 km; scored on the whole hull, hard rock puts the branch point
  $\xi = -1$ in the band and every grid is refused.
- **The score bounds the steepest component, not the field.** Against
  Kraken on a 9 × 19 receiver grid (sand, silt, rock, 100-200 Hz) the field
  error is 3-10× below $\tau\,n_{steps}$. The near field, within about 15
  range steps, and components steeper than the band are outside it.
- **RAM moves the grid after the search.** It floors, caps and places the
  returned grid, then rescores the grid it marches through `grid=`: a
  search's `predicted_error` describes the unadjusted pair. Compare a
  pinned pair with the automatic grid's score rather than with `eps`.
- **The binaries march a slightly different approximant.** The Collins
  binaries trade one accuracy row for the stability constraint
  $P(-3) = 0$ (`ns = 1`, `epade`): 4-12× the per-step error of the pure
  $[p/p]$ scored here, still orders of magnitude under the $\Delta z$ term
  at the grids selected. The defaults, 30°, $\varepsilon = 10^{-3}$ and
  order 8, are Lytaev's §5.1 example and Collins' sample deck.
- **On rams0.5, stability is a race with the seabed.** The rotated
  Crank-Nicolson step amplifies the steep components just above cutoff
  ($\xi \approx -0.9$, about 70° grazing), as $(k_0\Delta r)^3$ for small
  steps; the seabed drains them once per bounce cycle $2h/\tan\theta$. On
  a 100 m sand channel the growth/leak ratio was at most 1.06 on every grid
  that ran and at least 1.90 on every grid that diverged (order 6); 0.96
  and 1.16 at order 8. The rules halve the leak (safety 2), a fluid
  Rayleigh estimate that is conservative over an elastic seabed, and stop
  at one wavelength, past which the growth per metre falls again.
- **The rotation grows on its own.** At 1 kHz, $c_0$ 1500 m/s and 45°,
  `rotated_growth_floor` peaks at 3.9e-4 Np/m at order 6 and 2.4e-4 at
  order 8, under 1e-6 at 20° or less. `rams_stable_theta` names the
  largest stable angle on its ladder (uacpy guidance: NRL's RAMS guide
  raises the angle only "to the point that you don't see NaN",
  `ramsurf/readme.orig`).
- **`rams_dz_shear_cap`'s 14** is the coarsest of Collins (1991)'s four
  worked examples ($\lambda_s/\Delta z$ of 85, 24, 14 and 64). Against OASES
  it read 0.81 and 3.58 dB on two elastic cases, where $0.55\,\lambda_s$
  diverged (134 and 141 dB).

```{api-page}
```
