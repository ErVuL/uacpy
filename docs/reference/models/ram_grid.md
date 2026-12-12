# RAM grid selection

These functions score and choose the march grid of the parabolic equation,
the one RAM picks when `dr` and `dz` are left unset, so a pinned grid can be
checked before a run.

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
Crank-Nicolson step taken per term; the `rams_*` functions score that step.

[1] M. D. Collins and W. L. Siegmann, *Parabolic Wave Equations with
Applications*, Springer, 2019.
[2] M. S. Lytaev, "Mesh Optimization for the Acoustic Parabolic
Equation", *J. Mar. Sci. Eng.* 11(3), 496, 2023,
doi:10.3390/jmse11030496.
[3] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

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
print(round(grid_error(dr=38.23, dz=0.366, **water), 2))  # dz near λ/20
choice = optimize_grid(**water)
print(round(choice.dr, 1), 'm', choice.predicted_error < 1e-3)
```

## Pitfalls

- **`c0` is an input, not a medium speed.** It is the expansion point
  factored out as $e^{ik_0 r}$; `optimize_grid` and `grid_error` use the
  value given.
- **The score bounds the steepest component, not the field.** The near
  field and components steeper than the band are outside it
  ([RAM](ram.md#pitfalls)).
- **RAM moves the grid after the search.** It floors, caps and places the
  returned grid, then rescores the grid it marches through `grid=`: a
  search's `predicted_error` describes the unadjusted pair. Compare a
  pinned pair with the automatic grid's score rather than with `eps`.
