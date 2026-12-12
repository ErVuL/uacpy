# RAM

RAM marches the parabolic equation outward in range: the model for an
environment that changes with range, over ranges too long for a full-field
solver.

## Theory

With $k_0 = \omega/c_0$ a reference wavenumber, the far-field wave equation
factors into an outgoing and an incoming operator; the parabolic equation
keeps the outgoing one [1, §1.3.1, eq. (1.50)]:

$$
\frac{\partial p}{\partial r} = i k_0 (1 + X)^{1/2} p , \qquad
X = k_0^{-2}\left(\rho\frac{\partial}{\partial z}\frac{1}{\rho}
\frac{\partial}{\partial z} + k^2 - k_0^2\right) .
$$

The factorisation is exact only where the medium does not change with
range; over a range step it is taken as range-independent, and the
split-step Padé solution [2] replaces the step's exponential by a rational
function of $X$ [1, §2.4]:

$$
p(r + \Delta r) = e^{i k_0 \Delta r}\prod_{j=1}^{n}
\frac{1 + \gamma_{j,n} X}{1 + \beta_{j,n} X}\, p(r)
\simeq e^{i k_0 \Delta r (1 + X)^{1/2}} p(r) ,
$$

with $n$ = `n_pade`. Approximating the step rather than the square root
absorbs the range numerics, so steps of several wavelengths are possible
[1, §2.4]; order, step and the angle carried are one trade, which
[RAM grid selection](ram_grid.md) prices. The march keeps no back-scattered
energy: the method assumes that the outgoing energy dominates it [1, §1.1].

[1] M. D. Collins and W. L. Siegmann, *Parabolic Wave Equations with
Applications*, Springer, 2019.

[2] M. D. Collins, "A split-step Padé solution for the parabolic equation
method", *J. Acoust. Soc. Am.* 93, 1736-1742, 1993.

## API

```{api-page}
```

<!-- figure-script: ram.py -->
## Example

The coherent field of a 100 m channel over sand at 200 Hz, the channel the
Bellhop and Kraken pages draw.

```python
import numpy as np
import uacpy
from uacpy.models import RAM, RunMode

WIDE = (9.0, 4.2)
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

tl = RAM().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='RAM — coherent transmission loss, 200 Hz')
```

![RAM coherent TL](../../models/figures/ram_tl.png)

The grid the run chose is on `tl.run_settings.engine.grids`.

```python
shelf = uacpy.Environment(
    bathymetry=[(0.0, 100.0), (8000.0, 120.0), (12000.0, 220.0),
                (20000.0, 400.0)],
    ssp=[(0.0, 1520.0), (50.0, 1505.0), (200.0, 1490.0), (400.0, 1485.0)],
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.9,
                                    attenuation=0.5),
)
low = uacpy.Source(depths=50.0, frequencies=100.0)
section = uacpy.Receiver(depths=np.linspace(1.0, 395.0, 110),
                         ranges=np.linspace(100.0, 20_000.0, 260))
tl = RAM().run(shelf, low, section, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=shelf, source=low, figsize=WIDE,
                  title='RAM — 100 m shelf falling to 400 m over 20 km, 100 Hz')
```

![RAM over a sloping shelf](../../models/figures/ram_shelf.png)

## Pitfalls

- **The default grid is not converged in shallow water.** Nothing warns,
  and on a Pekeris guide the error grows with range. Unless $f H < c$, pin
  `accuracy` and an `angle_max_deg` that holds the steepest mode.
- **The near field is outside the band.** Paths steeper than the wider of
  `angle_max_deg` and the fastest medium's critical angle are damped, not
  marched.
- **A jump in shear stiffness between two solid layers is not resolved.**
  `rams` matches the media at the seafloor only; below it the seabed is
  differenced as continuous in depth. Use Kraken (`krakenc`), Scooter or
  OASES there.
- **`rams` can diverge.** A grid too coarse for the shear waves, or a `dr`
  past the stability threshold, blows up. Stable is not converged.
- **A pinned grid is unscored.** It is checked only against the seabed's
  trapped modes. Keep `h/dz = n + 0.25` and check against Kraken or OASES.
