# Bellhop

Bellhop traces rays and sums beams along them: the model for mid to high
frequency, and the only one that returns ray paths, eigenrays and arrivals.

## Theory

Each ray obeys the eikonal equations in range and depth, with arc length
$s$ and slowness components $\xi$, $\zeta$ [1, §3.3.1, eqs. (3.23)-(3.24)]:

$$
\frac{dr}{ds} = c\,\xi, \quad \frac{d\xi}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial r},
\qquad
\frac{dz}{ds} = c\,\zeta, \quad \frac{d\zeta}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial z} .
$$

A beam around each ray spreads its contribution to nearby receivers. `'hat'`
(BELLHOP's own) and `'gaussian'` are both geometric beams: the Gaussian replaces
the hat at the same fan-derived width ([1, §3.3.5.5]: "The beams serve
simply to interpolate the field"). The asymptotics hold while the wavelength
is small against every scale of the problem [1, §3.4.2]; below that use
Kraken or Scooter.

`SEMICOHERENT_TL` is the incoherent sum with each launch amplitude first
shaded by the Lloyd-mirror factor
$\sqrt{2}\,|\sin(\omega z_s \sin\theta_0 / c)|$:
the source's surface-image pattern renormalised to unit mean, which moves
energy and adds none.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

<!-- figure-script: bellhop.py -->
## Example

The coherent field of a 100 m channel over sand at 200 Hz, then the arrivals
at one receiver.

```python
import numpy as np
import uacpy
from uacpy.models import Bellhop, RunMode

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

tl = Bellhop(n_beams=3000).run(
    env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Bellhop — coherent transmission loss, 200 Hz')
```

![Bellhop coherent TL](../../models/figures/bellhop_tl.png)

```python
rays = Bellhop(n_beams=41, launch_angles_deg=(-20.0, 20.0)).run(
    env, source, receiver, run_mode=RunMode.RAYS)
fig, ax = rays.plot(env=env, show_receivers=False, figsize=WIDE,
                    title='Bellhop — ray fan, launch_angles_deg=(-20°, +20°)')
```

![Bellhop ray fan](../../models/figures/bellhop_rays.png)

```python
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
arr = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0)).run(
    env, source, point, run_mode=RunMode.ARRIVALS)
fig, ax = arr.plot(figsize=WIDE,
                   title='Bellhop — arrivals at (3 km, 60 m)')
```

![Bellhop arrivals](../../models/figures/bellhop_arrivals.png)

Each stem is one path: the default hat beams merge the two rays that bracket
the receiver into one arrival (30 here). With `beam_type='gaussian'`
every physical path is resolved into a picket of neighbouring beams inside
the beam window, several hundred entries for the same run.

## Pitfalls

- **`'hat'` or `'gaussian'`.** `'gaussian'` does better in shadow zones and
  at caustics. `'hat'` does better in a duct a few wavelengths deep, which
  the Gaussian width floor biases.
- **Converge `n_beams`.** The default fan is sized on the farthest receiver,
  so one receiver gets different fans in two grids. Eigenrays and arrivals
  need a finer fan.
- **A band is one trace at `fc`.** Beam amplitudes and the seabed reflection
  are taken at `fc`. `'hat'` bins match a trace per frequency, `'gaussian'`
  bins do not: run a wide `'gaussian'` band as sub-bands.
- **A layered bottom becomes a reflection table.** BOUNCE turns it into one
  range-independent plane-wave $R(\theta)$, with no head wave. `beam_shift`
  acts only on a half-space bottom, never on a table.
- **The backends are not the same code.** `'cxx'` and `'cuda'` port a fork
  that fixes BELLHOP bugs. `'cuda'` is not bit-reproducible: pin
  `backend='fortran'` for identical output. Arrivals come in another order.
