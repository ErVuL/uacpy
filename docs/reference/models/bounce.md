# Bounce

Bounce computes no field: it tabulates what a stratified seabed returns to a
plane wave at each grazing angle, the table other engines read in place of
the seabed.

## Theory

At an interface between two fluids, continuity of pressure and of normal
particle velocity give the Rayleigh reflection coefficient in terms of the
impedances $Z_i = \rho_i c_i / \sin\theta_i$, the grazing angles tied by
Snell's law $\cos\theta_1 / c_1 = \cos\theta_2 / c_2$ [1, §1.6.1]:

$$
R(\theta_1) = \frac{Z_2 - Z_1}{Z_2 + Z_1} ,
$$

with $|R| = 1$ below the critical angle $\theta_c = \arccos(c_1/c_2)$ when
the lower medium is faster. BOUNCE solves the same problem for fluid and
elastic layers over a half-space by meshing the stack and marching its
impedance up from the bottom, and returns $|R|$ and the phase in the
Acoustics Toolbox's $e^{+i\omega t}$ convention.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

<!-- figure-script: bounce.py -->
## Example

The reflection coefficient of a lossless sand half-space under 100 m of
isovelocity water at 200 Hz, on one angular grid from 0 to 90° grazing.

```python
import numpy as np
import uacpy
from uacpy.models import Bounce

WIDE = (9.0, 4.2)
GRID = dict(c_low=1400.0, c_high=1e9, rmax=10_000.0)
WATER_SPEED = 1500.0


def seabed(bottom):
    """100 m of isovelocity water over ``bottom`` — the one thing that varies."""
    return uacpy.Environment(
        name='Reflection test case',
        bathymetry=100.0,
        ssp=[(0.0, WATER_SPEED), (100.0, WATER_SPEED)],
        bottom=bottom,
    )


def reflection(bottom, frequency=200.0):
    """Plane-wave reflection coefficient of ``bottom`` at ``frequency``."""
    source = uacpy.Source(depths=25.0, frequencies=frequency)
    return Bounce(**GRID).compute_reflection(seabed(bottom), source)


sand = uacpy.BoundaryProperties(
    acoustic_type='half-space',
    sound_speed=1650.0, density=1.9, attenuation=0.0,
)
rc = reflection(sand)
fig, ax = rc.plot(
    show_phase=True, figsize=WIDE,
    title='Bounce — lossless sand half-space, 200 Hz')
```

![Reflection coefficient of a lossless sand half-space](../../models/figures/bounce_reflection.png)

Below the critical angle, $\arccos(1500/1650) = 24.6°$, the lossless sand
half-space reflects everything, and the phase sweeps from $\pi$ at grazing to
0 there; above it $|R|$ falls to the impedance-contrast value at normal
incidence, 0.341 over the 1.027 g/cm³ water every deck writes.

## Pitfalls

- **A consumer reads $R = 0$ off the table**, without a word: past the last
  row, which a finite `c_high` sets, and below the first, which a `c_low`
  above the seafloor water speed sets.
- **The angles are coarse at low grazing.** The table comes from a
  uniform sweep in horizontal slowness, so it is uniform in $\cos\theta$.
  Raise `rmax` or set `n_angles`.
- **A layer stack's table is right at its own frequency only.**
  Its nulls move with frequency and angle. A half-space has no length scale, so
  its table holds at every frequency.
- **A table holds no interface wave.** A Scholte wave travels slower than
  the water, out of the angles a table holds, so a ray tracer reading the
  table never sees it.
