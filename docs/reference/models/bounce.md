# Bounce

Bounce computes no field: it tabulates what a stratified seabed returns to a
plane wave at each grazing angle, the table other engines read in place of
the seabed.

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

## Gotchas

- **`c_high` sets where the table stops**, at $\arccos(c_0/c_{high})$, and
  every consumer reads $R = 0$ past the last row without a word
  (`misc/RefCoef.f90:144-149`). The default 1e9 trips
  `IF ( cHigh > 1.0E6 ) kMin = 0.0` (`bounce.f90:47`): the full 0-90°.
- **`c_low` sets where it starts.** BOUNCE references the water speed at
  the seafloor (`bounce.f90:186-190`); a `c_low` above it starts the table
  above 0° and a consumer reads $R = 0$ below (`misc/RefCoef.f90:137-141`).
  The 1400 m/s floor is the manual's example, so cold or brackish water
  takes its own lower speed.
- **The grid is uniform in $\cos\theta$**, from a uniform sweep in horizontal
  slowness: coarse at low grazing (0.9° below 5° at `rmax=10 km`), fine near
  normal incidence. `NkTab = INT(1000·RMax_km·(kMax−kMin)/2π)`
  (`bounce.f90:49`), so raise `rmax` or set `n_angles`. The rows below the
  water speed are evanescent and read back as one: `n_angles=50` over
  1500 m/s water with `c_low` 1400 returns 47 angles.
- **The table holds one frequency and one column.** A band is refused
  (loop, or use OASR); a range-dependent bottom is reduced to its median
  column. A half-space has no length scale, so its table holds at every
  frequency; a layer stack's nulls move with $f\sin\theta$, so its table is
  right at its own frequency only.
- **Who reads what.** The `.brc` feeds Bellhop, Scooter and Kraken through
  `krakenc` (`acoustic_type='file'`); the `.irc` feeds Kraken and Scooter
  (`'precalc'`); SPARC reads neither. Without a pinned `work_dir` both are
  deleted when `run` returns.
- **A bare half-space is written with `NMedia = 0`** (`doc/bounce.htm`), so
  its phase is referenced at the seafloor; a padding layer would rotate
  every row by $-2k\,dz\sin\theta$.
- **No interface wave.** A Scholte wave travels slower than the water, out
  of the angles a table holds, so a ray tracer reading one never sees it.
  The table is specular: it drops the lateral displacement of a beam, which
  scales as $1/f$.

```{api-page}
```
