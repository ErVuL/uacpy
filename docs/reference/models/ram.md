# RAM

RAM marches the parabolic equation outward in range: the model for an
environment that changes with range, over ranges too long for a full-field
solver.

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
split-step Padé solution replaces the step's exponential by a rational
function of $X$ [1, §2.4]:

$$
p(r + \Delta r) = e^{i k_0 \Delta r}\prod_{j=1}^{n}
\frac{1 + \gamma_{j,n} X}{1 + \beta_{j,n} X}\, p(r)
\simeq e^{i k_0 \Delta r (1 + X)^{1/2}} p(r) ,
$$

with $n$ = `n_pade`. Approximating the step rather than the square root
absorbs the range numerics, so steps of several wavelengths are possible;
order, step and the angle carried are one trade, which
[RAM grid selection](ram_grid.md) prices. The march keeps no back-scattered
energy.

[1] M. D. Collins and W. L. Siegmann, *Parabolic Wave Equations with
Applications*, Springer, 2019.
[2] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **Four binaries behind one class.** `mpirams` (Dushaw's mpiramS: fluid,
  flat surface, broadband), `ramgeo` (layered fluid seabed, narrowband),
  `rams` (any shear) and `ramsurf` (altimetry); no published Collins PE
  takes shear and altimetry together. `run_settings(...).engine.backend_origin`
  names the rule that chose. On `rams` the seabed level is the dilatation,
  not the pressure (`rams0.5.f:251`).
- **A fluid top layer over a sheared seabed is refused on `rams`**:
  `rams0.5.f:593-600` divides by the top sediment node's shear modulus, so
  every sample would be NaN. `SedimentLayer` defaults to no shear; give the
  top layer a shear speed or zero every shear (`env.without_shear()`). A
  jump in shear stiffness between two solid layers is not resolved either:
  the scheme takes the seabed as continuous in depth [2, §6.3], measured
  6 dB median too little loss at 50 Hz against OASES. Use Kraken
  (`krakenc`), Scooter or OASES there.
- **Steps onto a dense seabed come out too quiet.** The march keeps
  $p/\alpha$, $\alpha = (\rho/k)^{1/2}$, continuous at a range step: on
  Evans & Gilbert's corrugation over a 2.5 g/cm³ seabed every backend read
  4.7-5.8 dB below COUPLE07's two-way solution (0.7-0.9 dB at 1.5 g/cm³).
- **The default grid is not converged in shallow water, and nothing
  warns.** Its $\lambda/15$ `dz` floor binds on most runs: on a 200 m,
  25 Hz pressure-release guide it read 3.79 dB from the modal sum, where
  `angle_max_deg=65, accuracy=1e-3` read 0.024 dB. On a Pekeris guide
  the error grows with range (0.24 / 0.59 / 0.80 dB median over 1-4 / 4-7 /
  7-10 km). Only $f H < c$ is safe; otherwise pin `accuracy` and an
  `angle_max_deg` holding the steepest mode, or a finer `dz`. The search
  ignores range dependence: the Collins backends bound `dr` by the closest
  environment breaks (an unbounded 319 m step read 8.9 dB off over 10 m
  breaks at 25 Hz); on mpiramS pin it yourself.
- **The near field is outside the band.** Components steeper than the
  band, the wider of `angle_max_deg` and the fastest medium's critical
  angle, are damped, not marched: on a 100 m sand channel at 200 Hz RAM
  read 10-20 dB from `Scooter(c_high=1e9)` at 5-50 m, within a dB from
  100 m. A receiver whose direct or surface-reflected path is steeper warns.
- **A pinned grid is unscored.** It is checked only against the seabed's
  trapped modes, and a pinned `dz` puts the seafloor wherever `h/dz`
  falls; over hard rock the seafloor's place in its cell moved the field
  0.7-3.6 dB. Keep `h/dz = n + 0.25` and check against Kraken or OASES.
- **`rams` can diverge.** A grid too coarse for the shear waves, or a `dr`
  past the rotated step's stability threshold (it tightens as $f^{-3/2}$),
  blows up; samples the binary wrote as NaN or inf come back NaN, every
  finite one as marched. Stable is not converged: budget about a thirtieth
  of a water wavelength in `dr` at a few kHz.
- **The domain floor absorbs; a pad of real seabed sits above it.** Samples
  inside the absorbing layer come back NaN, the sediment field above it as
  computed. On a lossless slow seabed the absorber's width matters (1.38 /
  1.04 dB rms from Kraken at 20 / 80 wavelengths); on a lossy one it does
  not. A band sizes the layer at its lowest bin, which can dominate the
  depth points of a pulse reaching a few hertz.
- **The Collins binaries have fixed arrays** (505 range slots, a depth-slot
  budget per backend; `ramgeo1.5.f:142-145` caps `n_pade` at 10); uacpy
  refuses a deck past them before launching. mpiramS has none.
- **`ramsurf` models depressions only**: crests are clamped to 0 m, and it
  zeroes every row down to `int(1 + zsrf/dz)` (`ramsurf1.5.f:115, :281-290`),
  so the surface sits up to a cell high off a depth node.
- **`stability_range` on mpiramS** is tested against the distance left to
  the current output range (`ram.f90:251`), so on a multi-range receiver it
  is largely inert.
- **Seabed densities are ratios** to `env.water_density` (1.027 g/cm³
  unless set); pass `water_density=1.0` to match a benchmark with
  $\rho_w = 1$. Water-column absorption, a dB/λ profile on the water
  wavenumber, needs the patched binaries `install.sh` builds.
- **Particle velocity: use mpiramS.** It marches to each receiver range;
  the Collins backends resample in range, exact only on their written
  ranges (`RAM(dr=h)` with receivers on multiples of `h`). RAM's own
  vertical velocity read 1.3-2.5 dB off on a Pekeris guide: take one that
  matters from Kraken, Scooter or OASP.

```{api-page}
```
