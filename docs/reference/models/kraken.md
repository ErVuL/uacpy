# Kraken

Kraken sums normal modes: the right model for shallow water at low frequency,
and the only one that returns the modes themselves.

## Theory

In a range-independent waveguide the Helmholtz equation separates. Kraken
solves the depth equation by finite differences for the mode shapes
$\Psi_m$ and horizontal wavenumbers $k_m$, normalised as
$\int_0^D \Psi_m^2/\rho \, dz = 1$:

$$
\rho(z)\frac{d}{dz}\left(\frac{1}{\rho(z)}\frac{d\Psi_m}{dz}\right)
+ \left(\frac{\omega^2}{c^2(z)} - k_m^2\right)\Psi_m = 0 .
$$

FIELD sums them with the far-field form of the Hankel function, valid for
$k_m r \gg 1$:

$$
p(r, z) \simeq \frac{i\,e^{-i\pi/4}}{\rho(z_s)\sqrt{8\pi r}}
\sum_m \Psi_m(z_s)\,\Psi_m(z)\,\frac{e^{i k_m r}}{\sqrt{k_m}} ,
$$

for the source whose free-field pressure is $e^{ikR}/(4\pi R)$ [1]. uacpy's
pressure is re a source of 1 Pa at 1 m, so it is that sum times $4\pi$
(22.0 dB). The sum is written for $e^{-i\omega t}$; `Modes.k` keeps the
Acoustics Toolbox's $e^{+i\omega t}$ sign, where a decaying mode has
$\mathrm{Im}\,k_m < 0$, so a sum written by hand over `modes.k` uses
$e^{-i k_m r}$. `INCOHERENT_TL` is the root of the sum of the
squared per-mode terms, with no modulus: the incoherent loss of [1]
eq. (5.18) only while the modes are real, that is on `kraken`. A line
source is scaled per frequency to unit amplitude at 1 m, as the
[conventions](../../guide/conventions.md) state.

Over a half-space of speed $c_b$ under water of speed $c_w$ and depth $D$,
a mode is trapped only below $c_b$, and mode $m$ is cut off below
[1, §2.4.5.2]

$$
f_{0m} = \frac{(m - \tfrac{1}{2})\, c_w c_b}{2D\sqrt{c_b^2 - c_w^2}} .
$$

Below $f_{01}$ the field is the continuous spectrum alone, which no mode sum
holds; just above it a barely trapped mode still reaches deep into the seabed.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011, §5.2.1.

## API

```{api-page}
```

<!-- figure-script: kraken.py -->
## Example

The shallow-water channel the Bellhop and RAM pages draw: its first five
modes at 200 Hz, then the field they sum to.

```python
import numpy as np
import uacpy
from uacpy.models import Kraken, RunMode

WIDE = (9.0, 4.2)
TALL = (7.0, 6.4)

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

modes = Kraken().compute_modes(env, source)
fig, ax = modes.plot(
    n_modes=5, figsize=TALL,
    title=f'Kraken — mode functions ψ$_m$(z), 200 Hz '
          f'({modes.n_modes} modes)')
```

![Kraken mode functions](../../models/figures/kraken_modes.png)

Fourteen modes at 200 Hz in 100 m of water: eleven trapped, and three the
default ceiling keeps past the 1650 m/s seabed, which the repr counts apart.
Mode $m$ has $m - 1$ zeros below the surface; none ends flat at the seafloor,
which is not rigid.

```python
tl = Kraken().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Kraken — coherent transmission loss, 200 Hz')
```

![Kraken coherent TL](../../models/figures/kraken_tl.png)

## Pitfalls

- **Only trapped modes, only the far field.** The continuous spectrum is not
  in the sum, and the sum needs $k_m r \gg 1$. Near the source, or where the
  receivers need paths steeper than `c_high` keeps, the field is wrong.
  `leaky_modes=True` recovers it there; otherwise use Scooter.
- **A `c_low` floor drops modes.** It is safe up to the larger of the
  slowest speeds at the sources and at the receivers.
- **Over shear the default floor leaves out the Scholte wave.** Where the
  shear speed nears the water's, that wave carries the field at range.
  `c_low=1000` keeps it on the limestone preset at 30 Hz.
- **Coupled modes do not converge with `n_segments`.** The `'coupled'` sum
  does not conserve energy. Check either coupling against RAM on a slope
  ([measured cases](validation.md#5-known-limits)).
- **A source `beam_pattern` shades modes, not rays.** A pattern written for
  Bellhop does not reproduce on Kraken.
