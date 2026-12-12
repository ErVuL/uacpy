# Modes

A mode set holds a waveguide's horizontal wavenumbers and depth shapes:
this page covers it, what it computes, and the records it returns.

## Theory

`modal_pressure_field` is the far-field sum of the
[Kraken page](../models/kraken.md), conjugated to the travelling-wave
form; `form='hankel'` keeps the exact Hankel function, eq. 5.13 of [1,
§5.2.1] times $4\pi$ and conjugated,

$$
p(r, z) = -\frac{i\pi}{\rho(z_s)} \sum_m \Psi_m(z_s)\,\Psi_m(z)\,
H_0^{(2)}(k_m r) ,
$$

which holds near the source, where the large-argument form [1, eq. 2.39]
needs $k_m r \gg 1$.

`with_attenuation` is the first-order perturbation of [1, §5.9.1],
eq. 5.176 with the normalisation of eq. 5.169 written out, both integrals
run to $\infty$ as the text after eq. 5.176 extends them into the bottom:

$$
\alpha_m = \frac{\omega}{k_{rm}}\,
\frac{\int_0^\infty \alpha(z)\,\Psi_m^2 / (c\,\rho)\,dz}
     {\int_0^\infty \Psi_m^2/\rho\,dz} ,
$$

$\alpha(z)$ in nepers per metre. The tabulated shape stops at the seabed,
so a trapped mode's tail adds $\Psi_m(D)^2/(2\gamma_m\rho_b)$ to the
normalisation, beside the seabed-loss term. A mode's grazing angle against
a speed $c$ is $\theta_m = \arccos(c/v_m)$, $v_m = \omega/\mathrm{Re}\,k_m$,
the dictionary between modes and rays.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

## Example

The modes of a Pekeris guide, attenuated by 1 dB/km in the water, then
summed to a field.

```python
import numpy as np
import uacpy
from uacpy.analytic import pekeris_modes

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                    attenuation=0.0))
modes = pekeris_modes(env, 100.0, depths=np.linspace(0.0, 100.0, 201))
print(modes.n_modes, 'modes, phase speeds', modes.phase_speeds.round())

lossy = modes.with_attenuation(1e-3, sound_speed_z=1500.0, bottom=env.bottom,
                               seafloor_depth=100.0)
print('alpha_m, dB/km:', (-lossy.k.imag * 20 * np.log10(np.e) * 1e3).round(3))

field = lossy.modal_pressure_field(source_depth=25.0, receiver_depths=[50.0],
                                   ranges=np.linspace(1000.0, 10000.0, 10))
print(field.dB.round(1))
```

## Pitfalls

- **`group_speeds` comes only from `krakenc`.** A `kraken` set holds
  `None`, and a set of more than 30 modes has NaN gaps: use
  `group_speeds_between`. Either way the group speeds of leaky modes are
  wrong, and so is `dispersion`.
- **Kraken never sees the perturbed `k`.** uacpy writes no `.mod`, and
  Kraken reads attenuation from the environment. For its TL, attach an
  `Absorption` to the `Environment` and run `Kraken`.
