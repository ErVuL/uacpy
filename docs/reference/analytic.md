# Analytic solutions

The textbook closed forms that check an engine, returned as the
complex-pressure `Field` an engine returns, so the metrics and
`compare_models` take them unchanged.

## Theory

Every field is in uacpy's travelling-wave phase $e^{-ikR}$, the complex
conjugate of the $e^{ikR}$ form of [1], and re a source of unit amplitude
at 1 m. The free field and the image solution are [1, §2.3.2, eq. 2.50;
§1.4.2.1, eq. 1.19]

$$
p = \frac{e^{-ikR}}{R}, \qquad
p = \frac{e^{-ikR_1}}{R_1} - \frac{e^{-ikR_2}}{R_2},
$$

with $R_1$ the distance to the source and $R_2$ to its image at $-z_s$.
The waveguides are modal sums, eq. 5.13 of [1, §5.2.1] times $4\pi$ and
conjugated, with modes normalised as $\int \Psi_m^2/\rho\,dz = 1$:

$$
p(r, z) = -\frac{i\pi}{\rho(z_s)} \sum_m \Psi_m(z_s)\,\Psi_m(z)\,
H_0^{(2)}(k_{rm} r) .
$$

The ideal waveguide's sum is eq. 2.150 of [1, §2.4.4.3], with
$\Psi_m \propto \sin(k_{zm} z)$ and
$k_{zm} D = (m - \tfrac12)\pi$ over a rigid bottom [1, §5.4] and $m\pi$ over
a pressure-release one [1, §2.4.4.2]. In the Pekeris guide the shape is
$\sin(k_z z)$ in the water and $\sin(k_z D)\,e^{-\gamma (z - D)}$ below;
continuity of $p$ and of $\rho^{-1}\partial_z p$ at the seabed, eq. 2.186 of
[1, §2.4.5.1] with $k_{z,2} = i\gamma$, gives

$$
\rho_w\,\gamma \sin(k_z D) + \rho_b\,k_z \cos(k_z D) = 0 ,
\qquad 0 < k_z < \sqrt{k^2 - k_b^2} ,
$$

one root in each interval $((m - \tfrac12)\pi/D,\ m\pi/D)$, each mode's
phase speed between the water's and the bottom's.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

## Example

The trapped modes of a Pekeris guide, summed two ways: the exact Hankel sum
of `pekeris` and the far-field sum of its mode set.

```python
import numpy as np
import uacpy
from uacpy.analytic import pekeris, pekeris_modes
from uacpy.metrics import tl_rmse

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                    attenuation=0.0))
source = uacpy.Source(depths=25.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(2.0, 98.0, 49),
                          ranges=np.linspace(5000.0, 10000.0, 51))

exact = pekeris(env, source, receiver)
modes = pekeris_modes(env, 100.0, depths=np.union1d([25.0], receiver.depths))
far = modes.modal_pressure_field(source_depth=25.0,
                                 receiver_depths=receiver.depths,
                                 ranges=receiver.ranges)
print(modes.n_modes, 'modes;', round(tl_rmse(far, exact), 3), 'dB apart')
```
