# OASES

The OASES programs integrate over horizontal wavenumber in a stratified,
elastic medium: transmission loss, pulses, reflection coefficients, array
noise and rough-interface scattering from one kernel.

## Theory

In a horizontally stratified medium the field of a point source is the
Hankel transform of a depth-dependent Green's function [1, §4.5, eq. (4.93),
$m = 0$]:

$$
g(r, z) = \int_0^\infty g(k_r, z)\, J_0(k_r r)\, k_r\, dk_r .
$$

For each $k_r$ OASES takes the layers' closed-form solutions, compressional
and shear potentials in every solid, and solves the boundary conditions of
every interface at once as one global system, the numerically stable direct
global matrix [1, §4.3.1]. The transform is evaluated by FFT in its fast-field form [1, §4.5.1,
eq. (4.96)], with the near-source and steep-angle limits stated on
[Scooter](scooter.md#theory). Every other error is the sampling and truncation of the $k_r$
window: `n_wavenumbers`, `c_low`, `c_high`. Range dependence is collapsed.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

<!-- figure-script: oases.py -->
## Example

The noise covariance a 24-element vertical array measures over sand on
elastic granite, from OASN.

```python
import numpy as np
import uacpy
from uacpy.models import OASN

SQUARE = (6.4, 5.2)
env = uacpy.Environment(
    name='Sand over granite (elastic)',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (100.0, 1490.0)],
    bottom=uacpy.SeabedColumn.from_presets(
        layers=[('sand', 8.0)], halfspace='granite', elastic=True,
    ),
)
source = uacpy.Source(depths=40.0, frequencies=100.0)
array = uacpy.Receiver(depths=np.linspace(20.0, 90.0, 24), ranges=0.0)

cov = OASN(surface_noise_level_dB=60.0,
           white_noise_level_dB=20.0).compute_covariance(env, source, array)
fig, ax = cov.plot(figsize=SQUARE,
                   title='OASN — surface-noise |C|, 24-element VLA')
```

![OASN surface-noise covariance](../../models/figures/oases_oasn_covariance.png)

The diagonal is each element's power, in Pa²/Hz. Off it, the noise's vertical
coherence oscillates with separation rather than decaying, peaking every third
element: far from the white $\sigma^2 I$ a plain beamformer assumes.

## Pitfalls

- **OAST interpolates in dB.** Its TL is computed on its own range grid and
  interpolated to the receivers, which fills interference nulls. Near an
  elastic seabed, or where null depth matters, read `components['native']`
  or run OASP for complex pressure.
- **Converge `n_wavenumbers` over a seabed slower in shear than the water.**
  Automatic sampling can be far off there: compare counts up to 65 536,
  OASES' array bound.
- **`c_low` and Scholte waves**, as on [Scooter](scooter.md#pitfalls).
  Under automatic sampling a wave just slower than the floor is weakened by
  the taper, not kept whole.
