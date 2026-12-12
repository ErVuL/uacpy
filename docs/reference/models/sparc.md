# SPARC

SPARC marches a pulse forward in time, one horizontal wavenumber at a time:
the model for a transient waveform in a range-independent guide over a rigid
or pressure-release floor.

## Theory

A Hankel transform in range turns the wave equation into one problem in
depth and time per horizontal wavenumber $k_r$ [1, §8.3.2, eq. (8.36)]:

$$
\left[\rho\frac{\partial}{\partial z}\left(\frac{1}{\rho}\frac{\partial}{\partial z}\right)
- k_r^2 - \frac{1}{c^2(z)}\frac{\partial^2}{\partial t^2}\right] p(k_r, z, t)
= -S(t)\,\delta(z - z_s) ,
$$

from a medium at rest. `sparc.exe` marches it on a finite-element mesh and
sums $p(r, z, t) = \int_0^\infty p(k_r, z, t)\, J_0(k_r r)\, k_r\, dk_r$ in
its far-field form on the real axis: the pulse is limited in space, so the
kernel is band-limited and needs no contour offset. The band sets the
window, $k_{min} = 2\pi f_{min}/c_{high}$ to $k_{max} = 2\pi f_{max}/c_{low}$,
and $\Delta k = 2\pi/\mathrm{RMax}$ [1, §8.3.2].

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## API

```{api-page}
```

<!-- figure-script: sparc.py -->
## Example

The shallow-water channel of the other engine pages, with a rigid floor in
place of its sand half-space, which SPARC refuses, and the pulse on 100 Hz,
since the cost grows as the cube of the band: a record section along 50 m.

```python
import numpy as np
import uacpy
from uacpy.models import SPARC

TALL = (7.0, 6.4)

env = uacpy.Environment(
    name='Shallow-water channel',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(acoustic_type='rigid'),
)
source = uacpy.Source(depths=25.0, frequencies=100.0)

array = uacpy.Receiver(depths=50.0, ranges=np.linspace(200.0, 1200.0, 24))
p = SPARC().run(env, source, array, output_duration=1.0)

section = p.at(depth=50.0)
gained = section.replace(data=section.data * np.sqrt(section.ranges)[:, None])
fig, ax = gained.plot(
    stacked=True, figsize=TALL,
    title='SPARC — horizontal array at 50 m, gained by √r')
```

![SPARC record section](../../models/figures/sparc_record_section.png)

Twenty-four ranges at one depth are one march under `'horizontal'`; the
$\sqrt{r}$ gain undoes cylindrical spreading. The arrival walks out at about 1 s per
1500 m, and the paths the surface and the rigid floor reflect pile up
behind it into a coda that lengthens with range.

## Pitfalls

- **The march is lossless.** Water absorption and sediment attenuation never
  reach it. For an attenuating guide run Scooter's `TIME_SERIES`.
- **`rmax_factor` folds the field back, mirrored.** A receiver at $r$ also
  hears the arrival that belongs at $\mathrm{RMax} - r$. The default margin
  keeps that replica out of the record; leave `rmax_factor` alone.
- **The record is an estimate.** A rigid floor rings long after the window
  ends, and a spectrum read from the trace depends on the window. Set
  `run(output_duration=)`.
- **Cost grows as $f_{max}^3$**: the wavenumbers, each one's time steps and
  the mesh all grow with the band's top.
