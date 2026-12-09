# SPARC

SPARC marches a pulse forward in time, one horizontal wavenumber at a time:
the model for a transient waveform in a range-independent guide over a rigid
or pressure-release floor.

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

Twenty-four ranges at one depth are one march under `'R'`; the $\sqrt{r}$
gain undoes cylindrical spreading. The arrival walks out at about 1 s per
1500 m, and the paths the surface and the rigid floor reflect pile up
behind it into a coda that lengthens with range.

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

## Gotchas

- **The march is lossless.** `sparc.f90:221` converts each complex sound
  speed with `REAL(cp(ii), 4)`, keeping its real part, so water absorption
  and sediment attenuation never reach the march (0.000 dB where Scooter
  applies 0.95-3.37 dB). Restoring `Im c` breaks the explicit scheme. For
  an attenuating guide run Scooter's `TIME_SERIES`.
- **The floor is rigid or vacuum.** `sparc.f90:101-104` takes no other
  boundary, and uacpy refuses a half-space rather than substitute a rigid
  floor: that is another waveguide (TL a median 5.6 / 7.5 dB lower than over
  a 1600 m/s half-space at 100 / 500 Hz). Layers above the floor are kept.
- **The level is the package's.** The binary's field is
  $\rho(z_s)\,s(t - R/c)/(2R)$, so uacpy multiplies by $2/\rho(z_s)$; it
  also divides `'R'` by $\sqrt\pi$, which `sparc.f90:292` (`'D'`) applies
  and `'R'` does not, so all three geometries read the same level.
- **`RMax` folds the field back, mirrored.** The sum is periodic in range
  with period `RMax`, and `EXTRACT` folds it mirrored (`sparc.f90:595`,
  `:622`): a receiver at $r$ also hears the arrival that belongs at
  $\mathrm{RMax} - r$. The rule of [1, §8.3.2], $c_{fast}\,t_{max}$, leaves
  that replica inside the record, hence the default margin of 1.2 past
  the receivers; leave `rmax_factor` alone.
- **The record is an estimate.** A rigid floor rings long after the window
  ends; a trace still within 20 dB of its peak over the last 10 % warns,
  and a spectrum read from it depends on the window (2.9 dB median between
  0.8 s and 2.4 s records). Set `run(output_duration=)`. The output step is
  $t_{max}/(n - 1)$, $n = \lfloor 8 f_{max} t_{max} \rfloor + 2$, whatever
  the waveform's `sample_rate`, and `march_start` moves no output time;
  `run(t_start=)` is not read.
- **The band is stated once.** A canned pulse marches the band its Source
  lists, from its lowest to its highest frequency, or on one frequency the
  pulse's own support; a `source_waveform=`, beside a Source without
  frequencies, the band its spectrum implies. The deck frequency, on which a
  canned pulse is built, is that one frequency or the band's centre unless
  `carrier_frequency=` is set.
- **Cost grows as $f_{max}^3$** (the wavenumbers, each one's Courant steps
  and the mesh): 0.92 s at 160 Hz, 208.6 s at 991 Hz. `'R'` launches once
  per receiver depth and `'D'` once per range, `timeout` applying to each.
- **`c_high` stops at 1e7.** A `'B'` / `'H'` pulse is band-passed up to
  $k\,c_{high}/2\pi$ (`sparc.f90:398`), and `tslib/bandpassc.f90:16` indexes
  that edge as a 4-byte INTEGER that overflows at 1e9 on a long series,
  silencing the source; such a deck is refused.
- **The mesh is sized at the band's top**, since `sparc.f90` never rescales
  it with frequency. Off the explicit scheme stability depends on the step:
  `consistent_mass=1` came back non-finite at `courant_factor=0.6` and
  finite at 0.57.
- **A trace has no particle velocity.** `Field.particle_velocity` refuses a
  SPARC field (`velocity.time_domain`) and its received spectrum
  (`velocity.received_spectrum`): for a vector sensor's traces run Scooter
  `BROADBAND` on a stencilled receiver and synthesise from its velocity.
- **The Ricker pulse peaks late.** `cans.f90:31-35` defines `'R'` on
  $U = \omega T - 5$, so its peak sits $5/(2\pi F)$ after the pulse origin.

```{api-page}
```
