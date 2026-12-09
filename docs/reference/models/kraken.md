# Kraken

Kraken sums normal modes: the right model for shallow water at low frequency,
and the only one that returns the modes themselves.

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
Mode $m$ has $m - 1$ zeros; none vanishes at the seafloor, which is not rigid.

```python
tl = Kraken().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Kraken — coherent transmission loss, 200 Hz')
```

![Kraken coherent TL](../../models/figures/kraken_tl.png)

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
$e^{-i k_m r}$. `INCOHERENT_TL` is FIELD's `SQRT(SUM(z**2))` over the
per-mode terms `z` (`EvaluateMod.f90:66`), the incoherent loss of [1]
eq. (5.18) only while the modes are real, that is on `kraken`. A line
source is scaled per frequency to unit amplitude at 1 m by its own
$\sqrt{k_0}$, $k_0 = 2\pi f / c(z_s)$ [1, §5.2.2], so a pulse's 1 m
free-field spectrum is its `source_waveform`'s.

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

## Gotchas

- **Only trapped modes, only the far field.** The continuous spectrum is not
  in the sum, and the sum needs $k_m r \gg 1$: near the source, or where the
  receivers need paths steeper than the window keeps, the field is wrong
  (measured +11.9 dB at 200 m on a 100 m Pekeris guide). `leaky_modes=True`
  recovers it there (within 0.04 dB of Scooter); otherwise use Scooter.
- **Leaky modes are krakenc's complex roots.** On the Example's channel
  the default finds 14 modes; asking for leaky ones finds 27. The 13 extra
  ones fall 20 dB within 60 m to 3.6 km: they matter in the near field.
- **`kraken` solves a fluid seabed above its speed as rigid**
  (`Kraken/BCImpedanceMod.f90:83-88`), where `krakenc` computes leaky
  modes. `leaky_modes=False` does not exclude them: kraken.exe lowers
  `c_high` only for an elastic half-space (`Kraken/kraken.f90:209`; the
  acoustic clamp at `Kraken/kraken.f90:212` is commented out), so the
  default window, 5 % past the seabed speed, keeps a few modes above it.
  Over shear it also drops the elastic media's loss (`Kraken/kraken.f90:728`).
- **A `c_low` floor drops modes.** It is safe up to the larger of the
  slowest speeds at the sources and at the receivers: a slower mode is
  evanescent at one end [1, §2.5.2]. On a range-dependent track take the
  least of that over the profiles; an adiabatic track pairs modes by index
  from profile to profile (`EvaluateADMod.f90:78`), so there no floor above
  the slowest water speed of any profile is safe (measured: 11-23 dB).
- **Over shear the default floor leaves out the Scholte wave.** It is
  slower than the derived `c_low`; where the shear speed nears the water's,
  the field at range is that wave's. The limestone preset at 30 Hz sums to
  140.9 / 231.2 dB at 1 / 2 km against OAST's 66.6 / 72.8; `c_low=1000`
  keeps the wave and reads 66.3 / 72.8.
- **Coupled modes do not converge with `n_segments`.** `'coupled'`
  marches forward and projects only the pressure onto each segment's modes
  (`EvaluateCMMod.f90`), so it does not conserve energy: on a 100 m shelf
  falling to 400 m over 20 km it sits 7.4 dB above a refined RAM run where
  the adiabatic run sits 0.15 dB below. The projection is not unitary on modes at and
  above the half-space speed, and over many short segments the field runs
  away by tens of dB. Check either against RAM on a slope. The method
  itself is off too: COUPLE07, with the same one-way matching, sits 4.1 dB
  below its single-scatter reference on PE Workshop case 4c (shelf, 150 m).
- **Adiabatic modes are not reciprocal.** The adiabatic sum weights the
  receiver's local wavenumber [1, §5.11.3]: on that shelf at 100 Hz,
  swapping source and receiver depths moves mean TL by 3 to 12 dB.
  The same swap on a range-independent channel reproduces to 0.000 dB.
- **KRAKENC can lose modes.** Every krakenc solve is checked on its own
  output, from the zero counts of the mode shapes and the mode count at the
  window edge [1, §5.8], at 2-4 ms a solve. On a hard elastic seabed some
  `n_mesh` counts lose modes the next count keeps (2.9 dB at 200 points,
  0.24 dB at 250); a loss on every mesh needs Scooter or OAST. kraken.exe
  isolates its roots with Sturm sequences (`Kraken/kraken.f90:914`). Both
  take the shapes from the first mesh (`Kraken/kraken.f90:269`), so a sum
  that moves with `n_mesh` at the same wavenumbers has not converged.
- **A failed inverse iteration zeroes a mode.** The binary keeps the root
  and zeroes its shape (`Kraken/kraken.f90:665-668`,
  `Kraken/krakenc.f90:708-711`), so the mode adds nothing to the field; its
  `.prt` line reaches you as an `IOWarning`.
- **A source beam pattern shades modes, not rays.** `field.exe` applies one
  shading to every source depth, against a speed fixed at 1500 m/s
  (`KrakenField/field.f90:203`), puts every mode slower than that at 0°,
  and reads only the non-negative half of the table: a pattern written for
  Bellhop does not reproduce here.
- **`rmax` is a tolerance.** A larger value refines the mesh further and
  moves no output range; the manual's 0, no mesh doubling, left a 1.09 rad
  mode phase error at 10 km on a Pekeris guide.
- KRAKENC's root-finder restart option is not offered: its restarts draw
  unseeded random numbers (`Kraken/krakenc.f90:393-395`). Only krakenc
  fills the solver's group speeds (`Kraken/krakenc.f90:819`); on kraken use
  `Modes.group_speeds_between`. FIELD selects no
  purely elastic component (`KrakenField/field.f90:83-90`). A rough sea
  surface needs Bellhop or RAM's `ramsurf`.

```{api-page}
```
