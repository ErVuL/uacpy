# Bellhop

Bellhop traces rays and sums beams along them: the model for mid to high
frequency, and the only one that returns ray paths, eigenrays and arrivals.

<!-- figure-script: bellhop.py -->
## Example

The coherent field of a 100 m channel over sand at 200 Hz, then the arrivals
at one receiver.

```python
import numpy as np
import uacpy
from uacpy.models import Bellhop, RunMode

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

tl = Bellhop(n_beams=3000).run(
    env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Bellhop — coherent transmission loss, 200 Hz')
```

![Bellhop coherent TL](../../models/figures/bellhop_tl.png)

```python
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
arr = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0)).run(
    env, source, point, run_mode=RunMode.ARRIVALS)
fig, ax = arr.plot(figsize=WIDE,
                   title='Bellhop — arrivals at (3 km, 60 m)')
```

![Bellhop arrivals](../../models/figures/bellhop_arrivals.png)

Each stem is one path: the default hat beams merge the two rays that bracket
the receiver into one arrival (30 here). With `beam_type='B'`
every physical path is resolved into a picket of neighbouring beams inside
the beam window, several hundred entries for the same run.

## Theory

Each ray obeys the eikonal equations in range and depth, with arc length
$s$ and slowness components $\xi$, $\zeta$ [1, §3.3.1, eqs. (3.23)-(3.24)]:

$$
\frac{dr}{ds} = c\,\xi, \quad \frac{d\xi}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial r},
\qquad
\frac{dz}{ds} = c\,\zeta, \quad \frac{d\zeta}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial z} .
$$

A beam around each ray spreads its contribution to nearby receivers. `'G'`
(BELLHOP's own) and `'B'` are both geometric beams: the Gaussian replaces
the hat at the same fan-derived width ([1, §3.3.5.5]: "The beams serve
simply to interpolate the field"). The asymptotics hold while the wavelength
is small against every scale of the problem [1, §3.4.2]; below that use
Kraken or Scooter.

`SEMICOHERENT_TL` is the incoherent sum with each launch amplitude first
shaded by the Lloyd-mirror factor
$\sqrt{2}\,|\sin(\omega z_s \sin\theta_0 / c)|$ (`bellhop.f90:276-278`):
the source's surface-image pattern renormalised to unit mean, which moves
energy and adds none.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **`'G'` or `'B'`.** Neither is right everywhere: against Kraken `'G'`
  wins on a Pekeris guide (1.4 vs 2.3 dB rms), `'B'` on the Munk profile's
  shadow zones and caustics (2.7 vs 3.2 dB). `'B'` floors its width at
  `min(0.2·fc·τ, πλ)` (`influence.f90:563`), which keeps caustics finite but
  biases a duct a few `πλ` deep (+2.55 dB on 100 m at 200 Hz, where `'G'`
  reads +0.32 dB). Only `'G'` is exactly reciprocal (`'B'` differs by about
  1 dB). The Bellhop User Guide finds `'B'` "In general ... more accurate TL
  plots" and keeps `'G'` the default "since people are usually most familiar
  with that approach".
- **Beam letters are RunType(2:2)**, sharing the alphabet of RunType(1:1),
  where `C`, `S` and `R` mean coherent TL, semi-coherent TL and a ray trace.
  `run_mode` sets the first, `beam_type` the second.
- **Cerveny beams `'C'` / `'R'` run coherent TL and rays only:** their
  incoherent level falls as `n_beams**-0.5`. `'C'`, `'R'` and `'g'` never
  write the first range column, so the wrapper pads one; a first range within
  a step of the source is NaN. `'S'` on a line source differs by backend:
  the Fortran `InfluenceSGB` applies `sqrt(cos(alpha))` (`influence.f90:665`),
  0.57 dB above Scooter where the ports read 0.46 dB. `beam_width_type` is
  `'F'`, not the toolbox decks' `'M'`, which with `r_loop` 1 km read twice
  the error against KRAKENC.
- **Converge `n_beams`, finer for eigenrays and arrivals.** 0 lets BELLHOP
  take `MAX(INT(0.3 * Rmax * f / c0), 300)` (`angleMod.f90:38`), raised by a
  beam-width rule (`angleMod.f90:44-50`), both on the farthest receiver
  range, so one receiver gets different fans in two grids. On a 100 m sandy
  channel at 1 kHz that fan gave 44 arrivals, 2000-16000 beams gave 26.
  `single_beam` keeps the width the beam has in the full fan, which
  `n_beams=1` does not.
- **`ray_step`.** BELLHOP's own `depth/10` (`bellhop.f90:170-171`)
  under-resolves a near-horizontal refracted ray (26.56 dB off on Munk at
  100 Hz), hence `depth/50`. A build stores at most `MaxN` steps per ray
  (100 000 on bellhopcuda / cxx, `bhc/structs.hpp:66`; 1 000 000 on Fortran,
  `bellhopMod.f90:4`) and cuts a longer ray short. The manual: "You should
  then halve the step size until the results are convergent to your
  required accuracy."
- **Leave the ray box alone.** BELLHOP drops a ray leaving it
  (`bellhop.f90:571-572`); returning paths turn back from beyond the
  farthest receiver, so the 1.2× margin. The manual's "say 1%" read
  3.06 dB off the analytic wedge, against 0.57 dB at 1.2×.
- **A band is one trace at `fc`.** Delays $\mathrm{Re}\,\tau$ are exact per
  frequency; $\mathrm{Im}\,\tau$ is rescaled by the absorption law (exact for
  Thorp, 0.058 dB/km at worst for Francois-Garrison). Beam amplitudes are
  held at `fc`: `'G'` bins match a trace per frequency (0.04-0.06 dB at
  ±95 %), `'B'` bins do not (+1.41 / −0.88 dB at ±50 %): run a wide `'B'`
  band as sub-bands (Bellhop User Guide §9). The seabed reflection, native
  or a BOUNCE table, is taken at `fc` too.
- **Layered bottoms go through BOUNCE**, as the manual advises ("elastic
  boundaries can be treated using BOUNCE to generate an equivalent
  reflection coefficient", `doc/bellhop.htm`): one range-independent
  column, a specular plane-wave $R(\theta)$ with no head wave and no
  displacement but `beam_shift`. An elastic half-space runs natively
  (`Bellhop/bellhop.f90:694-712`). `run_with_bounce` has no preview: the
  settings of a call pinning a BOUNCE knob, or not routed by `auto_bounce`,
  are read from `result.run_settings.engine.bounce` after it runs.
- **Volume absorption** goes to TopOpt(4): Thorp `'T'`, Biological `'B'`;
  Francois-Garrison and a constant law are carried in the SSP rows, a
  depth-dependent law from the range-0 profile (`Bellhop/sspMod.f90:520`).
- **The backends are not the same code.** `'cxx'` and `'cuda'` port
  A-New-BellHope, a fork that fixes BELLHOP bugs
  (`bellhopcuda/doc/accuracy.md:38-39`); over two scenarios they agree with
  the Fortran to about 0.3 dB at p99, with no bias. `'cuda'` is not
  bit-reproducible run to run (1.53e-05 dB); pin `backend='fortran'` for a
  byte-identical `.shd`. Arrivals come in another order and differ at
  float32 scale: align on delay and compare with a tolerance.
- **Empty cells and `r = 0`.** A cell no beam reached is a loss of `+inf`;
  the `r = 0` column and receivers below the seafloor are NaN. A
  range-dependent profile needs `interp_ssp='quad'`, picked when unset; AT's
  `'analytic'` is a fixed Munk curve (`misc/munk.f90`) and refused. `'3D'`
  needs a 3-D deck; the file layer is in `uacpy.io` (`write_bty_3d`,
  `read_boundary_3d`, `read_ssp_3d`, `write_field3dflp`, `read_flp3d`).
- **Particle velocity: `v_r` only.** The beams interpolate the field across
  rays [1, §3.3.5.5], so a depth derivative inherits an interpolant: `v_z`
  read 2.5-4.5 dB off on a Pekeris guide, hat or Gaussian beams, 5000 beams,
  any spacing from λ/10 to λ/200, and `particle_velocity` warns. Take `v_z` from Kraken, Scooter or
  OASP. A `BROADBAND` field's delays are float32
  (`Bellhop/ArrMod.f90:54,64`), which floors a centred spacing (1.6 cm at
  15 km).

```{api-page}
```
