# STAR

STAR (Slab Transfer by Algebraic Recursion) solves the wave equation itself,
both ways in range, through water, sediment, rock and ice that all change with
range: for fields that back-scatter or shear shapes. The solver is uacpy's own.

**STAR is experimental.** It is new, its results and its interface may still
change, and it has been compared with exact solutions and published benchmarks
([Validation](validation.md)) but not with measurements at sea. Check a result
that matters against another engine.

The [white paper](../../papers/star_white_paper.pdf)
([LaTeX source](../../papers/star_white_paper.tex)) gives the formulation, the
solver, the comparisons, the cost and the limits in full.

## Theory

In fluids the unknown is the pressure, in solids the displacement
$\mathbf{u}$, with cylindrical symmetry about the source:

$$
\nabla\cdot\frac{\nabla p}{\rho} + \frac{\omega^2}{\rho c^2}\,p = s ,
\qquad
\nabla\cdot\boldsymbol\sigma(\mathbf{u}) + \rho\,\omega^2\mathbf{u} = 0 ,
$$

joined on every interface by the continuity of normal displacement and
traction. The track is cut into slabs about one wavelength long whose element
edges follow the sea surface, the seafloor and the layers, with elements of
polynomial order 8 in between. No angle or one-way approximation is made.

Eliminating the inside of slab $j$ leaves the fields $\mathbf{x}_j$ on its
faces:

$$
\mathbf{D}_{j}\,\mathbf{x}_{j-1} + \mathbf{E}_{j}\,\mathbf{x}_{j}
+ \mathbf{D}_{j+1}^{T}\,\mathbf{x}_{j+1} = \mathbf{b}_{j} .
$$

A sweep inward then outward [1] solves this chain as if all beyond a face were
open. Openness is a few layers of complex length $2i/k_l$ [2], which return a
wave of horizontal wavenumber $k$ with the amplitude

$$
\prod_l \left(\frac{k_l - k}{k_l + k}\right)^2 .
$$

The ten $k_l$ are fixed multiples of $\omega/(1500\ \mathrm{m/s})$, five for
propagating and five for evanescent waves, from the formula that makes the
largest return smallest [3]. They set the number of iterations, not the result.

An echo that has come back to the source leaves behind it, as with the source
"backed by an absorber" of COUPLE [5]: up to the first slab face past one
wavelength the field is the direct wave plus the echo, and the echo goes out
through the same layers. From features on one side that is what happens. With `behind_source='axis'` every
feature rings the source, and its echo passes through the axis and travels out
again. A flat seabed gives the same field either way.

What the sweep misses, the echoes, is iterated to `tolerance` (GMRES [4]); where
the iterations stall, the run starts again on slightly shorter slabs, and where
the echoes are too many, the chain is eliminated exactly. Below the media, depth
becomes $z(1 + i)$ over a layer deep enough for the waves that graze the
half-space.

[1] M. Eslaminia and M. N. Guddati, "A double-sweeping preconditioner for the
Helmholtz equation", *J. Comput. Phys.* 314, 800-823, 2016.
[2] M. N. Guddati and K.-W. Lim, "Continued fraction absorbing boundary
conditions for convex polygonal domains", *Int. J. Numer. Methods Eng.* 66,
949-977, 2006.
[3] V. Druskin, S. Güttel and L. Knizhnerman, "Near-optimal perfectly matched
layers for indefinite Helmholtz problems", *SIAM Rev.* 58, 90-116, 2016.
[4] Y. Saad and M. H. Schultz, "GMRES: A generalized minimal residual algorithm
for solving nonsymmetric linear systems", *SIAM J. Sci. Stat. Comput.* 7,
856-869, 1986.
[5] R. B. Evans, *COUPLE, December 11, 2007 Version*, documentation, OALIB, 2007
(input `IREFL`).

## API

```{api-page}
```

<!-- figure-script: star.py -->
## Example

A 50 Hz source under a wavy sea surface, in front of a rock step.

```python
import numpy as np
import uacpy
from uacpy.models import STAR

WIDE = (9.0, 4.2)
rock = uacpy.BoundaryProperties(sound_speed=3000.0, density=2.2,
                                attenuation=0.1, shear_speed=1700.0,
                                shear_attenuation=0.2)
x = np.linspace(0.0, 4000.0, 401)
env = uacpy.Environment(
    bathymetry=[(0.0, 200.0), (2500.0, 160.0), (2510.0, 70.0),
                (4000.0, 70.0)],
    altimetry=np.column_stack([x, 2.0 * np.sin(2 * np.pi * x / 150.0)]),
    ssp=[(0.0, 1500.0), (200.0, 1485.0)],
    bottom=uacpy.SeabedColumn(
        layers=[uacpy.SedimentLayer(thickness=15.0, sound_speed=1650.0,
                                    density=1.7, attenuation=0.5)],
        halfspace=rock),
)
source = uacpy.Source(depths=100.0, frequencies=50.0)
receiver = uacpy.Receiver(depths=np.linspace(1.0, 219.0, 110),
                          ranges=np.linspace(20.0, 4000.0, 400))

tl = STAR().run(env, source, receiver)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='STAR — wavy surface and rock step, 50 Hz')
```

![STAR coherent TL](../../models/figures/star_tl.png)

The slabs, rows and slowest speed the run chose are on
`tl.run_settings.engine.grids`; `tl.backend` is `'star-cuda'` where a CUDA device
did the work. `CUDA_VISIBLE_DEVICES=""` in the environment keeps it on the
processor, which gives the same field to within `tolerance`.

## Pitfalls

- **The domain ends at the last receiver**, or at 19 wavelengths in water where
  that is farther. A wall beyond it sends no echo: put a receiver past what
  should be heard.
- **An echo is as loud as from a ring.** The model is two-dimensional: a
  straight wall on one side sends back less, by the cylindrical spreading of
  its way back.
- **A feature within two wavelengths of the source.** Its echo passes through the
  axis whatever `behind_source` is.
- **Cost follows the area in square wavelengths.** Seconds at tens of hertz,
  minutes for kilohertz over kilometres; slow shear in a soft sediment adds
  rows.
- **A vertical wall over a vacuum seabed loses accuracy.** Spread it over a
  hundredth of a wavelength; walls of sediment, rock or a rigid seabed need
  nothing.
- **A receiver exactly on an interface is in the fluid.** Pressure jumps between
  water and rock; put the receiver just below to read the rock.
- **Layers thin out on a wall.** Their thickness is measured in depth. Where the
  slope is over 10 and a layer under 0.005 wavelength across, the wall is meshed
  without it, with a `FallbackWarning`.
- **Within one wavelength of the source the level can be many dB off.** The
  elements there do not follow the peak at the source; `elements_per_wavelength=2`
  does from half a wavelength.
- **Water thinner than half a wavelength over soft elastic mud.** The faint
  far field is carried by slow waves: lower `c_low` to them.
- **A long range on little memory loses echoes.** A run aims at three quarters of
  the free memory at most; past that it is cut into sections, no echo goes from
  one to the section before it, and a `NumericsWarning` says so. Large runs
  started together do not share that room: run them one after the other.
