# Velocity, arrays and grids

What a pressure field gives beyond its level: particle velocity and
intensity, the pattern of a line array, the closest approach of a ray, and
the resampling and seafloor mask every Field view uses.

## Example

A plane wave going out in range, its velocity and intensity, then a
four-element array at half a wavelength with an element pattern.

```python
import numpy as np
from uacpy.acoustics import (array_factor, complex_intensity,
                             element_directivity, particle_velocity,
                             resample_along_axis)

f, c, rho = 100.0, 1500.0, 1.0
r = np.arange(0.0, 100.0, 0.25)
p = np.exp(-1j * 2 * np.pi * f / c * r) * np.ones((4, 1))
vr, vz = particle_velocity(p, depths=[0.0, 1.0, 2.0, 3.0], ranges=r,
                           frequency=f, density=rho)
I = complex_intensity(p, vr)
print(round(float(I[1, 200].real) * 2 * rho * 1000 * c, 4), 'of |p|²/(2ρc)')
print(round(float(np.nanmax(np.abs(vz))), 12), 'm/s vertical')

angles = np.array([0.0, 15.0, 30.0, 60.0])
af = array_factor([0.0, 0.75, 1.5, 2.25], np.ones(4), angles, 1000.0)
element = element_directivity([[0.0, 0.0], [90.0, -6.0]], angles)
print(np.round(np.abs(af * element), 3))

print(resample_along_axis([80.0, np.inf], [0.0, 1.0], [0.5], dB=True))
```

## Theory

The linearised momentum equation $\rho\,\partial\mathbf v/\partial t =
-\nabla p$ in the package's $e^{+i\omega t}$ convention gives [1, §10.1,
eq. (10.6)]

$$
\mathbf v = \frac{i}{\omega\rho}\,\nabla p ,
$$

with $\rho$ converted from g/cm³ to kg/m³, so a plane wave $e^{-ikx}$
moves the water at $v_x = p/(\rho c)$. The gradient is a three-point
central difference on uneven spacing, a one-sided second-order difference
at an edge, and a two-point difference where only one neighbour is usable.
The complex intensity of one component is [2, §4.5]

$$
C = \tfrac12\, p\, v^{*}, \qquad I_\text{active} = \operatorname{Re} C ,
$$

$|A|^2/(2\rho c)$ for the plane wave. A line of elements at $z_n$ with
weights $w_n$ radiates, at angle $\theta$ from the horizontal, the array
factor [3, §4.5 "Three-Dimensional Arrays"]

$$
AF(\theta) = \sum_n w_n\, e^{\,i k (z_n - \bar z)\sin\theta} ,
\qquad AF = \sqrt N\,\overline{\mathbf d(\theta)}^{\mathsf T}\mathbf w ,
$$

$\bar z$ the mean element position and $\mathbf d$ the unit-norm replica of
`steering_vectors` measured from it; the total pattern is the product of
$AF$ and the element factor $f(\theta)$. An `.sbp` table's levels become
amplitudes $10^{L/20}$ before interpolation (`beampattern.f90:59`).

[1] J. L. Butler and C. H. Sherman, *Transducers and Arrays for Underwater
Sound*, 2nd ed., §10.1, eq. (10.6).
[2] F. J. Fahy, *Sound Intensity*, 2nd ed., §4.5.
[3] D. Havelock, S. Kuwano and M. Vorländer (eds.), *Handbook of Signal
Processing in Acoustics*.

## Gotchas

- **`v_z` is positive down**, like the depth axis, and `v_r` positive away
  from the source.
- **A difference never crosses a medium label.** The pressure is
  continuous across a fluid-fluid interface but its depth derivative jumps
  with the density, so pass `medium=` for a field that spans the seabed.
  A NaN sample (a masked seafloor) is left out the same way.
- **The gradient is a finite difference.** On a central stencil it reads
  `sin(kh)/(kh)` of the true gradient on even spacing: 0.993 at a 0.5 m
  step for 100 Hz.
- **Density above 20 is refused** as kg/m³ typed for g/cm³.
- **`instantaneous_intensity` refuses complex traces**: the product of two
  analytic signals is not the power flow. Use `complex_intensity` on
  amplitudes.
- **Resampling a coherent field is faithful only while its carrier is
  resolved**, samples under a quarter wavelength apart on both axes.
  `Field.resample_to` checks it; `resample_depth_range` cannot, since it
  may be handed a field with its carrier taken out. Take the level first
  if the level is all you want.
- **A no-energy cell is interpolated in energy** with `dB=True`: halfway
  between an 80 dB loss and no energy reads 83.01 dB, not `inf`.
- **A ray's nearest stored point is not its miss.** A ray passing through a
  receiver has its nearest vertex up to half a step away (0.188 m for a
  flat 1500 m case at 40 kHz with a 0.5 m step); `polyline_miss_distance`
  measures to the segments.
- **`mask_below_seafloor` keeps a sample on the seafloor.** Bellhop's field
  routes pass through it; Kraken, Scooter, SPARC, OASES and RAM return the
  seabed field, and this call puts every engine on the water column alone.

```{api-page}
```
