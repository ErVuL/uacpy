# Boundaries and ducts

What a boundary does to a plane wave (reflection, critical angle, the
interface wave) and what a sound-speed profile does to the rays (channel
axis, surface duct, critical depth, convergence zone).

## Example

A sand seabed under the default water, then the North Atlantic profile of
Jensen et al. (Table 1.1) and its convergence zone.

```python
import numpy as np
from uacpy.acoustics import (critical_angle_deg, reflection_coeff,
                             scholte_wave_speed, ssp_diagnostics)

grazing = np.array([10.0, 30.0, 60.0, 90.0])
R = reflection_coeff(grazing, sound_speed=1650.0, density=1.9,
                     attenuation=0.8)
print(np.round(-20 * np.log10(np.abs(R)), 2), 'dB bottom loss')
print(round(critical_angle_deg(1650.0), 2), 'degrees critical angle')
print(round(scholte_wave_speed(1800.0, 600.0, 1.8, water_density=1.0), 1),
      'm/s Scholte wave')

d = ssp_diagnostics([0.0, 300.0, 1200.0, 2000.0, 5000.0],
                    [1522.0, 1501.0, 1514.0, 1496.0, 1545.0],
                    seafloor_depth=5000.0)
print(d.axis_depth, round(d.critical_depth, 1), round(d.depth_excess, 1))
print(round(d.convergence_zone_range / 1000.0, 1), 'km')
```

## Theory

A fluid half-space of density ratio $m = \rho_1/\rho$ and index
$n = c/c_1$ reflects a plane wave at angle $\theta$ from the normal with
[1, eqs. (3.1.12), (5.5.1)]

$$
V = \frac{m\cos\theta - \sqrt{n^2 - \sin^2\theta}}
{m\cos\theta + \sqrt{n^2 - \sin^2\theta}} ,
$$

a lossy medium written $n = n_0(1 + i\alpha)$ with
$\alpha = A\ln 10/(40\pi)$ for an attenuation $A$ in dB/wavelength
(`Bellhop/ReadEnvironmentBell.f90:527`). A solid adds the shear wave
through its impedances [1, eq. (3.4.22)]:

$$
V = \frac{Z_\text{in} - Z}{Z_\text{in} + Z}, \qquad
Z_\text{in} = Z_1\cos^2 2\gamma_1 + Z_t\sin^2 2\gamma_1 ,
$$

$Z = \rho c/\cos\theta$, $Z_1 = \rho_1 c_1/\cos\theta_1$,
$Z_t = \rho_1 b_1/\cos\gamma_1$, $\sin\theta_1 = (c_1/c)\sin\theta$,
$\sin\gamma_1 = (b_1/c)\sin\theta$. Both are written for $e^{-i\omega t}$;
`reflection_coeff` returns their complex conjugate. The critical grazing
angle is $\arccos(c_w/c_b)$.

Jensen et al. name the interface wave by its media: "a Scholte wave when
propagating along a fluid-solid interface, and a Stoneley wave when
associated with a solid-solid boundary" [2, §8.5.4]; this is the first.
Its speed $v$ solves [1, §3.4.2, eq. (3.4.29)]

$$
\frac{\rho}{\rho_1}\, s^2 \sqrt{\frac{1 - sq}{1 - sr}}
= 4\sqrt{1 - s}\,\sqrt{1 - sq} - (2 - s)^2 ,
$$

$s = (v/c_s)^2$, $q = (c_s/c_p)^2$, $r = (c_s/c)^2$ ($c$, $\rho$ the
liquid's; $c_p$, $c_s$, $\rho_1$ the solid's), "which always has one real
root s < 1, sr < 1", found by bisection: slower than the solid's shear wave
and the liquid, independent of frequency, decaying away from the interface
in both media. `water_density=0` gives the Rayleigh wave ("in the
particular case ϱ/ϱ₁ = 0, (3.4.29) reduces to the equation for the
velocity of the Rayleigh wave").

`ssp_diagnostics` takes the convergence-zone range as the loop of the ray
horizontal at the sonic layer depth, where the speed is $c_L$, down to the
critical depth and back, over linear segments of gradient $g_i$:

$$
R_{CZ} = 2\sum_i \frac{c_L}{|g_i|}\left|\sin\theta_{i+1} - \sin\theta_i\right| ,
\qquad \cos\theta_i = \frac{c_i}{c_L} ,
$$

Jensen et al.'s four-layer formula extended to any number of segments [2,
§1.4.2.2, eq. (1.34)]: 65.9 km on their North Atlantic profile. The
surface-duct cutoff is $c/\lambda_\text{max}$, $\lambda_\text{max}$ the
longest wavelength the duct traps (Etter, *Underwater Acoustic Modeling and
Simulation*, §3.7.3, eq. 3.9), integrated over the segments.
`pekeris_root` is the branch of Acoustics-Toolbox
`Matlab/Kraken/PekerisRoot.m` (Pekeris 1948).

[1] L. M. Brekhovskikh and Yu. P. Lysanov, *Fundamentals of Ocean
Acoustics*, 3rd ed., §3.1, §3.4.
[2] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.

## Gotchas

- **A slow seabed has no critical angle.** `critical_angle_deg` returns
  NaN when the seabed is not faster than the water (the `clay` preset,
  1500 m/s): it reflects weakly at every angle and shows an angle of
  intromission instead, where the loss peaks. Returning zero there would
  read as "totally reflecting everywhere", the opposite of the truth.
- **Shear lowers the reflection.** The transverse wave softens the
  boundary, and past the compressional critical angle a shear wave slower
  than the water carries energy away [1, §3.4.1], most between the shear
  and compressional critical angles [2, §1.6.2]: lossless basalt (c_p
  5250 m/s, c_s 2500 m/s, 2.7 g/cm³) loses 2.8-3.6 dB a bounce at 55-70°
  grazing, where its fluid curve, `bottom_loss_curve(
  BoundaryProperties.from_preset('basalt', elastic=False))`, loses none.
- **The default water is 1.027 g/cm³**, the water every deck writes. A
  textbook curve drawn against unit water density (Jensen et al. quote
  densities as ratios to it) needs `water_density=1.0`.
- **No Scholte wave without shear**: a liquid-liquid interface carries
  none, "at least one of the media must be a solid" [2, §8.5.4]. NaN too
  for `shear_speed ≥ (√3/2)·sound_speed`, which no real solid has
  (elastic stability, Garrett, *Understanding Acoustics*, §4.2.3), and
  where the root is not bracketed. Jensen et al. place it at
  k_r = 0.24 m⁻¹ at 20 Hz (about 524 m/s) for 1500 m/s water over sand of
  c_p 1800 m/s, c_s 600 m/s and 1800 kg/m³, and at 0.47 m⁻¹ for c_s
  300 m/s [2, §4.10.1].
- **The diagnostics read the nodes.** The axis and the layer depth are
  profile nodes (an axis between two nodes reads at the slower), the
  critical depth a linear crossing, and the cutoff a transition rather
  than a sharp edge. The critical depth is measured from the maximum above
  the axis, not from the surface speed. A seafloor above the axis leaves
  no critical depth.

```{api-page}
```
