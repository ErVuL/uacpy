# Modes and wavenumbers

The modal sum, modal attenuation, excitation and angles on plain arrays,
and the wavenumber-integration tools: the Hankel transform of a spectrum,
its alias period and sampling window, and the frequency component of a
time-domain snapshot.

## Example

One mode of a 100 m isovelocity channel summed to a pressure, its angle and
attenuation, then the wavenumber window a spectral run would sample.

```python
import numpy as np
from uacpy.acoustics import (modal_attenuation, modal_field,
                             modal_grazing_angles_deg, mode_shapes_at,
                             wavenumber_sampling)

f, c, D = 100.0, 1500.0, 100.0
z = np.linspace(0.0, D, 201)
kz = np.pi / D
k = np.array([np.sqrt((2 * np.pi * f / c) ** 2 - kz ** 2)])
phi = (np.sqrt(2.0 / D) * np.sin(kz * z))[:, None]

print(np.round(modal_grazing_angles_deg(k, f, c), 2), 'degrees')
alpha = modal_attenuation(k, phi, z, 0.001, frequency=f, sound_speed_z=c)
print(round(float(alpha[0] * 20 / np.log(10)) * 1000, 3), 'dB/km')
p = modal_field(k, mode_shapes_at(phi, z, 30.0)[0],
                mode_shapes_at(phi, z, [20.0, 50.0]), [1000.0, 5000.0],
                source_density=1.0)
print(np.round(-20 * np.log10(np.abs(p)), 2), 'dB loss')

s = wavenumber_sampling(f, c_low=1400.0, c_high=1e4, delta_k=0.001,
                        rmax=5000.0, water_sound_speed=c,
                        seabed_sound_speed=1700.0)
print(round(s.k_min, 4), round(s.k_max, 4), round(s.alias_period), s.fits)
```

## Theory

The far-field modal sum, written for the package's $e^{+i\omega t}$
convention and a source of unit pressure at 1 m, is [1, §5.2.1, eq. (5.14)]
conjugated and times $4\pi$:

$$
p(z_r, r) \approx \frac{e^{-i\pi/4}}{\rho_s}\sqrt{\frac{2\pi}{r}}
\sum_m \psi_m(z_s)\,\psi_m(z_r)\,\frac{e^{-ik_m r}}{\sqrt{k_m}} ,
$$

$\rho_s = \rho(z_s)$ in g/cm³, the unit Kraken normalises its modes in.
`form='hankel'` sums the exact
$(-i\pi/\rho_s)\sum_m \psi_m(z_s)\psi_m(z_r)H_0^{(2)}(k_m r)$ it
approximates [1, §5.2.1]. A mode's phase speed is $v_m = \omega/\mathrm{Re}\,k_m$
and its grazing angle $\theta_m = \arccos(c/v_m)$. An array of elements at
$z_n$ driven by $w_n$ excites mode $m$ by $\sum_n w_n\,\psi_m(z_n)$, times
the element response $S(\theta_m)$ (`field.f90` applies it as
`C = C * REAL(S)`): choosing the weights chooses the modal content, the
mode filter of Medwin & Clay §11.3.1.

The first-order modal attenuation of a volume attenuation $\alpha(z)$ is
[1, §5.9.1, eq. (5.176)], with the normalisation of eq. (5.169) written as
the denominator,

$$
\alpha_m = \frac{\omega}{k_{rm}}\,
\frac{\int \alpha(z)\,\psi_m^2/(c(z)\,\rho(z))\,dz}
{\int \psi_m^2/\rho(z)\,dz} .
$$

A penetrable half-space below $D$, where
$\psi = \psi(D)\,e^{-\gamma_m(z - D)}$ (eqs. 5.177-5.179), adds
$\psi(D)^2\,\alpha_b\,\omega/(2k_{rm}\gamma_m c_b\rho_b)$ to the numerator
(eq. 5.180) and $\psi(D)^2/(2\gamma_m\rho_b)$ to the normalisation.
`pekeris_root` gives $\gamma_m$ on the decaying branch.

A spectrum sampled every $\Delta k$ transforms to a range answer periodic
in $r_\text{wrap} = 2\pi/\Delta k$: the discrete sum is the true field plus
its images repeated every $r_\text{wrap}$ [1, §4.5.3]. `hankel_transform`
is "This version uses the trapezoidal rule directly to do a DFT, rather
than an FFT" of `fieldsco.m:5`, with the denominator $\sqrt{2\pi r}$ for a
point source and $\sqrt{2\pi}$ for a line source or a scaled point source,
and the branches of `fieldsco.m` other than its exact-Bessel `'H'`
(`fieldsco.m:139-144`). The window $[\omega/c_\text{high},
\omega/c_\text{low}]$ decides the physics carried: its low end holds "the
continuous portion of the spectrum that corresponds to steep propagation
angles" [1, §9.2.6.2], which matters within typically 5-10 water depths
[1, §4.9.1]; its high end the evanescent components, the highest
significant $k_r$ being $\omega$ over the slowest wave speed [1, ch. 4,
Appendix 1, "Wavenumber Integration", step 1; §4.5.2]. `wavenumber_taper`
mirrors `fieldsco.m:taper`, symmetric Hanning roll-offs at the spectrum
edges, its `c_low` / `c_high` being `fieldsco.m`'s `cmin` / `cmax`.

A snapshot record is the source pulse convolved with the medium response,
so $\mathrm{DFT}(G)/\mathrm{DFT}(s) = h(\omega_0)$ [1, eq. (8.1)], both
rectangular full DFTs. Without the pulse the component is the steady-tone
amplitude $2X_k/\sum_n w_n$ under a Hann window, $X_k = \sum_n w_n G_n
e^{-2\pi i f t_n}$: a real tone $A\cos(2\pi f t + \phi)$ returns
$A e^{i\phi}$.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.

## Gotchas

- **Aliasing reads as physics.** Folded energy cannot be told from real
  energy once it lands, and it makes the field too loud. `fits` is
  necessary, not sufficient: refine `delta_k` until the field stops
  moving. A range past `10/dk` is refused, as `fieldsco.m:109-111`
  refuses it; `spectrum='positive'` is the recommended branch.
- **Lowering `c_high` discards the steep angles**, and below the seabed
  speed the trapped modes nearest cutoff; raising `c_low` discards the
  evanescent field, significant when source and receiver share a depth,
  and past the slowest water speed the near-horizontal paths.
- **A snapshot is read at the frequency, not the nearest bin.** Taking the
  same bin on both sides of a deconvolution leaves the leakage on a
  multipath channel (+0.06 dB / +6° at half a bin). A taper would null
  the transient pulse in the first samples, so the transfer function uses
  none. SPARC writes `Green(Itout, irz, ik)` (`sparc.f90:283-289`),
  complex-typed (`sparc.f90:42`) but the response to a real pulse, so the
  factor 2 applies.
- **`sound_speed_z` is required**: every $\alpha_m$ scales as $1/c$, so a
  1480 m/s column read at 1500 m/s is 1.3 % under-attenuated.
  `env.ssp.sound_speed_at(depths)` gives it on the tabulation. A mode the
  perturbation cannot answer is NaN rather than undamped.
- **Kraken's prefactor is the negative.** `field.exe`'s
  `i*sqrt(2*pi)*exp(i*pi/4)` (`EvaluateMod.f90:34`) is the negative of this
  sum's and lacks `1/rho_s`; the Kraken reader removes both, so a Kraken
  pressure equals this sum at `source_density=rho(z_s)`. `r <= 0` is NaN,
  not a number a few dB from the 1 m answer.
- **An evanescent mode has no grazing angle**: NaN, where clipping to 1
  would stack those modes on broadside and under a patterned source's
  notch.
- **Shapes are never extrapolated.** Outside the tabulation `np.interp`
  would hold the end value, neither the shape nor the half-space tail;
  `mode_shapes_at` refuses or returns NaN. `Modes.shapes_at`,
  `Modes.excitation` and `Modes.modal_pressure_field` read through it.
- **A depth on an interface belongs to the upper medium** in
  `medium_density_at`, the $\rho(z_s)$ of eq. (5.14).
- **SCOOTER stores phase speeds**, recomputing $k$ per frequency
  (`scooter.f90:127`): `wavenumbers_from_phase_speeds` needs the frequency.

```{api-page}
```
