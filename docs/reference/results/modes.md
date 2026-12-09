# Modes

A mode set holds a waveguide's horizontal wavenumbers and depth shapes:
this page covers it, what it computes, and the records it returns.

## Example

The modes of a Pekeris guide, attenuated by 1 dB/km in the water, then
summed to a field.

```python
import numpy as np
import uacpy
from uacpy.analytic import pekeris_modes

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                    attenuation=0.0))
modes = pekeris_modes(env, 100.0, depths=np.linspace(0.0, 100.0, 201))
print(modes.n_modes, 'modes, phase speeds', modes.phase_speeds.round())

lossy = modes.with_attenuation(1e-3, sound_speed_z=1500.0, bottom=env.bottom,
                               seafloor_depth=100.0)
print('alpha_m, dB/km:', (-lossy.k.imag * 20 * np.log10(np.e) * 1e3).round(3))

field = lossy.modal_pressure_field(source_depth=25.0, receiver_depths=[50.0],
                                   ranges=np.linspace(1000.0, 10000.0, 10))
print(field.dB.round(1))
```

## Theory

`modal_pressure_field` is the far-field sum of the
[Kraken page](../models/kraken.md), conjugated to the travelling-wave
form; `form='hankel'` keeps the exact Hankel function, eq. 5.13 of [1,
§5.2.1] times $4\pi$ and conjugated,

$$
p(r, z) = -\frac{i\pi}{\rho(z_s)} \sum_m \Psi_m(z_s)\,\Psi_m(z)\,
H_0^{(2)}(k_m r) ,
$$

which holds near the source, where the large-argument form [1, eq. 2.39]
needs $k_m r \gg 1$.

`with_attenuation` is the first-order perturbation of [1, §5.9.1],
eq. 5.176 with the normalisation of eq. 5.169 written out, both integrals
run to $\infty$ as the text after eq. 5.176 extends them into the bottom:

$$
\alpha_m = \frac{\omega}{k_{rm}}\,
\frac{\int_0^\infty \alpha(z)\,\Psi_m^2 / (c\,\rho)\,dz}
     {\int_0^\infty \Psi_m^2/\rho\,dz} ,
$$

$\alpha(z)$ in nepers per metre. The tabulated shape stops at the seabed,
so a trapped mode's tail adds $\Psi_m(D)^2/(2\gamma_m\rho_b)$ to the
normalisation, beside the seabed-loss term. A mode's grazing angle against
a speed $c$ is $\theta_m = \arccos(c/v_m)$, $v_m = \omega/\mathrm{Re}\,k_m$,
the dictionary between modes and rays.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **`trapped` is the discrete spectrum**, evanescent in the bottom
  ($\mathrm{Re}\,k_r > \omega/c_b$); a False mode belongs to the
  continuous spectrum and radiates into the seabed [1, §2.4.5.1,
  Fig. 2.26].
- **`group_speeds` comes only from `krakenc`.** KRAKENC computes it in its
  perturbation pass (`krakenc.f90:819`, `VG = 1/Slow`); KRAKEN prints the
  column but never fills it, the assignment commented out at
  `kraken.f90:815-819`, so it is `None` there rather than zeros. The print
  file holds every `MAX(1, M/30)`-th mode (`kraken.f90:101`), so a set of
  more than 30 has NaN gaps: use `group_speeds_between`. Either way the
  caveat of `kraken.f90:772` applies, "group speeds will be wrong for leaky
  modes", and so to `dispersion`. Both speeds start at the seabed speed at a
  mode's cutoff and tend to the water speed; the group speed's minimum is
  the Airy phase, which arrives last [1, §2.4.5.2].
- **The modes exist only on `depths`**, KRAKEN's `zTab`
  (`Kraken/kraken.f90:573` builds it, `Kraken/kraken.f90:598` writes it);
  the `.mod` also records the density at the top of every medium it
  tabulates, the water first (`kraken.f90:595-596`), which `media` holds.
  Past the span, a
  set read from a `.mod` continues each mode into an acoustic half-space
  as $\phi\,e^{-\gamma (z - D)}$ below the interface `D` the file records
  (`metadata['bottom_halfspace']['depth']`) and the same way above the top
  one (`KrakenField/ReadModes.f90:275-279`), as OALIB `read_modes.m`
  computes it for `evalcm.m`: `halfspace_tails` holds `'k2'`
  ($(2\pi f/c_p)^2$, rad²/m², with the file's complex $c_p$), `'gamma'`
  ($\sqrt{k_m^2 - k_2}$, $\mathrm{Re} \ge 0$, from $\mathrm{Re}\,k$ for
  KRAKEN and the full $k$ for KRAKENC, `KrakenField/ReadModes.f90:79`,
  `KrakenField/ReadModes.f90:254-272`) and `'phi'` (the mode at the interface). Kraken's sets carry
  an empty dict when no half-space is acoustic.
- **Without a half-space, `with_attenuation` is an upper bound.** The
  normalisation stops at the seabed and no seabed-loss term is added; the
  omitted tail only lowers $\alpha_m$. On an analytic Pekeris guide (100 m,
  1500/1800 m/s, 1.0/1.8 g/cm³, lossless seabed, 50 Hz, uniform $\alpha$)
  the water-only figure is 0.7, 2.4, 5.1 and 17 % high for modes 1-4 (0.7,
  2.4, 5.2 and 18 % on Kraken's modes), the near-cutoff mode most, which
  dominates at long range. The half-space a Kraken `.mod` records returns
  the `bottom=env.bottom` result to rounding (0 to 0.8 dB/λ seabeds, kraken
  and krakenc, any volume law) when it lies under the water column and the
  tabulation reaches it.
- **Tabulate to the seafloor.** The bottom term reads $\Psi(D)$ at
  `depths[-1]`: a grid stopping 20 m short of a 100 m guide inflated it
  2-4x (measured). A depth-varying $\alpha$ needs a grid that resolves
  $\Psi^2$: off by 1-3 % at 51 depths and up to 104 % at 5 on a step
  $\alpha$ (measured), where a scalar $\alpha$ is right on any grid; the
  merged source/receiver vector is often 8-20 points.
- **`alpha_dB_per_m` need not be what the solver applied.** Build it with
  `absorption.table(modes.f0, modes.depths, units='dB/m').data[:, 0]`; a law
  the SSP rows carry is the solver's at each node, interpolated between
  them. A `ConstantAbsorption` table converts dB/λ at its own sound speed,
  the deck at each SSP row's (`AttenMod.f90:73`), ±3.3 % over 1450-1550
  m/s: pass a scalar computed at the deck's speed to match. `sound_speed_z`
  matters as much: a 1480 m/s column read at 1500 m/s is 1.3 % under.
- **`field.exe` never sees the perturbed `k`**: uacpy writes no `.mod`, and
  FIELD reads attenuation from the environment. For its TL, attach an
  `Absorption` to the `Environment` and run `Kraken`. On plain arrays the
  perturbation is `uacpy.acoustics.modal_attenuation`, the sum
  `uacpy.acoustics.modal_field`.
- **A `.mod` stores `k` as complex64**, which shows at the bottom of an
  interference null. On a 7-mode 100 Hz Pekeris guide (100 m, 1500/1800
  m/s, 1.0/1.8 g/cm³), 1-50 km, $z_s$ = 20 m, $z_r$ = 50 m, exact roots
  stored both ways differ by a median 6.9e-04 dB, 0.050 dB at the 99.9th
  percentile and 0.004 dB over the brightest half (8.5e-04, 0.065 and 0.004
  dB at $z_r$ = 35 m), stable across range steps of 0.49 to 0.024 m; no null
  moved by more than 0.25 m. The deepest null's depth does not converge
  (1.11 dB at a 0.49 m step, 1.25 dB at 0.245 and 0.122 m, 3.00 dB at
  0.024 m): its floor is worth about a dB and is not determined.
- **`excitation` is the mode filter** of Medwin & Clay §11.3.1 ("Arrays of
  sources and receivers in a waveguide: mode filters"), why Jensen et al.
  pose the vertical array as a "modal, rather than plane-wave beamformer":
  drive the elements with a mode's own shape and that mode dominates. It
  agrees with the free-field pattern only while that is symmetric in
  $\pm\theta$, a trapped mode being a standing wave; `excitation_pattern`
  folds $P(\theta) = f(\theta)A(\theta)$ (Butler & Sherman §7.1.1) to
  compare. FIELD applies the same shading (`C = C * REAL(S)`,
  `KrakenField/field.f90:211`) at 1500 m/s, so `sound_speed=1500.0`
  reproduces its angles for the modes faster than that, and NaN for the
  slower ones FIELD puts at 0°. Defaulting the reference speed would move
  every angle, up to 5.3° on a 1545 m/s environment, hence the refusal.

```{api-page}
```
