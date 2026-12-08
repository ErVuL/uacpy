# Scattering, reverberation and targets

The terms of an active sonar's echo and of the reverberation it competes
with: boundary and volume scattering strengths, reverberation level against
range, and the target strength of simple rigid shapes.

## Example

A 30 kHz sonar 50 m above a sandy-silt seabed: the bottom backscatter of
the APL-UW model and of Lambert's law, then the echo of a 1 m sphere
against the bottom reverberation.

```python
import numpy as np
from uacpy.sonar import (BottomParameters, apl_uw_bottom_backscatter,
                         boundary_reverberation, echo_level, lambert_bottom,
                         ts_sphere)

x = np.array([200.0, 500.0, 1000.0])          # horizontal range, m
r = np.hypot(x, 50.0)                         # slant range, m
grazing = np.degrees(np.arctan2(50.0, x))
seabed = BottomParameters.from_sediment('sandy silt')
s_apl = apl_uw_bottom_backscatter(grazing, 30e3, seabed)
print('S_b APL-UW ', s_apl.round(1), 'dB')
print('S_b Lambert', lambert_bottom(grazing).round(1), 'dB')

rl = boundary_reverberation(r, 210.0, s_apl, pulse_length=0.01,
                            horizontal_beamwidth=0.1)
el = echo_level(210.0, 20 * np.log10(r), ts_sphere(1.0))
print('echo - reverberation', (el - rl).round(1), 'dB')
```

## Theory

A randomly rough interface of RMS height $\sigma$ lowers the coherent
reflection by its Rayleigh roughness parameter [1, §1.7, eq. (1.79)]:

$$
\mathcal R'(\theta) = \mathcal R(\theta)\,e^{-0.5\,\Gamma^2},
\qquad \Gamma = 2k\sigma\sin\theta ,
$$

$\theta$ the grazing angle, "if the roughness is small with respect to the
acoustic wavelength". Lambert's law gives the bottom backscattering
strength $S_B = 10\log_{10}\mu + 10\log_{10}\sin^2\theta$; energy
conservation caps $\mu$ at $1/\pi$, $S_B = -5 + 10\log\sin^2\theta$ [1,
§1.7.2, eq. (1.85)]. Chapman and Harris fit the surface's [1, §1.7.1,
eq. (1.83)]:

$$
S_S = 3.3\,\beta\log\frac{\theta}{30} - 42.4\log\beta + 2.6,
\qquad \beta = 107\,(w f^{1/3})^{-0.58} ,
$$

$w$ in m/s; `chapman_harris_surface` writes it with the original 158 and
the wind in knots, the same curve. A boundary cell at slant range $r$ of
area $A = \Phi r\,c\tau/2$ reverberates at [2, §3.5.3, eq. (3.237)]

$$
\text{RL} = \text{SL} - 2\,\text{PL} + S_a + 10\log_{10}A ,
$$

and a volume cell $\Psi r^2\,c\tau/2$ with $S_v$ [2, eqs. (3.235)-(3.236)].
In the geometric regime a smooth convex body of principal radii $a_1, a_2$
has $\sigma = a_1a_2/4$ and a rigid cylinder $\frac{aL^2}{2\lambda}
\left[\frac{\sin\beta}{\beta}\right]^2\cos^2\theta$ [2, §3.4.3.2, eqs.
(3.217), (3.221)], after Urick's Table 9.1, which also gives the plate's
$(A/\lambda)^2$. The APL-UW models follow the *APL-UW High-Frequency Ocean
Environmental Acoustic Models Handbook*, TR 9407 (1994): the surface's
§II.B (eqs. 1-16), the bottom's loss §IV.B (eqs. 29-33) and backscatter
§IV.C (eqs. 34-66).

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*, 2019.

## Gotchas

- **Two Rayleigh-parameter conventions.** Jensen et al. and Brekhovskikh &
  Lysanov (§9.1) take $P$ as the RMS phase itself, as here; Abraham's $g_r$
  (§3.2.7.6, eq. 3.140) is its square, and his footnote 8 notes the square
  root is also called the Rayleigh parameter. Brekhovskikh & Lysanov also
  write $2k\sigma\cos\theta_0$ against incidence, the same number. Their
  measured coherence parameter, the coherent intensity over the total,
  follows $\exp(-P^2)$ "rather well", near zero for $P \gg 1$ (§1.6, Fig.
  1.25). Check $P$ before trusting `OASS` or `OASSP`: their rough
  interface is that perturbation. In a waveguide the energy that survives
  is shallow-grazing, so a `perturbative_grazing_limit` of a few tens of
  degrees still covers the long-range multipath.
- **Lambert's law is for shallow angles.** It "appears to provide a good
  approximation to the observed data for many deep-water bottoms at grazing
  angles below about 45°" (Etter, *Underwater Acoustic Modeling and
  Simulation*, §9.3.3, after Urick). The default $-27$ dB is Mackenzie's:
  "The term 10 log10 mu was found to be constant at -27 dB for both
  frequencies" (530 and 1030 Hz, deep water; Etter eq. 9.6); for
  unconsolidated sediments the spread is $-25$ to $-35$ dB with $-29$ dB
  "a popular first guess" [1, §1.7.2].
- **Chapman-Harris has three envelopes.** Fitted over 400-6400 Hz and winds
  to 15 m/s [1, §1.7.1]; it "performs well for grazing angles below 40-50°,
  but fails to account for the high-angle roughness effects" (ibid., the
  angle the warning uses); Chapman & Scott (1964) "validated these results
  over the frequency range 0.1 kHz to 6.4 kHz for grazing angle below 80°"
  (Etter, §9.3.1), wider data, not a wider accuracy bound. Outside them the
  fit stays smooth and plausible: 10 kn and 10° run from -76.50 dB at
  100 Hz to -28.76 dB at 200 kHz with nothing to mark the extrapolation.
- **APL-UW accuracy.** Surface (II.B.5.b): about ±4 dB for winds above
  8 m/s, ±5 dB below, where breaking is uncertain; the report advises a
  ±1 m/s spread about the measured wind, and bubble scattering saturates
  above about 8 m/s (eq. 7). Bottom backscatter (IV.C.3): about 3 dB for
  well-characterised sand and silt above 5°, 5-10 dB when poorly
  characterised, about 10 dB for rock and gravel above 15°; soft bottoms
  ($M_z > 3$) are most sensitive to `volume_parameter`, best fitted to
  backscatter data, harder ones to `spectral_exponent` and
  `spectral_strength`. Bottom loss (IV.B.2): data at 20-30 kHz and 5-30°,
  errors about the loss itself on soft bottoms and 1-2 dB on hard sand;
  roughness is neglected. Its value is the package's fluid reflection loss
  in the handbook's ratios (`bottom_loss_curve`).
- **The Kirchhoff term is the integral, not eq. 37.** TR 9407 (p. IV-27)
  says the Kirchhoff approximation "yields an integral for the
  backscattering cross section … which must be integrated numerically or
  otherwise approximated"; eq. 37 is exact only at $\gamma = 3$. The
  integral (Jackson, Winebrenner & Ishimaru 1986) is evaluated, with the
  report's $C_h^2$, $q_c$, $|R(90°)|^2$ and 40° limit: at
  $\gamma = 3.25$, every Table 3 cell's, it lies 3.6 dB above eq. 37 near
  vertical, the level Table 3 prints. The tables used 1528 m/s water
  (`TABLE_WATER_SOUND_SPEED`), not the 1500 m/s default.
- **Choosing `BottomParameters`.** Table 2 "does not constitute the APL-UW
  bottom interaction model": per name, $\sigma_2$ and $w_2$ spread by an
  order of magnitude. Inputs outside IV.A.8's limits are "extremes
  suggested by a combination of numerical and physical considerations"
  that "may yield suspect results". `from_geoacoustics` builds `delta`
  without the report's $c_1$, so it sits 1528/1500 - 1 = 1.87 % below
  `from_grain_size` on the same seabed. `from_bottom`'s two routes differ
  where the seabed's geoacoustics are not the handbook's relations: the
  `'silt'` preset ($\nu$ = 1.050, $\rho$ = 1.70) gives 2.1 dB of loss at
  10° where its grain size by eqs. 2-3 ($\nu$ = 0.989, $\rho$ = 1.149)
  gives 19.3 dB. The handbook's relations are "ad hoc relations" fitted to
  acoustic data, lower than geoacoustic regressions on fine sediments
  (Jackson & Richardson, *High-Frequency Seafloor Acoustics*, §11.2.1), so
  `method='grain-size'` reproduces the handbook's curves.
- **Reverberation takes slant range** and one grazing angle per cell [2,
  §3.5.3]. A horizontal range $x$ gives a cell low by $-10\log\cos\theta$
  (0.29 dB at 20.6°, 1.5 dB at 45°): pass $\sqrt{x^2 + h^2}$. A waveguide
  is ignored [2, §3.5.4]: under Lambert's rule echo and reverberation both
  decay as $30\log r$ far out (Zhou and Harrison), so their ratio becomes
  constant; `tl_dB` carries a modelled loss, not the angle. The cell
  formula is low by $10\log(1 + D/2r)$ (boundary) for a cell of extent
  $D = c\tau/2$: 0.21 dB at $D = r/10$, 1.76 dB at $D = r$ (volume
  3.68 dB), where the warning starts. `pulse_length` is the transmit
  duration [2, eqs. 2.62-2.63, 3.238]: a threshold crediting the
  matched-filter gain $10\log(T_pW)$ [2, eq. 2.65] must not credit it again
  for a compressed pulse length (about $1/W$). Components add
  incoherently: `sum_levels_dB(RL_bottom, RL_surface, RL_volume)`.
- **Target strength is geometric only.** The sphere family is "reasonably
  accurate when ka > 10" [2, §3.4], the cylinder needs $ka \gg 1$ and the
  plate both sides above a wavelength; the far field is $r > L^2/\lambda$
  (cylinder), $r > A/\lambda$ (plate). Below the regime the formula bounds
  nothing: the rigid sphere's form function oscillates about it (1.07 at
  $ka = 3.6$, 0.63 at 1.8; Medwin & Clay, *Fundamentals of Acoustical
  Oceanography*, Table 7.1) and a pressure-release sphere rises above it
  [2, §3.4.3.3, Fig. 3.22]. The cylinder and plate patterns hold near
  broadside: they null end-on, where real end caps still reflect [2, Fig.
  3.24]; the cylinder's main lobe spans about $\lambda/L$ null to null.

```{api-page}
```
