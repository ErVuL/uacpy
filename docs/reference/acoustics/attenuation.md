# Attenuation and bubbles

The absorption formulas on plain arrays, the conversions between attenuation
units, and the acoustics of bubbles: resonance, bubbly-water speed and the
surface-bubble loss. The laws an environment takes are on
[Volume absorption](../absorption.md).

## Example

Thorp against Francois-Garrison in cold deep water, an attenuation in
dB/wavelength, and a 100 µm bubble going down.

```python
import numpy as np
from uacpy.acoustics import (absorption_francois_garrison, absorption_thorp,
                             bubble_resonance, bubble_sound_speed,
                             convert_attenuation_units)

f = np.array([100.0, 1000.0, 10000.0])
print(np.round(absorption_thorp(f), 4), 'dB/km (Thorp)')
print(np.round(absorption_francois_garrison(f, 4.0, 35.0, 8.0, depth=3000.0),
               4), 'dB/km (Francois-Garrison)')
print(np.round(convert_attenuation_units(0.5, f, 'dB/wavelength', 'dB/km'),
               1))

print([round(float(bubble_resonance(100e-6, depth=d))) for d in (0.0, 10.0, 100.0)],
      'Hz')
print(round(float(bubble_sound_speed(1e-5)), 1), 'm/s at a void fraction 1e-5')
```

## Theory

Thorp's expression, with $f$ in kHz [1, eq. (1.47)]:

$$
\alpha \simeq 3.3\times10^{-3} + \frac{0.11\,f^2}{1 + f^2}
+ \frac{44\,f^2}{4100 + f^2} + 3.0\times10^{-4}\,f^2 \quad \text{dB/km} .
$$

The Francois-Garrison and biological-layer formulas are written out on
[Volume absorption](../absorption.md). A small gas bubble of radius $a$
resonates at [2, eq. (8.2.13)]

$$
f_h = \frac{1}{2\pi a}\sqrt{\frac{3\gamma\,p_A}{\rho_A}}, \qquad
p_A = p_{A0} + \rho_A\, g\, z ,
$$

valid while $ka \lesssim 1$. Well below resonance, bubbly water of void
fraction $U$ takes the volume-averaged density and compressibility, Wood's
equation [2, §8.3.3, eq. (8.3.39)]:

$$
\rho_A = U\rho_b + (1 - U)\rho_w, \qquad
\frac{1}{E_A} = \frac{U}{E_b} + \frac{1 - U}{E_w}, \qquad
c = \sqrt{E_A/\rho_A} ,
$$

with the gas modulus $E_b = \rho_w c_{\text{gas}}^2 / (\rho_w/\rho_b)$ here.
The surface-bubble loss is APL-UW TR 9407 §II.C.4, eqs. 28a/28b:
$\mathrm{SBL} = 1.26\times10^{-3}\,U^{1.57} f^{0.85}/\sin\theta$ dB for a
wind $U \ge 6$ m/s ($f$ in kHz), times $e^{1.2(U - 6)}$ below, returned as the
amplitude factor $10^{-\mathrm{SBL}/20}$. `ph_to_nbs` adds
$-\log_{10} f_H$, $f_H = 1.2948 - 0.002036\,T_K
+ (0.0004607 - 1.475\times10^{-6}\,T_K)\,S^2$ (Takahashi et al. 1982,
GEOSECS vol. 3, p. 80; stated for S of 20-40). The units convert through
the nepers/m attenuation $a$ of $e^{-ax}$: dB/m is $a \cdot 20/\ln 10$,
$Q$ is $a = \omega/(2cQ)$ and the loss tangent $L$ is $a = L\,\omega/c$
(`AttenMod.f90:57-80`).

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., §1.5.2.
[2] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
§8.2.4 and §8.3.3.

## Gotchas

- **Thorp holds where it was measured.** JKPS states, right after the
  equation: "The above expression applies for a temperature of 4 deg C, a
  salinity of 35 ppt, a pH of 8.0, and a depth of about 1000 m, where most
  of the measurements on which it is based were made." [1, §1.5.2]
  Nothing checks it, and JKPS goes on: "the low-frequency (< 1 kHz)
  attenuation in the North Pacific (pH = 7.7) is only about half that in
  the North Atlantic (pH = 8.0)", and "high-frequency (> 1 kHz)
  attenuation in, e.g., the Baltic (S = 8 ppt) is less than half that in
  open oceans". Use Francois-Garrison away from those waters (JKPS cites
  5 % for it; AT provides it as `CASE ( 'F' )`).
- **Below about 50 Hz the two laws part.** Thorp's 3.3e-3 dB/km constant
  term is region I, which "is still not completely understood but it is
  conjectured that it is related to … leakage out of the deep sound
  channel" (JKPS §1.5.2); at 10 Hz it gives 3.3e-3 dB/km against
  Francois-Garrison's 1.2e-5 at 4 °C, 35 ppt, pH 8.0, 3000 m.
- **The array formulas check nothing.** `absorption_francois_garrison`
  returns NaN for a negative salinity or a temperature at or below
  −273 °C, and the extrapolated number outside its envelope;
  `FrancoisGarrison` refuses the first and warns on the second.
  `AttenMod.f90` checks neither. Francois & Garrison (1982, Part II)
  compile it "to predict absorption in natural seawater in the frequency
  range of 200 Hz to 1 MHz and to depths of 5000 m" (§IV) and tabulate it
  (Table IV) for −1.8 to 30 °C; its salinity terms rest on data at
  30-41 ‰ and the seawater pH range is 7.7-8.3.
- **`ph_to_nbs` takes a total-scale pH as seawater-scale**, about 0.01
  high (the fluoride term), well inside the formula's 5 %. The `fH`
  conversion is chosen over Marion's Pitzer-model offset because the
  1970s atlas data were electrode readings against NBS buffers.
- **Wood's speed is the low-frequency limit.** Near and above the bubbles'
  resonance the mixture is dispersive. The defaults describe one fixed gas,
  its modulus 16 % below surface air's 1.4 × 101325 Pa: 1372.4 m/s at a
  void fraction of 1e-5 where surface air gives 1391.0 m/s, 331.8 against
  360.9 m/s at 1e-3. At depth, set `gas_sound_speed` and
  `gas_density_ratio` from $E_b = \gamma p_A$ and the gas density there.
- **The surface-bubble loss has no ceiling.** The handbook fits 20-40 kHz
  data within ±3 dB, gives 30 dB as a nominal ceiling never observed and
  recommends 15 dB in practice; none is imposed, and `grazing_deg=0`
  returns the multiplier 0.
- `convert_attenuation_units` does not convert the Acoustics Toolbox's
  `'m'` (a frequency power law) and `'F'` (dB/(m·kHz)) units: pass them to
  the toolbox directly.

```{api-page}
```
