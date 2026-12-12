# Attenuation and bubbles

The absorption formulas on plain arrays, the conversions between attenuation
units, and the acoustics of bubbles: resonance, bubbly-water speed and the
surface-bubble loss. The laws an environment takes are on
[Volume absorption](../absorption.md).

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
f_h = \frac{1}{2\pi a}\sqrt{\frac{3\gamma\,p_A}{\rho_w}}, \qquad
p_A = p_{A0} + \rho_w\, g\, z ,
$$

$\rho_w$ the water density, valid while $ka \lesssim 1$. Well below resonance, bubbly water of void
fraction $U$ takes the volume-averaged density and compressibility, Wood's
equation [2, §8.3.3, eq. (8.3.39)]:

$$
\rho_A = U\rho_b + (1 - U)\rho_w, \qquad
\frac{1}{E_A} = \frac{U}{E_b} + \frac{1 - U}{E_w}, \qquad
c = \sqrt{E_A/\rho_A} ,
$$

with the gas modulus $E_b = \rho_w c_{\text{gas}}^2 / (\rho_w/\rho_b)$ here.
The surface-bubble loss is the APL-UW (1994) model [3], applicable from
10 to 100 kHz [4]:
$\mathrm{SBL} = 1.26\times10^{-3}\,v^{1.57} f^{0.85}/\sin\theta$ dB for a
wind $v \ge 6$ m/s ($f$ in kHz), and its value at 6 m/s times
$e^{1.2(v - 6)}$ below, returned as the
amplitude factor $10^{-\mathrm{SBL}/20}$. `ph_to_nbs` adds
$-\log_{10} f_H$, $f_H = 1.2948 - 0.002036\,T_K
+ (0.0004607 - 1.475\times10^{-6}\,T_K)\,S^2$ (Takahashi et al. 1982,
GEOSECS vol. 3, p. 80; stated for S of 20-40). The units convert through
the nepers/m attenuation $a$ of $e^{-ax}$: dB/m is $a \cdot 20/\ln 10$,
$Q$ is $a = \omega/(2cQ)$ and the loss tangent $L$ is $a = L\,\omega/c$,
as the Acoustics Toolbox converts them.

## API

```{api-page}
```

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

## Pitfalls

- **Thorp holds where it was measured**: 4 °C, 35 ppt, pH 8.0 and about
  1000 m. Use Francois-Garrison away from those waters.
- **The surface-bubble loss has no ceiling.** The model carries an upper
  limit of 15 dB [4]; uacpy does not impose it, and `grazing_deg=0` returns
  the multiplier 0.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., §1.5.2.

[2] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
§8.2.4 and §8.3.3.

[3] X. Lurton, *An Introduction to Underwater Acoustics*, §2.3.4.

[4] M. A. Ainslie, *Principles of Sonar Performance Modelling*, 2010,
§8.1.1.2.2.
