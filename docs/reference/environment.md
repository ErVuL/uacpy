# Environment

An `Environment` is the ocean every engine runs in: the seafloor, the sound
speed, the seabed and the sea surface, built from plain numbers or from the
carriers on this page.

## Theory

`SoundSpeedProfile.from_munk` samples the Munk profile [1]:

$$
c(z) = 1500\left[1 + \epsilon\left(\tilde z - 1 + e^{-\tilde z}\right)\right],
\qquad \tilde z = \frac{2(z - 1300)}{1300}, \qquad \epsilon = 0.00737 ,
$$

in m/s with $z$ in m: $\tilde z - 1 + e^{-\tilde z}$ is zero at $\tilde z = 0$
and positive elsewhere, so 1500 m/s is the channel minimum, on the axis.

`generate_sea_surface` draws random phases under the Pierson-Moskowitz
spectrum of a fully developed sea [2, 3]:

$$
\Phi(\Omega, W) = \alpha g^2 \Omega^{-5}
\exp\!\left[-\beta\left(\Omega_0/\Omega\right)^4\right],
\qquad \Omega_0 = g/W ,
$$

with $\alpha = 8.1\times10^{-3}$, $\beta = 0.74$ and $W$ the wind speed in m/s
19.5 m above the sea. Its rms height is $\sqrt{\alpha/(4\beta)}\,W^2/g \approx
0.0053\,W^2$ [3], so the significant wave height, four times it, is
$H_s \approx 0.0213\,W^2$: 0.6 m at 10 kn, 2.3 m at 20 kn, 5.1 m at 30 kn,
9.0 m at 40 kn, and 2.1 m at the default 10 m/s. The default grid puts 8
samples on the nominal peak wavelength $2\pi W^2/g$.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011, §5.6; after
W. H. Munk, "Sound channel in an exponentially stratified ocean, with
application to SOFAR", *J. Acoust. Soc. Am.* 55(2), 220-226, 1974.

[2] W. J. Pierson and L. Moskowitz, "A proposed spectral form for fully
developed wind seas based on the similarity theory of S. A. Kitaigorodskii",
*J. Geophys. Res.* 69(24), 5181-5190, 1964.

[3] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
Academic Press, 1998, §13.1.1, eqs. (13.1.11) and (13.1.12).

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

A shelf that deepens from 100 m to 200 m over 10 km, a measured profile and a
sandy seabed.

```python
import uacpy

env = uacpy.Environment(
    bathymetry=[(0.0, 100.0), (10000.0, 200.0)],
    ssp=[(0.0, 1520.0), (50.0, 1500.0), (200.0, 1495.0)],
    bottom='sand',
)
print(env)
print(env.depth, env.range_max, env.is_range_dependent)
print(env.ssp.sound_speed_at([25.0]).tolist())
env.plot()
```

![The shelf: the seafloor sloping from 100 m to 200 m, the sound speed in the water, the sand seabed](figures/environment_shelf.png)

## Pitfalls

- **The default seabed is a benchmark's, not a material.** 1600 m/s,
  1.5 g/cm³ and 0.5 dB/λ is the fluid seabed of Jensen's 1984 downslope
  wedge (Etter §5.3.3.2), whose density *ratio* 1.5 is stored as an
  absolute 1.5 g/cm³. It matches no preset.
- **Seabed densities are absolute; the water is 1.027 g/cm³.** A textbook's
  density is a ratio to water of density 1, so the contrast here is 2.6 %
  lower: pass `water_density=1.0` to reproduce such a benchmark.
- **A profile that stops above the seafloor is held constant below.** Under
  a cast, pressure alone raises the sound speed by about 0.0163 m/s per
  metre (Mackenzie 1981), so a deep hold is slow at the seafloor. Extend
  the cast with `uacpy.data.extend_ssp_below_data`, or build the profile
  from T/S down to the seafloor
  (`SoundSpeedProfile.from_temperature_salinity`).
