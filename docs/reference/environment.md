# Environment

An `Environment` is the ocean every engine runs in: the seafloor, the sound
speed, the seabed and the sea surface, built from plain numbers or from the
carriers on this page.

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
```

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

## Gotchas

- **The default seabed is a benchmark's, not a material.** 1600 m/s,
  1.5 g/cm³ and 0.5 dB/λ is the seabed of Jensen's 1984 downslope wedge
  (Etter §5.3.3.2), whose density *ratio* 1.5 is stored as an absolute
  1.5 g/cm³; it matches no preset. A preset name (`bottom='sand'`) is
  elastic; `env.without_shear()`, or `from_preset(name, elastic=False)` at
  load time, gives its fluid twin.
- **Seabed densities are absolute, the water is 1.027 g/cm³.** The decks that
  carry a water density write it (the Acoustics Toolbox and Bellhop SSP rows,
  the OASES water layers); RAM and BOUNCE, which fix the water at 1, receive
  each seabed density divided by it. The impedance contrast is then 2.7 %
  below a textbook's $\rho_b/1$, a few tenths of a dB per bottom bounce:
  pass `water_density=1.0` to reproduce such a benchmark.
- **A profile that stops above the seafloor is held constant below.** Water
  under a cast speeds up by about 0.0163 m/s per m from pressure alone
  (Mackenzie 1981), so a deep hold is slow at the seafloor; extend the cast
  with `uacpy.data.extend_ssp_below_data` or build it from T/S down to the
  seafloor (`SoundSpeedProfile.from_temperature_salinity`).
- **`kind` changes nothing.** It labels the data; how samples connect is the
  engine's `interp_ssp=`. A profile may start above 0 m when it also runs
  below it: its first depth is the top boundary, as in an Acoustics Toolbox
  deck.
- **Two kinds of "range-dependent".** `is_range_dependent` counts nodes on
  the ssp, bottom and surface (equal nodes count) and asks whether the
  bathymetry's depths differ. The altimetry is never counted: the engines
  that read it (Bellhop's `.ati`, RAM's `ramsurf`) take it as boundary
  geometry, not as segmented profiles.
- **`collapse_range('mean')` is a node mean.** Every node weighs the same
  whatever its spacing, so a profile sampled densely on a shelf leans to the
  shelf; `np.trapezoid(depths, ranges) / span` is the range average.
- **`generate_sea_surface` is positive up; an `.ati` file is positive down.**
  Pass the carrier (`Altimetry.from_sea_state`, `env.altimetry`) to
  `uacpy.io.write_ati_file`, which negates it: the raw array given to the
  writer comes out mirrored, every crest a trough. A coarser grid than the
  default realizes less than the wind's wave height, and says so.
- **T/S profiles use TEOS-10 unless asked.** `from_temperature_salinity`
  takes the fetchers' default equation; `formula='mackenzie'` sits about
  0.2 m/s from it at 4 km. The other equations are stated in pressure,
  converted at latitude 45° unless one is given.
- **The NetCDF file** holds one group per carrier and the rest as JSON in the
  root's `uacpy_fields`; the `bottom` and `surface` groups also hold their
  tables for any reader, not read back. The site and date are written as
  ACDD 1.3 attributes (`geospatial_lat_min`…, `time_coverage_start`), with
  `'ACDD-1.3'` appended to any `Conventions` given.

```{api-page}
```
