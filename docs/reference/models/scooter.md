# Scooter

Scooter integrates over horizontal wavenumber: the reference answer in a
range-independent ocean, layered and elastic seabeds included.

<!-- figure-script: scooter.py -->
## Example

The shallow-water channel the Kraken and Bellhop pages draw, then the
depth-separated Green's function Scooter solved before the transform.

```python
import tempfile
from pathlib import Path
import numpy as np
import uacpy
from uacpy.io import read_grn_file
from uacpy.models import RunMode, Scooter

WIDE = (9.0, 4.2)

env = uacpy.Environment(
    name='Shallow-water channel',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1650.0, density=1.8, attenuation=0.6,
    ),
)
source = uacpy.Source(depths=25.0, frequencies=200.0)
receiver = uacpy.Receiver(
    depths=np.linspace(1.0, 99.0, 100),
    ranges=np.linspace(50.0, 5000.0, 250),
)

tl = Scooter().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Scooter — coherent transmission loss, 200 Hz')
```

![Scooter coherent TL](../../models/figures/scooter_tl.png)

A pinned `work_dir` keeps the `.grn`, whose path the field records:

```python
def run_with_greens_function(env, source, receiver, **knobs):
    with tempfile.TemporaryDirectory() as tmp:
        field = Scooter(work_dir=Path(tmp), **knobs).run(env, source, receiver)
        return field, read_grn_file(field.metadata['grn_file'])

_, grn = run_with_greens_function(env, source, receiver)
k = grn.wavenumbers()
```

![Scooter Green's function](../../models/figures/scooter_greens_function.png)

Each bright stripe of $|G(k, z)|$ marks a pole, its depth structure a mode
shape and its width the mode's decay; Kraken's eigenvalues, found by a root
search, land on the peaks. Below the seabed line the poles broaden into the
branch-cut continuum that a mode sum leaves out.

## Theory

In a stratified medium a Hankel transform in range separates the Helmholtz
equation into one depth problem per horizontal wavenumber $k_r$, the
depth-separated Green's function [1, eq. (5.32)]:

$$
\rho(z)\frac{d}{dz}\left[\frac{1}{\rho(z)}\frac{dg}{dz}\right]
+ \left[\frac{\omega^2}{c^2(z)} - k_r^2\right] g = -\frac{\delta(z - z_s)}{2\pi} .
$$

`scooter.exe` solves it with linear finite elements, each medium meshed on
its own, and uacpy transforms $g(k_r, z)$ back to range in Python with the
fast-field form of the inverse transform [1, §4.5.1, eq. (4.96)]:

$$
g(r, z) \simeq \sqrt{\frac{1}{2\pi r}}\; e^{-i\pi/4}
\int_0^\infty g(k_r, z)\,\sqrt{k_r}\, e^{i k_r r}\, dk_r ,
$$

which drops the incoming-wave Hankel term and takes the outgoing one's
large-argument form: accurate except within a few wavelengths of the source
and at very steep angles. Every other error is a discretisation one, which a
knob converges: `n_mesh` (depth mesh), `c_low` / `c_high` / `taper` (the
wavenumber window), `rmax_factor` (the wavenumber spacing). The separation
needs depth-only coefficients, so range dependence is collapsed. A line
source is scaled per frequency to unit amplitude at 1 m by its own
$\sqrt{k_0}$, $k_0 = 2\pi f / c(z_s)$ [1, §5.2.2].

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **`RMax` comes from the receiver grid.** `RMax = receiver.range_max ×
  rmax_factor` sets the spacing, $\Delta k \approx \pi/(2\,\mathrm{RMax})$
  (`Nk = INT(2000·RMax_km·(kMax−kMin)/π)`, `scooter.f90:69`), and the
  sampled integral is periodic in range with period $4\,\mathrm{RMax}$. Too
  small a factor folds a source image back from the far edge; receivers
  far past the ranges of interest cost wavenumbers for nothing.
- **Converge `rmax_factor` over a seabed slower in shear than the water.**
  On the `chalk` preset (30 m, 30 Hz), TL at 2 km read 87.5, 95.1, 98.4,
  99.9 and 100.6 dB for factors 1, 2, 4, 8 and 16, where OAST gives
  101.5 dB: the default is 5 dB short there.
- **Cost scales as frequency × range**, the opposite of Bellhop. A band
  solves the integral per frequency; `run_settings(...).engine` states
  `n_wavenumbers` and `peak_memory_bytes` before any launch. The memory
  check compares the peak (about twice the Green's-function cube, plus the
  transform's `outer(k, r)`) with the host's free memory.
- **`n_mesh` below 100 does nothing.** The binary meshes each medium on
  `MAX(INT(f/freq0·NG), 100)` points (`scooter.f90:106-111`) while the
  `.prt` echoes the count asked for: a convergence study over 20-100 reads
  converged on identical answers. Step by factors above 100. Near an
  elastic seabed the automatic mesh can be off (0.86 dB 1 m above it on the
  Jensen et al. §4.10.1 guide, 0.05 dB at 400 points).
- **A finite `c_high` is a square cut that rings near a boundary.** Pinned
  just above the seabed speed it keeps every trapped mode, right far from
  the boundaries; within a few wavelengths of one the near-bed field
  oscillates with a period the cut sets. The unbounded default has no
  edge, since the $\sqrt{k}$ kernel vanishes at $k = 0$.
- **`c_low` and Scholte waves.** The default floor sits 10 % under the
  slowest wave, a Scholte wave included (`scooter.f90:258`), so an elastic
  seabed costs wavenumbers (15× a water-only window on elastic sand). A
  pinned floor is safe up to the larger of the slowest speeds at the
  sources and at the receivers [1, §2.5.2]; keep a margin under it.
- **A floor above the Scholte wave matters near the bed.** On elastic sand
  a water-only window moved TL 0.004 dB for a source 75 m above the seabed,
  up to 2.4 dB 1 m above it. On the limestone preset at 30 Hz,
  `c_low=1275` read 33 / 21 dB above OAST at 1 / 2 km.
- **`taper` smooths an edge; it cannot recover spectrum.** It helps when it
  spans several periods of $e^{ik_r r}$, $\texttt{taper}\,(k_{max}-k_{min})\,
  r_{max} \gg 2\pi$; far above that it attenuates real spectrum.
- **The stabilising attenuation is load-bearing.** The contour offset
  $\Delta k$ (`scooter.f90:129`) is the wrap-around cure of [1, §4.5.5].
  Without it a 100 m Pekeris guide read 1.4 dB from Kraken (7.7 dB without
  seabed loss), against 0.06 dB with it.
- A sea-surface roughness is read only under a pressure-release surface
  (`scooter.f90:309`); a seabed roughness is read nowhere.

```{api-page}
```
