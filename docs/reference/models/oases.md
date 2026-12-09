# OASES

The OASES programs integrate over horizontal wavenumber in a stratified,
elastic medium: transmission loss, pulses, reflection coefficients, array
noise and rough-interface scattering from one kernel.

<!-- figure-script: oases.py -->
## Example

The noise covariance a 24-element vertical array measures over sand on
elastic granite, from OASN.

```python
import numpy as np
import uacpy
from uacpy.models import OASN

SQUARE = (6.4, 5.2)
env = uacpy.Environment(
    name='Sand over granite (elastic)',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (100.0, 1490.0)],
    bottom=uacpy.SeabedColumn.from_presets(
        layers=[('sand', 8.0)], halfspace='granite', elastic=True,
    ),
)
source = uacpy.Source(depths=40.0, frequencies=100.0)
array = uacpy.Receiver(depths=np.linspace(20.0, 90.0, 24), ranges=0.0)

cov = OASN(surface_noise_level_dB=60.0,
           white_noise_level_dB=20.0).compute_covariance(env, source, array)
fig, ax = cov.plot(figsize=SQUARE,
                   title='OASN — surface-noise |C|, 24-element VLA')
```

![OASN surface-noise covariance](../../models/figures/oases_oasn_covariance.png)

The diagonal is each element's power, in Pa²/Hz. Off it, the noise's vertical
coherence oscillates with separation rather than decaying, peaking every third
element: far from the white $\sigma^2 I$ a plain beamformer assumes.

## Theory

In a horizontally stratified medium the field of a point source is the
Hankel transform of a depth-dependent Green's function [1, §4.5, eq. (4.93),
$m = 0$]:

$$
g(r, z) = \int_0^\infty g(k_r, z)\, J_0(k_r r)\, k_r\, dk_r .
$$

For each $k_r$ OASES takes the layers' closed-form solutions, compressional
and shear potentials in every solid, and solves the boundary conditions of
every interface at once as one global system, the numerically stable direct
global matrix [1, §4.3.1]. The transform is evaluated by FFT in its fast-field form [1, §4.5.1,
eq. (4.96)]:

$$
g(r, z) \simeq \sqrt{\frac{1}{2\pi r}}\; e^{-i\pi/4}
\int_0^\infty g(k_r, z)\,\sqrt{k_r}\, e^{i k_r r}\, dk_r ,
$$

accurate except within a few wavelengths of the source and at very steep
angles. Every other error is the sampling and truncation of the $k_r$
window: `n_wavenumbers`, `c_low`, `c_high`. Range dependence is collapsed.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

## Gotchas

- **Converge `n_wavenumbers` over a seabed slower in shear than the water.**
  On the `chalk` preset (30 m, 30 Hz), OAST read 118.3 dB at 2 km under
  automatic sampling and 100.7 to 101.5 dB with `n_wavenumbers` 8192 to
  65 536, OASES' array bound (`oases/src/compar.f:37-38`).
- **`c_low` and Scholte waves.** The default floor sits 10 % under the
  slowest wave, a Scholte wave included. A floor above the slowest speed at
  the sources and at the receivers cuts propagating spectrum, and under
  automatic sampling the Hann taper below the floor weakens it: on the
  Pekeris guide at 100 Hz, `c_low=1600` moved TL 0.15 dB, 1620-3000 m/s
  moved it 21-56 dB. Keep a margin under it [1, §4.5.2].
- **OAST interpolates in dB.** Its TL is computed on its own range grid and
  interpolated to the receivers, which fills interference nulls; read
  `components['native']`, or run OASP for complex pressure (and a particle
  velocity), near an elastic seabed or where null depth matters. Against a
  dense Scooter field on a Pekeris guide the p90 error was 0.09 dB at the
  native step, 0.13-0.35 dB at one wavelength, 1.8-3.8 dB at four. A
  receiver 1 m above an elastic seabed read 0.47 dB median off at the native
  step: the Scholte wave varies faster than the water's wavelength.
- **`integration_offset=0` is not "no offset".** Under `'J'` OASES takes any
  value below 1e-10 as a request for its own, `60 c/(f R_max)` dB per
  wavelength for OAST (`unoast31.f:499-501`).
- **A receiver inside a solid layer.** The bulk pressure `'K'` is that of the
  compressional potential alone; the normal stress `'N'`, also the quantity
  OASN and OASS record, mixes in the shear potential there
  (`oasaun31.f:1489-1491`) and is not a pressure.
- **OAST's `vrec` is no Doppler shift**: source and receiver move at one
  speed and in one direction (`oast.tex:215-222`).
- **OASR: the water above the seabed is the collapsed SSP's speed there**,
  so the SSP collapse moves the reflection coefficient through the critical
  angle $\theta_c = \arccos(c_1/c_2)$ [1, §1.6.1]. On a fluid seabed it
  matches Bounce (max $|\Delta R|$ 0.0012 on sand).
- **OASN noise levels and discrete-source levels are not on one scale**:
  they enter through different deck blocks, and a surface noise field can
  outweigh a discrete source the numbers suggest is louder. A deep-noise run
  without surface noise reads $10\log_{10}(c/f)$ dB high (11.8 dB at 100 Hz),
  since the deep loop divides by a plane-geometry factor only surface noise
  sets (`oasnun22.f:509-511`, `oasnun22.f:705`).
- **OASS `c_low` truncates the scattering integral.** Raising it from 1350 to
  2000 m/s moved the reverberation 30.15 dB on one `.rhs`; lowering it to
  900 m/s changed nothing, since REVINT bounds its own reads of the mean
  field's wavenumbers (`oassun26.f:744-748`). Leave it to the mean field.
- **OASP and OASSP sweep one FFT ladder.** The band a run asks for, a
  Source's frequencies on `BROADBAND` or the waveform's band on
  `TIME_SERIES`, sets its edges, and `NX` is the power of two whose bins are
  as fine as its step (on `TIME_SERIES` one over the record); one frequency
  on `BROADBAND` sweeps up to 2.5 `fc` in 2047 bins (`NX` = 4096). An `NX`
  past 131 072 (`oases/src/compar.f:37-38`) is refused
  (`time_samples.above_bound`): list fewer frequencies, or shorten
  `output_duration`.
- **OASSP holds at most 4096 wavenumbers**; a run predicted past it is
  refused before `oassp2` starts. For a point Source
  `realization` also sets the Fourier order `k/2` (`unoassp30.f:171`),
  whose Bessel functions $J_{m+k/2}$ it tabulates (`oascun31.f:550-552`): 0
  and 1 are two draws of order 0, 2 and up sat 2-8 dB lower on a Pekeris
  guide. Its `'p'` is never used: re-scattering is disabled in the
  integration routines (`oasvun31.f:76-80`).
- **Shear is on in the presets.** `from_presets(...)` keeps it;
  `elastic=False` or `env.without_shear()` gives the fluid.
- OASES is not redistributable: `install.sh` downloads it, and the first
  construction warns its licence terms.

```{api-page}
```
