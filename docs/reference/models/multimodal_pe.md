# MultimodalPE

MultimodalPE marches a wide-angle parabolic equation whose field is a sum of
sine functions of depth: for low frequencies over layered fluid seabeds that
change with range. The solver is uacpy's own, of the method of He and Guo [1].

## Theory

The pressure is expanded on $N$ = `n_basis` sine functions, each zero at the
sea surface and at the floor $H$ of the domain:

$$
p(r, z) = \sqrt{\frac{2\pi}{r}}\, e^{i\pi/4} \sum_{m=1}^{N} u_m(r)\,
\sqrt{\frac{2}{H}} \sin\frac{m\pi z}{H} .
$$

Projecting the wave equation on the same functions leaves a matrix equation in
range, $\mathbf{B}\,\mathbf{u}'' + \mathbf{A}\,\mathbf{u} = 0$, whose outgoing
part over a step $\Delta r$ is

$$
\mathbf{u}(r + \Delta r) = e^{i k_0 \Delta r (1 + \mathbf{X})^{1/2}}\,
\mathbf{u}(r) , \qquad
\mathbf{X} = k_0^{-2}\,\mathbf{B}^{-1}\mathbf{A} - 1 .
$$

Interfaces enter through the integrals over depth, so none has to fall on a
grid point. Up to the first change of the environment the exponential is
evaluated on the eigenvectors of $\mathbf{B}^{-1}\mathbf{A}$, exactly in range;
beyond, it is a sum of `n_pade` rational terms, the split-step Padé solution
[RAM](ram.md) uses, with a numerator one degree lower (`damp_evanescent`) so
that steeply evanescent waves die out. Where the medium changes, $p/\sqrt{\rho c}$ is kept, which
nearly conserves energy; steps end where the seabed or the sound speed
changes. Back-scatter is neglected. The domain ends in a perfectly
matched layer, `absorber_width_wavelengths` thick: depth is stretched there by
$1 + i \sigma x^2$, $x$ running from 0 to 1 and $\sigma$ = `absorber_strength`.

[1] T. He and W. Guo, "Wide-angle multimodal parabolic equations: modelling of
directional sound propagation in stratified range-dependent fluid waveguides",
*Proc. R. Soc. A* 482, 20251036, 2026, doi:10.1098/rspa.2025.1036.

## API

```{api-page}
```

<!-- figure-script: multimodal_pe.py -->
## Example

A 100 Hz source aimed 10° down, over a sediment layer that thins upslope.

```python
import numpy as np
import uacpy
from uacpy.models import MultimodalPE

WIDE = (9.0, 4.2)
angles = np.linspace(-90.0, 90.0, 181)
level = 20 * np.log10(np.exp(-((angles - 10.0) / 15.0)**2) + 1e-3)
rock = uacpy.BoundaryProperties(sound_speed=2200.0, density=2.2,
                                attenuation=0.2)
env = uacpy.Environment(
    bathymetry=[(0.0, 200.0), (8000.0, 80.0)],
    ssp=[(0.0, 1500.0), (200.0, 1485.0)],
    bottom=uacpy.SeabedColumn(
        layers=[uacpy.SedimentLayer(thickness=20.0, sound_speed=1600.0,
                                    density=1.7, attenuation=0.5)],
        halfspace=rock),
)
source = uacpy.Source(depths=50.0, frequencies=100.0,
                      beam_pattern=np.column_stack([angles, level]))
receiver = uacpy.Receiver(depths=np.linspace(1.0, 219.0, 110),
                          ranges=np.linspace(50.0, 8000.0, 260))

tl = MultimodalPE().run(env, source, receiver)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='MultimodalPE — source aimed 10° down, 100 Hz')
```

![MultimodalPE coherent TL](../../models/figures/multimodal_pe_tl.png)

The basis and the range step the run chose are on
`tl.run_settings.engine.grids`.

## Pitfalls

- **Cost grows steeply with frequency and depth.** The matrices are full and
  `n_basis` follows depth in wavelengths; each range step over a changing
  environment factorises `n_pade` of them. Past a few hundred functions use
  [RAM](ram.md).
- **The sea surface is flat and the seabed fluid.** Altimetry and shear are
  dropped with a `FallbackWarning`.
- **The near field is that of a one-way march.** Beyond the first change of
  the environment, paths in the water steeper than `angle_max_deg` lose
  accuracy.
- **A thin, slow sediment layer may need more functions.** 10 m at 1200 m/s
  under 100 m of water at 100 Hz is 0.7 dB off at 5-20 km; twice the default
  `n_basis` brings it under 0.1 dB.
- **Receivers in the absorbing layer are NaN.** Pin a deeper `zmax` to reach
  them.
