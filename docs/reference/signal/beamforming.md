# Beamforming

From an array record or a modelled field to beams: snapshots, covariance,
the Bartlett, MVDR and MUSIC processors, and the array gains.

## Theory

The steering vector of a line at $z_n$, for a wave at $\theta$ from
broadside (positive down, Bellhop's declination sign), is

$$
e_n(\theta) = \frac{1}{\sqrt N}\, e^{-i k z_n \sin\theta}, \qquad k = 2\pi f/c ,
$$

the conjugate of the Acoustics Toolbox's plane-wave replica, because every
consumer here applies it in Hermitian form ($e^H p$, $e^H R e$) where the
toolbox's MATLAB beamformer applies its $+j$ vector as $e\,p$. Under the
toolbox's $e^{+i\omega t}$ convention an arrival at $+\theta$ carries the
depth phase $e^{-ikz\sin\theta}$, so $e^H p$ peaks at $+\theta$ only with
this sign.

With the sample covariance $\hat K = \frac1L\sum_l d_l d_l^H$ of $L$
snapshots [1, §10.3.2], the processors are [1, §10.3.1-§10.3.2.3]

$$
B_\text{Bart} = w^H R\, w, \qquad
B_\text{MV} = \left[w^H (R + \delta I)^{-1} w\right]^{-1}, \qquad
B_\text{MUSIC} = \left[w^H E_n E_n^H w\right]^{-1},
$$

$w$ each row at unit norm, $\delta = \epsilon\,\operatorname{tr}R/N$ with
$\epsilon$ the `diagonal_loading`, $E_n$ the noise eigenvectors. For the
minimum-variance processor "it may be necessary to diagonally load the
matrix, i.e., add some small quantity to the diagonal" (Stergiopoulos,
*Advanced Signal Processing Handbook*, §4.2.3), which gives no value;
the default 1e-2 is the package's.

The array gain a weight vector realises on a broadside plane wave is
$AG = |\sum w_n|^2/\lVert w\rVert^2$, the white-noise gain. It is
Abraham's shaded-line-array directivity index at the design frequency
[2, §8.4.4],

$$
DI \approx 10\log_{10}\!\left[\frac{f_c}{f_d}\,
\frac{(\sum w_n)^2}{\sum w_n^2}\right],
$$

with $f_c = f_d$. In general array gain is a ratio of SNRs,
$G_a = v\,|w^H d|^2/(w^H Q w)$ [2, §8.4.4], so `realised_array_gain`, a
ratio of signal powers (best beam over mean element), is it only where
$w^H R_n w = 1$: noise uncorrelated across the elements, which for
isotropic noise ($R_n = \sin(k d_{ij})/(k d_{ij})$) holds at
half-wavelength spacing. That gain is Ainslie's Equation (6.70)
prescription, the signal-to-noise ratio "calculated not just once, but
twice, with and without the effects of the beamformer", evaluated on a
modelled field. Writing the quadratic form over $s = \sin\theta$,

$$
w^H R_n w = \frac{1}{2u}\int_{-u}^{u} |W(\pi s)|^2\, ds, \qquad u = f_c/f_d ,
$$

and with $\int_{-1}^{1}|W|^2 ds = 2\lVert w\rVert^2$, the departure from
Abraham's factor, which "illustrates a 10-dB-per-decade reduction when
operating the array at frequencies below the design", is the array-factor
energy outside $|\sin\theta| \le f_c/f_d$.

Beams $\lambda/(N d)$ apart in $\sin\theta$ are orthogonal on a uniform
line (the DFT spacing), so a sector of span $S$ in $\sin\theta$ holds
$S\,N d/\lambda$ cells; over the visible region a half-wavelength array of
N sensors gives N, Stergiopoulos's count: "with any array of (2N + 1)
sensors, we may produce a beamforming network with (2N + 1) orthogonal
beam ports" (*Advanced Signal Processing Handbook*, ch. 2, adaptive
beamformer, the orthogonal-beam set). `snr_dB` is the beam level plus the
source level minus the noise level, as the Acoustics Toolbox's MATLAB
beamformer computes it.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

A 250 Hz tone from 20° on a 16-element half-wavelength line in noise, found
by both processors, then the same wave beamformed with a Hann taper.

```python
import numpy as np
from uacpy.acoustic_signal import (bartlett, beamform_field, independent_beams,
                                   mvdr, plane_wave_array_gain, shading_taper,
                                   snapshots, steering_vectors)

fs, f0, c = 4000.0, 250.0, 1500.0
z = 3.0 * np.arange(16)
t = np.arange(8192) / fs
delay = z * np.sin(np.radians(20.0)) / c
rng = np.random.default_rng(0)
data = (np.cos(2 * np.pi * f0 * (t[:, None] - delay))
        + 0.5 * rng.standard_normal((t.size, z.size)))
snaps = snapshots(data, fs, f0, nperseg=256)
R = snaps.covariance()
angles = np.arange(-60.0, 60.5, 0.5)
e = steering_vectors(z, angles, snaps.frequency, c)
print(snaps.frequency, 'Hz,', snaps.data.shape[1], 'snapshots')
print(angles[np.argmax(bartlett(R, e))], angles[np.argmax(mvdr(R, e))],
      'degrees')

w = shading_taper(16)
print(round(plane_wave_array_gain(w), 2), 'dB Hann against',
      round(plane_wave_array_gain(np.ones(16)), 2))
print(round(independent_beams(z, angles, f0, weights=w), 2), 'independent looks')

p = np.exp(-2j * np.pi * f0 / c * z * np.sin(np.radians(20.0)))
beams = beamform_field(p[:, None], angles, positions=z, frequency=f0,
                       weights=w)
print(float(beams.best_angle_deg[0]), round(float(beams.array_gain()[0]), 2))
beams.plot()
```

![The Hann-shaded beam power against look angle, peak at 20°](../figures/beamforming_beams.png)

## Pitfalls

- **Steer at the bin, not the request.** `snapshots` answers at the
  nearest DFT bin, `sample_rate / nperseg` apart. Replicas built at the
  requested frequency mismatch the snapshots, and nothing downstream can
  tell. Build them at `Snapshots.frequency`.
