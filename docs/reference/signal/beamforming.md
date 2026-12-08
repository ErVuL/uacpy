# Beamforming

From an array record or a modelled field to beams: snapshots and their
covariance, the Bartlett, MVDR and MUSIC processors, the beam output over a
whole field, and the array gains that read it.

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
```

## Theory

The steering vector of a line at $z_n$, for a wave at $\theta$ from
broadside (positive down, the declination sign of `Bellhop/bellhop.f90:453`),
is

$$
e_n(\theta) = \frac{1}{\sqrt N}\, e^{-i k z_n \sin\theta}, \qquad k = 2\pi f/c ,
$$

the conjugate of Acoustics-Toolbox `planewave_rep.m:32`, because every
consumer here applies it in Hermitian form ($e^H p$, $e^H R e$) where
`Matlab/beamform.m:20` applies its $+j$ vector as $e\,p$. Under the
toolbox's $e^{+i\omega t}$ convention (`KrakenField/EvaluateMod.f90:42`) an
arrival at $+\theta$ carries the depth phase $e^{-ikz\sin\theta}$, so
$e^H p$ peaks at $+\theta$ only with this sign.

With the sample covariance $\hat K = \frac1L\sum_l d_l d_l^H$ of $L$
snapshots [1, §10.3.2], the processors are [1, §10.3.2.1-§10.3.2.3]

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
isotropic noise ($R_n = \operatorname{sinc}(k d_{ij})$) holds at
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
beamformer, the orthogonal-beam set). `snr_dB` is
`power = 20 * log10(abs(e * pressure)) + SL - NL` of the Acoustics
Toolbox's `Matlab/beamform.m`.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*.

## Gotchas

- **Steer at the bin, not the request.** A 1024-point segment at 2 kHz
  resolves 1.95 Hz, so 200 Hz is answered at 199.22 Hz; replicas built at
  200 Hz mismatch the snapshots, and nothing downstream can tell.
  `Snapshots.frequency` is the bin.
- **One bin, deliberately.** Pooling 170-229 Hz into one covariance on a
  12-element array costs 2.4 dB of MVDR contrast against steering each bin
  at its own frequency. Broadband processing is a sum of per-bin
  surfaces; `beamform_field` steers each bin of a band at its own
  frequency for the same reason.
- **`nperseg` has no default**: it sets both the bin spacing and the
  snapshot count. Overlapped segments are correlated and buy fewer
  independent snapshots than their count. The default `'boxcar'` keeps an
  on-bin tone's amplitude; `'hann'` halves it for less leakage.
- **The taper is RMS-normalised.** A unit-mean taper would scale every
  power by `mean(w**2)`, +2.04 dB for Hann on 16 elements, in the
  direction that flatters the array.
- **Broadside, not matched.** `plane_wave_array_gain` is the gain at
  broadside: a Hann taper spends 2.34 dB of `10·log10(N)` at N = 8,
  1.90 dB at N = 32. A complex taper steers: a phase ramp of 8 rad across
  16 elements gives −0.33 dB there against 10.0 dB on the wave it matches
  (`BeamformedField.array_gain`). Butler and Sherman's alternating
  superdirective shading gives a negative broadside gain, `-inf` when the
  weights sum to zero. It is not `-10·log10(Σ|w|⁴)`, which differs by
  about 1.1 dB for Hann.
- **The realised gain overstates below the design frequency.** For a
  24-element Hann array, λ/2 at 200 Hz, the noise term is +1.25 dB at
  150 Hz, +0.58 at 175, 0 at 200, −0.51 at 225, −0.97 at 250, −1.76 at
  300 (positive: the ratio overstates the gain). A taper to zero leaves
  about 1e-6 dB outside the window, an unshaded array 1.3 % of its energy
  at half the design frequency (0.058 dB); above it ($u > 1$) the
  agreement breaks, where the array aliases. Real ocean noise is not
  isotropic either (Butler & Sherman 8.3.1: "sea noise is probably never
  isotropic").
- **A plane-wave scan's shortfall in a waveguide belongs to the replica.**
  `matched_replica_gain` reaches `10·log10(N)` on any field; the replica
  that does is the channel's Green's function, matched-field processing
  (`uacpy.sonar`).
- **Count the looks with the taper.** A Hann taper divides the DFT count
  by 3.2 at 16 elements (3.0 in the limit), Blackman by 5.3; omitting
  `weights` over-counts, which is safe but spends detection performance.
  The cell is `N·d`, not the aperture `(N−1)·d`: beams at that spacing
  still correlate at 1/N (0.062 at 16 elements, 0.042 at 24) and give
  fewer cells (10.61 against 11.31 over ±45° at N = 16, 16.26 against
  16.97 at N = 24), an optimistic threshold.
- **`best_angle_deg` hops between ±θ** on a multi-mode arrival: the modes
  come in up- and down-going pairs and the interference picks the winner.
- **The noise level of `snr_dB` is per element and wideband**, dB re
  1 µPa²: the unit-norm rows already fold `10·log10(N)` into the response,
  so do not correct for it; add `10·log10` of the bandwidth to a PSD.
  `noise_level_dB=0` with `source_level_dB=0` reads the receive level.
- **`to_time_trace` needs `range`**: it sets where the window opens. At
  zero the window would start before anything arrives, and the wrap
  warning is suppressed at `t_start = 0`. Set `t_start` for a path faster
  than the nominal speed; `window='hann'` shows the impulse response
  without band-edge ringing.
- **A Field with several source depths beside its depth axis is
  ambiguous**: pass `field.at(source_depth=...)` for a receiver array, or
  `field.p` with `positions=` for a reciprocity array. A per-angle weight
  bank is refused: `weights` is one shading.

```{api-page}
```
