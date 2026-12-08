# Array gathers

Transforms of a line-array gather `(time, trace)`: frequency-wavenumber,
the slant stack (tau-p) and the curved Radon transforms, with their
adjoints.

## Example

A plane wave crossing a 16-sensor line at 1500 m/s, found on the slowness
axis.

```python
import numpy as np
from uacpy.acoustic_signal import taup_transform, fk_transform

fs, dx, c = 2000.0, 1.0, 1500.0
t = np.arange(512) / fs
x = np.arange(16) * dx
gather = np.stack([np.sinc(200.0 * (t - 0.05 - xi / c)) for xi in x], axis=1)

taup = taup_transform(gather, fs, dx, slownesses=np.linspace(0.0, 1e-3, 301))
row = np.argmax(np.abs(taup.panel).max(axis=1))
print(round(1.0 / taup.slownesses[row]))            # apparent speed, m/s

fk = fk_transform(gather, fs, dx)
print(fk.power.shape, fk.scaling)
```

## Theory

`fk_transform` uses the kernel $e^{-i\omega t + ikx}$, so a wave towards
$+x$ at speed $c$ lies on $\omega = +ck$, the sign of the apparent slowness
$p = +1/c$ (Yilmaz, *Seismic Data Analysis*, SEG, 2001, App. A eq. A-40;
`inverse_fk` is eq. A-41). Under `scaling='density'` the panel is the
wavenumber-frequency spectral density of Blake (*Mechanics of Flow-Induced
Sound and Vibration*, vol. 1, §2.7.2 eq. 2.132), per Hz rather than per
rad/s.

The slant stack is $u(p,\tau) = \sum_x d(x, \tau + p(x - x_0))$, the
vespagram of Thomas [1, ch. 92 §3.2] without its $1/M$ (Claerbout,
*Imaging the Earth's Interior*, 1985, §5.2 eq. 6; Yilmaz §6.3 eq. 6-4b),
computed per frequency as Beylkin's fast discrete Radon transform (*IEEE
Trans. ASSP* 35, 1987). The curved families are the velocity stack of
Thorson & Claerbout (*Geophysics* 50, 1985) and Hampson's parabolic
moveout (*J. Can. Soc. Expl. Geophys.* 22, 1986, eq. 10); Yilmaz §6.4
eqs. 6-10a and 6-18a write the parabolic $q$ over half-offset, 4 times
this one.

The adjoints are the transposes, $\langle Lx, y\rangle = \langle x, Ay
\rangle$ to machine precision, which an iterative least-squares (sparse
Radon) solver needs. They are not inverses: Yilmaz says the forward and
back sums "are not exact inverses" (§6.4); the inverse needs a rho filter
$|f|$ (times $dx\,dp$ for the slant stack, Claerbout §5.2 eq. 15), and the
least-squares inverse $(L^TL + \beta I)^{-1}L^T$ (Hampson eq. 9/16) is not
computed.

[1] D. Havelock, S. Kuwano and M. Vorländer (eds.), *Handbook of Signal
Processing in Acoustics*, Springer, 2008.

## Gotchas

- **The wavenumber sign is not `np.fft.fft2`'s.** Its $e^{-i2\pi\nu x}$
  kernel puts a +x wave on $\omega = -ck$; directional f-k muting must use
  uacpy's sign.
- **One f-k snapshot is not a consistent estimate.** Averaging $N$
  segments (`nperseg`) cuts the variance about as $1/N$, but an averaged
  panel has no phase: `spectrum` is None and `inverse_fk` refuses it.
- **A window is not undone.** A tapered forward transform inverts to the
  tapered gather; keep `window='boxcar'` for an exact round trip.
- **Tau-p is circular.** An intercept outside $[0, N_T/f_s)$ stacks at full
  amplitude modulo $N_T/f_s$; `nfft` adds a guard band of
  $(N_T - n_t)/f_s$ s, it does not refine `tau`.
- **The array spacing sets aliasing, not resolution.** Past
  $|p| = 1/(2 f\,dx)$ a slowness folds: a 900 Hz plane wave at
  $p = +4\times10^{-4}$ s/m on a 2 m array surfaces at
  $-1.55\times10^{-4}$, the wrong direction. Zero traces change nothing,
  so the slant stack has no spatial `nfft`.

```{api-page}
```
