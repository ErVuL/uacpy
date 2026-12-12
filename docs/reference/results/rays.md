# Arrivals and Rays

`Arrivals` and `Rays` are what a ray run returns: the arrival table at each
receiver and the ray paths. `Arrivals` builds the channel from its table:
`H(f)`, the impulse response, the received signal, modem taps and the delay
statistics.

## Theory

The frequency response of a multipath channel is "the weighted sum over the
paths of a complex phase term depending on each path's delay" [1, §3.2.3.2]:

$$
H(f) = \sum_i a_i(f)\, e^{i\phi_i}\, e^{-i 2\pi f \tau_i} ,
\qquad a_i(f_0) = A_i\, e^{\omega_0\, \mathrm{Im}\,\tau_i} ,
$$

$A_i$ the geometric amplitude and $\mathrm{Im}\,\tau_i$ the imaginary travel
time, which Bellhop writes as its own field and in which it keeps the volume
absorption, exact at the trace frequency $f_0$. At another
frequency the loss is scaled by the recorded law: as $\alpha(f)/\alpha(f_0)$
for Thorp and linearly in $f$ for a constant dB/λ law (both exact). The
rest are approximations: the surface ratio $\alpha(f)/\alpha(f_0)$ for one
Francois-Garrison water, whose pressure terms change it with depth, and a
linear scaling for a Francois-Garrison profile, a Biological layer and a
list with no law. A `BROADBAND` Bellhop run on the same grid reproduces
`transfer_function` to floating-point.

A modem at carrier $f_c$ sampling at $T = 1/(\mathrm{sps}\cdot R)$ sees the
taps

$$
h[k] = \sum_i a_i(f_c)\, e^{i\phi_i}\, e^{-i 2\pi f_c \tau_i}\, g(kT - \tau_i) ,
$$

the sparse tap-delay line with per-path gains and delays [2, §II], and the
tapped-delay-line model of a frequency-selective channel, taps spaced $1/W$
for a signal of bandwidth $W$ [3, §13.5-1]. In uacpy's $e^{+i\omega t}$
convention a burst $\mathrm{Re}\{b(t)\,e^{i2\pi f_c t}\}$ arrives as
$\mathrm{Re}\{\sum_i a_i e^{i\phi_i} b(t-\tau_i)\, e^{i2\pi f_c (t-\tau_i)}\}$,
so mixing with the same carrier leaves the rotation
$e^{-i2\pi f_c\tau_i}$; the opposite convention gives its conjugate.

The coherence bandwidth is $B_c = 1/(k\,\tau_{\mathrm{rms}})$,
$\tau_{\mathrm{rms}}$ the power-weighted rms delay spread. $k = 1$ is the
convention of APL-UW, "the inverse [of the elongation time] in hertz is a
measure of the coherence bandwidth of the channel" (APL-UW TR 9407, sect.
II.7.b, p. II-32), and of Abraham, $W < 1/\sigma_t = W_c$ [1, §8.8.1,
Fig. 8.34]: a 33 ms spread gives 30 Hz. $k = 5$ and $k = 50$ are the 0.5- and
0.9-correlation rules [4, §5.4.2]. `channel_regime` calls the
channel selective when the signal bandwidth exceeds $B_c$ [3, §13.1-1 and
§13.2; 2, §II].

[1] D. A. Abraham, *Underwater Acoustic Signal Processing: Modeling,
Detection, and Estimation*, Springer, 2019.

[2] M. Stojanovic and J. Preisig, "Underwater acoustic communication
channels: propagation models and statistical characterization", *IEEE
Communications Magazine* 47(1), 2009.

[3] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed.,
McGraw-Hill, 2008.

[4] T. S. Rappaport, *Wireless Communications*, 2nd ed., Prentice Hall, 2002.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

The eigenrays and arrivals of one receiver in a Pekeris guide, then the
channel they make.

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5))
source = uacpy.Source(depths=50.0, frequencies=1000.0)
receiver = uacpy.Receiver(depths=[30.0], ranges=[2000.0])

bellhop = uacpy.Bellhop()
eigenrays = bellhop.compute_eigenrays(env, source, receiver)
arrivals = bellhop.compute_arrivals(env, source, receiver)

paths = eigenrays.distinct_paths()          # one ray per path
loudest = arrivals.top_n_by_amplitude(5)    # absorption included
H = arrivals.transfer_function(np.linspace(900.0, 1100.0, 201))
print(paths.n_rays, 'paths;', arrivals.n_arrivals, 'arrivals;', H.axes)
print(f"rms spread {arrivals.rms_delay_spread() * 1e3:.2f} ms, "
      f"coherence bandwidth {arrivals.coherence_bandwidth():.0f} Hz")
eigenrays.plot()
```

![The eigenrays from 50 m to the receiver at 30 m and 2 km, coloured by path family](../figures/rays_eigenrays.png)
