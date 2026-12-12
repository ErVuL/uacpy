# Synchronisation and equalisation

Equalizers (DFE, LMS, RLS, MMSE), channel estimation from pilots, preamble
detection, timing recovery and Doppler-scale estimation and compensation.

## Theory

The block MMSE equalizer is
$W(f) = H^*(f)/(|H(f)|^2 + \sigma^2)$, which reduces to zero-forcing as
$\sigma^2 \to 0$ [1, §6.8.5, eq. 6.8.29]. `mmse_equalizer` takes
$\sigma^2 = \overline{|H|^2}/\mathrm{SNR}$. `snr_linear` is the SNR at the
equalizer input, received signal power over noise power, so the regulariser
is in the units of $|H|^2$. A channel scaled by a propagation gain is then
damped the same.

The DFE's carrier loop is second order: proportional gain $k_p$ =
`pll_gain` and integral gain $k_p^2/4$, critical damping (uacpy's
choice). The loop runs jointly with the taps, after Stojanovic, Catipovic
and Proakis (1994), the phase-coherent receiver [2, eq. 22]. LMS
converges in about $20N$ symbols against $2N$ for RLS, for $N$ adaptive
coefficients [2, §Choice of the Adaptive Algorithm].

`symbol_sync` is the non-data-aided Gardner timing-error detector (F. M.
Gardner, IEEE Trans. Commun. COM-34(5), 423-429, 1986). It drives a PI loop
filter that steers a two-point linear interpolator. `omp_estimate` is
orthogonal matching pursuit (Mallat, *A Wavelet Tour of Signal Processing*,
§9.4.3). It suits what [2] ("Reduced-Complexity Receiver Structures")
calls a naturally sparse channel, a few distinct arrivals separated by
negligible reverberation, as Berger, Zhou, Preisig and Willett (2010)
estimate it.

[1] D. G. Manolakis, V. K. Ingle, S. M. Kogon, *Statistical and Adaptive Signal Processing*.

[2] R. S. H. Istepanian, M. Stojanovic, *Underwater Acoustic Digital Signal Processing and Communication Systems*.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy import comms

rng = np.random.default_rng(0)
c = comms.constellation('qpsk')
tx = comms.psk_qam_modulate(rng.integers(0, 2, 2000), 'qpsk')
rx = comms.apply_channel(tx, [1.0, 0.4j])[:tx.size] * np.exp(0.7j)  # ISI, phase
rx = comms.awgn(rx, 20.0, rng=rng)

eq = comms.DFE(forget=0.99, pll_gain=0.02)
d = eq.output_delay                      # train delayed by it, output lags by it
y, mse = eq.equalize(rx, c, train=np.r_[np.zeros(d), tx[:200]])
print(d, comms.symbol_error_rate(reference=tx[:-d], received=comms.slicer(y[d:], c)))

# A probe compressed by a 2 m/s closing speed, and the speed estimated back
probe = rng.standard_normal(4800)
a = comms.doppler_from_speed(2.0)
received = np.r_[np.zeros(200), comms.compensate_doppler(probe, -a), np.zeros(200)]
est = comms.estimate_doppler_scale(received, probe)
print(round(a * 1500, 1), round(float(est.best_scale) * 1500, 1))
```
