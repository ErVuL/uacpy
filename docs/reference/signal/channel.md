# Channel responses

Turn a multipath arrival list or a transfer function into taps, received
waveforms, band losses and delay-spread measures, and back.

## Theory

An arrival list is the channel $H(f)$ of
[Arrivals and Rays](../results/rays.md#theory). In time each path delivers
$A_r S(t-\tau) - A_i \hat S(t-\tau)$, $\hat S$ the Hilbert transform of the
waveform [1, §8.3.1, eq. 8.30]; `simulate_arrival_reception` takes
$\hat S$ as $-i\,\mathrm{sgn}(f)S(f)$ on a record padded four waveform
lengths either side (256 to $2^{20}$ samples), after Porter's MATLAB
delay-and-sum (Bellhop User Guide, §9.3).

Fourier synthesis, $p(t) = 2\,\mathrm{Re}\sum_k H(f_k)S(f_k)e^{2\pi i f_k t}\Delta f$,
is periodic in $1/\Delta f$. A window that starts at $r/c_{\max}$ and moves
with range is the "running" time window of reduced time [1, §8.2.1.3,
eq. 8.15], which `synthesis_band(t_start='reduced')` budgets.
`impulse_response_from_transfer_function` returns the unscaled taps
$h[n] = (\Delta f/f_s)\,2\,\mathrm{Re}\sum_k w_k H(f_k)e^{2\pi i f_k(t_0+n/f_s)}$,
with $w_k = 1/2$ at 0 Hz and at the Nyquist frequency. They differ by the
factor $f_s$ from the density convention of `synthesize_time_series`.

Broadband propagation loss averages the coherent $|H|^2$ over the band,
weighted by the source spectrum: $\mathrm{PL} = 10\log_{10}[\sum w / \sum w|H|^2]$
[2, §11.3.3, eq. 11.46 and footnote 13]. Abraham's pulse loss is
the same quantity [3, §3.2.4.2].

The coherence bandwidth, its conventions and the frequency-selective test
are those of [Arrivals and Rays](../results/rays.md#theory).

The group speed is $v_g = d\omega/d(\mathrm{Re}\,k_r)$ [1, §2.4.5, §5.9.2].
Warping maps $t \mapsto \sqrt{t^2 - t_r^2}$ with the weight
$\sqrt{t_w/h(t_w)}$, which conserves energy. The default warped length and
the sinc reader are eqs. 13-14 and C12 of [4]; the inverse is eq. 16.
`tone_phasor` solves $A = (E - E^*\rho)/(1-|\rho|^2)$, with $E = 2X/\sum w$
and $\rho = \sum w e^{-4\pi i f t}/\sum w$. This is the weighted
least-squares fit of a real sinusoid at a known frequency [5, Algs. 9.2-9.3].
`fractional_delay_taps` is the window method of FIR design with a Kaiser
window [3, §4.9.2, §4.10.5]. The Hilbert part of `arrival_impulse_response`
is the same method cut to its record [3, §4.9.2], with the margin tapered
by a half Hann window. `apply_impulse_response_blocks` uses
overlap-and-add [3, §4.9.4]; its default transform length is uacpy's
choice.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter, H. Schmidt, *Computational Ocean Acoustics*, 2nd ed., Springer, 2011.

[2] M. A. Ainslie, *Principles of Sonar Performance Modelling*, Springer, 2010.

[3] D. A. Abraham, *Underwater Acoustic Signal Processing*, Springer, 2019.

[4] J. Bonnel, A. Thode, D. Wright, R. Chapman, *JASA* 147(3), 1897-1926, 2020, after Le Touzé et al. (2009).

[5] S. M. Kay, *Fundamentals of Statistical Signal Processing*, Vol. III, Prentice Hall, 2013.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy import acoustic_signal as sig

fs = 48000.0
amplitudes = np.array([1e-3, 6e-4, 3e-4])     # magnitudes
delays = np.array([0.6667, 0.6681, 0.6712])   # travel times, s
phases = np.array([0.0, np.pi, np.pi])        # surface bounces flip the sign

# The channel over a 9-11 kHz band, and the loss of a flat-spectrum signal
f = np.arange(9000.0, 11000.0, 5.0)
H = sig.arrival_transfer_function(f, amplitudes, delays, phases=phases)
print(round(float(sig.broadband_loss(H)), 1))

# A 2 ms chirp received through the three paths
chirp = sig.lfm_chirp(9000.0, 11000.0, 0.002, sample_rate=fs)
t, rx = sig.simulate_arrival_reception(amplitudes, delays, phases=phases,
                                       source_waveform=chirp, sample_rate=fs)
print(round(float(t[0]), 4), rx.size)

# How a 1 kBd modem sees the channel
powers = amplitudes ** 2
print(round(sig.rms_delay_spread(delays, powers) * 1e3, 2),
      sig.channel_regime(delays, powers, 1000.0).frequency_selective)
```

## Pitfalls

- **Two conventions; do not mix them.** The taps of
  `impulse_response_from_transfer_function`,
  `transfer_function_from_impulse_response` and `apply_impulse_response`
  are unscaled. `synthesize_time_series`, `Field.impulse_response` and
  `Field.to_transfer_function` use spectral densities. Mixing them is off
  by $f_s$.
- **Records wrap**, as a [Field](../results/field.md#pitfalls)'s synthesis
  does. Start the record a little before $r/c_{\max}$.
