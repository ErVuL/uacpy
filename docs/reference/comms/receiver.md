# Synchronisation and equalisation

Equalizers (DFE, LMS, RLS, MMSE), channel estimation from pilots, preamble
detection, timing recovery and Doppler-scale estimation and compensation.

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

## Theory

The block MMSE equalizer is
$W(f) = H^*(f)/(|H(f)|^2 + \sigma^2)$, which reduces to zero-forcing as
$\sigma^2 \to 0$ [1, §6.8.5, eq. 6.8.29, p.330]. `mmse_equalizer` takes
$\sigma^2 = \overline{|H|^2}/\mathrm{SNR}$. `snr_linear` is the SNR at the
equalizer input, received signal power over noise power, so the regulariser
is in the units of $|H|^2$. A channel scaled by a propagation gain is then
damped the same.

The DFE's carrier loop is second order: proportional gain $k_p$ =
`pll_gain` and integral gain $k_p^2/4$, critical damping (uacpy's
choice). The loop runs jointly with the taps, after Stojanovic, Catipovic
and Proakis (1994), the phase-coherent receiver [2, eq. 22, p.27]. LMS
converges in about $20N$ symbols against $2N$ for RLS, for $N$ adaptive
coefficients [2, §Choice of the Adaptive Algorithm, p.27].

`symbol_sync` is the non-data-aided Gardner timing-error detector (F. M.
Gardner, IEEE Trans. Commun. COM-34(5), 423-429, 1986). It drives a PI loop
filter that steers a two-point linear interpolator. `omp_estimate` is
orthogonal matching pursuit (Mallat, *A Wavelet Tour of Signal Processing*,
§9.4.3). It suits what [2] ("Reduced-Complexity Receiver Structures")
calls a naturally sparse channel, a few distinct arrivals separated by
negligible reverberation, as Berger, Zhou, Preisig and Willett (2010)
estimate it.

1. D. G. Manolakis, V. K. Ingle, S. M. Kogon, *Statistical and Adaptive Signal Processing*.
2. R. S. H. Istepanian, M. Stojanovic, *Underwater Acoustic Digital Signal Processing and Communication Systems*.

## Gotchas

- **Training alignment.** The taps start as a centre spike at `n_taps // 2`
  (`n_ff // 2` for the DFE). The output at step `k` therefore estimates the
  symbol received that many samples earlier. `train` must be the
  transmitted symbols delayed by that much, zero-padded in front, and
  `eq_symbols[n_taps // 2:]` lines up with them. `simulate_link` applies
  both. An undelayed `train` sets LMS chasing a target one spike-width
  away: 1e-2 BER on 16-QAM over a noiseless identity channel (measured).
  QPSK hides it because its decisions ignore amplitude. RLS re-learns a
  causal filter within a few symbols on a minimum-phase channel, so it
  usually recovers, but the delayed form is the contract.
- **MMSE is circular.** The FFT wraps the convolution tail. `received` must
  carry a cyclic prefix of at least `len(h) - 1` samples, or its first
  `len(h) - 1` outputs must be discarded. Unlike the adaptive equalizers it
  returns one array, with no learning curve. A large `snr_linear`
  approaches zero-forcing, but `snr_linear=np.inf` returns zeros.
- **Doppler on the passband.** `compensate_doppler` reads the record as one
  period of its Fourier series, evaluated by a chirp z-transform in
  $O(N\log N)$. A record that does not start and end in silence has the
  jump between its ends spread over its edges (Gibbs). A compressed output
  ($a < 0$) is low-passed to the band its sampling keeps. Apply it to the
  passband or analytic record. After down-conversion the time base comes
  back, but a carrier offset of `scale * fc` remains. `|scale| > 0.1` is
  refused: no platform reaches a tenth of the sound speed.
- **Doppler scan.** The default grid is 601 candidates over ±5e-3, a step
  of 1.67e-5 (0.025 m/s at 1500 m/s). It is searched in two stages: every
  `stride`-th candidate first, then the `2*stride - 1` around the coarse
  peak. `scales` returns only the candidates evaluated. The coarse step is
  at most $1/(4N)$, capped at 15 grid steps, and falls to a full scan from
  $N$ = 15 000 samples. On a real passband record the metric oscillates in
  $a$ with a period of 0.68/N to 1.39/N (measured on four 1-5.9 kHz LFM
  probes at 12 kHz). Every candidate resamples and correlates the whole
  record, so pass the stretch around the probe, not a whole capture;
  `OFDMReceiver.from_passband` does.
- **Timing loop.** The integer stride is pinned at `sps` and only the
  fractional delay moves, with anti-windup clamps, which avoids the
  half-rate false lock. The mid-symbol sample is read half a symbol before
  the on-time one, between two samples when `sps` is odd. Pull-in at
  `loop_bw=0.005` was measured noise-free on 16-QAM, `sps=8`, roll-off
  0.25, span 8, taking lock as a residual under 5 % of a symbol. From a
  quarter-symbol offset the residual first crosses 5 % at 91-160 symbols and
  stays under from 420-560. From half a symbol, the loop's unstable
  equilibrium, these are 267-509 and 695-978: pass `start`. Locked, the loop
  sits 0.06-0.11 sample late at `sps=8`, about 1 % of a symbol, with 0.07
  sample rms jitter and 0.3-0.4 sample peak-to-peak. The lag scales as a
  fraction of a symbol (0.013-0.016 symbol at `sps` 4 and 16).
- **Preamble threshold.** The default 0.5 of `detect_preamble` and
  `detect_frames` is uacpy guidance. `estimate_doppler_scale` reads its
  `best_scale` with the package's sign: positive for a closing geometry,
  the value to feed straight back to `compensate_doppler`.

```{api-page}
```
