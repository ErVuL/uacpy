# Channel responses

Turn a multipath arrival list or a transfer function into taps, received
waveforms, band losses and delay-spread measures, and back.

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
_, chirp = sig.lfm_chirp(9000.0, 11000.0, 0.002, sample_rate=fs)
t, rx = sig.simulate_arrival_reception(amplitudes, delays, phases=phases,
                                       source_waveform=chirp, sample_rate=fs)
print(round(float(t[0]), 4), rx.size)

# How a 1 kBd modem sees the channel
powers = amplitudes ** 2
print(round(sig.rms_delay_spread(delays, powers) * 1e3, 2),
      sig.channel_regime(delays, powers, 1000.0).frequency_selective)
```

## Theory

An arrival list is the channel
$H(f) = \sum_i A_i e^{i\varphi_i} e^{\omega\,\mathrm{Im}\tau_i} e^{-i\omega\,\mathrm{Re}\tau_i}$.
Bellhop puts the volume absorption in the imaginary travel time
(`ArrMod.f90:118-125`); with `trace_frequency` and a Thorp or
Francois-Garrison law it scales as $\alpha(f)/\alpha(f_t)$, otherwise
linearly in $f$. In time each path delivers
$A_r S(t-\tau) - A_i \hat S(t-\tau)$, $\hat S$ the Hilbert transform of the
waveform [1, §8.3.1, eq. 8.30, p.638]; `simulate_arrival_reception` takes
$\hat S$ as $-i\,\mathrm{sgn}(f)S(f)$ on a record padded four waveform
lengths either side (256 to $2^{20}$ samples), after Porter's MATLAB
delay-and-sum (Bellhop User Guide, §9.3).

Fourier synthesis, $p(t) = 2\,\mathrm{Re}\sum_k H(f_k)S(f_k)e^{2\pi i f_k t}\Delta f$,
is periodic in $1/\Delta f$. A window that starts at $r/c_{\max}$ and moves
with range is the "running" time window of reduced time [1, §8.2.1.3,
eq. 8.15, p.634], which `synthesis_band(t_start='reduced')` budgets.
`impulse_response_from_transfer_function` returns the unscaled taps
$h[n] = (\Delta f/f_s)\,2\,\mathrm{Re}\sum_k w_k H(f_k)e^{2\pi i f_k(t_0+n/f_s)}$,
with $w_k = 1/2$ at 0 Hz and at the Nyquist frequency. They differ by the
factor $f_s$ from the density convention of `synthesize_time_series`.

Broadband propagation loss averages the coherent $|H|^2$ over the band,
weighted by the source spectrum: $\mathrm{PL} = 10\log_{10}[\sum w / \sum w|H|^2]$
[2, §11.3.3, eq. 11.46 and footnote 13, p.622]. Abraham's pulse loss is
the same quantity [3, §3.2.4.2].

The coherence bandwidth is $1/(k\,\tau_{\rm rms})$ with $k = 1$, as
APL-UW TR 9407 (§II.7.b, p. II-32) and [3, §8.8.1, Fig. 8.34] state.
`'rappaport_0.5'` and `'rappaport_0.9'` use the radio-channel rules
$k = 5, 50$ [4, §5.4.3, eqs. 5.39-5.40]. A link is frequency-selective
when its band $(1+\beta)R_s$ is the wider of the two [5, §13.1-1, §13.2;
Stojanovic and Preisig 2009, §II].

The group speed is $v_g = d\omega/d(\mathrm{Re}\,k_r)$ [1, §2.4.5, §5.9.2].
Warping maps $t \mapsto \sqrt{t^2 - t_r^2}$ with the weight
$\sqrt{t_w/h(t_w)}$, which conserves energy. The default warped length and
the sinc reader are eqs. 13-14 and C12 of [6]; the inverse is eq. 16.
`tone_phasor` solves $A = (E - E^*\rho)/(1-|\rho|^2)$, with $E = 2X/\sum w$
and $\rho = \sum w e^{-4\pi i f t}/\sum w$. This is the weighted
least-squares fit of a real sinusoid at a known frequency [7, Algs. 9.2-9.3].
`fractional_delay_taps` is the window method of FIR design with a Kaiser
window [3, §4.9.2, §4.10.5]. The Hilbert part of `arrival_impulse_response`
is the same method cut to its record [3, §4.9.2], with the margin tapered
by a half Hann window. `apply_impulse_response_blocks` uses
overlap-and-add [3, §4.9.4]; its default FFT length
`next_fast_len(max(8M, 65536))` is uacpy's choice.

1. F. B. Jensen, W. A. Kuperman, M. B. Porter, H. Schmidt, *Computational Ocean Acoustics*, 2nd ed., Springer, 2011.
2. M. A. Ainslie, *Principles of Sonar Performance Modelling*, Springer, 2010.
3. D. A. Abraham, *Underwater Acoustic Signal Processing*, Springer, 2019.
4. T. S. Rappaport, *Wireless Communications*, 2nd ed., Prentice Hall, 2002.
5. J. G. Proakis, M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.
6. J. Bonnel, A. Thode, D. Wright, R. Chapman, *JASA* 147(3), 1897-1926, 2020, after Le Touzé et al. (2009).
7. S. M. Kay, *Fundamentals of Statistical Signal Processing*, Vol. III, Prentice Hall, 2013.

## Gotchas

- **Two conventions; do not mix them.** These functions use unscaled taps:
  `impulse_response_from_transfer_function`,
  `transfer_function_from_impulse_response` and `apply_impulse_response`.
  `synthesize_time_series`, `Field.impulse_response` and
  `Field.to_transfer_function` use spectral densities. Each pair round-trips;
  mixing them is off by $f_s$ while the phase stays right.
- **Records wrap.** With $\Delta f = 62.5$ Hz (a 16 ms record), a 20 ms
  arrival lands at 4.000 ms, and nothing shows it. Start the record a
  little before $r/c_{\max}$. A 5 km channel on a 0.25 Hz grid, started at
  0, is 83 % pure delay.
- **Sub-sample placement.** A two-tap linear split is a lowpass: −3.0 dB at
  $0.25f_s$ and −10.2 dB at $0.40f_s$. The windowed sinc of
  `impulse_response` is flat to about 0.01 dB below $0.35f_s$ (−0.58 dB at
  0.40, −4.1 dB at 0.45, −11 dB at 0.48). `arrival_impulse_response` holds
  the band to the Nyquist frequency. `fractional=False` errs by up to half a
  sample, which is tens of degrees of carrier phase.
- **Taps cannot rotate low frequencies.** On a finite record the Hilbert
  part reaches $-i\,\mathrm{sgn}(f)$ only above about 1/margin: 188 Hz for
  the 256-sample margin at 48 kHz. Through a lone quarter-turn arrival, a
  4-cycle 50 Hz pulse comes out off by 0.55 of its peak with
  `arrival_impulse_response`, and by 1.7e-5 with
  `simulate_arrival_reception`. At 10 kHz both stay within 2e-7.
- **Geometric is not received amplitude.** Take a 1 km near-bottom link at
  40 kHz. On the geometric column, a 3161 m surface bounce reads 20 dB
  above a 1000 m bottom bounce. With its 41 dB of absorption applied
  (`received_amplitudes`), it reads 7.5 dB below. A negative amplitude is
  refused: the sign belongs in `phases`.
- **Bins are not frequencies.** Most `linspace` grids, and every default
  BROADBAND grid, are offset from the `rfft` bins, so a bare `rfft` returns
  `H` leaked onto a shifted axis: pass `frequencies=`. Dropping the
  `t_start` rotation leaves the magnitude exact, but the two-path round
  trip then errs by 3.16. Interpolating `H` between samples scales an
  arrival by $|\cos(\pi\tau\Delta f)|$, 10.3 dB at $\tau\Delta f = 0.4$. A
  tone read at the nearest bin is off by −0.056 dB and 18° a tenth of a bin
  away, and by −1.418 dB and 89.8° at half a bin; `tone_phasor` avoids
  this. `channel_response` and `impulse_response_from_transfer_function`
  are not exact inverses: 1.8e-4 peak error for 40 taps.
- **Spread measures.** `ptp(delays)` follows the faintest last path. On a
  1 km bottom-to-bottom path at 40 kHz it exceeds the rms spread by more
  than two orders of magnitude. The 0.999 of `energy_support` leaves the
  energy 30 dB down outside the span. The `synthesis_band` margin of 1.2
  is uacpy guidance; a band loss or an exposure needs 2 or more
  ($\Delta\tau\,\Delta f < 0.5$).
- **Incoherent TL is not broadband loss.** Bellhop sums ray intensities
  ([2, eq. 11.47], "incoherent" in the ray sense, not valid within a few
  wavelengths of the surface), and Kraken sums modes [1, eq. 5.18]. Both
  approximate the band average that `broadband_loss` computes.
- **Group speed from a model file.** KRAKEN stores $k_r$ as `COMPLEX*8`.
  Refining a 40-point 30-70 Hz sweep to 400 points makes float64 9x more
  accurate but float32 9x worse. `modal_group_speeds` warns and names a
  better step (3.3x better at the median over 30 tests). $v_g$ dips
  through the Airy minimum while $k_r$ climbs [1, Fig. 2.28b].
- **Warping.** `range` and `sound_speed` are trial values: [6] warps all
  its data at 10 km and 1500 m/s. The time origin matters: too early
  spreads the modes, and too late separates them but loses mode 1.
  `oversample=1` falls below that paper's Nyquist bound (eq. C8), and a
  white-noise round trip then loses 46.5-60.5 % with `'linear'`. The
  default length loses 15.6-20.6 % with `'linear'` and 0.0036-0.0067 %
  with `'sinc'`. `'sinc'` costs O(N·K), about 400 ms against 0.25 ms at
  n = 2048, and makes `oversample=1` worse (65 % against 58 %).

```{api-page}
```
