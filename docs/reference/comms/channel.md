# Channel simulation

Noise at a chosen SNR or Eb/N0, static multipath taps, pulse-shaped
symbol-rate taps, and Rayleigh or Rician fading.

## Example

```python
import numpy as np
from uacpy import comms

fs = 1000.0                                          # one sample per symbol
h = comms.multipath_channel([1.0, 0.5j], [0.0, 0.003], sample_rate=fs)
symbols = comms.psk_qam_modulate(np.random.default_rng(1).integers(0, 2, 200), 'qpsk')
y = comms.apply_channel(symbols, h)
snr_dB = comms.ebn0_to_snr_dB(10.0, bits_per_symbol=2, symbol_rate=fs,
                              sample_rate=fs)
r = comms.awgn(y, snr_dB, rng=np.random.default_rng(2))
print(h.size, round(float(snr_dB), 2), r.size)

# The same two paths as the equalizer sees them, through the raised cosine
ch = comms.pulse_shaped_taps([1.0, 0.5j], [0.0, 0.0025], symbol_rate=fs)
print(ch.taps.size, float(ch.delays[0]))

H = comms.fading_taps(2, 4096, 2.0, sample_rate=fs, rng=np.random.default_rng(3))
print(H.shape)
```

## Gotchas

- **The SNR of `awgn` is over the whole sampled band.** For an oversampled
  signal of bandwidth $B$, the SNR inside $B$ is higher by
  $10\log_{10}(f_s/B)$ for a complex signal ($B$ two-sided), or by
  $10\log_{10}(f_s/2B)$ for a real one. A complex RRC baseband at `sps=8`,
  `rolloff=0.25` reads 8.06 dB above `snr_dB` in-band (8.07 dB measured).
  At one sample per symbol, as `simulate_link` runs, the two coincide.
  `ebn0_to_snr_dB` makes the conversion.
- **`reference_power`.** Set it when the array holds more than the signal
  the SNR describes, such as a beacon inside a longer record or one with
  its echoes added. Use the power of that signal alone, for example
  `np.mean(np.abs(clean)**2)`.
- **Taps from a model.** `multipath_channel` is an integer-tap FIR. For a
  channel from Bellhop, `Arrivals.channel_taps` does the carrier rotation
  and the pulse. With `pulse='nearest'`, it is `multipath_channel` called
  on the rotated gains $a_i e^{i\phi_i} e^{-2\pi i f_c \tau_i}$, with the
  delays re-referenced to the earliest. Here $a_i e^{i\phi_i}$ is the
  received complex amplitude at $f_c$, which is `received_amplitudes` when
  $f_c$ is the traced frequency.
- **Pulse, not interpolation.** A symbol-rate equalizer sees the transmit
  filter, the channel and the receive filter together, so
  `pulse_shaped_taps` lays each arrival down as the pulse. The windowed sinc
  of `impulse_response` interpolates a band-limited sample and is the wrong
  placement for this purpose. The delays are used as given: subtract the
  first arrival yourself. A negative delay is refused because the grid opens
  only `span/2` symbols before 0.
- **`ChannelTaps` puts the taps before the delays.** Elsewhere the package's
  `(axis, values)` pairs put the axis first. Read its fields by name. Tap 0
  sits at `delays[0]`, on the pulse's leading skirt, so the first arrival
  reaches the output of `apply_channel` `-delays[0]*symbol_rate*sps` samples
  in. Its frequency response is
  `uacpy.acoustic_signal.channel_response(taps)` at the taps' rate,
  `symbol_rate * sps` Hz.
- **`apply_channel` cost.** It uses FFT overlap-add, and the direct sum
  below 19 taps, so it costs $O(N\log M)$. Pass a signal too long to hold
  in blocks to `uacpy.acoustic_signal.apply_impulse_response_blocks`.
- **Fading statistics.** The flat Doppler spectrum is uacpy guidance. The
  unit power is an ensemble average, not the power of one realisation. With
  `doppler_shift_max=0` only the DC bin survives, so each tap is one
  complex-Gaussian draw held over the block. The Doppler band spans
  $2 f_d N/f_s$ DFT bins, the process's degrees of freedom. Below 8 (uacpy
  guidance) the envelope is not Rayleigh, and `fading_taps` warns.
- **Input-time gains.** `apply_fading_channel` reads a gain at the input time
  of the sample it delays. The textbook tap-delay line reads it at the
  output time, `taps[i, n] x[n - d_i]`. The two differ by a shift of $d_i$
  samples in each gain history. For `fading_taps` gains, which are
  stationary and independent, the statistics are the same. For a
  deterministic gain history, the shift is the difference.

```{api-page}
```
