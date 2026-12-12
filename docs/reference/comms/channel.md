# Channel simulation

Noise at a chosen SNR or Eb/N0, static multipath taps, pulse-shaped
symbol-rate taps, and Rayleigh or Rician fading.

## API

```{api-page}
```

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

## Pitfalls

- **The SNR of `awgn` is over the whole sampled band.** For an oversampled
  signal of bandwidth $B$, the SNR inside $B$ is higher by
  $10\log_{10}(f_s/B)$ for a complex signal ($B$ two-sided), or by
  $10\log_{10}(f_s/2B)$ for a real one. At one sample per symbol the two
  coincide. `ebn0_to_snr_dB` makes the conversion.
- **`ChannelTaps` puts the taps before the delays.** Read its fields by
  name. Tap 0 sits at `delays[0]`, on the pulse's leading skirt, so the
  first arrival reaches the output of `apply_channel`
  `-delays[0]*symbol_rate*sps` samples in.
