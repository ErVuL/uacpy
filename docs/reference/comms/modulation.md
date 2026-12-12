# Modulation and pulse shaping

Bits to symbols and back (PSK, QAM, DPSK, FSK), root-raised-cosine pulse
shaping and matched filtering, and the mix to and from a carrier.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy import comms

bits = np.random.default_rng(0).integers(0, 2, 400)
mod = comms.Modulator('16qam')
symbols = mod.modulate(bits)

fs, fc, sps = 48000.0, 12000.0, 8
x = comms.upconvert(comms.pulse_shape(symbols, sps), fs, fc)    # real passband
y = comms.rrc_matched_filter(comms.downconvert(x, fs, fc), sps)
rx = y[8 * sps::sps][:symbols.size]     # skip the filters' delay, span*sps
print(x.dtype, symbols.size, bool(np.array_equal(mod.demodulate(rx), bits)))
```

## Pitfalls

- **Scale before slicing.** Decisions are taken against the constellation at
  its unit average energy. An amplitude-scaled QAM input decodes to the wrong
  rings with no warning, so restore the scale first; the equalizers and the
  OFDM chain do. A common gain leaves PSK unchanged.
