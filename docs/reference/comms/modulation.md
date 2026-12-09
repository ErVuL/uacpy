# Modulation and pulse shaping

Bits to symbols and back (PSK, QAM, DPSK, FSK), root-raised-cosine pulse
shaping and matched filtering, and the mix to and from a carrier.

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

## Gotchas

- **Scale before slicing.** Decisions are taken against the constellation at
  its unit average energy. An amplitude-scaled QAM input decodes to the wrong
  rings with no warning, so restore the scale first; the equalizers and the
  OFDM chain do. A common gain leaves constant-modulus PSK unchanged.
  `slicer` and `psk_qam_demodulate` search in blocks, so their memory is
  bounded whatever the record length.
- **DPSK** needs no carrier-phase reference and tolerates a slow phase drift.
  Its first symbol is the reference, so `n` symbols carry `n - 1` symbols of
  bits.
- **FSK tones.** The correlators are orthogonal only when the tones are a
  whole number of cycles apart over one symbol as sampled,
  `round(symbol_duration * sample_rate)` samples. The tone spacing must be a
  multiple of `1/symbol_duration`. `ber_theory('bfsk', ...)` assumes this.
  `fsk_modulate` does not keep the phase continuous between symbols.
- **Pulse footing.** `rrc_pulse` is unnormalised: its peak is
  $1 - \beta + 4\beta/\pi$ and its energy is not one. To put it on the
  unit-energy footing of `rrc_filter`, divide by the root energy of its
  samples on the same grid. `Arrivals.channel_taps` evaluates `rrc_pulse` at
  $kT - \tau_i$, a tap at a delay that is not a whole number of samples.
- **The raised cosine is what the receiver sees.** `rc_pulse` is the transmit
  root raised cosine convolved with its matched filter. It is zero at every
  non-zero integer `t`, the Nyquist property (Oppenheim, Willsky & Nawab,
  *Signals and Systems*, §8.6.2). Between integers, it gives the
  inter-symbol interference that a path delayed by a fraction of a symbol
  leaves. `Arrivals.channel_taps` samples it for its symbol-spaced (`sps=1`)
  taps.
- **Unit-gain mixing.** `upconvert` emits $\mathrm{Re}\{b e^{j\omega n}\}$, so
  `downconvert`'s factor 2 gives $b + b^* e^{-2j\omega n}$. The low-pass part
  is $b$ itself, and the image is left for the matched filter.
- **Defaults.** `rolloff=0.25` and `span=8` are uacpy guidance. The output
  of `pulse_shape` followed by `rrc_matched_filter` is delayed by
  `span * sps` samples.

```{api-page}
```
