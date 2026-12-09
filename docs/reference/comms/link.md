# Links, transceivers and error rates

Error-rate metrics and their AWGN theory, the symbol-spaced link simulator
and its sweeps, and the single-carrier and OFDM transmitter and receiver
pairs.

## Example

```python
import numpy as np
from uacpy import comms

rng = np.random.default_rng(0)
ebn0 = [0.0, 4.0, 8.0]
measured = comms.ber_sweep('qpsk', ebn0, n_bits=20000, rng=rng)
theory = comms.ber_theory_curve('qpsk', ebn0)
print(np.round(measured.ber, 4), np.round(theory.ber, 4))

# Two paths seen at the decision instants, through an RLS DFE
ch = comms.pulse_shaped_taps([1.0, 0.4j], [0.0, 0.0025], symbol_rate=1000.0)
r = comms.simulate_link('16qam', 14.0, channel=ch,
                        equalizer=comms.DFE(forget=0.99), rng=rng)
print(r.ber, round(r.evm, 3))

# Bits to passband and back
tx, rx = comms.Transmitter('qpsk'), comms.CommsReceiver('qpsk')
bits = rng.integers(0, 2, 512)
x = tx.transmit_passband(bits, sample_rate=48000.0, fc=12000.0)
print(bool(np.array_equal(rx.receive_passband(x, 48000.0, 12000.0)[:512], bits)))
```

## Theory

`ber_theory` follows [1]. With $k = \log_2 M$ and
$\gamma = E_b/N_0$, the M-PSK symbol error is
$P_M = 2Q(\sqrt{2k\gamma}\sin(\pi/M))$ (eq. 4.3-17). For square M-QAM it is
$P_M \approx 4(1 - 1/\sqrt M)\,Q(\sqrt{3k\gamma/(M-1)})$ (eqs. 4.3-29 into
4.3-27), dropping the second-order term. Both are exact for BPSK and QPSK
and nearest-neighbour approximations above. Dividing by $k$ gives the bit
error rate only under Gray mapping (eq. 4.3-20): adjacent points differ in
one bit, so the dominant symbol error costs one of $k$ bits.
`constellation` is Gray-mapped throughout. The two non-coherent binary
modems have exact forms. Binary DPSK with differential detection gives
$P_b = e^{-\gamma}/2$ (§4.5-5). Orthogonal binary FSK detected by tone
energy gives $P_b = e^{-\gamma/2}/2$ (§4.5-3, $M = 2$). Both match the
package's demodulators in simulation.

1. J. G. Proakis, M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.

## Gotchas

- **`simulate_link` convolves symbols.** No pulse shaping is applied on the
  way out and no matched filter on the way in. The taps must therefore be
  the channel at the decision instants: symbol-spaced, with the raised
  cosine folded in. That is what `Arrivals.channel_taps` returns at `sps=1`
  (`pulse='rc'`, or `'nearest'` at whole-symbol delays). A
  root-raised-cosine half alone (`'rrc'`) is the wrong channel here. A
  `ChannelTaps` places tap 0 `span/2` symbols ahead of the arrival, and the
  symbols are read from the zero-delay tap on. A bare tap array has no delay
  axis, so `ChannelTaps.taps` passed alone gives symbols `span/2` positions
  late.
- **No equalizer still restores the gain.** Without one, the received
  symbols are divided by the channel's least-squares complex gain over the
  first `n_train` symbols. A QAM decision needs the constellation's scale
  and phase, and 16-QAM through a 0.5 tap decodes at BER 0.25 without the
  gain. On multipath this restores the main path only: the no-equalizer
  baseline. With `channel=None` the symbols are sliced as received, and the
  BER matches `ber_theory`. A `code` lowers the channel $E_c/N_0$ by its
  rate, so `ebn0_dB` stays the information-bit figure.
- **Sweeps.** `ber_sweep` defaults to 50 000 bits, more than
  `simulate_link`'s 20 000, because a curve reaches lower BERs and resolves
  about `1/n_bits`. `BerCurve.plot` marks zero-error points there.
  `DFE.equalize` re-adapts from scratch at each point. `ber_theory_curve`
  describes only an uncoded link with no channel. In `ofdm_ber_sweep` the
  noise is referred to the received payload power. The receiver corrects
  each block's common phase on its own decisions, so a residual CFO error
  loses the later blocks of a long frame. At QPSK, 256 subcarriers and 8 dB
  the BER was 0.006 at 2048 bits, 0.06 at 8192 and 0.20 at 32768
  (measured), hence `frame_bits=2048`.
- **Single-carrier receiver.** The sampling phase is taken once, from the
  earliest preamble alignment that clears the 0.5 gate, and the timing loop
  starts there. The stretch ahead of it, and a record with no detection,
  are tracked from the matched filter's delay `span*sps`. A weaker path
  ahead of the main arrival can take that phase. At 0.3 of the main
  arrival and 80.5 symbols ahead, half the bits were lost with the default
  64-symbol preamble, with or without a DFE, and none with 128 symbols or
  more (measured). A later frame on another sampling phase has only the
  loop's pull-in, several hundred symbols. Without an equalizer the payload
  is taken to start exactly `len(preamble)` symbols after the detected
  start. Delay spread then leaks preamble ISI into the first payload
  symbols, and only a DFE with `pll_gain` tracks a drifting phase. An LMS
  DFE needs about $20N$ training symbols against $2N$ for RLS, so
  `CommsReceiver` warns on a shorter preamble. `Transmitter.to_passband` and
  `CommsReceiver.from_passband` share their `sps`, `rolloff` and `span`
  defaults (uacpy guidance), so a pair left unset matches.
- **OFDM receiver.** It removes the common Doppler scale by resampling,
  then the residual CFO, transforms each block, estimates the channel from
  the pilot and equalizes each subcarrier, correcting each block's common
  phase on its decisions. Every whole block after the pilot is decoded,
  including the zero guard block, which alone adds
  `n_subcarriers * bits_per_symbol` coded bits of noise: slice the bits to
  the payload. In the diagnostics, pass `n_symbols=payload_symbol_count(n)`.
  Otherwise the padding and the guard appear as symbols at the origin.
  `payload_symbol_count` counts the code's `K - 1` flush bits, its rate and
  the interleaver's padding, which are real coded symbols.

```{api-page}
```
