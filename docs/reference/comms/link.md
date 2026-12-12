# Links, transceivers and error rates

Error rates and their AWGN theory, the symbol-spaced link simulator and its
sweeps, and the single-carrier and OFDM transmitter-receiver pairs.

## Theory

`ber_theory` follows [1]. With $k = \log_2 M$ and
$\gamma = E_b/N_0$, the M-PSK symbol error is
$P_M = 2Q(\sqrt{2k\gamma}\sin(\pi/M))$ (eq. 4.3-17). For square M-QAM it is
$P_M \approx 4(1 - 1/\sqrt M)\,Q(\sqrt{3k\gamma/(M-1)})$ (eqs. 4.3-29 into
4.3-27), dropping the second-order term. Both are nearest-neighbour
approximations; for BPSK and QPSK `ber_theory` returns the exact bit error
rate $Q(\sqrt{2\gamma})$. Dividing by $k$ gives the bit
error rate only under Gray mapping (eq. 4.3-20): adjacent points differ in
one bit, so the dominant symbol error costs one of $k$ bits.
`constellation` is Gray-mapped throughout. The two non-coherent binary
modems have exact forms. Binary DPSK with differential detection gives
$P_b = e^{-\gamma}/2$ (§4.5-5). Orthogonal binary FSK detected by tone
energy gives $P_b = e^{-\gamma/2}/2$ (§4.5-3, $M = 2$). Both match the
package's demodulators in simulation.

[1] J. G. Proakis, M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.

## API

```{api-page}
```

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

## Pitfalls

- **`simulate_link` convolves symbols.** It applies no pulse shaping and no
  matched filter, so the taps must be the channel at the decision
  instants, with the raised cosine folded in: `Arrivals.channel_taps` at
  `sps=1`. A root-raised-cosine half alone (`'rrc'`) is the wrong channel
  here. Pass a `ChannelTaps` whole: its `.taps` alone have no delay axis
  and give symbols `span/2` positions late.
