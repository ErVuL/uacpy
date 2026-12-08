# JANUS

The JANUS baseline packet (STANAG 4748): the 64-bit packet, its coding, the
FH-BFSK waveform, and a receiver that detects, Doppler-compensates and
decodes it, after the CMRE janus-c reference.

## Example

```python
import numpy as np
from uacpy import comms

packet = comms.JanusPacket(class_id=16, app_type=1)
x = comms.janus_transmit(packet, sample_rate=48000.0, wakeup=True)

rng = np.random.default_rng(0)
rec = np.r_[np.zeros(9600), x, np.zeros(9600)]
rec = comms.awgn(rec, 0.0, reference_power=float(np.mean(x ** 2)), rng=rng)

got, reception = comms.janus_receive(rec, 48000.0)
print(got == packet, reception.crc_ok, reception.detected, reception.start)
```

## Gotchas

- **Chip envelope.** The chip lasts `1/FSw`, 6.25 ms in the initial band.
  The standard says "While the chip amplitude envelope should be nominally
  square, a Tukey window may optionally be applied to smoothly modulate the
  initial and final 2.5% of the window" (Potter et al. 2014, §II.I).
  `window='boxcar'`, the default, is that nominal square chip. `'tukey'` is
  the option: the Tukey (tapered-cosine) window over 5 % of the chip, 2.5 %
  at each end, as the CMRE reference's external:utils/tukey_window.c
  computes it, which softens the edge transient a rectangular chip radiates.
  The CMRE reference tapers too, but differently.
  external:modulator.c:78-90 puts a Hamming half-taper over `lt/16`
  samples (6.25 %) at each end, from 0.08 rather than from 0. Neither
  setting is therefore sample-identical to it, and the two differ only over
  the outer few percent of each chip.
- **Sample at twice the band edge.** `sample_rate` must be at least
  `2*(fc + bandwidth/2)`. An aliased waveform cannot be detected
  downstream, because the loopback demodulator correlates with the same
  aliased tone kernels and decodes it cleanly. A recording sampled lower
  holds the upper tones aliased, and the detector would search it for tones
  it cannot hold.
- **A start is always found.** The recording is resampled once to a
  canonical rate (whole samples per chip), and `start` is mapped back to the
  input. On any recording longer than one Goertzel frame and the 32-chip
  alignment span, the detector returns a start: the statistic's argmax when
  nothing crosses the GO-CFAR threshold. Noise alone yields a spurious
  candidate. Its 2-point max filter across columns (CMRE `chips_alignment`)
  lets the peak sit up to one quarter-chip column before the preamble.
- **`crc_ok` is the test.** A frame that runs past the end of the recording
  is not decoded. Neither is one none of whose data chips favours a tone,
  such as a silent stretch: chips without a vote would leave the decoder the
  all-zero packet, whose CRC-8 is valid. A chip holding a non-finite sample
  has no vote either. On noise alone, 6 of 12 white-noise records (2 s and
  6 s at 48 kHz) gave `bits=None` and the other 6 decoded with
  `crc_ok=False` (measured), so a loop over a stream reads both as "no
  packet". Near the decoding threshold every correct decode is found
  without a crossing, so `detected` says which way a packet was found and
  `crc_ok` remains the test of the bits.
- **`start=` skips Doppler.** It bypasses the detector and the Doppler
  compensation, so use it only on a clean, Doppler-free recording.
- **Sound speed.** 1540 m/s reproduces the CMRE janus-c reference, which
  hard-codes it in the detector's Goertzel window and in the Doppler search
  (external:chips_alignment.c:143, external:doppler.c:108). uacpy defaults
  to 1500 m/s.

```{api-page}
```
