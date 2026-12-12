# JANUS

The JANUS baseline packet (STANAG 4748), its coding and FH-BFSK waveform, and
a receiver after the CMRE janus-c reference that detects and decodes it.

## API

```{api-page}
```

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

## Pitfalls

- **`crc_ok` is the test.** The detector always returns a start, so noise
  alone can decode to bits. `detected` says only whether the GO-CFAR
  threshold was crossed: near the decoding threshold, correct packets are
  found without a crossing.
