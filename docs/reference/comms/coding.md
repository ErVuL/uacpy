# Coding and framing

Bytes to bits and back, CRC-32 framing, convolutional coding with Viterbi
decoding, block interleaving and direct-sequence spreading.

## Example

```python
import numpy as np
from uacpy import comms

bits = comms.pack_frame(b'hello')       # [length | payload | CRC-32]
code = comms.ConvCode(interleave_depth=8)
coded = code.encode(bits)
print(bits.size, coded.size, code.rate)

# A burst of 6 flipped coded bits: the interleaver spreads it, Viterbi fixes it
coded[100:106] ^= 1
payload, crc_ok = comms.unpack_frame(code.decode(coded))
print(payload, crc_ok)
```

## Gotchas

- **Padding comes back.** The interleaver works on independent
  `depth x depth` blocks and zero-pads to whole blocks, so the coded stream
  grows to a multiple of `depth**2`. An outer layer that pads to whole
  symbols (OFDM) therefore appends only whole zero blocks.
  `ConvCode.decode` without `info_len` returns the payload followed by the
  decoded padding. A framed payload carries its own length, which is what
  `unpack_frame` reads; pass `info_len` for bits that are not framed.
- **Failed frame, not an error.** `unpack_frame` cannot tell a corrupt frame
  from a malformed one. A stream too short, or whose length header does not
  fit, returns `(b'', False)`. Only `crc_ok=True` means the frame arrived
  intact.
- **Viterbi ends in state 0.** The encoder flushes `K - 1` zeros, so the
  traceback starts at state 0, not at the survivor with the smallest metric,
  which noise could move. Every state of a rate-`1/n` binary code has two
  predecessors, so only the branch metrics depend on the rate. The default
  `(0o171, 0o133)` is the K = 7 maximum-free-distance pair.
- **Spreading.** `despread` divides by the code energy `sum(|c|**2)`.
  Dividing by the chip count is the same only for a unit-modulus code.

```{api-page}
```
