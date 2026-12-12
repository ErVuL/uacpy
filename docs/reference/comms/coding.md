# Coding and framing

Bytes to bits and back, CRC-32 framing, convolutional coding with Viterbi
decoding, block interleaving and direct-sequence spreading.

## API

```{api-page}
```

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
