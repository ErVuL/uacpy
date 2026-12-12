# OFDM

Cyclic-prefix blocks, Schmidl & Cox sync, pilot channel estimation and
per-subcarrier equalisation; `OFDMTransmitter` and `OFDMReceiver` assemble them.

## Theory

With $L = N/2$ for $N$ subcarriers, the Schmidl & Cox sums are
$P(d) = \sum_{m=0}^{L-1} r^*_{d+m} r_{d+m+L}$ and
$R(d) = \sum_{m=0}^{L-1} |r_{d+m+L}|^2$. The timing metric is
$M(d) = |P(d)|^2/R(d)^2$ [1, eqs. 5, 7, 8]. Two identical halves give
$M = 1$, and the preamble shows as a plateau as long as its cyclic prefix
[1, Fig. 3]. The carrier offset is $\arg P/(2\pi L)$ cycles per sample. Noise
lowers the plateau: at a per-sample SNR $g$ each half carries a signal
fraction $g/(1+g)$, so the plateau sits near $(g/(1+g))^2$, 0.25 at 0 dB.

Per subcarrier, the MMSE weight is the zero-forcing one times the positive
real factor $|H|^2/(|H|^2 + N/S)$ [2, §6.8.5, eq. 6.8.29]. With a hard
slicer every PSK decision is therefore the same, and QAM decisions are
slightly worse, since the estimate is biased toward zero and outer points
fall inward. MMSE pays only with soft decisions or bias removal, which this
receiver does not do.

[1] T. M. Schmidl, D. C. Cox, "Robust frequency and timing synchronization for OFDM", *IEEE Trans. Commun.* 45(12), 1613-1621, 1997.

[2] D. G. Manolakis, V. K. Ingle, S. M. Kogon, *Statistical and Adaptive Signal Processing*.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy import comms

nsc, cp = 64, 16
blk = nsc + cp
rng = np.random.default_rng(0)
data = comms.psk_qam_modulate(rng.integers(0, 2, 8 * nsc), 'qpsk')   # 4 blocks
pilot = comms.psk_qam_modulate(rng.integers(0, 2, 2 * nsc), 'qpsk')
frame = np.r_[comms.schmidl_cox_preamble(nsc, cp),
              comms.ofdm_symbol(pilot, nsc, cp),
              comms.ofdm_modulate(data, nsc, cp)]

h = [1.0, 0.3j, 0.0, 0.2]                              # shorter than the CP
rx = comms.remove_cfo(comms.apply_channel(frame, h), -0.002)   # add a CFO
rx = comms.awgn(np.r_[np.zeros(50), rx], 25.0, rng=rng)

start, cfo = comms.schmidl_cox_sync(rx, nsc)           # a little before 50
x = comms.remove_cfo(rx[start:], cfo)
H = comms.estimate_channel(x[blk:2 * blk], pilot, nsc, cp)
y = comms.ofdm_demodulate(x[2 * blk:6 * blk], nsc, cp, channel_response=H)
c = comms.constellation('qpsk')
print(start, round(cfo, 4),
      comms.symbol_error_rate(reference=data, received=comms.slicer(y, c)))
```
