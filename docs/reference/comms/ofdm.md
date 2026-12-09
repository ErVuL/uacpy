# OFDM

The OFDM building blocks: blocks with a cyclic prefix, the Schmidl & Cox
preamble for timing and carrier-offset sync, pilot channel estimation and
per-subcarrier equalisation. `OFDMTransmitter` and `OFDMReceiver` assemble
them.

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

1. T. M. Schmidl, D. C. Cox, "Robust frequency and timing synchronization for OFDM", *IEEE Trans. Commun.* 45(12), 1613-1621, 1997.
2. D. G. Manolakis, V. K. Ingle, S. M. Kogon, *Statistical and Adaptive Signal Processing*.

## Gotchas

- **Taps or response, not both.** `channel` takes the impulse response and
  transforms it (`subcarrier_response`). `channel_response` takes the
  frequency response as `estimate_channel` gives it. A frequency response
  handed to `channel` is transformed a second time: SER 0.66 against 0 on
  a 4-tap 16-QAM link (measured).
- **Unshifted grid.** `subcarrier_response` indexes by subcarrier number.
  `uacpy.acoustic_signal.channel_response` centres its grid on 0 Hz, which
  is right for a spectrum but the wrong indexing here. Use it to see which
  subcarriers a channel nulls, or to supply an estimate.
- **Under-CP channels.** A channel longer than `n_subcarriers` is refused.
  One with more than 1 % of its energy beyond the prefix (ISI-to-signal
  above about −20 dB) warns, but is run. The test is the tail's energy, not
  the tap count, so a full-length form of a short channel such as
  `np.fft.ifft(H_est)` passes silently.
- **Nulls and scale.** Both equalizers are `conj(H)/(|H|^2 + eps)`, so a
  nulled subcarrier comes back as zero, unrecoverable either way. `eps`
  scales with $|H|^2$, so a channel in any amplitude unit gives the same
  symbols. A fixed offset would give 16-QAM over a 4-tap channel a BER of
  0.24 at an amplitude of 1e-12 (1e-9 for MMSE), measured. An unloaded
  pilot subcarrier, such as an odd one of the Schmidl & Cox block, is
  estimated as zero.
- **Sync margin.** `schmidl_cox_sync` walks left from the metric's argmax
  to where it falls to 90 % of the peak. That point sits about
  `n_subcarriers/40` samples (7 at 256) before the frame boundary, which
  keeps the FFT window inside the prefix under multipath. Clean-frame yield
  at 20 dB with a 6-sample delay spread was 100 %, against 50 % for a fixed
  one-prefix step back (measured). `OFDMReceiver` caps the margin at half
  the prefix. The prefix length plays no other part in the search.
- **What scores as a preamble.** A window reads 0 where its second half
  carries less than a quarter of its first half's energy (uacpy guidance;
  the paper has no such gate). Otherwise the trailing edge of a loud
  stretch could outscore the preamble. The gate compares the halves of each
  window, so the metric depends on no sample outside it and not on the
  record's units. The peak is taken where the correlation over the larger
  half-energy ranks first: a tone ramping down reads 1.9 on the metric
  alone, against 0.98 on a 20 dB frame's plateau. A tone, or any content
  periodic in `n_subcarriers/2` samples, scores near 1, like the preamble.
- **Threshold.** The default 0.5 (uacpy guidance) loses frames below a few
  dB. At 256 subcarriers it found 0/20 at 0 dB, 11/20 at 2 dB and 20/20 at
  4 dB (measured). Lower it for a coded link that decodes lower, but stay
  above noise: 0.093 at most over 20 white-noise records of 3000 samples.
- **Fixed preamble.** `schmidl_cox_preamble` with `rng` unset draws the same
  sequence every call, so transmitter and receiver agree.

```{api-page}
```
