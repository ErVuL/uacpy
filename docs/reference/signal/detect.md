# Detection and matched filtering

Compress a received record against its replica, normalise it by the
background, and threshold it at a false-alarm probability.

## Theory

The narrowband ambiguity function is
$\chi(\tau,\nu) = \sum_t s(t)\,s^*(t-\tau)\,e^{j2\pi\nu t}$ divided by the
signal energy, 1 at the matched peak [1, §8.3.2.1, where $\nu$ has the
other sign].

With $T = Y/\hat\lambda$ and $L$ independent exponential training cells,
cell averaging gives $P_f = (1 + h/L)^{-L}$, so $h = L\,(P_f^{-1/L} - 1)$,
which tends to $-\ln P_f$, the known-noise threshold, as $L$ grows
[1, §8.6.1.1]; Barkat thresholds the sum, $h = L\,T_B$ [2, §11.3,
eqs. 11.17-11.18]. The order statistic of rank $k$ gives
$P_f = \prod_{l=1}^{k} [1 + h/(L-l+1)]^{-1}$ [1, eq. 8.372]; uacpy
solves it by root finding, and its default rank $\lceil 3L/4 \rceil$ is
Abraham's (§8.6.3.3).

For a Gaussian-fluctuating signal, $P_D$ at SNR $S$ is $P_f$ at the
threshold $h/(1+S)$ (eqs. 8.354, 8.376), so the SNR needed is
$h_f/h_d - 1$ against $\ln P_f/\ln P_d - 1$ with a known background
(eq. 2.75), and

$$
\mathrm{loss} = 10\log_{10}\frac{h_f/h_d - 1}{\ln P_f/\ln P_d - 1},
$$

eq. 8.356 for cell averaging [1, §8.6.1.3]. The deterministic signal is
close to it (Fig. 8.25) and is not computed.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy.acoustic_signal import (lfm_chirp, pulse_compression,
                                   cfar_normalize, cfar_threshold)

fs = 8000.0
replica = lfm_chirp(1000.0, 2000.0, 0.05, sample_rate=fs)
rng = np.random.default_rng(1)
received = 0.3 * rng.standard_normal(4000)
received[1200:1200 + replica.size] += replica          # echo at 0.15 s

lags, y = pulse_compression(received, replica, fs)
statistic = cfar_normalize(np.abs(y) ** 2, n_training=32, n_guard=4)
h = cfar_threshold(1e-4, n_independent=32)
print(round(lags[np.nanargmax(statistic)], 3), np.nanmax(statistic) > h)
```

## Pitfalls

- **`n_independent` is not `n_training`.** The thresholds count independent
  cells; an oversampled window holds fewer. Pass the equivalent count
  $L_{eq} = 2 T_{half} W + 2$ for a split window of $T_{half}$ seconds a
  side at bandwidth $W$ [1, eq. 8.339].
- **The thresholds hold for independent exponential training cells that
  share the test cell's mean.** Interferers in them mask a target, and a
  background varying across the window raises the false-alarm rate
  [1, §8.6.2].

[1] D. A. Abraham, *Underwater Acoustic Signal Processing: Modeling,
Detection, and Estimation*, Springer, 2019.

[2] M. Barkat, *Signal Detection and Estimation*, 2nd ed., Artech House,
2005, §11.3.
