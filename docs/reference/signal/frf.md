# Frequency-response estimation

A system's transfer function from input and output records: Welch H1/H2 with
coherence, the empirical estimate, its period average, or a least-squares FIR fit.

## Theory

For jointly stationary input and output the frequency response is the
cross-spectrum over the input autospectrum, $H = S_{yx}/S_{xx}$
[1, §5.4.2], here $H_1 = S_{xy}/S_{xx}$ with scipy's
$S_{xy} = E[X^* Y]$, unbiased by output noise; $H_2 = S_{yy}/S_{yx}$ is
unbiased by input noise, and the coherence $|S_{xy}|^2/(S_{xx}S_{yy})$ is
the share of the output linearly explained by the input. A block of
measurements is averaged as a two-channel analyser does: the spectra
first, $\sum X^* Y / \sum |X|^2$ for the ETFE (Jacobsen & Juhl,
*Fundamentals of General Linear Acoustics*, App. B.6.2 and B.7.3), not
the mean of the ratios.

`lsfir` scores each order $m$ (taps) on $V = \mathrm{SSE}/N$ over the
$N$ output samples: AIC $\log V + 2m/N$ (Akaike 1974), FPE
$V(1 + m/N)/(1 - m/N)$ (Akaike 1969), BIC $\log V + m\log N/N$ (Schwarz
1978), as Ljung gives them (*System Identification*, 2nd ed., 1999,
§16.4); and Mallows' $C_p = \mathrm{SSE}/\sigma^2 - N + 2p$
(*Technometrics* 15, 1973), counted here with $p = m + 1$, with $\sigma^2$ the residual variance of a
reference fit at order $\max(2, N/4)$, capped at `max_order` and $N - 1$
(uacpy's choice: Mallows takes the full set of regressors).

[1] D. G. Manolakis, V. K. Ingle and S. M. Kogon, *Statistical and
Adaptive Signal Processing*, McGraw-Hill, 2000.

## API

```{api-page}
```

## Example

```python
import numpy as np
from scipy.signal import lfilter
from uacpy.acoustic_signal import FRF

fs = 8000.0
rng = np.random.default_rng(0)
x = rng.standard_normal(2 ** 15)
y = lfilter([1.0, 0.6, -0.2], [1.0], x) + 0.01 * rng.standard_normal(x.size)

welch = FRF('welch', nperseg=1024).compute(x, y, fs)
fir = FRF('lsfir', order='AIC', nperseg=1024).compute(x, y, fs)
print(fir.order, np.round(fir.impulse_response[:3], 2))
print(float(np.max(np.abs(welch.transfer_function - fir.transfer_function))) < 0.05)
```
