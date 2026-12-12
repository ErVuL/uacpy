# Field

`Field` is the result most runs return: a pressure or loss map, a broadband
transfer function, a time series, and every map derived from them.

## Theory

A received spectrum's level is the sound-exposure spectral density [1]. With
$X(f)$ the transform of the trace $p(t)$ (`rfft` times `dt`),

$$
\int p^2\,dt = \int_0^\infty E_f\,df , \qquad E_f = 2\,|X(f)|^2 ,
$$

counted once at 0 Hz and at the Nyquist frequency, which have no negative
twin; `dB` is $10\log_{10}(E_f / 1\ \mu\mathrm{Pa^2\,s/Hz})$.

A reduced time axis opens each range's record at the earliest arrival the
fastest speed $c$ allows, $t_{\min} \le r/c$ [2, eq. 8.15], so the axis is
$t - |r|/c$, the same at every range.

[1] A. D. Pierce, *Acoustics: An Introduction to Its Physical Principles and
Applications*, 3rd ed., Springer, 2019, §2.8.2.

[2] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed., Springer, 2011, §8.2.1.3.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

A free-field transfer function over a band, read three ways: its loss in dB,
one tone at one cell, and the signal a receiver gets.

```python
import numpy as np
import uacpy
from uacpy.analytic import free_field

source = uacpy.Source(depths=50.0, frequencies=np.arange(100.0, 401.0, 10.0))
receiver = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9),
                          ranges=np.linspace(100.0, 1000.0, 10))
H = free_field(source, receiver)       # H(f) over (depth, range, frequency)
print(H.axes, H.dB.shape)              # .dB of complex pressure is TL

tone = H.at(frequency=200.0)           # nearest sample; the axis moves to pinned
print(tone.pinned, round(float(tone.at(depth=50.0, range=1000.0).dB), 1))

pulse = np.hanning(64) * np.sin(2 * np.pi * 250.0 * np.arange(64) / 4000.0)
# free_field stamps no sound speed, so place the 1/Δf = 0.1 s record by hand:
# open it before the arrival at r/c = 1000/1500 = 0.67 s.
trace = H.to_time_trace(depth=50.0, range=1000.0, source_waveform=pulse,
                        sample_rate=4000.0, t_start=0.6)
trace.plot()
```

![The pulse at 50 m depth and 1 km range, arriving at 0.67 s](../figures/field_trace.png)

## Pitfalls

- **An untagged real map reads as transmission loss**, so build real linear
  magnitudes with `unit='Pa'`. `unit == 'dB'` does not say which way is
  louder; `max`, `loudest_along` and `view('level')` do.
- **A synthesis record is $1/\Delta f$ long and circular.** An arrival later
  than that folds onto the start and leaves nothing at the end: only the
  arrivals tell (`Arrivals.synthesis_band`).
- **Exposure and peak take the source level in the waveform.** Scale it
  first ([how](../signal/generate.md#pitfalls)).
- **Remove the bulk delay before reading a phase** (`remove_delay`). A delay
  $\tau$ is unambiguous on a step $\Delta f$ only for $\tau < 1/(2\Delta f)$,
  so two models on different grids alias differently.
