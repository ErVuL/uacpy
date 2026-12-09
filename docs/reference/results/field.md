# Field

`Field` is the result most runs return: a pressure or loss map, a broadband
transfer function, a time series, and every map derived from them.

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
print(trace.axes, trace.unit, trace.n_times)
```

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

## Gotchas

- **The axes say what a Field holds.** Complex over `(depth, range)` is
  narrowband pressure, real is TL in dB; a `frequency` axis makes `H(f)`, a
  `time` axis `p(t)`; a leading `source_depth` axis holds one unit-amplitude
  field per source depth, which `superpose` sums. The canonical order is
  `source_depth, depth, range, frequency` (or `time`).
- **`data` is writeable, and the views share it.** `field.data *= k`
  rescales the field and what `.p` and `.dB` return afterwards; the
  constructor copies its input, so the caller's array never reaches the
  Field. `.dB` of real data aliases `data` in its dtype (float32 from a
  `.shd` file): take `np.asarray(field.dB, dtype=float)` where it matters.
- **An untagged real map reads as transmission loss**, so build real linear
  magnitudes with `unit='Pa'`. TL and OASS reverberation (OASES writes
  $-10\log_{10} E[|p_{scat}|^2]$) are losses, every other dB kind a level:
  `unit == 'dB'` does not say which way is louder; `max`, `loudest_along`
  and `view('level')` do.
- **Interpolation needs a resolved carrier.** `eval` and `resample_to` of a
  coherent field need samples under a quarter wavelength on every axis they
  interpolate (measured: +2.6 dB from range, +1.4 dB from depth, +4.9 dB
  from both, the phase corrupted) and a frequency step under $c/(4r)$ at the
  farthest range; a phase map needs under half a wavelength. Interpolating
  TL in dB smooths the nulls. `at` returns a stored sample.
- **A synthesis record is $1/\Delta f$ long and circular.** An arrival later
  than that folds onto the start and leaves nothing at the end: only the
  arrivals tell (`Arrivals.synthesis_band`, `margin=2` or more for an energy
  product). `truncate_response` sees only energy still live in the far half
  of the record.
- **Keep `window='boxcar'` for a level.** A band window is a filter across
  the band: under `'hann'` a 5-cycle 500 Hz burst over 25 Hz–4 kHz reads
  17.1 dB low in SEL, a peak moves, and `to_transfer_function` of the trace
  is off by up to 100 % at the band edges. Use `'hann'` to look at `h(t)`
  without the band-edge ringing.
- **Exposure and peak take the source level in the waveform.** For SL in
  dB re 1 µPa² m², scale the waveform to an rms of `1e-6 * 10**(SL/20)` Pa.
  A waveform of unit energy, $\int u^2 dt$ = (1 µPa)²·1 s, gives the
  propagation term instead, to which an energy source level
  $\mathrm{ESL} = \mathrm{SL} + 10\log_{10} T$ adds: adding ESL to the
  rms-scaled result counts $120 + 10\log_{10} T$ dB twice.
- **SEL and peak are a pair.** Exposure criteria for impulsive sound are
  stated as "frequency-weighted SEL and unweighted peak sound pressure
  level", with "exceeding either threshold by the specified level ...
  sufficient to result in the predicted TTS or PTS" (Southall et al.,
  *Marine Mammal Noise Exposure Criteria*, 2019). Neither substitutes for
  the other: SEL integrates the whole transmission, the peak reads its
  single loudest excursion.
- **Pass `broadband_loss` the waveform, not an interpolated `rfft`.**
  Interpolated onto the axis, an `rfft` is 43–75 % off in $S(f)$ for
  ordinary waveforms, over 100 % half a bin off; `source_waveform=` keeps
  `SEL = ESL - loss` exact.
- **Derive particle velocity on the run's own grid.** Run on
  `sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)`, `h`
  about λ/50 at the top frequency and the slowest speed, and derive with
  `receiver=sensors`. `v_z` is as good as the engine's vertical structure:
  against a Pekeris field, relative to its own size, Kraken's, Scooter's and
  OASP's were within 0.2 dB, RAM's 1.3–2.5 dB, Bellhop's 4.7–9 dB.
- **Remove the bulk delay before reading a phase.** A delay $\tau$ is
  unambiguous on a step $\Delta f$ only for $\tau < 1/(2\Delta f)$, so two
  models on different grids alias differently; `plot_transfer_function`
  wraps its phase every $1/\tau$ Hz, and at `synthesis_band`'s default
  margin 1.2 draws the modulus critically sampled.

```{api-page}
```
