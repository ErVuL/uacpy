# Arrivals and Rays

`Arrivals` and `Rays` are what a ray run returns: the arrival table at each
receiver and the ray paths. `Arrivals` builds the channel from its table:
`H(f)`, the impulse response, the received signal, modem taps and the delay
statistics.

## Example

The eigenrays and arrivals of one receiver in a Pekeris guide, then the
channel they make.

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5))
source = uacpy.Source(depths=50.0, frequencies=1000.0)
receiver = uacpy.Receiver(depths=[30.0], ranges=[2000.0])

bellhop = uacpy.Bellhop()
eigenrays = bellhop.compute_eigenrays(env, source, receiver)
arrivals = bellhop.compute_arrivals(env, source, receiver)

paths = eigenrays.distinct_paths()          # one ray per path
loudest = arrivals.top_n_by_amplitude(5)    # absorption included
H = arrivals.transfer_function(np.linspace(900.0, 1100.0, 201))
print(paths.n_rays, 'paths;', arrivals.n_arrivals, 'arrivals;', H.axes)
print(f"rms spread {arrivals.rms_delay_spread() * 1e3:.2f} ms, "
      f"coherence bandwidth {arrivals.coherence_bandwidth():.0f} Hz")
```

## Theory

The frequency response of a multipath channel is "the weighted sum over the
paths of a complex phase term depending on each path's delay" [1, §3.2.3.2]:

$$
H(f) = \sum_i a_i(f)\, e^{i\phi_i}\, e^{-i 2\pi f \tau_i} ,
\qquad a_i(f_0) = A_i\, e^{\omega_0\, \mathrm{Im}\,\tau_i} ,
$$

$A_i$ the geometric amplitude and $\mathrm{Im}\,\tau_i$ the imaginary travel
time in which Bellhop keeps the volume absorption (`ArrMod.f90:118-125`
writes it as its own field), exact at the trace frequency $f_0$. At another
frequency the loss is scaled by the recorded law: as $\alpha(f)/\alpha(f_0)$
for Thorp and Francois-Garrison and linearly in $f$ for a constant dB/λ law
(both exact), linearly for a Biological layer (an approximation) and for a
list with no law. A `BROADBAND` Bellhop run on the same grid reproduces
`transfer_function` to floating-point.

A modem at carrier $f_c$ sampling at $T = 1/(\mathrm{sps}\cdot R)$ sees the
taps

$$
h[k] = \sum_i a_i(f_c)\, e^{i\phi_i}\, e^{-i 2\pi f_c \tau_i}\, g(kT - \tau_i) ,
$$

the sparse tap-delay line with per-path gains and delays [2, §II], and the
tapped-delay-line model of a frequency-selective channel, taps spaced $1/W$
for a signal of bandwidth $W$ [3, §13.5-1]. In uacpy's $e^{+i\omega t}$
convention a burst $\mathrm{Re}\{b(t)\,e^{i2\pi f_c t}\}$ arrives as
$\mathrm{Re}\{\sum_i a_i e^{i\phi_i} b(t-\tau_i)\, e^{i2\pi f_c (t-\tau_i)}\}$,
so mixing with the same carrier leaves the rotation
$e^{-i2\pi f_c\tau_i}$; the opposite convention gives its conjugate.

The coherence bandwidth is $B_c = 1/(k\,\tau_{\mathrm{rms}})$,
$\tau_{\mathrm{rms}}$ the power-weighted rms delay spread. $k = 1$ is the
convention of APL-UW, "the inverse [of the elongation time] in hertz is a
measure of the coherence bandwidth of the channel" (APL-UW TR 9407, sect.
II.7.b, p. II-32), and of Abraham, $W < 1/\sigma_t = W_c$ [1, §8.8.1,
Fig. 8.34]: a 33 ms spread gives 30 Hz. $k = 5$ and $k = 50$ are the 0.5- and
0.9-correlation rules [4, §5.4.3, eqs. 5.39–5.40]. `channel_regime` calls the
channel selective when the signal bandwidth exceeds $B_c$ [3, §13.1-1 and
§13.2; 2, §II].

[1] D. A. Abraham, *Underwater Acoustic Signal Processing: Modeling,
Detection, and Estimation*, Springer, 2019.

[2] M. Stojanovic and J. Preisig, "Underwater acoustic communication
channels: propagation models and statistical characterization", *IEEE
Communications Magazine* 47(1), 2009.

[3] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed.,
McGraw-Hill, 2008.

[4] T. S. Rappaport, *Wireless Communications*, 2nd ed., Prentice Hall, 2002.

## Gotchas

- **`amplitudes` is geometric.** On it a long, absorbed path stands at its
  lossless height: on a 1 km near-bottom link at 40 kHz a 3161 m
  surface-bounce path reads 20 dB stronger than a 1000 m bottom bounce, and
  7.5 dB weaker on `received_amplitudes`, after the 41 dB it loses; a 6 km
  bounce path with three times the direct path's amplitude lands 55 dB below
  it. The sorts, the delay statistics and the syntheses use the received
  value.
- **A hand-built list without `delays_imag` is lossless**, frequency-
  dependently too loud, and silently so. Give the trace frequency as
  `frequencies=` and the law as `absorption=`, as Bellhop records them.
- **Units.** `phase` is radians: the `.arr` file holds degrees
  (`ArrMod.f90:120` writes `RadDeg * Phase`) and `read_arr_file` converts
  once. The angles stay in the degrees Bellhop makes (`bellhop.f90:263`) and
  writes (`ArrMod.f90:123`, `ArrMod.f90:124`). Ray polylines are in metres
  (`Bellhop/WriteRay.f90:45`), so are the miss distances, with no unit
  detection. On an irregular grid one depth block pairs `receiver_depths[i]`
  with `receiver_ranges[i]` (`bellhop.f90:202-206`).
- **Prefer the rms spread to `ptp(delays)`**, which the faintest late ray
  sets: on a 1 km bottom-to-bottom path in 1000 m of water at 40 kHz they
  differ by more than two orders of magnitude. The span a record must hold
  is `energy_support`.
- **`synthesis_band` budgets the arrivals, not the pulse**: a 20 ms waveform
  through a 2.7 ms channel can be handed a 5 ms record without a word. State
  the budget several times over, `output_duration=6.0 * span` with
  `span = arrivals.energy_support(0.999) + len(waveform) / fs` (it bypasses
  `margin`): on example 45's geometry, energy before the first path ran
  1.9 % at 1.5× that span and 0.18 % from 4×. `margin=1.2` suffices for the
  inverse FFT; raise it to about 8 to draw `|H(f)|`, and to 2 or more for an
  energy product:
  at 2, 0.11 dB off over 25 Hz–4 kHz, but 1.6 dB where a 200 Hz band held
  3 samples. Sizing to the faintest last
  ray is costly: some 440 000 bins for one ray around 200 dB down on a 1 km
  bottom-mounted link at 40 kHz, where 0.999 of the energy spans a few
  milliseconds. Drop the tail first with `window` or `top_n_by_amplitude`.
- **`impulse_response` cannot rotate the phase of content below about one
  over its margin** (188 Hz at 256 samples at 48 kHz): a 4-cycle 50 Hz pulse
  through a lone quarter-turn arrival comes out 0.55 of its peak off.
  `synthesize_time_series` rotates the waveform itself, on one window shared
  by every cell, which across a range grid holds the travel time across the
  section; for each range on its reduced record, play
  `arr.impulse_response(sample_rate=fs).apply(source_waveform=w, sample_rate=fs)`.
  A record that `output_duration` or a numeric `t_start` brings closer to its
  arrivals than the margin is built padded and cut back, at the padded cost.
  The fractional-delay taps of the comms tap placer
  `acoustic_signal.impulse_response` are flat only below 0.35 `fs`.
- **Eigenrays come in pairs.** With the default beam, "the rays that are
  written will be only the bracketing rays for the receiver location", and
  other beam types write "lots of additional rays" (Bellhop User Guide, §3
  "Eigenray plots"): on a 1 km near-bottom link at 40 kHz a 2.56M-beam fan
  returns 40 rays for 20 paths. For arrivals the beam gives "arrivals [that]
  come in pairs", and
  "there is also logic inside BELLHOP to try and combine such pairs into a
  single arrival" (ibid., §9.3). `distinct_paths` keys a path by its bounce
  counts and launch direction, which identify it over a flat seabed: the four
  members of one surface order, `(n, n-1, down)`, `(n, n, down)`,
  `(n, n, up)`, `(n, n+1, up)`, differ only by a 1 m detour to the bed at
  either end.
- **`first_n` on an untouched fan keeps one edge of it**: 41 rays of a
  5001-ray ±76.6° fan span 1.2°.
- **`channel_taps` pulses.** `'rc'` agrees with the `sps=16`
  root-raised-cosine taps matched-filtered and decimated to an NMSE of 1e-4,
  on- and off-grid, where the root-raised-cosine half alone is 1.7e-2 to
  2.4e-2 off. `'rrc'` is normalised as `comms.rrc_filter`, so
  `comms.apply_channel(upsampled_symbols, h)` is the shaped waveform through
  the channel, for a receiver with its own matched filter; `'nearest'` is
  `comms.multipath_channel` on the rotated gains, tap for tap; on plain
  arrays the shaped placement is `comms.pulse_shaped_taps`.
  `comms.simulate_link` sets its noise from the received power, so
  `normalize` leaves the SNR as it is.

```{api-page}
```
