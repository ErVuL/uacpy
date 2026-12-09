# Source and receiver

Where a run's sound starts and where it is computed: the source depths and
frequencies, and the receiver grid of depths by ranges.

## Example

A 100 Hz source at 50 m, a grid of receivers, then two sources in antiphase
and the free-field array factor they make.

```python
import numpy as np
import uacpy

source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(5, 95, 19),
                          ranges=np.linspace(100, 10000, 100))
depth, rng = receiver.grid()
print(source, receiver, depth.shape)

pair = uacpy.Source(depths=[40.0, 60.0], frequencies=200.0, weights=[1, -1])
print(np.abs(pair.array_factor([0.0, 30.0])).round(3))
```

## Theory

For identical, co-aligned elements the far-field pattern of an array is the
element pattern $f(\theta)$ times the pattern of point sources at the element
centres [1]. The theorem "does not apply to arrays on curved surfaces where
the transducer axes do not all point in the same direction" [1]; a `Source`
satisfies it by construction, one `beam_pattern` and one `source_type`
describing every depth. With $\theta$ from the horizontal, positive downward,
$k = 2\pi f/c$ and $\bar z$ the mean element depth, `array_factor` is

$$
A(\theta) = \sum_n w_n \, e^{\,i k (z_n - \bar z)\sin\theta} ,
$$

and `array_beam_pattern` is $f(\theta)\,A(\theta)$, for any magnitudes,
phases and spacings [1, eq. (7.3)], [2]. Both are free-field. In a waveguide
a trapped mode is a standing wave, and what the array sets is each mode's
amplitude $\sum_n w_n \phi_m(z_n)$, the mode filter of [3], which
`Modes.excitation` computes. The two agree only while the pattern stays
symmetric in $\pm\theta$, which steering breaks.

[1] J. L. Butler and C. H. Sherman, *Transducers and Arrays for Underwater
Sound*, 2nd ed., Springer, 2016, §7.1.1.

[2] C. A. Balanis, *Antenna Theory*, eq. (6-5).

[3] H. Medwin and C. S. Clay, *Fundamentals of Acoustical Oceanography*,
Academic Press, 1998, §11.3.1.

## Gotchas

- **Beam-pattern angles are positive downward**, Bellhop's declination
  (`SrcDeclAngle`, `bellhop.f90:267`), the opposite of the elevation many
  sonar datasheets use: a pattern written in elevation comes out mirrored
  about the horizontal, with no error. Span the angles the engine queries:
  Bellhop's launch angles (its `shaded.sbp` covers ±180°), Kraken's mode
  angles in [0°, 90°], which carry no sign.
- **A pattern interpolates in amplitude, not in dB.** The engines convert
  each level to `10**(dB/20)` before interpolating (`beampattern.f90:59`),
  as `element_directivity` does: sample finely across steep roll-offs.
- **`weights` and `source_level_dB` are not run inputs.** Each plane of a
  multi-depth result's `source_depth` axis is the field of one unit source;
  `Field.superpose` sums them as $\sum_i w_i p_i$, and a single-depth run is
  scaled by its one weight (`[1, -1]` is antiphase, `[1, 1j]` quadrature).
  A run's loss is the same with or without `source_level_dB`;
  `Field.at_source_level` turns it into the level a hydrophone would read.
- **One frequency on a broadband mode is a band.** It expands to the
  engine's default band, on Bellhop, Kraken, Scooter and RAM 128 bins over
  $f_c(1 \pm 0.25)$; any other band is a `Source` listing it. A run marches
  the frequencies ascending, so a result's frequency axis ascends.
- **A run states its band once.** `Source(depths)` lists no frequencies:
  it is for `run(source_waveform=, sample_rate=)` on `TIME_SERIES` (its
  default mode), whose band the waveform implies; any other mode, and any
  reader that needs frequencies, refuses it (`source.no_frequencies`). A
  Source listing frequencies beside a `source_waveform=` is refused
  (`run.band_stated_twice`); to hear several signals through one channel,
  run `BROADBAND` on the Source's band once and call
  `Field.synthesize_time_series` per signal.
- **`array_factor` against `steering_vectors`.** The factor is
  `sqrt(N) * conj(steering_vectors(z - z.mean(), θ, f, c)) @ w`:
  `steering_vectors` is the conjugate (replica) convention and measures
  depth from zero, so composing the two without that agrees in level and
  can be more than a radian out in phase. A field composed with the factor
  puts its one element at the mean depth.
- **A track is a grid run indexed.** Every engine returns the full
  depth x range grid, except Bellhop's `grid_type='I'`, which pairs the i-th
  depth with the i-th range after sorting both. For a glider track run the
  grid of `np.unique(track_depths, return_inverse=True)` and of the ranges,
  and index `tl[iz, ir]`.
- **Choosing a gradient-stencil step.** About λ/50, at the highest frequency
  and slowest speed: the centred difference then errs by about 0.02 dB and
  the one-sided one by 0.05 dB, under the 0.5 dB the velocity derivation
  holds; 5 x 5 cells per sensor cost far less than a λ/20 grid. Two
  positions exactly `4h` apart share their outer point. The engine's own
  limits are not checked by the stencil: RAM's mpiramS refuses ranges
  closer than 0.1 m (`MPIRAMS_RANGE_TOL`); the Collins backends write every
  `dr x ndr` and resample, exact only on ranges they wrote, so use
  `RAM(dr=h)` with the sensors on multiples of `h`, the farthest within
  20 000 spacings, and in depth they interpolate between kept depths
  (`dz x depth_decimation`). OASP takes only a uniform range axis
  (`range_spacing=None`, a dense uniform axis). Kraken and Scooter limit
  the depth derivative by their mesh (`n_mesh`), not this step. Bellhop
  `BROADBAND` stores delays in single precision: about 1.6 cm at 15 km.

```{api-page}
```
