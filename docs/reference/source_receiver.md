# Source and receiver

Where a run's sound starts and where it is computed: the source depths and
frequencies, and the receiver grid of depths by ranges.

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

## API

```{api-page}
```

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

## Pitfalls

- **Beam-pattern angles are positive downward**, as Bellhop's launch
  angles are. A pattern written in elevation, positive up, comes out
  mirrored about the horizontal, with no error.
- **One frequency on a broadband mode is a band.** It expands to the
  engine's default band: on Bellhop, Kraken, Scooter, RAM, MultimodalPE and STAR, 128 bins over
  $f_c(1 \pm 0.25)$. Any other band is a `Source` listing it. A run marches
  the frequencies ascending, so a result's frequency axis ascends.
