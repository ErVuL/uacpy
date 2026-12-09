# Matched-field processing

Locate a source by matching the field a vertical array measures against
replicas, the fields a model predicts for each candidate position.

## Example

The modes of a Pekeris guide give the replicas and the "measured" field of
a source at 40 m and 2.5 km; both processors find it through the noise.

```python
import numpy as np
import uacpy
from uacpy.analytic import pekeris_modes
from uacpy.sonar import bartlett, csdm, mvdr, replica_bank, synthesize_replica

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                    attenuation=0.0))
modes = pekeris_modes(env, 100.0)
array = np.linspace(10.0, 90.0, 9)
bank = replica_bank(modes, array_depths=array,
                    candidate_depths=np.linspace(10.0, 90.0, 17),
                    candidate_ranges=np.linspace(1000.0, 5000.0, 41))

signal = synthesize_replica(modes, source_depth=40.0, ranges=2500.0,
                            array_depths=array)
rng = np.random.default_rng(0)
noise = 0.1 * np.abs(signal).mean() * (rng.normal(size=(9, 20))
                                       + 1j * rng.normal(size=(9, 20)))
K = csdm(signal[:, None] + noise)

print('Bartlett:', bartlett(K, bank).max().pinned)
print('MVDR:    ', mvdr(K, bank).max().pinned)
```

## Theory

$L$ snapshots $\mathbf d_l$ give the sample cross-spectral density matrix
(CSDM), and a replica $\mathbf w$ scans it with the Bartlett and the
minimum-variance (MV) processors [1, §10.3.1, §10.3.2.1-10.3.2.2]:

$$
\hat K = \frac{1}{L}\sum_{l=1}^{L} \mathbf d_l \mathbf d_l^\dagger , \qquad
B_\text{Bart} = \mathbf w^\dagger K \mathbf w , \qquad
B_\text{MV} = \left[\mathbf w^\dagger K^{-1} \mathbf w\right]^{-1} .
$$

uacpy scales each replica to unit norm and divides the Bartlett output by
$\operatorname{tr} K$, so an exact match to a rank-one $K$ scores 1; the
MV surface is scaled to its maximum. A replica is the ocean Green's
function sampled at the array for a hypothesised source (Baggeroer et al.
1993; Etter, *Underwater Acoustic Modeling and Simulation*, §11.5.7.1):
modes, a parabolic-equation march and a ray sum evaluate the same function,
so any coherent run supplies replicas (`replica_bank_from_field`).

Diagonal loading adds $\delta\,\operatorname{tr}(K)/N$ to the diagonal,
the "small quantity" Stergiopoulos names for a matrix the MV processor must
invert (*Advanced Signal Processing Handbook*, §4.2.3: "it may be necessary
to diagonally load the matrix, i.e., add some small quantity to the
diagonal"). Jensen et al. set it from an allowed white-noise-gain drop: "For
a larger constraint, the processor starts to behave a bit like the
Bartlett" [1, §10.3.4.1]. Neither gives a fixed value; the default
`mvdr(diagonal_loading=0.01)` is uacpy's guidance.

[1] F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt,
*Computational Ocean Acoustics*, 2nd ed.

## Gotchas

- **Far-field replicas.** `synthesize_replica` and `replica_bank` use the
  asymptotic Hankel form, valid for $k_m r \gg 1$, as Kraken's `field.exe`
  does: not a near-source field.
- **MVDR is fragile to mismatch.** Small environmental or model error
  collapses its peak [1, §10.6], most of all with range-dependent (PE, ray)
  replicas; raise `diagonal_loading` toward Bartlett, which is forgiving.
  Loading is also needed when $K$ is rank-deficient (fewer snapshots than
  sensors).
- **`csdm(diagonal_loading=...)` and `mvdr` both load.** A CSDM loaded in
  `csdm` is loaded twice by `mvdr` unless `mvdr(..., diagonal_loading=0)`.
- **One non-finite sample poisons $K$**, and with it the whole surface:
  `csdm` refuses it. Engines NaN their $r \le 0$ columns and Bellhop its
  shadow-zone cells, so snapshots assembled from model fields can hold one.
- **Reciprocity is cheaper when the array is small.** With fewer elements
  than candidate depths, put the source at each element and the receivers
  over the candidate grid, one run per element: $p(z_a; z_s, r) = p(z_s;
  z_a, r)$ (Pierce, *Acoustics*, §4.9.3), then assemble the same bank.

```{api-page}
```
