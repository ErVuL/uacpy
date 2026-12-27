# MultimodalPE files

The deck of uacpy's multimodal PE solver and the pressure file it writes, for
use outside a model run. The header of
`uacpy/native/multimodal_pe/multimodal_pe.f90` specifies both.

## API

```{api-page}
```

## Example

A deck for a Pekeris waveguide, 100 m of water over sand.

```python
from uacpy.io import write_multimodal_pe_input

water = {'top': 0.0, 'bottom': 100.0, 'density': 1.0,
         'profile': [(0.0, 1500.0, 0.0)]}
sand = {'top': 100.0, 'bottom': 118.0, 'density': 1.8,
        'profile': [(100.0, 1700.0, 0.5)]}
write_multimodal_pe_input(
    'multimodal_pe.in', frequency=100.0, c0=1600.0, source_depth=50.0,
    absorber_top=118.0, absorber_width=68.0, absorber_strength=30.0,
    n_basis=75, n_pade=8, numerator_degree=7, dr=5000.0, n_steps=1,
    xi_band=(-0.6, 0.14), receiver_depths=[50.0],
    receiver_ranges=[1000.0, 5000.0], media=[(1, [water, sand])])
print(open('multimodal_pe.in').read().splitlines()[:5])
# uacpy/bin/multimodal_pe/multimodal_pe, run in that directory, writes
# multimodal_pe.out; read_multimodal_pe_output('multimodal_pe.out') reads it.
```

## Pitfalls

- **The last layer reaches the absorber.** Its bottom is `absorber_top`; the
  absorbing layer continues its deepest values.
- **Range 0 is written as 0.** `uacpy.MultimodalPE` turns it into NaN.
