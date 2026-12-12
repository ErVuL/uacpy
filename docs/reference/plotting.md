# Plotting

`uacpy.plot` draws every result, carrier and environment uacpy makes;
`.plot()` on an object calls the plotter named here.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

A transmission-loss field beside the sound-speed profile, on axes the
caller lays out.

```python
import matplotlib.pyplot as plt
import numpy as np
import uacpy

env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
ranges = np.linspace(100.0, 5000.0, 50)
depths = np.linspace(1.0, 99.0, 25)
tl = uacpy.Field(data=np.tile(20 * np.log10(ranges), (depths.size, 1)),
                 coords={'depth': depths, 'range': ranges})

# Each plotter draws into a new figure, or into the axes it is given.
fig, (ax_ssp, ax_tl) = plt.subplots(1, 2, figsize=(10, 4),
                                    width_ratios=(1, 3))
uacpy.plot.plot_ssp(env, ax=ax_ssp)
tl.plot(ax=ax_tl, env=env, title='Spherical spreading')
fig.savefig('tl.png')
print(ax_tl.get_xlabel(), '|', ax_tl.get_ylabel())
```

![The sound-speed profile beside the transmission-loss map, on one figure](figures/plotting_axes.png)

## Pitfalls

- **Credits go in the figure's footnote.** Each plotter adds the model and
  the data sources it drew to the grey footnote of its figure, new or the
  one `ax` belongs to, so a composed figure lists each once. The footnote
  is the figure's `supxlabel`: one you wrote yourself is kept, and a
  `ProvenanceWarning` hands you the credit text to place.
