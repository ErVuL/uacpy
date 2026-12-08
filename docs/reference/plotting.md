# Plotting

`uacpy.plot` draws every result, carrier and environment uacpy makes;
`.plot()` on an object calls the plotter named here.

## Example

A transmission-loss field beside the sound-speed profile, on axes the
caller lays out.

```python
import matplotlib
matplotlib.use('Agg')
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
plt.close(fig)
```

## Gotchas

- **Credits go in the figure's footnote.** Each plotter adds the model
  and the data sources it drew to the grey footnote of its figure, new or
  the one `ax` belongs to, so a composed figure lists each once. The
  footnote is the figure's `supxlabel`: one you wrote yourself is kept,
  and a `ProvenanceWarning` hands you the credit text to place.
- **A beam pattern is in Bellhop's convention.** The angle is the launch
  declination: `ray2D(1)%t = [COS(alpha), SIN(alpha)]/c`
  (`Bellhop/bellhop.f90:453`) over a depth axis positive downward sends
  `alpha > 0` deeper, so the polar axes run clockwise from due east. Each
  level is applied as an amplitude factor `10**(dB/20)`
  (`misc/beampattern.f90:59`) despite the "Power" print header, so a
  table peaking at +6 dB launches 6 dB of gain. No engine mirrors a
  one-sided table: `ReadPat` (`misc/beampattern.f90:43-46`) reads it
  verbatim and `bellhop.f90:269-274` interpolates with the index clamped
  but the weight unclamped, so the missing angles are extrapolated.
- **A Wigner-Ville distribution is signed.** Its interference terms
  "include positive and negative oscillations" (Mallat, *A Wavelet Tour
  of Signal Processing*, §4.5.2), hence the diverging map centred on
  zero.
- **Vector plots follow the books' figures.** `phase_deg=(0, 45, …, 315)`
  gives the eight snapshots of Fahy, *Sound Intensity*, Fig. 3.11, and
  the default `|v|^¼` arrow scale is Fahy's. Intensity is drawn as
  vectors over its level (Fahy Figs 4.13-4.16 and 10.8-10.12; Williams,
  *Fourier Acoustics*, Figs 5.14 and 5.16) or as power-flux streamlines
  (Fahy Fig. 10.15), a reactive intensity the same way (Fahy Figs 4.13b
  and 4.22). A duct's intensity averaged over a band reads far better
  than one frequency (Fahy Fig. 4.16): `vf.intensity(average='band')`.
- **Vector-sensor traces stack the pressure over the components** in the
  frame's order, a hydrophone over three geophones (Akal & Berkson,
  *Ocean Seismo-Acoustics*, p.630, Fig. 2), each part in its own unit.
  To see the velocities on the pressure's scale, plot
  `vf.in_pressure_units()` (Jensen et al., *Computational Ocean
  Acoustics*, eq. 10.65 pre-weights them by `ρ0·c`).
- **Channel taps need their delays.** `Arrivals.channel_taps` opens its
  grid half a pulse before the first arrival, so an axis rebuilt as
  `arange(n) / fs` puts the first arrival of a span-8, 50 Bd channel at
  +80 ms instead of 0. A ChannelTaps carries its delays; pass `delays=`
  with bare taps.
- **The high-frequency hearing groups fall below the weighting plot's
  default floor**, to -60 to -110 dB at the ends of 10 Hz-200 kHz.

```{api-page}
```
