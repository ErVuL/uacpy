# Sea surface, wind and ice

The top boundary from data: the wind and the sea state a rough surface is
drawn from, and the sea-ice cover that replaces the free surface.

## Example

The conversions need no data; the fetches read the network or the cached
climatologies (`./install.sh --data wind`, `--data seaice`).

```python
import uacpy

print(round(uacpy.data.hs_to_pm_wind(2.0), 1))      # kn at 19.5 m
ice = uacpy.data.sea_ice_surface(0.8, roughness=uacpy.data.SEA_ICE_TYPICAL_ROUGHNESS)
print(ice.sound_speed, ice.shear_speed, ice.density)
print(uacpy.data.sea_ice_surface(0.1))              # open water
```

```text
sea = uacpy.data.fetch_waves((45.6, -6.2), date='2024-07-15')
surface = uacpy.data.fetch_sea_surface((45.6, -6.2), date='2024-07-15', rmax=20000.0)
canopy = uacpy.data.fetch_sea_ice_surface((80.0, 0.0), month=3)
```

The surface realization follows the Pierson-Moskowitz spectrum of
[`generate_sea_surface`](../environment.md#theory).

## Gotchas

- **The ice canopy is a half-space, not a plate.** Jensen et al.,
  *Computational Ocean Acoustics* §4.10.4, give its parameters for a 4 m
  plate (the speeds in the Figs. 4.22 and 4.24 captions, the attenuations
  with Fig. 4.23; the density is §8.5.7's ice plate). The half-space is the
  thick-ice limit, valid well above $f = c_s/h$: about 450 Hz for 4 m of
  ice, 600 Hz for 3 m. Below, the ice is a fraction of a wavelength thick
  (Medwin & Clay, *Fundamentals of Acoustical Oceanography* §2.6.3,
  Fig. 2.6.5) and its reflection is not the plate's; the decks have no
  thickness field for a plate.
- **That smooth ice is known to under-predict the loss**: Computational Ocean
  Acoustics §4, on this exact 0.4 / 1.0 dB/λ environment, records that "it
  has been demonstrated that the loss computed for such an environment is too
  low ... the ice cover is extremely inhomogeneous ... characterized by
  significant roughness as well as many discrete features such as ridges with
  keels". The default is kept at 0 so the returned properties stay the
  published ones; pass `SEA_ICE_TYPICAL_ROUGHNESS` (or a site value) to have
  the solvers scatter off the canopy.
- **The 15 % threshold is an extent statistic** (NSIDC's ice edge, Sea Ice
  Index G02135 user guide), used as the acoustic switch as uacpy guidance;
  no acoustic source sets one (Etter §2.4.2 separates pack ice, the marginal
  ice zone and open ocean with none). Partial cover is a present/absent
  decision, never a mixed surface, and concentration never sets a thickness.
- **The wind climatology is a mean state.** `source='local'` gives the
  month's 1991-2020 mean, which understates the day's sea state; for a dated
  request the live product is the better answer, so it is not tried first.
- **The PM wind is at 19.5 m**, not a 10 m wind; every wind in uacpy is in
  knots.

```{api-page}
```
