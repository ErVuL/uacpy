# VectorField

`VectorField` holds a vector quantity at the receivers, a particle velocity
beside its pressure or an active or reactive intensity, as one `Field` per
component, and turns it to a sensor's axes.

## Example

The velocity at four sensors of a Pekeris guide, from a field on their
gradient stencil, then its intensity and its components on a sensor's axes.

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5))
source = uacpy.Source(depths=50.0, frequencies=100.0)
sensors = uacpy.Receiver(depths=[30.0, 60.0], ranges=[2000.0, 4000.0])
h = 1500.0 / 100.0 / 50                     # λ/50 at 100 Hz: 0.3 m
grid = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)

field = uacpy.Kraken().run(env, source, grid)
velocity = field.particle_velocity(env, receiver=sensors)
flow = velocity.intensity()                 # Re(p v*)/2, W/m²
print(velocity.quantity, flow.quantity, flow.axes)
print(np.round(flow.declination().data, 1))  # deg, positive down
xyz = velocity.to_sensor_axes(bearing_deg=30.0)
print(xyz.frame, xyz.orientation, list(xyz.parts))
```

## Gotchas

- **`v_radial` jumps at the seafloor.** `ρ·v_radial` is continuous along a
  horizontal interface, so `v_radial` jumps by the density ratio, 3.5–6 dB
  for water over a 1.5–2 g/cm³ sediment; values `eval` interpolates across
  it belong to neither medium.
- **Narrow before averaging.** `intensity(average='band')` and
  `energy_density(average='band')` average every bin of the axis, and
  `'time'` the whole record: narrow first with `window(frequency=(f0, f1))`
  or `window(time=(t0, t1))`.
- **`specific_impedance` describes the field only on the propagation's
  axes.** On a sensor's, along an axis at θ to a plane wave the ratio is
  ρc/cos θ (singular across the wave, negative past 90°), the turn of the
  axes rather than the field. Turn a recording's x to the source first
  (`rotate_axes`), then take the ratio of the `rfft` of its traces. The check
  that holds on any axes is
  `abs(vf.pressure.data) / vf.in_pressure_units().norm().data`: 1 for one
  plane wave, $kr/\sqrt{1 + (kr)^2}$ in a spherical wave's near field.
- **A gated ratio is of the sum of what the gate holds**, not of any one
  arrival; `.window(frequency=(f0, f1))` keeps the band the pulse carries.
  Its phase says how energy moves: 0 resistive, ±π/2 reactive (a near field,
  standing waves). An outgoing spherical wave has
  $p/v_R = \rho c\, ikr/(1 + ikr)$, phase $\pi/2 - \arctan(kr)$ in uacpy's
  $e^{+i\omega t}$ (Garrett, *Understanding Acoustics*, §12.2.1, Eq. 12.13,
  p.581; Jacobsen & Juhl, *Fundamentals of General Linear Acoustics*, §3.3,
  Eq. 3.40). A ratio plots as `|p/v|` on a log colour scale, or its phase,
  with no check of the grid against the carrier, which cancels in the ratio.
- **`to_north_east_down` applies only the horizontal rotation of a 2-D
  field**, the source at the transect's start; at a pole, where north is
  undefined, the bearing is measured against the longitude-0 meridian.

```{api-page}
```
