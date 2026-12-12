# VectorField

`VectorField` holds a vector quantity at the receivers, a particle velocity
beside its pressure or an active or reactive intensity, as one `Field` per
component, and turns it to a sensor's axes.

## API

```{api-page}
```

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

## Pitfalls

- **`v_radial` jumps at the seafloor.** `ρ·v_radial` is continuous along a
  horizontal interface, so `v_radial` jumps by the density ratio. Values
  `eval` interpolates across the seafloor belong to neither medium.
