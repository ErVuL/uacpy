"""Basic shallow-water propagation — the Pekeris waveguide.

The shortest complete uacpy run: build an Environment, place a Source and a
Receiver grid, run Bellhop for coherent transmission loss, and plot the field
with two cuts through it. Start here.

Uses: uacpy.Environment · Source · Receiver · Bellhop.run · Field.plot ·
Field.at().plot() · env.plot()
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# A Pekeris waveguide: isovelocity water over a faster fluid half-space. The
# classic shallow-water benchmark, and the simplest environment uacpy takes.
env = uacpy.Environment(
    name="Pekeris waveguide",
    bathymetry=100.0,                   # flat seafloor, m
    ssp=1500.0,                         # isovelocity water column, m/s
    bottom=uacpy.BoundaryProperties(
        sound_speed=1600.0,             # sediment, m/s — faster than the water
        density=1.5,                    # g/cm³
        attenuation=0.5,                # dB/wavelength
    ),
)

source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(5, 95, 50),
                          ranges=np.linspace(100, 10000, 100))

# 300 beams over the default ±80° fan, enough to fill a 100 m duct out to
# 10 km; one frequency runs coherent TL by default. backend='fortran': the
# examples pin the single-threaded build, whose field is byte-identical run to
# run, for reproducible figures; Bellhop() alone takes the fastest build.
field = uacpy.Bellhop(backend='fortran', n_beams=300).run(env, source, receiver)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# The field is complex pressure; it draws itself as TL on colour limits fitted
# to the levels of the map (rounded outward to 10 dB), with the jet_r colormap
# of the Acoustics Toolbox: red is loud, blue is quiet.
field.plot(env=env, ax=axes[0, 0])
# A Field sliced to one axis plots itself as a line cut.
field.at(depth=50.0).plot(ax=axes[0, 1], color='b',
                          title='TL vs range at source depth')
field.at(range=5000.0).plot(ax=axes[1, 0], color='r',
                            title='TL vs depth at 5 km')
env.plot(ax=axes[1, 1], source=source, receiver=receiver,
         title='Environment')
fig.tight_layout()
fig.savefig(OUT / 'example_01_basic_shallow_water.png', dpi=150,
            bbox_inches='tight')

print(f"TL spans {np.nanmin(field.dB):.1f} to {np.nanmax(field.dB):.1f} dB "
      f"over {field.ranges[-1] / 1000:.0f} km")
print(f"wrote {OUT / 'example_01_basic_shallow_water.png'}")
