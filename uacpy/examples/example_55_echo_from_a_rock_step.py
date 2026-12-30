"""The echo of a rock step — what a one-way model leaves out.

A pulse leaves a source in 100 m of water, meets a rock wall 500 m away that
rises to 40 m, and part of it comes back. STAR solves the wave equation both
ways in range, so its traces hold the echo; MultimodalPE marches outward only,
so its traces end with the outgoing pulse.

Uses: STAR · RunMode.TIME_SERIES (source_waveform= / sample_rate= /
output_duration= / t_start=) · Field.at · Field.window ·
Field.plot(stacked=True)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustic_signal import ricker_wavelet

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

WALL = 500.0
env = uacpy.Environment(
    name='Rock step', ssp=1500.0,
    bathymetry=[(0.0, 100.0), (WALL, 100.0), (WALL + 5.0, 40.0),
                (800.0, 40.0)],
    bottom=uacpy.BoundaryProperties(sound_speed=2000.0, density=2.2,
                                    attenuation=0.5))

# A 25 Hz pulse, zero at t = 0. The echo returns through the axis and goes out
# again: the record outlasts these round trips, which would otherwise wrap
# round to its start. The receivers run past the wall: STAR's domain ends at
# the last one, and so do its echoes.
FS, F0 = 1000.0, 25.0
t = np.arange(0.0, 0.2, 1.0 / FS)
pulse = ricker_wavelet(t, F0)
source = uacpy.Source(depths=30.0)
receiver = uacpy.Receiver(depths=[25.0], ranges=np.arange(25.0, 626.0, 25.0))

traces = {
    name: model.run(env, source, receiver,
                    run_mode=uacpy.RunMode.TIME_SERIES,
                    source_waveform=pulse, sample_rate=FS, output_duration=3.2,
                    t_start=0.0)
    for name, model in (('MultimodalPE', uacpy.MultimodalPE()),
                        ('STAR', uacpy.STAR()))
}

# Halfway to the wall the direct pulse passes at 0.17 s and the echo at 0.5 s
HALFWAY = WALL / 2
for name, field in traces.items():
    trace = field.at(depth=25.0, range=HALFWAY)
    direct, echo = (np.sqrt(np.mean(np.abs(trace.window(time=w).data) ** 2))
                    for w in ((0.15, 0.45), (0.5, 0.8)))
    print(f"  {name:12s} echo {20 * np.log10(echo / direct):+6.1f} dB "
          f"from the direct pulse, {HALFWAY / 1000:.2f} km out")

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, (name, field) in zip(axes, traces.items()):
    field.at(depth=25.0).plot(
        ax=ax, stacked=True, color='k', linewidth=0.6,
        title=f'{name} — 25 m deep, rock wall at {WALL / 1000:g} km')
    ax.set_xlim(0.0, 1.2)
fig.tight_layout()
fig.savefig(OUT / 'example_55_echo_from_a_rock_step.png', dpi=130)
plt.close(fig)
