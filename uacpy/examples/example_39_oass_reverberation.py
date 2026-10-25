"""OASS reverberation from a rough seabed.

The reverberant field scattered back from a rough water/sediment interface —
and why it is not transmission loss. OASS computes nothing on its own: it
integrates the scattered field over the mean-field boundary operators that a
producer run leaves in a .rhs file, so run() drives the producer first, into
the same work dir, and hands its .rhs to oass2. Pinning work_dir with
cleanup=False keeps both decks on disk, which is what makes the chain
debuggable.

Uses: uacpy.OASS(interface=, correlation_length=, rms_roughness=) ·
RunMode.REVERBERATION · Field.kind ('reverberation', a different quantity
from TL in the same dB unit) · result.plot()
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# A 100 m isovelocity duct over a rough sand half-space (the roughness lets the
# mean-field run write a non-empty .rhs; the spectrum is OASS's own)
env = uacpy.Environment(
    bathymetry=100.0,
    ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1500.0]),
    bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
        sound_speed=1700.0, density=1.8, attenuation=0.5, roughness=0.5)),
)
source = uacpy.Source(depths=50.0, frequencies=250.0)
receiver = uacpy.Receiver(depths=[10.0, 50.0, 90.0],
                          ranges=np.linspace(100.0, 5000.0, 40))

work_dir = OUT / 'example_39_work'

# Reverberation run; OASS's notice says where the 0.5 m roughness leaves
# perturbation theory at 250 Hz
reverb = uacpy.OASS(correlation_length=10.0,
                    work_dir=work_dir, cleanup=False).run(
    env, source, receiver, run_mode=uacpy.RunMode.REVERBERATION)

print(f"  kind={reverb.kind!r} unit={reverb.unit!r} grid={reverb.data.shape}")
print("  both decks left on disk: "
      + ", ".join(sorted(p.name for p in work_dir.iterdir())))

# Plots: reverberation is a loss in dB like TL, tagged by Field.kind, so a
# shared colour scale with TL is refused
fig, ax = plt.subplots(figsize=(10, 5))
reverb.plot(ax=ax, env=env,
            title='OASS — reverberation loss, 250 Hz over rough sand')
fig.savefig(OUT / 'example_39_oass_reverberation.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
