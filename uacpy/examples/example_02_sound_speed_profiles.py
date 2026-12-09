"""Sound-speed profiles — Munk, Pekeris, thermocline.

Three water columns, the same comparison run on each: a deep-ocean Munk profile
with its SOFAR channel, a shallow isovelocity Pekeris waveguide over an elastic
seabed, and a coastal mixed layer over a thermocline. The SSP shape is what
decides the physics — trapping, convergence zones, downward refraction.

A zero-gradient mixed layer ducts nothing: trapping needs dc/dz > 0, and a duct
of thickness H cuts off below c / (8.51e-3·H^1.5) anyway (Etter §3.7.3) — 505 Hz
for the 50 m layer in scenario C, five times its 100 Hz. The profile's own
diagnostics read such features off it: the Munk channel axis, critical depth
and convergence-zone range, and no duct cutoff for scenario C's flat layer.

Uses: SoundSpeedProfile.from_munk / from_pairs / diagnostics(...).plot · a
float ssp for isovelocity · elastic bottom via shear_speed ·
Kraken.compute_modes().n_modes / .k · env.plot · compare_models · plot.compare
· metrics.field_statistics
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# A. Munk canonical profile: c_min = 1500 m/s on the axis at 1300 m, source
# 300 m above it and still well inside the channel.
munk_env = uacpy.Environment(
    name="Deep ocean — Munk profile",
    bathymetry=5000.0,
    ssp=uacpy.SoundSpeedProfile.from_munk(5000.0),
    bottom=uacpy.BoundaryProperties(sound_speed=1600, density=1.5,
                                    attenuation=0.2),
)

# B. Pekeris waveguide: isovelocity water (a bare float is a whole SSP) over an
# ELASTIC seabed — shear_speed > 0 is what makes it elastic.
pekeris_env = uacpy.Environment(
    name="Pekeris waveguide — elastic bottom",
    bathymetry=100.0,
    ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, shear_speed=400.0,
                                    density=1.8, attenuation=0.5,
                                    shear_attenuation=0.8),
)

# C. Coastal: a bilinear profile, zero-gradient mixed layer over a
# -0.27 (m/s)/m thermocline.
coastal_env = uacpy.Environment(
    name="Coastal — mixed layer over thermocline",
    bathymetry=200.0,
    ssp=uacpy.SoundSpeedProfile.from_pairs([(0, 1520), (50, 1520),
                                            (200, 1480)]),
    bottom=uacpy.BoundaryProperties(sound_speed=1600, density=1.7,
                                    attenuation=0.5),
)

# What each profile does to sound, read off the profile: channel axis, sonic
# layer, duct cutoff, critical depth, depth excess, convergence-zone range
# (a feature the water lacks is left out of the line). Both seafloors are
# flat, so env.depth is the seafloor under the profile; under a sloping one,
# pass env.bathymetry.eval(range=r) at the range r of the profile read
munk_diagnostics = munk_env.ssp.diagnostics(seafloor_depth=munk_env.depth)
print(f"  Munk: {munk_diagnostics}")
print(f"  Coastal: "
      f"{coastal_env.ssp.diagnostics(seafloor_depth=coastal_env.depth)}")
fig, ax = munk_env.ssp.plot()
munk_diagnostics.plot(ax=ax)
fig.savefig(OUT / 'example_02a_munk_ssp_diagnostics.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# Elastic vs fluid vs rigid seabed, on the modes: trapped count and modal loss
pekeris_source = uacpy.Source(depths=50.0, frequencies=50.0)
fluid_env = uacpy.Environment(
    name="Pekeris waveguide — fluid bottom, same c_p", bathymetry=100.0,
    ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.8,
                                    attenuation=0.5))
rigid_env = uacpy.Environment(
    name="Pekeris waveguide — rigid bottom", bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
elastic_modes = uacpy.Kraken(backend='krakenc').compute_modes(
    pekeris_env, pekeris_source)
fluid_modes = uacpy.Kraken(backend='krakenc').compute_modes(
    fluid_env, pekeris_source)
n_rigid = uacpy.Kraken(backend='kraken').compute_modes(
    rigid_env, pekeris_source).n_modes
print(f"  Trapped modes at 50 Hz: elastic {elastic_modes.n_modes}, fluid "
      f"same c_p {fluid_modes.n_modes}, rigid {n_rigid}")
# Modal attenuation in dB/km, one column of the modes' table
loss_elastic = elastic_modes.to_dataframe()['attenuation_dB_per_km']
loss_fluid = fluid_modes.to_dataframe()['attenuation_dB_per_km']
for m in range(min(elastic_modes.n_modes, fluid_modes.n_modes)):
    print(f"    mode {m + 1}: {loss_elastic[m]:6.3f} dB/km elastic vs "
          f"{loss_fluid[m]:6.3f} dB/km fluid")

scenarios = [
    ('example_02a_munk', munk_env,
     uacpy.Source(depths=1000.0, frequencies=25.0),
     uacpy.Receiver(depths=np.linspace(100, 4900, 49),
                    ranges=np.linspace(1000, 20000, 25)),
     {'Bellhop': uacpy.Bellhop(backend='fortran'), 'Kraken': uacpy.Kraken()}),
    ('example_02b_pekeris', pekeris_env, pekeris_source,
     uacpy.Receiver(depths=np.linspace(2, 98, 49),
                    ranges=np.linspace(300, 5000, 40)),
     {'Bellhop': uacpy.Bellhop(backend='fortran'), 'RAM': uacpy.RAM(),
      'Kraken': uacpy.Kraken(), 'Scooter': uacpy.Scooter()}),
    ('example_02c_thermocline', coastal_env,
     uacpy.Source(depths=30.0, frequencies=100.0),
     uacpy.Receiver(depths=np.linspace(2, 198, 50),
                    ranges=np.linspace(500, 5000, 40)),
     {'Bellhop': uacpy.Bellhop(backend='fortran'), 'RAM': uacpy.RAM(),
      'Kraken': uacpy.Kraken(), 'Scooter': uacpy.Scooter()}),
]

# TL computing and plots per scenario. Two Kraken notices are expected: the
# mode window on the Munk run (its 1 km receivers see paths steeper than the
# window keeps) and, on the elastic Pekeris guide, the Scholte wave below the
# mode-search floor, which the notice names
for prefix, env, source, receiver, models in scenarios:
    fields = {name: model.run(env, source, receiver)
              for name, model in models.items()}
    # Both cuts sit on receiver samples (each grid holds the source depth), so
    # every model is cut at the same place: Field.at picks the nearest sample.
    depth = float(source.depths[0])
    mid_range = float(receiver.ranges[receiver.ranges.size // 2])
    print(f"  {env.name}: " + ", ".join(
        f"{name} {np.nanmin(f.dB):.0f}-{np.nanmax(f.dB):.0f} dB"
        for name, f in fields.items()))

    fig, _ = env.plot(source=source, receiver=receiver)
    fig.savefig(OUT / f'{prefix}_environment.png', dpi=150,
                bbox_inches='tight')
    plt.close(fig)

    fig, _ = uacpy.plot.compare_models(fields, env=env)
    fig.savefig(OUT / f'{prefix}_fields.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    uacpy.plot.compare([f.at(depth=depth) for f in fields.values()],
                       labels=list(fields), ax=axes[0],
                       title=f'TL vs range at {depth:.0f} m')
    uacpy.plot.compare([f.at(range=mid_range) for f in fields.values()],
                       labels=list(fields), ax=axes[1],
                       title=f'TL vs depth at {mid_range / 1000:.1f} km')
    fig.tight_layout()
    fig.savefig(OUT / f'{prefix}_curves.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, _ = uacpy.metrics.field_statistics(fields, depth=depth).plot()
    fig.savefig(OUT / f'{prefix}_stats.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
