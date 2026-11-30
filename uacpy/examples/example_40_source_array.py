"""A vertical source array: the fields, the two totals, the level, the response.

Several sources driven together raise questions one source never does. How do
their fields combine — coherently, as the elements of one array, or in
intensity, as unrelated platforms? How loud is the result, rather than how
much quieter than a unit source? And what does the array do to the channel?

Transmission loss is referenced to ONE unit source at 1 m (JKPS 1.3.4), so a
map of a multi-source total is a level with the array's gain inside it, not a
loss — which is why the last panels name a source level and read out dB re
1 µPa² instead.

The array response has two right answers and this draws both. Free field, the
product theorem gives the array beam pattern P(theta) = f(theta)*A(theta)
(Butler & Sherman 7.1.1). In a waveguide the array is a mode filter (Medwin &
Clay 11.3.1): it sets each mode's amplitude to sum_n w_n phi_m(z_n). They
agree while the pattern is symmetric in +/-theta, and part company once
steering breaks that symmetry.

Uses: Source(depths=[...], weights=, source_level_dB=, beam_pattern=) ·
Field over source_depth: .plot / .superpose(coherent=True|False) ·
Field.at_source_level ·
Source.array_factor / .array_beam_pattern · Modes.excitation ·
Modes.excitation_pattern · Kraken (one launch for every depth) vs RAM (one march
per depth, same contract)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

FREQ = 150.0
C_REF = 1500.0

# A 200 m isovelocity duct over a sand half-space.
env = uacpy.Environment(
    name='array-duct', bathymetry=200.0, ssp=C_REF,
    bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
        sound_speed=1700.0, density=1.9,
        attenuation=0.5)),
)
# Ranges start at 600 m: closer in, the deepest receivers see direct and
# surface-reflected paths steeper than the modes (33°) and the PE (30°) carry.
receiver = uacpy.Receiver(depths=np.linspace(5.0, 195.0, 60),
                          ranges=np.linspace(600.0, 12000.0, 145))

# Five elements at λ/2, steered by complex weights; source_level_dB (one unit
# weight's drive) rides with every result
spacing = 0.5 * C_REF / FREQ
depths = 100.0 + spacing * np.arange(-2, 3)
k = 2.0 * np.pi * FREQ / C_REF
steer_deg = 12.0
weights = np.exp(-1j * k * (depths - depths.mean())
                 * np.sin(np.deg2rad(steer_deg)))

array = uacpy.Source(depths=depths, frequencies=FREQ, weights=weights,
                     source_level_dB=180.0)
# The same five positions as independent sources (equal drives, no phase)
fleet = uacpy.Source(depths=depths, frequencies=FREQ,
                     source_level_dB=180.0)
kraken = uacpy.Kraken()

# ── 1. one field per source ─────────────────────────────────────────────
# One Field whose source_depth axis holds each source's unit field (Kraken:
# one binary launch for every depth)
sources = kraken.run(env, array, receiver)
fleet_sources = kraken.run(env, fleet, receiver)
print(f"Kraken: {sources.coords['source_depth'].size} fields over "
      f"source_depth {np.round(sources.coords['source_depth'], 1).tolist()}")

# one panel per source depth, each marking its own source
fig, _ = fleet_sources.plot(
    env=env, title='One source at a time — the fields a total is built from')
fig.savefig(OUT / 'example_40_sources.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# The same Source on RAM returns the same shape of answer, one march per depth
ram_sources = uacpy.RAM().run(env, array, receiver)
print(f"RAM   : {ram_sources.coords['source_depth'].size} fields, looped one "
      f"march per depth")

# ── 2. the two totals ───────────────────────────────────────────────────
# coherent: one array, fixed relative phase; incoherent: unrelated sources
coherent = sources.superpose()
incoherent = fleet_sources.superpose(coherent=False)

one = kraken.run(env, uacpy.Source(depths=float(depths[2]), frequencies=FREQ,
                                   source_level_dB=180.0), receiver)
median_one = np.nanmedian(one.dB)
median_coherent = np.nanmedian(coherent.dB)
median_incoherent = np.nanmedian(incoherent.dB)
print(f"median loss, one source         : {median_one:6.2f} dB")
print(f"median loss, coherent total     : {median_coherent:6.2f} dB "
      f"({median_one - median_coherent:+.2f} dB of array gain)")
print(f"median loss, incoherent total   : {median_incoherent:6.2f} dB "
      f"({median_one - median_incoherent:+.2f} dB)")

# ── 3. the level, not the loss ──────────────────────────────────────────
# at_source_level() reads the 180 dB the Source carried; source= marks every
# element depth
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
uacpy.plot.plot_field(coherent.at_source_level(), ax=axes[0], env=env,
                      source=array,
                      title=f'Coherent array, steered {steer_deg:g} deg')
uacpy.plot.plot_field(incoherent.at_source_level(), ax=axes[1], env=env,
                      source=fleet,
                      title='The same five sources, mutually incoherent')
fig.tight_layout()
fig.savefig(OUT / 'example_40_level.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ── 4. what the array does to the channel ───────────────────────────────
# Modal excitation with omnidirectional and directional elements (the element
# pattern f multiplies each mode's excitation: P = f·A in the modal domain)
element = np.array([[-90.0, -18.0], [-40.0, -8.0], [0.0, 0.0],
                    [40.0, -8.0], [90.0, -18.0]])
shaded = uacpy.Source(depths=depths, frequencies=FREQ, weights=weights,
                      beam_pattern=element, source_level_dB=180.0)
modes = kraken.compute_modes(env, uacpy.Source(depths=depths,
                                               frequencies=FREQ))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
modes.excitation_pattern(array, sound_speed=C_REF).plot(
    ax=axes[0], title='Omnidirectional elements')
modes.excitation_pattern(shaded, sound_speed=C_REF).plot(
    ax=axes[1], title='Directional elements — P = f·A')
fig.tight_layout()
fig.savefig(OUT / 'example_40_array_response.png', dpi=140,
            bbox_inches='tight')
plt.close(fig)

angles = np.linspace(-90.0, 90.0, 721)
A = np.abs(array.array_factor(angles, sound_speed=C_REF))
P = np.abs(shaded.array_beam_pattern(angles, sound_speed=C_REF))
print(f"array factor A peaks at {angles[int(np.argmax(A))]:+.1f} deg "
      f"(steered to {steer_deg:+.1f})")
print(f"array beam pattern P = f*A peaks at "
      f"{angles[int(np.argmax(P))]:+.1f} deg — the element pattern pulls the "
      f"lobe back toward broadside")
print(f"\nFigures written to {OUT}")
