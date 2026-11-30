"""Beamforming a modelled field on a vertical receive array.

Example 29 resolves two synthetic plane waves. This one puts a real array in a
real waveguide and asks what it hears — which is not one plane wave but a
handful, because a trapped mode IS a plane-wave pair travelling at
+/- its grazing angle arccos(c/v_p,m). The arrivals fill the trapped-mode
fan, out to +/- the grazing angle of the last trapped mode. This array's beam
is wider than the spacing between neighbouring modes, so it shows the fan,
not the single modes: resolving them one by one needs a beamwidth below the
mode spacing. That is the receive half of what plot_mode_excitation shows on
the transmit side: the same waveguide, described by angle or by mode.

Three practical levers follow, and all three are array design rather than
acoustics: shading trades beamwidth for sidelobes, element spacing above
lambda/2 folds a grating lobe back into the fan, and aperture sets how finely
two arrivals can be separated.

Uses: Receiver as a vertical array ·
shading_taper · beamform_field (a Field whole; BeamformedField.snr_dB) ·
Modes.grazing_angles_deg (the edge of the
trapped-mode fan) · Kraken
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustic_signal import beamform_field, shading_taper
from uacpy.acoustics import power_to_dB

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

FREQ, C_REF = 200.0, 1500.0
SOURCE_LEVEL_dB, NOISE_LEVEL_dB = 180.0, 60.0
HALF = 0.5 * C_REF / FREQ                     # the Nyquist element spacing

env = uacpy.Environment(
    name='vla-duct', bathymetry=100.0, ssp=C_REF,
    bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
        sound_speed=1700.0, density=1.9,
        attenuation=0.5)),
)
source = uacpy.Source(depths=25.0, frequencies=FREQ,
                      source_level_dB=SOURCE_LEVEL_dB)
kraken = uacpy.Kraken()

# 24 elements at lambda/2, centred in the duct: an 86 m aperture in 100 m.
n_el = 24
elements = 50.0 + HALF * (np.arange(n_el) - (n_el - 1) / 2.0)
array = uacpy.Receiver(depths=elements, ranges=[5000.0])
field = kraken.run(env, source, array).at(range=5000.0)   # one value per element
print(f"array: {n_el} elements, {HALF:.2f} m apart, "
      f"{float(np.ptp(elements)):.1f} m aperture at {FREQ:g} Hz")

# Trapped modes: each is a plane-wave pair at +/- arccos(c / v_p)
modes = kraken.compute_modes(env, source)
grazing = modes.grazing_angles_deg(C_REF)    # nan for a mode slower than C_REF
mode_angles = grazing[np.isfinite(grazing)]
print(f"{mode_angles.size} trapped modes span "
      f"{mode_angles.min():.1f}-{mode_angles.max():.1f} deg grazing")

angles = np.linspace(-60.0, 60.0, 1201)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

# ── 1. what the array hears, against what the waveguide can send ────────
ax = axes[0]
scan = beamform_field(field, elements, angles, FREQ, sound_speed=C_REF)
theta_max = float(mode_angles.max())     # no trapped arrival is steeper
ax.axvspan(-theta_max, theta_max, color='C3', alpha=0.10,
           label=f'trapped-mode fan (±{theta_max:.1f}°)')
ax.axvline(-theta_max, color='C3', alpha=0.7, lw=1.1)
ax.axvline(theta_max, color='C3', alpha=0.7, lw=1.1)
scan.plot(ax=ax, color='C0', lw=1.3, label='conventional (unshaded)')
ax.set(ylim=(-35, 2), title='Arrivals live inside the trapped-mode fan')
ax.legend(fontsize=8, loc='lower right')

# ── 2. shading: beamwidth against sidelobes ─────────────────────────────
ax = axes[1]
for name, style in (('boxcar', 'C0-'), ('hann', 'C1-'), ('hamming', 'C2--')):
    shaded = beamform_field(field, elements, angles, FREQ, sound_speed=C_REF,
                            weights=shading_taper(n_el, name))
    b = power_to_dB(shaded.power / shaded.power.max(), ref=1.0)
    out = np.abs(angles) > theta_max + 2.0     # sidelobes: outside the fan
    shaded.plot(ax=ax, color=style[:2], ls=style[2:] or '-', lw=1.2,
                label=f"{name} (worst sidelobe {b[out].max():.0f} dB)")
ax.set(ylim=(-45, 2), title='Shading buys sidelobes with beamwidth')
ax.legend(fontsize=8, loc='lower right')

# ── 3. element spacing: the grating lobe (same aperture, spacing λ) ─────
ax = axes[2]
coarse = elements[::2]
aliased = beamform_field(np.asarray(field.data)[::2], coarse, angles, FREQ,
                         sound_speed=C_REF)
scan.plot(ax=ax, color='C0', lw=1.3, label=f'{HALF:.2f} m spacing (λ/2)')
aliased.plot(ax=ax, color='C3', lw=1.3, alpha=0.85,
             label=f'{2 * HALF:.2f} m spacing (λ) — aliased')
ax.set(ylim=(-35, 2), title='Above λ/2 a grating lobe folds in')
ax.legend(fontsize=8, loc='lower right')

fig.tight_layout()
fig.savefig(OUT / 'example_41_beam_response.png', dpi=140,
            bbox_inches='tight')
plt.close(fig)

# ── 4. SNR per look angle, and the beam power inside the fan ────────────
snr = scan.snr_dB(source_level_dB=SOURCE_LEVEL_dB,
                  noise_level_dB=NOISE_LEVEL_dB)               # (n_angles,)
print(f"peak beam at {angles[int(np.nanargmax(snr))]:+.1f} deg, "
      f"SNR {np.nanmax(snr):.1f} dB (SL {SOURCE_LEVEL_dB:g}, "
      f"NL {NOISE_LEVEL_dB:g} per element)")
inside_fan = np.abs(angles) <= theta_max
print(f"beam power inside the ±{theta_max:.1f} deg fan: "
      f"{100.0 * scan.power[inside_fan].sum() / scan.power.sum():.1f} % "
      f"(the fan is {100.0 * inside_fan.mean():.0f} % of the scanned angles)")
print(f"\nFigures written to {OUT}")
