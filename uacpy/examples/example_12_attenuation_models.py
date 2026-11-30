"""Attenuation models — Thorp against Francois-Garrison.

Volume absorption from 10 Hz to 1 MHz, two formulas, what the environment does
to it, and the unit conversions in between.

Francois-Garrison has three terms, and which one dominates depends on the
frequency:

1. boric acid relaxation, below ~1 kHz — temperature, salinity and pH
   dependent (there is no low-frequency viscous mechanism; viscosity is term 3);
2. magnesium sulfate relaxation, ~10-500 kHz — relaxation at
   f₂ = 8.17·10^(8 − 1990/T_K) kHz, i.e. 76 kHz at 10 °C and 132 kHz at
   20 °C. Well below f₂ the term goes as A₂P₂·f²/f₂, so at 10 kHz warming
   *reduces* attenuation even though A₂ grows with temperature — the sign
   people get wrong (Francois & Garrison 1982, Part II);
3. pure-water viscous absorption, above ~500 kHz — proportional to f².

Uses: Thorp.table · FrancoisGarrison.table ·
convert_attenuation_units · acoustics.sound_speed_mackenzie ·
AbsorptionCoefficient.plot (curve and overlay) · the α(z, f) values of
a depth-resolved AbsorptionCoefficient · Field.plot of a loss along range
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustics import convert_attenuation_units
from uacpy.acoustics import sound_speed_mackenzie

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# ── The two models over the full band, at standard conditions ───────────────
frequencies = np.logspace(1, 6, 501)     # 10 Hz - 1 MHz, every decade a sample
TEMPERATURE, SALINITY, PH, DEPTH = 10.0, 35.0, 8.0, 100.0
a_thorp = uacpy.Thorp().table(frequencies)
# The band runs below the 200 Hz Francois-Garrison is fitted from, on purpose:
# its ValidityWarning says how much of the band is outside (here and below)
a_francois = uacpy.FrancoisGarrison(
    temperature=TEMPERATURE, salinity=SALINITY,
    pH=PH).table(frequencies, depths=DEPTH)
thorp, francois = a_thorp.data, a_francois.data

print(f"  at {TEMPERATURE:.0f} °C, S={SALINITY:.0f}, pH {PH}, {DEPTH:.0f} m:")
for probe in (100, 1000, 10000, 100000):
    index = int(np.argmin(np.abs(frequencies - probe)))
    print(f"    {probe:>7d} Hz  Thorp {thorp[index]:9.4f}  "
          f"F-G {francois[index]:9.4f}  Δ {francois[index] - thorp[index]:+8.4f}"
          f" dB/km")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
# A second .plot() on the same ax= overlays; the title goes on the last call
a_thorp.plot(ax=axes[0], label='Thorp (1967)', color='b', linewidth=2.5,
             alpha=0.8)
a_francois.plot(ax=axes[0], label='Francois-Garrison (1982)', color='r',
                linewidth=2.5, alpha=0.8,
                title='Attenuation vs frequency (full range)')
axes[0].set_xlim([frequencies[0], frequencies[-1]])

low_band = frequencies[frequencies <= 10000]
uacpy.Thorp().table(low_band).plot(
    ax=axes[1], label='Thorp', color='b', linewidth=2.5, alpha=0.8)
low_francois = uacpy.FrancoisGarrison(
    temperature=TEMPERATURE, salinity=SALINITY,
    pH=PH).table(low_band, depths=DEPTH)
low_francois.plot(ax=axes[1], label='Francois-Garrison', color='r',
                  linewidth=2.5, alpha=0.8,
                  title='Low frequency (10 Hz - 10 kHz)')
axes[1].set_yscale('linear')

fig.tight_layout()
fig.savefig(OUT / 'example_12a_model_comparison.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# ── One parameter at a time, over Francois-Garrison's fitted band ───────────
# Three values of T, S and pH each, the other two held at the baseline
PROBE_HZ = 10000
WATER = dict(temperature=TEMPERATURE, salinity=SALINITY, pH=PH)
fg_frequencies = np.logspace(np.log10(200.0), 6, 300)    # 200 Hz - 1 MHz
sweeps = [('temperature', (0.0, 10.0, 20.0), '°C'),
          ('salinity', (30.0, 35.0, 40.0), 'PSU'),
          ('pH', (7.7, 8.0, 8.3), '')]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
print(f"  sensitivity at {PROBE_HZ / 1000:.0f} kHz:")
for ax, (name, values, unit) in zip(axes, sweeps):
    for value in values:
        law = uacpy.FrancoisGarrison(**{**WATER, name: value})
        law.table(fg_frequencies, depths=DEPTH).plot(
            ax=ax, label=f'{name} = {value:g} {unit}'.strip(),
            title=f'Effect of {name}')
        alpha = float(np.ravel(law.table(PROBE_HZ, depths=DEPTH).data)[0])
        print(f"    {name} = {value:g} {unit}: {alpha:.3f} dB/km")
fig.tight_layout()
fig.savefig(OUT / 'example_12b_environmental_sensitivity.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# The sign: at 10 kHz the MgSO4 term dominates and warming REDUCES attenuation
warm = uacpy.acoustics.absorption_francois_garrison(
    PROBE_HZ, **{**WATER, 'temperature': 20.0}, depth=DEPTH)
cool = uacpy.acoustics.absorption_francois_garrison(
    PROBE_HZ, **WATER, depth=DEPTH)
print(f"  warming 10 → 20 °C at 10 kHz: {cool:.3f} → {warm:.3f} dB/km "
      f"({100 * (warm / cool - 1):+.0f}%, a decrease)")

# ── The same number in every unit ───────────────────────────────────────────
sound_speed = sound_speed_mackenzie()
per_km = float(np.ravel(uacpy.Thorp().table(PROBE_HZ).data)[0])
print(f"  {PROBE_HZ / 1000:.0f} kHz, c={sound_speed:.1f} m/s, "
      f"λ={sound_speed / PROBE_HZ:.4f} m:")
for unit, digits in (('dB/m', 7), ('dB/wavelength', 7), ('Nepers/m', 10)):
    value = convert_attenuation_units(per_km, PROBE_HZ, 'dB/km', unit,
                                      sound_speed)
    print(f"    {per_km:.4f} dB/km = {value:.{digits}f} {unit}")
back = convert_attenuation_units(
    convert_attenuation_units(per_km, PROBE_HZ, 'dB/km', 'dB/m', sound_speed),
    PROBE_HZ, 'dB/m', 'dB/km', sound_speed)
print(f"    round trip through dB/m: {back:.4f} dB/km, "
      f"matches {np.isclose(back, per_km)}")

# The absorption part of TL along range, as a Field
ranges = np.linspace(0.0, 100e3, 101)
absorption_loss = uacpy.Field(data=per_km * ranges / 1000.0,
                              coords={'range': ranges}, kind='pressure',
                              unit='dB')
fig, ax = absorption_loss.plot(
    figsize=(8, 5), title=f'Cumulative Thorp attenuation vs range '
                          f'({PROBE_HZ / 1000:.0f} kHz)')
fig.tight_layout()
fig.savefig(OUT / 'example_12c_unit_conversions.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# α(z, f): a depth axis on Francois-Garrison, T, S, pH held constant, so only
# the pressure terms vary (docs/guide/environment.md): α(f) at four depths
fg_depths = np.linspace(0.0, 4000.0, 81)
deep_francois = uacpy.FrancoisGarrison(temperature=TEMPERATURE,
                                       salinity=SALINITY, pH=PH)
over_depth = deep_francois.table(fg_frequencies, depths=fg_depths)
alpha_zf = np.asarray(over_depth.data)                 # (n_depths, n_freq)
ratio = alpha_zf / alpha_zf[0]
for probe in (1e3, 1e4, 1e5, 1e6):
    index = int(np.argmin(np.abs(fg_frequencies - probe)))
    print(f"    α(4 km)/α(0) at {probe / 1e3:6.0f} kHz: {ratio[-1, index]:.2f}")

fig, ax = plt.subplots(figsize=(8, 5.5))
khz_band = fg_frequencies[fg_frequencies >= 1e3]         # 1 kHz - 1 MHz
for depth_km in (0, 1, 2, 4):
    deep_francois.table(khz_band, depths=1000.0 * depth_km).plot(
        ax=ax, label=f'z = {depth_km} km', title='α(f) at four depths')
fig.suptitle(f'Volume absorption over depth — {TEMPERATURE:.0f} °C, '
             f'S = {SALINITY:.0f}, pH {PH:g}, held constant with depth',
             fontweight='bold')
fig.tight_layout()
fig.savefig(OUT / 'example_12d_absorption_over_depth.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
