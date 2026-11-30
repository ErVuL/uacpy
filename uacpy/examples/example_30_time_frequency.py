"""Time-frequency, wavenumber and slowness transforms.

Six transforms, each on the signal it suits:

* f-k — two plane waves in a space-time wavefield, separated by their apparent
  speed, with the 1500 m/s acoustic cone drawn over them.
* τ-p slant stack — two linear events focusing to points in (p, τ).
* Morlet CWT and Wigner-Ville — the same two-component transient, the second
  sharper but carrying a cross-term the first does not.
* Cepstrum — an echo delay recovered as a quefrency peak.
* Hyperbolic Radon — a curved (NMO) event focusing to its velocity.

Uses: acoustic_signal.ricker_wavelet(delay=) · fk_transform · taup_transform ·
cwt · wigner_ville · cepstrum · radon_transform · plot_fk(sound_speed=) ·
each result's .plot() (TauPResult, CWTResult, WignerVilleResult, Cepstrum,
RadonResult)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustic_signal import (cepstrum, cwt, fk_transform,
                                   radon_transform, ricker_wavelet,
                                   taup_transform, wigner_ville)

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

fs = 2000.0


# (A) Two plane waves at 1500 and 2500 m/s, tapered, for the f-k transform.
n_times, n_channels, dx = 256, 48, 1.5
t_fk = np.arange(n_times) / fs
x_fk = np.arange(n_channels) * dx
f0 = 200.0
wavefield = (
    np.cos(2 * np.pi * (f0 * t_fk[:, None] - (f0 / 1500.0) * x_fk[None, :]))
    + 0.8 * np.cos(2 * np.pi * (f0 * t_fk[:, None]
                                + (f0 / 2500.0) * x_fk[None, :])))
wavefield *= np.hanning(n_times)[:, None] * np.hanning(n_channels)[None, :]
fk = fk_transform(wavefield, fs, dx)     # a density; plot_fk reads its scaling

# (B) Two linear events in a pulsed gather, for the τ-p slant stack.
gather_fs, gather_nt, gather_nx, gather_dx = 1000.0, 512, 48, 10.0
t_gather = np.arange(gather_nt) / gather_fs
x_gather = np.arange(gather_nx) * gather_dx
# delay= broadcasts: one pulse per trace at its own arrival time
gather = sum(ricker_wavelet(t_gather[:, None], 40.0,
                            delay=tau + slowness * x_gather[None, :])
             for slowness, tau in [(1 / 1800.0, 0.04), (-1 / 2500.0, 0.13)])
# |p| to 1/1200 s/m so the 1500 m/s line fits; past 6.2e-4 s/m the 40 Hz pulses
# on 10 m spacing alias, which taup_transform's notice says
slant = taup_transform(gather, gather_fs, gather_dx, p_max=1 / 1200.0,
                       n_slownesses=301)

# (C, D) One transient with two components, for the CWT and Wigner-Ville.
t = np.arange(1024) / fs
transient = (
    np.sin(2 * np.pi * 150 * t) * np.exp(-0.5 * ((t - 0.20) / 0.03) ** 2)
    + np.sin(2 * np.pi * 500 * t) * np.exp(-0.5 * ((t - 0.40) / 0.03) ** 2))
scalogram = cwt(transient, fs, n_frequencies=140)
wv = wigner_ville(transient, fs)

# (E) A broadband pulse and its echo, for the cepstrum.
pulse = (np.exp(-((t - 0.06) / 0.004) ** 2)
         * np.cos(2 * np.pi * 250.0 * (t - 0.06)))
echo_delay = 0.040
shift = int(echo_delay * fs)
with_echo = pulse.copy()
with_echo[shift:] += 0.7 * pulse[:-shift]
ceps = cepstrum(with_echo, sample_rate=fs)
# Echo search over 8-100 ms of quefrency, above the pulse's own envelope
low, high = int(0.008 * fs), int(0.1 * fs)

# (F) A hyperbolic (NMO) event, for the Radon transform.
true_velocity = 1500.0
hyperbolic = ricker_wavelet(
    t_gather[:, None], 40.0,
    delay=np.sqrt(0.07 ** 2 + (x_gather[None, :] / true_velocity) ** 2))
velocities = np.linspace(1200.0, 2000.0, 121)
radon = radon_transform(hyperbolic, gather_fs, gather_dx,
                        moveout=velocities, kind='hyperbolic')

# The panels are (slowness or velocity, τ): the row of the largest value is
# the winning p or v
p_row = np.unravel_index(np.argmax(np.abs(slant.panel)), slant.panel.shape)[0]
v_row = np.unravel_index(np.argmax(np.abs(radon.panel)), radon.panel.shape)[0]
print(f"  τ-p strongest event ≈ {1 / abs(slant.slownesses[p_row]):.0f} m/s")
print(f"  cepstrum peak "
      f"{ceps.quefrencies[low + np.argmax(ceps.cepstrum[low:high])] * 1e3:.1f} ms "
      f"(echo {echo_delay * 1e3:.0f} ms)")
print(f"  hyperbolic Radon focus {radon.moveout[v_row]:.0f} m/s "
      f"(true {true_velocity:.0f})")

fig, axes = plt.subplots(3, 2, figsize=(12, 14), constrained_layout=True)

# The gather is synthetic and unit-less, so the density is referred to 1
# (ref=1.0); the colour window is the 40 dB below its peak.
uacpy.plot.plot_fk(fk, ax=axes[0, 0], ref=1.0, dynamic_range_dB=40,
                   cmap='jet', sound_speed=1500,
                   title='f-k density + 1500 m/s cone')
axes[0, 0].set_ylim(0, 400)

slant.plot(ax=axes[0, 1], sound_speed=1500,
           title='τ-p slant stack + 1500 m/s')

scalogram.plot(ax=axes[1, 0], title='Morlet CWT scalogram')
axes[1, 0].set_yscale('log')

wv.plot(ax=axes[1, 1], vmin=0.0, vmax=wv.distribution.max(),
        title='Wigner-Ville (cross-term near 325 Hz)')
axes[1, 1].set_ylim(0, 700)

ceps.plot(ax=axes[2, 0], color='#1f77b4', lw=1.2,
          title='Cepstrum — echo-delay recovery')
axes[2, 0].axvline(echo_delay, color='crimson', ls='--',
                   label=f'echo {echo_delay * 1e3:.0f} ms')
axes[2, 0].axvline(2 * echo_delay, color='crimson', ls=':', alpha=0.6,
                   label=f'2× ({2 * echo_delay * 1e3:.0f} ms)')
axes[2, 0].set_xlim(low / fs, high / fs)
# The value axis follows the search band, not the pulse's own envelope at
# quefrency 0, which is a hundred times the echo rahmonic.
axes[2, 0].set_ylim(1.2 * ceps.cepstrum[low:high].min(),
                    1.2 * ceps.cepstrum[low:high].max())
axes[2, 0].legend(loc='upper right')

radon.plot(ax=axes[2, 1], title='Hyperbolic Radon (velocity)')
axes[2, 1].axvline(true_velocity, color='w', ls='--', lw=1.1)

fig.suptitle('Time-frequency, wavenumber and slowness transforms',
             fontsize='x-large', fontweight='bold')
fig.savefig(OUT / 'example_30_time_frequency.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
