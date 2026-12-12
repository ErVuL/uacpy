"""Figures for ``docs/guide/comms.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
Every random stream is seeded, so the figures are reproducible.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy import comms
from uacpy.acoustic_signal import channel_response
from uacpy.models import Bellhop, RunMode
from uacpy.plot import plot_channel, plot_received_symbols

GUIDE = True

BAUD = 1000.0           # symbol rate (Hz) used by the single-carrier figures
ROW3 = (13.0, 4.2)
# ── 1. Equalisation: the constellation, before and after ─────────────────────


# ── 2. BER versus Eb/N0, against theory ──────────────────────────────────────


def ber_curve():
    """Measured QPSK error rates against Eb/N0; the page's theory curve draws
    a figure of its own."""
    rng = np.random.default_rng(0)
    link = comms.simulate_link('qpsk', 6.0, rng=rng)
    print(link.ber)
    ebn0 = np.arange(0.0, 9.0, 2.0)
    measured = comms.ber_sweep('qpsk', ebn0, 20000, rng=rng)
    measured.plot(label='QPSK measured')
    fig = plt.gcf()
    comms.ber_theory_curve('qpsk', ebn0).plot(label='QPSK theory')
    return fig


# ── 3. Pulse shaping and the eye ─────────────────────────────────────────────


# ── 4. Finding the frame ─────────────────────────────────────────────────────


# ── 5. OFDM ──────────────────────────────────────────────────────────────────

N_SC, CP = 256, 32
# ── 6. Doppler ───────────────────────────────────────────────────────────────


# ── 7. DSSS ──────────────────────────────────────────────────────────────────


# ── 8. JANUS ─────────────────────────────────────────────────────────────────


# ── 9. A link through a modelled channel ─────────────────────────────────────


def bellhop_channel():
    """Drive the modem with a Bellhop arrival structure instead of a guess."""
    env, source, _ = shallow_water()
    point = uacpy.Receiver(depths=60.0, ranges=3000.0)
    arrivals = Bellhop(n_beams=4000, launch_angles_deg=(-10.0, 10.0)).run(
        env, source, point, run_mode=RunMode.ARRIVALS)

    fc = source.frequencies[0]
    gains = (arrivals.received_amplitudes
             * np.exp(-2j * np.pi * fc * arrivals.delays))
    delays = arrivals.delays - arrivals.delays.min()
    channel = comms.multipath_channel(gains, delays, sample_rate=BAUD)
    channel /= np.abs(channel).max()

    rng = np.random.default_rng(0)
    dfe = comms.DFE(n_ff=24, n_fb=32, forget=0.999)
    link = comms.simulate_link('qpsk', 20.0, 20000, channel=channel,
                               equalizer=dfe, n_train=2000, rng=rng)

    fig, axes = plt.subplots(1, 3, figsize=ROW3)
    plot_channel(channel, BAUD, axes[0],
                 title=f'{len(arrivals)} arrivals → {channel.size} taps at 1 kBd')
    channel_response(channel, BAUD).plot(ax=axes[1])
    plot_received_symbols(link.rx_symbols[4000:], axes[2],
                          ideal=comms.Modulator('qpsk').constellation,
                          title=f'QPSK after the DFE — BER {link.ber:.1e}')
    fig.suptitle('A 1 kBd QPSK link over the modelled 3 km shallow-water '
                 'channel, Eb/N0 = 20 dB', fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


FIGURES = {
    'comms_ber': ber_curve,
    'comms_bellhop_channel': bellhop_channel,
}
