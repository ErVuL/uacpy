"""JANUS standard beacon (NATO STANAG 4748).

Build, transmit and decode a standards-compliant JANUS baseline packet — the
open NATO underwater interoperability protocol. A 64-bit packet with CRC-8,
rate-1/2 K=9 convolutional coding and depth-13 interleaving, sent as FH-BFSK in
the initial band, through delay + reverberation + noise, then detected and
decoded.

Uses: comms.JanusPacket · comms.janus_transmit / janus_detect /
janus_receive · acoustic_signal.spectrogram ·
JanusDetection.plot (plot_sync_metric) · uacpy.io.write_wav
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy import comms
from uacpy.acoustic_signal import spectrogram
from uacpy.comms import janus   # the band constants FC_INITIAL, BW_INITIAL

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0xACED)
fs = 48000.0

# Class user id 16 is "NATO JANUS reference implementation", whose app type 0
# plugin carries an 8-bit station identifier. The 34 app-data bits are filled
# arbitrarily: this example exercises the waveform, not the plugin's fields.
app_data = np.zeros(34, dtype=int)
app_data[:16] = comms.bytes_to_bits(b"SOS")[:16]
packet = comms.JanusPacket(class_id=16, app_type=0, app_data=app_data,
                           mobility=1)
print(f"  packet   : 64 bits, v{janus.JANUS_VERSION}, class {packet.class_id}, "
      f"app type {packet.app_type}")
print(f"  band     : Fc={janus.FC_INITIAL / 1e3:.2f} kHz, "
      f"Bw={janus.BW_INITIAL / 1e3:.2f} kHz, Cd=6.25 ms")

# 32 preamble chips + 144 data chips of FH-BFSK.
waveform = comms.janus_transmit(packet, sample_rate=fs)
uacpy.io.write_wav(OUT / 'example_34_janus.wav', waveform, fs, normalize=True,
                   metadata={'title': 'JANUS baseline packet',
                             'comment': 'NATO STANAG 4748, initial band'})
print(f"  waveform : {waveform.size} samples, {waveform.size / fs:.2f} s @ "
      f"{fs / 1e3:.0f} kHz")

# Channel: propagation delay, a 30 ms reverberation echo, then noise.
received = np.concatenate([np.zeros(811), waveform])
delay = int(0.03 * fs)
echo = np.zeros_like(received)
echo[delay:] = 0.4 * received[:received.size - delay]
received = received + echo
snr_dB = 12.0
# The SNR is referred to the clean beacon's power, not to the echo-laden record.
received = comms.awgn(received, snr_dB, reference_power=np.mean(waveform ** 2),
                      rng=rng)

# janus_detect returns the GO-CFAR statistic the receiver searches;
# janus_receive detects, demodulates, decodes and parses the packet.
detection = comms.janus_detect(received, fs)
start = detection.start
decoded, reception = comms.janus_receive(received, fs)
print(f"  preamble : detected at sample {start} (GO-CFAR)")
print(f"  CRC      : {'OK' if reception.crc_ok else 'FAIL'}")
print(f"  decoded  : class {decoded.class_id}, app type {decoded.app_type}, "
      f"mobility {decoded.mobility}, "
      f"payload match {np.array_equal(decoded.app_data, app_data)}")

fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
# The waveform's samples read as pascals: the levels are dB re 1 Pa²/Hz.
spectrogram(waveform, fs, nperseg=256, noverlap=224).plot(
    ax=axes[0], ref=1.0, freq_min=janus.FC_INITIAL - janus.BW_INITIAL,
    freq_max=janus.FC_INITIAL + janus.BW_INITIAL,
    title='FH-BFSK waveform — hopping over 13 tone pairs')
axes[0].axhline(janus.FC_INITIAL, color='w', ls='--', lw=0.8)

detection.plot(ax=axes[1], title='GO-CFAR preamble detection statistic')
axes[1].axvline(start / fs, color='g', ls=':', lw=1, label='detected preamble')
axes[1].legend()

fig.savefig(OUT / 'example_34_janus_beacon.png', dpi=120)
plt.close(fig)
