"""Figures for ``docs/guide/signal.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy import acoustic_signal as sig
from uacpy.acoustic_signal import analytic_signal, band_levels, lfm_chirp, make_bandlimited_noise, processing_gain_dB, pulse_compression, welch, synthesize_noise_from_psd
from uacpy.models import Bellhop, RunMode
from uacpy.plot import plot_band_levels, plot_psd, plot_waveform

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


def _dB(x, floor=-60.0):
    """Amplitude (real or complex) -> dB re peak, clipped at ``floor``."""
    a = np.abs(np.asarray(x))
    peak = a.max()
    with np.errstate(divide='ignore'):
        d = 20.0 * np.log10(a / peak)
    return np.maximum(d, floor)


# ── 1. waveform catalogue ────────────────────────────────────────────────────


def waveform():
    """The LFM chirp of the page's five generators, against time."""
    fs = 8000.0
    lfm = sig.lfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)
    hfm = sig.hfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)  # noqa: F841
    burst = sig.tone_burst(400.0, 8, sample_rate=fs)  # noqa: F841
    t = np.arange(lfm.size) / fs
    ricker = sig.ricker_wavelet(t, 200.0)  # noqa: F841
    chips = sig.m_sequence(6)                      # noqa: F841
    plot_waveform(lfm, fs, time_unit='ms')
    return plt.gcf()


# ── 2. the two chirps in time-frequency ──────────────────────────────────────


# ── 3. matched filtering through a modelled channel ──────────────────────────


def _bellhop_arrivals():
    """Bellhop arrival structure at 3 km / 60 m in the shallow-water channel."""
    env, _, _ = shallow_water()
    source = uacpy.Source(depths=25.0, frequencies=3000.0)
    point = uacpy.Receiver(depths=60.0, ranges=3000.0)
    return Bellhop(n_beams=6000, launch_angles_deg=(-60.0, 60.0)).run(
        env, source, point, run_mode=RunMode.ARRIVALS)


def pulse_compression_gain():
    """Compress an LFM chirp back out of a modelled multipath channel."""
    rng = np.random.default_rng(0)
    fs = 20_000.0
    freq_start, freq_end, T = 1000.0, 5000.0, 0.05
    tx = lfm_chirp(freq_start, freq_end, T, sample_rate=fs)

    arr = _bellhop_arrivals()
    # Each arrival's copy of the chirp, filtered by its volume absorption
    # across the band, on the record's own clock.
    received = arr.synthesize_time_series(source_waveform=tx, sample_rate=fs)
    t_rx = received.times
    rx = received.data[0, 0]
    # The 0 dB-source record placed at SL = 180 dB re 1 µPa² m², in Pa,
    # plus noise at 72 dB re 1 µPa²/Hz over the chirp's band.
    clean = rx * 1e-6 * 10.0 ** (180.0 / 20.0)
    noise = make_bandlimited_noise(3000.0, 4000.0, rx.size / fs, sample_rate=fs,
                                   psd_level_dB=72.0, rng=rng)
    noisy = clean + noise

    lags, comp = pulse_compression(analytic_signal(noisy), analytic_signal(tx), fs)
    lags = lags + t_rx[0]
    gain = processing_gain_dB(freq_end - freq_start, T)
    span = (arr.delays.min(), arr.delays.max())

    # Input SNR, measured rather than asserted: signal RMS over the arrival
    # window against the RMS of the noise actually drawn.
    inside = (t_rx >= span[0]) & (t_rx <= span[1])
    snr_dB = 20.0 * np.log10(np.sqrt(np.mean(clean[inside] ** 2))
                             / np.std(noisy - clean))

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4))
    plot_waveform(noisy, fs, axes[0], t_start=float(t_rx[0]), lw=0.4,
                  color='#9aa5b1')
    plot_waveform(noisy, fs, axes[0], t_start=float(t_rx[0]), value='envelope',
                  lw=0.7, color='#c0392b', label='envelope()',
                  title=f'Received — a 50 ms chirp smeared over '
                        f'{1e3 * (span[1] - span[0]):.0f} ms of Bellhop '
                        f'multipath, at {snr_dB:+.0f} dB in-band SNR')
    axes[0].title.set(fontweight='bold', fontsize=10)
    axes[0].set_ylabel('Pressure (Pa)')

    keep = (lags > 1.85) & (lags < 2.45)
    axes[1].plot(lags[keep], _dB(comp[keep], floor=-40.0), lw=0.6,
                 color='#1f4e79')
    axes[1].axvspan(*span, color='#f0ad4e', alpha=0.18,
                    label='Bellhop arrival window')
    axes[1].set_title(f'Matched-filter output — the channel impulse response, '
                      f'resolved to 1/B = {1e3 / (freq_end - freq_start):.2f} ms '
                      f'(processing gain 10·log10(BT) = {gain:.0f} dB)',
                      fontweight='bold', fontsize=10)
    axes[1].set_xlabel('Delay (s)')
    axes[1].set_ylabel('Level (dB re peak)')
    axes[1].set_ylim(-40.0, 3.0)
    for ax in axes:
        ax.set_xlim(1.85, 2.45)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Pulse compression against a modelled channel',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


# ── 4. waveform resolution: the ambiguity surface ────────────────────────────


def ambiguity():
    """The delay-Doppler ambiguity surface of the compressed chirp."""
    fs = 20_000.0
    freq_start, freq_end, T = 1000.0, 5000.0, 0.05
    tx = lfm_chirp(freq_start, freq_end, T, sample_rate=fs)
    doppler = np.linspace(-300.0, 300.0, 121)
    chi = sig.ambiguity_function(sig.analytic_signal(tx), fs,
                                 doppler_shifts=doppler)
    chi.plot(reference='peak', dynamic_range_dB=30.0)
    return plt.gcf()


# ── 5. the time-frequency resolution trade-off ───────────────────────────────


# ── 6. Wigner-Ville and its cross-terms ──────────────────────────────────────


# ── 7. f-k filtering of a modelled array gather ──────────────────────────────


# ── 8. modal dispersion and warping ──────────────────────────────────────────


# ── 9. spectra, levels and bands ─────────────────────────────────────────────


def spectra_and_bands():
    """A synthesised soundscape, its Welch PSD, and its decidecade band levels."""
    rng = np.random.default_rng(0)
    f_target = np.logspace(np.log10(10.0), np.log10(10_000.0), 200)
    level_dB = 100.0 - 17.0 * np.log10(f_target / 100.0)
    level_dB += 12.0 * np.exp(-0.5 * ((np.log10(f_target / 300.0)) / 0.02) ** 2)
    target = 1e-12 * 10.0 ** (level_dB / 10.0)          # Pa²/Hz

    fs = 25_000.0
    x = synthesize_noise_from_psd(
        target, f_target, duration=30.0, sample_rate=fs, method='log',
        rng=rng)
    frequencies, power = welch(x, fs, nperseg=32768)
    band = (frequencies >= 20.0) & (frequencies <= 11_000.0)
    bands = band_levels(power[band], frequencies=frequencies[band])
    centers = bands.centers

    shown = frequencies >= 10.0
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    plot_psd(frequencies[shown], power[shown], ax=axes[0],
             label='welch() of the realisation', ymin=55, ymax=125,
             color='#1f4e79', lw=0.6,
             title='synthesize_noise_from_psd → welch')
    plot_psd(f_target, target, ax=axes[0], label='target PSD', ymin=55,
             ymax=125, color='#f0ad4e', lw=2.0, ls='--')
    # The density at each band centre, drawn under the band levels
    plot_psd(centers, np.interp(centers, frequencies, power), ax=axes[1],
             ymin=55, ymax=125, color='#f0ad4e', lw=2.0, zorder=3,
             label='density level at the same frequency')
    plot_band_levels(bands, ax=axes[1], color='#1f4e79',
                     title='band_levels(power, frequencies)')
    axes[1].set_ylim(55, 125)
    axes[1].legend(fontsize=8, loc='lower left')
    fig.suptitle('Spectral density versus band level',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


FIGURES = {
    'signal_waveform': waveform,
    'signal_pulse_compression': pulse_compression_gain,
    'signal_ambiguity': ambiguity,
    'signal_levels': spectra_and_bands,
}
