"""Figures for the Examples of ``docs/reference/`` pages other than the
model pages.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
Each builder is one page's Example, ending in the one ``.plot()`` call whose
figure the page shows.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import uacpy
from uacpy.acoustic_signal import (bartlett, beamform_field, independent_beams,
                                   mvdr, plane_wave_array_gain, shading_taper,
                                   snapshots, steering_vectors)
from uacpy.acoustic_signal import (cwt, fk_transform, inverse_stft, lfm_chirp,
                                   spectrogram, stft, taup_transform)
from uacpy.analytic import free_field
from uacpy.noise import (WenzNoise, monopole_source_level,
                         nominal_source_depth, radiated_noise_level,
                         ship_source_level_wales_heitmeyer)

# Write into docs/reference/figures/.
FIGURE_DIR = Path(__file__).resolve().parent.parent / 'reference' / 'figures'


def field_trace():
    """``reference/results/field.md``: the pulse a receiver gets at 1 km."""
    source = uacpy.Source(depths=50.0, frequencies=np.arange(100.0, 401.0, 10.0))
    receiver = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9),
                              ranges=np.linspace(100.0, 1000.0, 10))
    H = free_field(source, receiver)       # H(f) over (depth, range, frequency)
    print(H.axes, H.dB.shape)              # .dB of complex pressure is TL

    tone = H.at(frequency=200.0)           # nearest sample; the axis moves to pinned
    print(tone.pinned, round(float(tone.at(depth=50.0, range=1000.0).dB), 1))

    pulse = np.hanning(64) * np.sin(2 * np.pi * 250.0 * np.arange(64) / 4000.0)
    trace = H.to_time_trace(depth=50.0, range=1000.0, source_waveform=pulse,
                            sample_rate=4000.0, t_start=0.6)
    trace.plot()
    return plt.gcf()


def eigenray_fan():
    """``reference/results/rays.md``: the eigenrays of a Pekeris guide."""
    env = uacpy.Environment(
        bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                        attenuation=0.5))
    source = uacpy.Source(depths=50.0, frequencies=1000.0)
    receiver = uacpy.Receiver(depths=[30.0], ranges=[2000.0])

    bellhop = uacpy.Bellhop()
    eigenrays = bellhop.compute_eigenrays(env, source, receiver)
    arrivals = bellhop.compute_arrivals(env, source, receiver)

    paths = eigenrays.distinct_paths()          # one ray per path
    loudest = arrivals.top_n_by_amplitude(5)    # noqa: F841
    H = arrivals.transfer_function(np.linspace(900.0, 1100.0, 201))
    print(paths.n_rays, 'paths;', arrivals.n_arrivals, 'arrivals;', H.axes)
    print(f"rms spread {arrivals.rms_delay_spread() * 1e3:.2f} ms, "
          f"coherence bandwidth {arrivals.coherence_bandwidth():.0f} Hz")
    eigenrays.plot()
    return plt.gcf()


def beam_power():
    """``reference/signal/beamforming.md``: the Hann-shaded beam of a plane
    wave from 20°."""
    fs, f0, c = 4000.0, 250.0, 1500.0
    z = 3.0 * np.arange(16)
    t = np.arange(8192) / fs
    delay = z * np.sin(np.radians(20.0)) / c
    rng = np.random.default_rng(0)
    data = (np.cos(2 * np.pi * f0 * (t[:, None] - delay))
            + 0.5 * rng.standard_normal((t.size, z.size)))
    snaps = snapshots(data, fs, f0, nperseg=256)
    R = snaps.covariance()
    angles = np.arange(-60.0, 60.5, 0.5)
    e = steering_vectors(z, angles, snaps.frequency, c)
    print(snaps.frequency, 'Hz,', snaps.data.shape[1], 'snapshots')
    print(angles[np.argmax(bartlett(R, e))], angles[np.argmax(mvdr(R, e))],
          'degrees')

    w = shading_taper(16)
    print(round(plane_wave_array_gain(w), 2), 'dB Hann against',
          round(plane_wave_array_gain(np.ones(16)), 2))
    print(round(independent_beams(z, angles, f0, weights=w), 2), 'independent looks')

    p = np.exp(-2j * np.pi * f0 / c * z * np.sin(np.radians(20.0)))
    beams = beamform_field(p[:, None], angles, positions=z, frequency=f0,
                           weights=w)
    print(float(beams.best_angle_deg[0]), round(float(beams.array_gain()[0]), 2))
    beams.plot()
    return plt.gcf()


def scalogram():
    """``reference/signal/timefreq.md``: the wavelet scalogram of a chirp."""
    fs = 8000.0
    x = lfm_chirp(500.0, 3000.0, 0.5, sample_rate=fs)

    S = spectrogram(x, fs, nperseg=256, detrend=False)
    ridge = S.frequencies[np.argmax(S.power, axis=0)]
    print(ridge[1] < ridge[-2])                         # the sweep rises

    Z = stft(x, fs, nperseg=256, detrend=False)
    back = inverse_stft(Z)
    print(np.allclose(back[1:], x[1:back.size]))        # exact round trip

    W = cwt(x, fs)
    W.plot()
    return plt.gcf()


def taup_panel():
    """``reference/signal/gathers.md``: the tau-p panel of a plane wave."""
    fs, dx, c = 2000.0, 1.0, 1500.0
    t = np.arange(512) / fs
    x = np.arange(16) * dx
    gather = np.stack([np.sinc(200.0 * (t - 0.05 - xi / c)) for xi in x], axis=1)

    taup = taup_transform(gather, fs, dx, slownesses=np.linspace(0.0, 1e-3, 301))
    row = np.argmax(np.abs(taup.panel).max(axis=1))
    print(round(1.0 / taup.slownesses[row]))            # apparent speed, m/s

    fk = fk_transform(gather, fs, dx)
    print(fk.power.shape, fk.scaling)
    taup.plot()
    return plt.gcf()


def environment():
    """``reference/environment.md``: a deepening shelf over sand."""
    env = uacpy.Environment(
        bathymetry=[(0.0, 100.0), (10000.0, 200.0)],
        ssp=[(0.0, 1520.0), (50.0, 1500.0), (200.0, 1495.0)],
        bottom='sand',
    )
    print(env)
    print(env.depth, env.range_max, env.is_range_dependent)
    print(env.ssp.sound_speed_at([25.0]).tolist())
    env.plot()
    return plt.gcf()


def plotting():
    """``reference/plotting.md``: a loss map beside the profile, on axes the
    caller lays out."""
    env = uacpy.Environment(
        bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                        attenuation=0.0))
    source = uacpy.Source(depths=30.0, frequencies=100.0)
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                              ranges=np.linspace(100.0, 5000.0, 200))
    tl = uacpy.analytic.pekeris(env, source, receiver)
    fig, (ax_ssp, ax_tl) = plt.subplots(1, 2, figsize=(10, 4),
                                        width_ratios=(1, 3))
    uacpy.plot.plot_ssp(env, ax=ax_ssp)
    tl.plot(ax=ax_tl, env=env)
    with tempfile.TemporaryDirectory() as scratch, contextlib.chdir(scratch):
        fig.savefig('tl.png')
    print(ax_tl.get_xlabel(), '|', ax_tl.get_ylabel())
    return fig


def wenz_spectrum():
    """``reference/noise.md``: the ambient spectrum and one ship's levels."""
    noise = WenzNoise(np.geomspace(10.0, 100e3, 200), wind_speed_kn=15.0,
                      shipping_level='high', water_depth='shallow')
    print('band 500-2000 Hz', round(noise.band_level(500.0, 2000.0), 1),
          'dB re 1 uPa^2')
    noise.plot()
    fig = plt.gcf()
    rnl = radiated_noise_level(120.0, 300.0)
    sl = monopole_source_level(rnl, 1000.0, nominal_source_depth(8.0))
    print('RNL', round(float(rnl), 1), 'SL', round(float(sl), 1),
          'dB re 1 uPa^2 m^2')
    print('fleet mean', round(float(ship_source_level_wales_heitmeyer(1000.0)), 1),
          'dB re 1 uPa^2 m^2/Hz')
    return fig


FIGURES = {
    'field_trace': field_trace,
    'rays_eigenrays': eigenray_fan,
    'beamforming_beams': beam_power,
    'timefreq_scalogram': scalogram,
    'gathers_taup': taup_panel,
    'environment_shelf': environment,
    'plotting_axes': plotting,
    'noise_wenz': wenz_spectrum,
}
