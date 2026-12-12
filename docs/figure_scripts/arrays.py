"""Figures for ``docs/guide/arrays.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import uacpy
from uacpy import acoustic_signal as sig
from uacpy.plot import plot_beam_power

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


def beam_pattern():
    """The beam pattern of a 16-element half-wavelength line, from broadside."""
    c, f = 1500.0, 1500.0                         # a 1 m wavelength
    z = np.arange(16) * 0.5                       # 16 elements at λ/2
    angles = np.linspace(-90.0, 90.0, 721)
    e = sig.steering_vectors(z, angles, f, c)
    wave = sig.steering_vectors(z, [0.0], f, c)[0]
    R = np.outer(wave, wave.conj())               # a plane wave from broadside
    plot_beam_power(angles, sig.bartlett(R, e))
    return plt.gcf()


def bearings():
    """Two sources 4° apart in a recording: the page loops over three
    processors, one figure each; the last, MUSIC, is the one shown."""
    c = 1500.0
    fs, f0 = 4000.0, 250.0
    z = 3.0 * np.arange(16)
    t = np.arange(16384) / fs
    rng = np.random.default_rng(0)
    data = 0.5 * rng.standard_normal((t.size, z.size))
    for bearing, tone in ((18.0, 250.0), (22.0, 251.0)):
        delay = z * np.sin(np.radians(bearing)) / c
        data += np.cos(2 * np.pi * tone * (t[:, None] - delay))
    snaps = sig.snapshots(data, fs, f0, nperseg=256)
    R = snaps.covariance()
    scan = np.arange(-60.0, 60.5, 0.5)
    e = sig.steering_vectors(z, scan, snaps.frequency, c)
    at = np.isin(scan, [18.0, 20.0, 22.0])
    for power in (sig.bartlett(R, e), sig.mvdr(R, e),
                  sig.music_spectrum(R, e, n_sources=2)):
        print(np.round(10 * np.log10(power[at] / power.max()), 1))  # 18, 20, 22°
        plot_beam_power(scan, power)
    return plt.gcf()


def beamformed_field():
    """A vertical line beamformed straight off a Kraken run."""
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
    source = uacpy.Source(depths=30.0, frequencies=250.0)
    array = uacpy.Receiver(depths=np.linspace(20.0, 80.0, 21), ranges=2000.0)
    field = uacpy.Kraken().run(env, source, array)
    beams = sig.beamform_field(field, np.linspace(-30.0, 30.0, 121),
                               weights=sig.shading_taper(21))
    print(beams.best_angle_deg, beams.array_gain())
    beams.plot()
    return plt.gcf()


FIGURES = {
    'arrays_beam_pattern': beam_pattern,
    'arrays_bearings': bearings,
    'arrays_beamformed_field': beamformed_field,
}
