"""Figures for ``docs/guide/environment.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


import uacpy

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


# ── bespoke scenarios ────────────────────────────────────────────────────────


def shelf_break():
    """A shelf-break transect exercising every carrier at once.

    Seafloor falling from 90 m to 380 m over 20 km, a summer profile with a
    thermocline at 60 m, a seabed that turns from sand-over-limestone to
    silt-over-chalk past the break, and a wind-driven sea surface. The
    receiver is a vertical array at 18 km.
    """
    env = uacpy.Environment(
        name='Shelf break',
        bathymetry=[(0.0, 90.0), (6000.0, 110.0),
                    (12000.0, 210.0), (20000.0, 380.0)],
        ssp=[(0.0, 1522.0), (20.0, 1521.0), (60.0, 1502.0),
             (150.0, 1492.0), (380.0, 1488.0)],
        bottom=uacpy.Bottom.from_columns(
            [uacpy.SeabedColumn.from_presets(
                layers=[('sand', 12.0)], halfspace='limestone'),
             uacpy.SeabedColumn.from_presets(
                layers=[('silt', 30.0)], halfspace='chalk')],
            ranges=[0.0, 20_000.0],
        ),
        altimetry=uacpy.generate_sea_surface(
            20_000.0, wind_speed_19_5m_kn=30.0, n_points=1200,
            rng=np.random.default_rng(0)),
    )
    source = uacpy.Source(depths=40.0, frequencies=150.0)
    receiver = uacpy.Receiver(depths=np.linspace(40.0, 320.0, 8),
                              ranges=18_000.0)
    return env, source, receiver


# ── figures ──────────────────────────────────────────────────────────────────


def overview():
    """Everything at once: the six carriers of one Environment."""
    env, source, receiver = shelf_break()
    fig, _ = env.plot(source=source, receiver=receiver, figsize=(9.5, 4.6),
                      title='Environment — shelf-break transect')
    return fig


def munk_profile():
    """The canonical Munk profile, one of four ways the page builds one."""
    summer = uacpy.SoundSpeedProfile.from_pairs(  # noqa: F841
        [(0.0, 1523.0), (30.0, 1512.0), (60.0, 1497.0), (200.0, 1493.0)])
    munk = uacpy.SoundSpeedProfile.from_munk(5000.0)
    ctd = uacpy.SoundSpeedProfile.from_temperature_salinity(
        np.array([0.0, 50.0, 200.0]), [18.0, 12.0, 8.0], 35.0)
    section = uacpy.SoundSpeedProfile.from_casts(
        [0.0, 10_000.0], [[(0.0, 1520.0), (200.0, 1495.0)],
                          [(0.0, 1510.0), (200.0, 1492.0)]])
    print(section.is_range_dependent, ctd.sound_speed_at([50.0]))
    munk.plot()
    return plt.gcf()


def absorption():
    """The Francois-Garrison absorption coefficient against frequency."""
    warm = uacpy.FrancoisGarrison(temperature=20.0, salinity=35.0, pH=8.0)
    absorbing = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand',  # noqa: F841
                                  absorption=warm)
    alpha = warm.table(np.logspace(2, 5, 100), depths=50.0)
    alpha.plot()
    return plt.gcf()


FIGURES = {
    'env_overview': overview,
    'env_ssp_munk': munk_profile,
    'env_absorption': absorption,
}
