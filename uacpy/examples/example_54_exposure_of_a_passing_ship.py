"""The exposure a ship leaves as it passes, slows down and waits.

A merchant ship enters the Sound between Rum and Eigg (Scotland), slows down,
waits a quarter of an hour and leaves. Its places and times are given as an AIS
log gives them, its noise as a spectrum (Wales and Heitmeyer 2002, the mean of
merchant ships). A fan of transects leaves each waypoint over the fetched
seafloor, up to the coast; the received level is then integrated over the time
of the passage, weighted for low-frequency cetaceans, whose TTS onset for
non-impulsive sound is 179 dB (Southall et al. 2019, Table 6). The spectrum is
the same all along: a ship that waits is quieter than this, and one ship can be
10 dB or more away from the mean. Example 53 takes a source of pulses.

Uses: exposure_fans(source_psd_dB=) · Field.accumulate_passage ·
noise.ship_source_level_wales_heitmeyer · data.points_along ·
data.fetch_bathy_grid · Field.plot(track=, bathymetry=)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy import data
from uacpy.noise import EXPOSURE_THRESHOLDS, ship_source_level_wales_heitmeyer

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# The log of the ship: (lat, lon) and s, the fourth line the end of its wait
TRACK = [(56.930, -6.360), (56.920, -6.310), (56.917, -6.290),
         (56.917, -6.290), (56.895, -6.250)]
TIMES = [0.0, 650.0, 1100.0, 2000.0, 2800.0]
LISTEN = 20.0                                    # m, the animal's depth
TTS = EXPOSURE_THRESHOLDS['LF']['non_impulsive']['TTS']['SEL']

if __name__ == '__main__':
    fans = uacpy.exposure_fans(
        uacpy.Bellhop(backend='fortran'),
        dict(date='2026-06-18', bottom_sources='emodnet',
             with_absorption=True),
        data.points_along(TRACK, spacing=1500.0),
        uacpy.Source(depths=6.0, frequencies=np.arange(100.0, 2000.0, 10.0)),
        uacpy.Receiver(depths=[LISTEN], ranges=np.geomspace(20.0, 9500.0, 64)),
        source_psd_dB=ship_source_level_wales_heitmeyer, weighting='LF',
        bearings_deg=np.arange(0.0, 360.0, 15.0), depth_min=8.0)
    print(fans)

    plan = fans.accumulate_passage(
        TRACK, TIMES, lats=np.linspace(56.880, 56.950, 120),
        lons=np.linspace(-6.39, -6.19, 180)).at(depth=LISTEN)
    fig, ax = plt.subplots(figsize=(8, 6.2), layout='constrained')
    seafloor = data.fetch_bathy_grid((56.875, 56.955), (-6.40, -6.18),
                                     n_lat=20, n_lon=53)   # GEBCO's cells
    plan.plot(ax=ax, track=TRACK, bathymetry=seafloor, contours=[150],
              vmin=125, vmax=165, title='A ship that passes and waits')
    print(f"loudest place: {np.nanmax(plan.data):.0f} dB, TTS onset {TTS:g} dB")
    fig.savefig(OUT / 'example_54_exposure_of_a_passing_ship.png', dpi=150)
    plt.close(fig)
