"""The exposure a survey leaves on a real coast: a turn, two tow depths.

A vessel tows a sparker between the islands of Rum and Eigg (Scotland), firing
once a second: a leg to the east 3 m deep, then a leg to the south-east 6 m
deep. A fan of transects leaves each waypoint of the track, its depth,
sediment, sound speed and absorption fetched along every bearing, up to the
coast. The shots are then summed on a map, against the impulsive TTS-onset
threshold of very-high-frequency cetaceans (Southall et al. 2019, Table 7).
The same fans give a second map in seconds: a shot every two seconds.
Example 47 takes the same sum over a flat, uniform sea.

Uses: exposure_fans · Field.accumulate_shots · data.points_along ·
acoustic_signal.scale_to_source_level · data.fetch_bathy_grid ·
Field.plot(track=, bathymetry=, contours=)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy import data
from uacpy.acoustic_signal import ricker_wavelet, scale_to_source_level

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

SPEED, INTERVAL = 2.0, 1.0                       # m/s, s between shots
PATH = [(56.920, -6.340), (56.925, -6.275), (56.908, -6.248)]    # (lat, lon)
LISTEN = 15.0                                    # m, the animal's depth
RATE = 16000.0
TTS = uacpy.noise.EXPOSURE_THRESHOLDS['VHF']['impulsive']['TTS']['SEL']

# Every shot of the path, 3 m deep on the first leg and 6 m on the second
shots = data.points_along(PATH, spacing=SPEED * INTERVAL)
first_leg = data.transect_length(*PATH[:2]) / (SPEED * INTERVAL)
depths = np.where(np.arange(len(shots)) < first_leg, 3.0, 6.0)

pulse = scale_to_source_level(
    ricker_wavelet(np.arange(-0.004, 0.004, 1 / RATE), 2800.0), 180.0,
    kind='energy', sample_rate=RATE)

if __name__ == '__main__':
    # One shot along every bearing of every waypoint: the slow part. 8 Hz
    # steps keep the SEL within 0.3 dB of 2 Hz steps on 95 % of the cells.
    fans = uacpy.exposure_fans(
        uacpy.Bellhop(backend='fortran'),
        dict(date='2026-06-18', bottom_sources='emodnet',
             with_absorption=True),
        PATH, uacpy.Source(depths=[3.0, 6.0],
                           frequencies=np.arange(155.0, 8000.0, 8.0)),
        uacpy.Receiver(depths=[LISTEN], ranges=np.geomspace(10.0, 6000.0, 60)),
        source_waveform=pulse, sample_rate=RATE, weighting='VHF',
        bearings_deg=np.arange(0.0, 360.0, 15.0), depth_min=5.0)
    print(fans)

    # The shots on the map, then half of them
    seafloor = data.fetch_bathy_grid((56.875, 56.955), (-6.40, -6.18),
                                     n_lat=20, n_lon=53)   # GEBCO's cells
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout='constrained')
    for ax, every in zip(axes, (1, 2)):
        plan = fans.accumulate_shots(
            shots[::every], source_depths=depths[::every],
            lats=np.linspace(56.880, 56.950, 120),
            lons=np.linspace(-6.39, -6.19, 180)).at(depth=LISTEN)
        plan.plot(ax=ax, track=PATH, bathymetry=seafloor, contours=[TTS],
                  vmin=120, vmax=155,
                  title=f'A shot every {every * INTERVAL:g} s')
        print(f"a shot every {every * INTERVAL:g} s: "
              f"{np.mean(plan.data > TTS):.0%} of the map above {TTS:g} dB")
    fig.savefig(OUT / 'example_53_exposure_map_of_a_survey.png', dpi=150)
    plt.close(fig)
