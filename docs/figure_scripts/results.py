"""Figures for ``docs/guide/results.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy.acoustic_signal import lfm_chirp
from uacpy.models import Bellhop, Bounce, Kraken, RunMode

GUIDE = True

CUT_DEPTH = 60.0        # m — the depth the range cut is taken at


def slicing():
    """A range cut of the loss map, the line the page's last call draws."""
    env, source, receiver = shallow_water()
    field = Bellhop(n_beams=3000).run(env, source, receiver)
    tl = field.to_dB()                          # transmission loss, a real Field in dB
    row = tl.at(depth=60.0)                     # a range cut
    print(row.axes, row.pinned)                 # ['range'] {'depth': 60.39...}
    column = tl.at(range=3000.0)                # noqa: F841
    cell = tl.eval(depth=60.0, range=3000.0)    # noqa: F841
    near = tl.window(range=(1000.0, 2000.0))    # noqa: F841
    loudest = tl.max()
    print(loudest.pinned)                       # where the loss is smallest

    tl.plot(env=env, source=source)             # two axes: a map
    row.plot()                                  # one axis: a line
    return plt.gcf()


def source_stack():
    """One panel per source depth; the page's ray stack draws a figure of
    its own."""
    env, _, receiver = shallow_water()
    three = uacpy.Source(depths=[15.0, 50.0, 85.0], frequencies=200.0)
    stack = Bellhop(n_beams=3000).run(env, three, receiver)
    print(stack.axes)                           # ['source_depth', 'depth', 'range']
    one = stack.at(source_depth=50.0)           # noqa: F841
    together = stack.superpose()                # noqa: F841
    stack.plot(env=env)
    fig = plt.gcf()

    rays = Bellhop(n_beams=50).run(env, three, receiver, run_mode=RunMode.RAYS)
    print(type(rays).__name__, rays.n_slabs)    # ResultStack 3
    rays.at(source_depth=15.0).plot(env=env)
    return fig


def eigenrays_and_arrivals():
    """The twelve eigenrays closest to one receiver; the page's arrival
    plot, the one the Bellhop page shows, draws a figure of its own."""
    env, _, _ = shallow_water()
    sample_rate = 4000.0
    chirp = lfm_chirp(150.0, 450.0, 0.04, sample_rate=sample_rate)
    waveform = chirp * np.hanning(chirp.size)

    tone = uacpy.Source(depths=25.0, frequencies=200.0)
    point = uacpy.Receiver(depths=60.0, ranges=3000.0)
    model = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0))
    eig = model.run(env, tone, point, run_mode=RunMode.EIGENRAYS)
    arr = model.run(env, tone, point, run_mode=RunMode.ARRIVALS)

    eig.top_n_by_miss(12).plot(env=env)         # the 12 closest eigenrays
    fig = plt.gcf()
    arr.plot()                                  # amplitude against delay
    print(arr.n_arrivals, round(arr.rms_delay_spread() * 1e3, 1), 'ms')
    trace = arr.synthesize_time_series(source_waveform=waveform,  # noqa: F841
                                       sample_rate=sample_rate)
    return fig


def modes_and_reflection():
    """The seabed's reflection coefficient from Bounce; the page's mode plot,
    sampled at its one receiver depth, draws a figure of its own."""
    env, _, _ = shallow_water()
    tone = uacpy.Source(depths=25.0, frequencies=200.0)
    point = uacpy.Receiver(depths=60.0, ranges=3000.0)
    modes = Kraken().run(env, tone, point, run_mode=RunMode.MODES)
    print(modes.n_modes, modes.phase_speeds[:3].round(1))
    modes.plot(n_modes=6)

    refl = Bounce().run(env, tone, point, run_mode=RunMode.REFLECTION)
    refl.plot(show_phase=True)
    return plt.gcf()


def time_synthesis():
    """``synthesize_time_series`` — H(f) convolved with a source chirp.

    The frequency grid sets the record length: Δf = 0.5 Hz gives 1/Δf = 2 s.
    The arrivals span 0.67 s (1 km) to 2.29 s (the 3 km tail), more than a 2 s
    record opened at t = 0 holds, so ``t_start=0.5`` places it at [0.5, 2.5] s.
    The chirp is Hann-shaded, as a projector transmits it; its spectrum is
    then 40 dB down outside 87-511 Hz, inside the 80-520 Hz band of H.
    """
    env, _, _ = shallow_water()
    source = uacpy.Source(depths=25.0,
                          frequencies=np.arange(80.0, 520.1, 0.5))
    receiver = uacpy.Receiver(depths=CUT_DEPTH,
                              ranges=np.linspace(1000.0, 3000.0, 9))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        H = Bellhop(n_beams=3000).run(env, source, receiver,
                                      run_mode=RunMode.BROADBAND)

    sample_rate = 4000.0
    chirp = lfm_chirp(150.0, 450.0, 0.04, sample_rate=sample_rate)
    waveform = chirp * np.hanning(chirp.size)
    series = H.synthesize_time_series(source_waveform=waveform,
                                      sample_rate=sample_rate, t_start=0.5)

    fig, (ax_src, ax_rx) = plt.subplots(
        1, 2, figsize=(11.0, 4.2), gridspec_kw={'width_ratios': [1.0, 2.0]})
    uacpy.plot.plot_waveform(
        waveform, sample_rate, ax_src, time_unit='ms',
        lw=0.8, color='C1',
        title='source: 150→450 Hz LFM chirp,\n40 ms, Hann-shaded')
    ax_src.title.set(fontsize=10)

    series.isel(depth=0).plot(ax=ax_rx, stacked=True)
    ax_rx.set_title('received p(t) — one trace per range', fontsize=10)

    fig.suptitle('H(f).synthesize_time_series(waveform, sample_rate)',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


def velocity_and_intensity():
    """A tone's particle velocity on a section, and the intensity it carries:
    the velocity derived on a λ/50 stencil about each display cell, at the
    environment Kraken ran on."""
    env, _, _ = shallow_water()
    source = uacpy.Source(depths=25.0, frequencies=50.0)
    wavelength = 1490.0 / 50.0                 # at the slowest water speed
    display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                             ranges=np.arange(300.0, 1500.0, wavelength / 4))
    grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                         range_spacing=wavelength / 50)
    kraken = Kraken()
    p = kraken.run(env, source, grid)
    env_run = kraken.projected_environment(env, source, grid)
    vf = p.particle_velocity(env_run, receiver=display)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), layout='constrained')
    vf.plot(ax=axes[0], env=env_run)            # the arrows at phase 0
    vf.intensity().plot(ax=axes[1], env=env_run,
                        title='vf.intensity().plot() — the active intensity')
    for ax in axes:
        ax.title.set_fontsize(10)
    fig.suptitle('A 50 Hz tone: vf.plot(), its particle velocity at phase 0 '
                 '(left), and the power it carries (right)',
                 fontweight='bold', fontsize=12)
    return fig


FIGURES = {
    'results_slicing': slicing,
    'results_stack': source_stack,
    'results_time_synthesis': time_synthesis,
    'results_velocity_intensity': velocity_and_intensity,
    'results_eigenrays': eigenrays_and_arrivals,
    'results_reflection': modes_and_reflection,
}
