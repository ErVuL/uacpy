"""The (fc, Q, T) sweep of a RAM broadband run, derived from its band,
and the cost of the band's grid."""

import numpy as np
from uacpy.core._validate import is_uniform_ascending
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.models._notices import give_notice
from uacpy.core.environment import (
    Environment,
)
from uacpy.core.source import Source
from uacpy.core.exceptions import NumericsWarning
from uacpy.models.ram._settings import RamGrid
from uacpy.models.ram._domain import absorbing_layer_thickness


def resolve_broadband_grid(source: Source, *, log):
    """Resolve ``(fc, Q, T)`` for the native broadband sweep of a
    ``BROADBAND`` or ``TIME_SERIES`` run on the band ``source.frequencies``
    (a Source listing it, the default band a lone ``fc`` expands to, or the
    grid a TIME_SERIES pulse implies), ascending as a run lists it
    (:func:`~uacpy.models._band.source_with_ascending_band`).

    mpiramS's internal loop is parameterised as

        band = fc · [1 - 1/Q, 1 + 1/Q]     (width = 2·fc/Q)
        Δf   = 1/T

    so ``1/Q`` is the HALF fractional width. ``fc`` is a bin near the centre
    of the band and ``Q`` / ``T`` are derived from its half-width and
    spacing (:func:`array_sweep`), so the marched sweep contains every bin
    of the band and the result is trimmed back to exactly them (the
    derivation is logged, not warned).

    A non-uniform band comes back as its middle bin with ``Q`` / ``T``
    ``None``, since no ``(fc, Q, T)`` sweep describes it: the Collins
    backends march it bin by bin on ``BROADBAND``, mpiramS refuses it
    (:func:`~uacpy.models.ram._mpirams.resolve_mpirams_band`); a
    ``TIME_SERIES`` band is the uniform grid the source waveform implies
    (:func:`~uacpy.models._band.time_series_band`).
    """
    freqs = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    sweep = array_sweep(freqs)
    if sweep is None:
        return float(freqs[len(freqs) // 2]), None, None
    fc, Q, T = sweep
    marched = broadband_frequencies(fc, Q, T)
    log(
        f"RAM: the {len(freqs)}-bin band "
        f"({float(freqs[0]):.2f}-{float(freqs[-1]):.2f} Hz, "
        f"Δf={1.0 / T:.4g} Hz) resolves to fc={fc:.2f} Hz, Q={Q:.4f}, "
        f"T={T:.4f} s; the sweep spans {np.size(marched)} bins and the "
        f"result carries exactly the {len(freqs)} bins of the band."
    )
    return fc, Q, T


def array_sweep(freqs):
    """``(fc, Q, T)`` of the ``(fc, Q, T)`` sweep that marches every bin of
    the increasing array ``freqs``, uniform by the package's one test
    (:func:`~uacpy.core._validate.is_uniform_ascending`), or ``None``
    for a non-uniform array, which no sweep describes.

    ``(fc, Q, T)`` can only march bins at ``fc + m·Δf``, so ``fc`` is an
    actual array bin (the upper-middle one) rather than the band midpoint —
    an even-length array's midpoint sits half a bin off-grid, which would
    drop one bin and shift every other by ``Δf/2``. The half-band
    ``(n//2 + 1/2)·Δf`` puts ``peramx.f90:361``'s
    ``nf1 = int((bw-df)/df)+1`` mid-interval (robust to float noise): an
    odd count round-trips exactly, an even count marches one extra bin at
    ``freq_max + Δf`` — a superset of the band that the broadband runners
    trim back off the result. The sweep's lowest bin is the band's first,
    ``fc - (n//2)·Δf``, so a band of positive frequencies marches no bin at
    or below zero."""
    freqs = np.asarray(freqs, dtype=float)
    if not is_uniform_ascending(freqs):
        return None
    df = float(freqs[1] - freqs[0])
    fc = float(freqs[len(freqs) // 2])
    return fc, fc / ((len(freqs) // 2 + 0.5) * df), 1.0 / df


def broadband_frequencies(fc: float, q_factor: float, record_duration: float) -> np.ndarray:
    """The symmetric frequency vector a ``(fc, Q, T)`` sweep marches.

    Reproduces ``peramx.f90:353-379``: half-bandwidth ``bw = fc/Q``,
    ``df = fs/Nsam = 1/T``, ``nf1 = int((bw - df)/df) + 1`` — ``0`` for
    a band narrower than one bin (``bw < df``, the UACPY patch at
    ``:362-370``), so that band marches ``fc`` alone — and
    ``frq(ii) = -(nf1 - (ii-1))·df + fc`` for ``ii = 1..2·nf1+1``: the
    bins mpiramS marches inside its Fortran loop.
    """
    bw = float(fc) / float(q_factor)
    df = 1.0 / float(record_duration)
    nf1 = 0 if bw < df else int((bw - df) / df) + 1
    return (np.arange(2 * nf1 + 1, dtype=float) - nf1) * df + float(fc)


#: Depth points past which a band grid whose absorbing layer holds most of
#: them is worth a warning rather than a log line: a wide band meshes metres
#: of sponge at the finest ``dz`` (:func:`report_band_grid_cost`). uacpy
#: guidance.
ABSORBER_COST_NOTICE_POINTS = 10000


def report_band_grid_cost(env: Environment, kind: str,
                           grid: RamGrid, freq_min: float,
                           freq_max: float, *, notices=None, knobs,
                          log) -> None:
    """Say what one band grid costs: its depth points and the share the
    absorbing layer takes. A band marches one grid, ``dz`` sized at its
    highest frequency and the absorber (``absorber_width_wavelengths``
    wavelengths) at its lowest, so a wide band — a pulse's -40 dB extent
    is ~40:1 — meshes metres of sponge at the finest ``dz``. Logged; a
    warning past :data:`ABSORBER_COST_NOTICE_POINTS` points when the
    absorber holds most of them, naming what narrows it. A pinned
    ``zmax`` sizes the domain itself, so its cost is only logged."""
    if knobs.zmax is not None:
        log(f"RAM:{kind}: the band {freq_min:.4g}-{freq_max:.4g} Hz marches "
            f"{grid.n_depth_points} depth points (dz={grid.dz:.4g} m, the "
            f"pinned zmax={grid.zmax:.5g} m).")
        return
    absorber = absorbing_layer_thickness(env, freq_min, knobs=knobs)
    share = min(1.0, absorber / float(grid.zmax))
    text = (
        f"RAM:{kind}: the band {freq_min:.4g}-{freq_max:.4g} Hz marches "
        f"{grid.n_depth_points} depth points (dz={grid.dz:.4g} m sized at "
        f"{freq_max:.4g} Hz, zmax={grid.zmax:.5g} m), {100.0 * share:.0f} % "
        f"of them the {absorber:.5g} m absorbing layer sized at "
        f"{freq_min:.4g} Hz."
    )
    if grid.n_depth_points > ABSORBER_COST_NOTICE_POINTS and share > 0.5:
        give_notice(notices,
            text + " A narrower band (on TIME_SERIES, a BROADBAND run on a "
            "Source listing it, then Field.synthesize_time_series per "
            "signal), or a lower absorber_width_wavelengths, shrinks it; a "
            "band narrower than the pulse's support leaves part of its "
            "energy out, which the synthesis states.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    else:
        log(text)
