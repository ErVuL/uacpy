"""What one Scooter deck is resolved to before it is written: the
phase-speed window, the spectral ``RMax`` and its multiplier, the wavenumber
count ``Nk`` the binary will derive, the memory the Green's-function cube and
the transform reach, and the notices of conditions the run warns about; and
the refusals of a deck the binary cannot run."""

from typing import Optional, Tuple

import numpy as np

from uacpy.core.exceptions import (
    NumericsWarning,
    ConfigurationError, FallbackWarning, UnsupportedFeatureError,
)
from uacpy.io.oalib_writer import writable_layers
from uacpy.models._window import (
    check_pinned_window, steep_path_notice as _steep_path_notice,
)
from uacpy.models._band import BAND_MODES
from uacpy.models._budget import memory_budget
from uacpy.models._checks import FLUID_SEABED_ROUTES
from uacpy.models._knobs import positive_finite, whole_count
from uacpy.core.run_settings import Notice


#: Scooter's ``rmax_factor`` default in every run mode: RMax in units of the
#: farthest receiver range (see :func:`resolve_rmax_factor`). 2 is the ratio
#: of the toolbox's own Scooter decks, narrowband and broadband alike
#: (tests/Munk/MunkS.env and tests/BroadBand/MunkS.env: RMax 200 km for
#: receivers to 100 km); doc/scooter.htm asks only that RMax reach the
#: farthest receiver ("You can get increased accuracy by making Rmax larger
#: than the largest receiver range; however, run time will increase in
#: direct proportion").
SCOOTER_RMAX_FACTOR = 2.0

#: The taper an unset ``Scooter(taper=)`` takes: 0, off, as the reference
#: transform sets it (``Matlab/Scooter/fieldsco.m:23-32``, which calls
#: tapering "user play (at your own risk)").
SCOOTER_TAPER = 0.0

# Bytes per (nk x nr) element the k->r transform holds at peak: the complex128
# phase array it exponentiates in place (16) plus the complex64 kernel that
# array is cast to (8). Measured against peak RSS at nk x nr = 120000 x 499,
# an estimate built on this bounds the real peak by 1.17x.
_TRANSFORM_BYTES_PER_ELEMENT = 24

# The wavenumber branches the k->r transform integrates (``hankel_transform``'s
# ``spectrum``).
_WAVENUMBER_SPECTRA = ('positive', 'negative', 'both')


def _nk_consequence(nk: int) -> str:
    """What a wavenumber count below 2 costs the run.

    ``Nk <= 0`` allocates ``k( Nk )`` empty (``scooter.f90:73``) and the
    Green's function comes back with no wavenumber samples at all. ``Nk = 1``
    allocates one sample and then divides by ``Nk - 1 = 0`` at
    ``scooter.f90:77`` and again per frequency at ``:125``, so ``Deltak`` and
    the stabilising ``Atten`` (``:129``) are both infinite and every Green's
    function value is NaN. Neither case changes the exit status, so both reach
    the caller as a full-shape result unless something refuses them.
    """
    if nk == 1:
        return (
            "scooter.f90:77 spaces the grid as "
            "Deltak = (kMax - kMin) / (Nk - 1), so a single sample divides by "
            "zero: the binary writes an all-NaN Green's function at exit 0 "
            "and the transformed field is all-NaN."
        )
    return (
        "The wavenumber vector is empty and the Green's function comes back "
        "with no samples at exit 0."
    )


def _deck_nk(rmax: float, freq_max: float, c_low: float, c_high: float) -> int:
    """The ``Nk`` ``scooter.f90:69`` will derive from this deck.

    ``Nk = INT( 2000.0 * RMax * ( kMax - kMin ) / pi )`` with ``RMax`` in km
    and ``kMax - kMin = 2*pi*freqVec(Nfreq)*(1/cLow - 1/cHigh)`` from
    ``scooter.f90:67-68``, which reduces to
    ``4000 * RMax_km * freq_max * (1/cLow - 1/cHigh)``.

    The deck's own rounding is applied first — ``write_phase_speed_and_rmax``
    writes RMax as ``%.6f`` km and the phase-speed pair exactly — so this
    reproduces the binary's count rather than an unrounded neighbour of it.
    """
    rmax_km = round(float(rmax) / 1000.0, 6)
    return int(4000.0 * rmax_km * float(freq_max)
               * (1.0 / float(c_low) - 1.0 / float(c_high)))


def check_knobs(*, taper, c_low, c_high, wavenumber_spectrum, n_mesh,
                rmax_factor) -> None:
    """Refuse a constructor knob no run could use: a taper outside
    ``[0, 0.5)``, a pinned phase-speed bound that is not a positive finite
    speed or two with ``c_low >= c_high``,
    an unknown ``wavenumber_spectrum``, an ``n_mesh`` count (one, or one per
    medium) that is not a whole number of at least 0 (each medium's mesh
    line is read into the INTEGER
    ``NG``, ``ReadEnvironmentMod.f90:22``, :81-90, 0 meaning automatic,
    :107-108), an ``rmax_factor``
    that is not positive and finite (it scales the spectral ``RMax``).

    Run at construction and again by every run (the attributes can be
    reassigned in between). A single pinned bound is held to the other
    once a run derives it (:func:`~uacpy.models._window.resolve_window`).
    """
    if not (0.0 <= float(taper) < 0.5):
        raise ConfigurationError(
            f"Scooter: taper is the fraction of the wavenumber span "
            f"rolled off at EACH edge, so it must satisfy "
            f"0 <= taper < 0.5; got {taper!r}."
        )
    check_pinned_window('Scooter', c_low=c_low, c_high=c_high)
    if isinstance(n_mesh, (list, tuple, np.ndarray)):
        for count in n_mesh:
            whole_count('Scooter: each n_mesh count', count, 0)
    elif n_mesh is not None:
        whole_count('Scooter: n_mesh', n_mesh, 0)
    positive_finite('Scooter: rmax_factor', rmax_factor, optional=True)
    if wavenumber_spectrum not in _WAVENUMBER_SPECTRA:
        raise ConfigurationError(
            f"Invalid wavenumber_spectrum '{wavenumber_spectrum}'. "
            f"Use 'positive', 'negative', or 'both'."
        )


def reject_fluid_below_elastic(env) -> None:
    """Refuse a fluid sediment layer below an elastic one.

    ``scooter.f90:206-207`` sets ``FirstAcoustic .. LastAcoustic`` over every
    acoustic medium, so the acoustic block (``NTotal1``, ``:139``) spans the
    elastic layer between the water and that fluid layer and assembles it
    with its elastic-form coefficients (``:213-224``), while ``BCImpedance``
    shoots up only through the media below ``LastAcoustic`` (``:374-379``):
    the binary returns a field without error, and it is wrong — measured on
    example 16's seabed against OAST, 52.44 against 60.07 dB median, whatever
    the shear speed. Elastic layers below the last fluid one, down to a
    fluid or elastic half-space, and an all-fluid stack run (measured within
    0.07 dB of OAST)."""
    shear = [float(layer.shear_speed) > 0.0
             for layer in writable_layers(env.bottom)]
    if True in shear and not all(shear[shear.index(True):]):
        raise UnsupportedFeatureError(
            'Scooter',
            "a fluid sediment layer below an elastic one — scooter.f90:206-207 "
            "takes FirstAcoustic..LastAcoustic over every acoustic medium, so "
            "the acoustic block (:139) spans the elastic layer with its "
            "elastic-form coefficients (:213-224) and BCImpedance shoots up "
            "only below LastAcoustic (:374-379): the binary returns a wrong "
            "field without an error",
            alternatives=['OAST', "RAM(backend='rams')"],
        )


def refuse_nonpositive_range(receiver) -> None:
    """Refuse a receiver with no positive range: the spectral ``RMax`` is
    ``receiver.range_max × rmax_factor``, and ``scooter.f90:69`` sizes
    the wavenumber grid from it."""
    if receiver.range_max <= 0.0:
        raise ConfigurationError(
            f"Scooter requires a positive receiver range: the spectral "
            f"RMax is receiver.range_max × rmax_factor, and "
            f"receiver.range_max = {receiver.range_max:.6g} m would "
            f"write RMax = 0, which scooter.exe rejects with an "
            f"unexplained STOP.",
            remediation="Pass a Receiver with at least one range > 0 m.",
        )


def resolve_rmax_factor(*, rmax_factor) -> Tuple[float, str]:
    """``(rmax_factor, origin)``: the effective multiplier for this
    run and where it came from — the pinned value, else
    :data:`SCOOTER_RMAX_FACTOR` in every run mode.

    ``scooter.exe`` writes only the wavenumber-domain ``.grn``; the k→r
    step is uacpy's :func:`~uacpy.core.acoustics.hankel_transform`, a
    direct trapezoidal-rule DFT (``fieldsco.m:5``), not an FFT. What
    ``RMax`` controls is the wavenumber grid the solver samples:
    ``scooter.f90:69`` sets ``Nk = INT(2000·RMax_km·(kMax−kMin)/π)``, so
    ``Δk ≈ π/(2·RMax_m)`` and both cost (``Nk`` samples of the
    finite-element solve) and resolution scale linearly with the
    multiplier. A uniform-``Δk`` DFT is periodic in range with period
    ``2π/Δk ≈ 4·RMax_m`` at the top frequency, so the wrap-around
    replica also moves out proportionally. User-pinned values win.
    """
    if rmax_factor is not None:
        return float(rmax_factor), 'Scooter(rmax_factor=…)'
    return (SCOOTER_RMAX_FACTOR,
            f"the default, {SCOOTER_RMAX_FACTOR:g} × the farthest receiver "
            f"as the toolbox's Scooter decks (tests/Munk/MunkS.env, "
            f"tests/BroadBand/MunkS.env)")


def deck_frequency(source, frequencies):
    """``freq0``, the frequency line of the deck ``Scooter._write_input``
    writes for the band ``frequencies`` (``None`` off a band): the one
    entry of a one-entry band, which
    :func:`~uacpy.io.oalib_writer.write_scooter_env_file` writes there,
    else ``source.frequencies[0]``."""
    if frequencies is not None and np.size(frequencies) == 1:
        return float(np.atleast_1d(frequencies)[0])
    return float(np.atleast_1d(np.asarray(source.frequencies,
                                          dtype=float))[0])


def deck_max_frequency(source, frequencies):
    """``freqVec( Nfreq )`` for the deck ``Scooter._write_input`` writes.

    ``scooter.f90:67-68`` sizes the wavenumber grid from the *last* entry
    of the frequency vector: the band's highest, the deck carrying the
    band ascending (a one-entry band is the deck's frequency line,
    :func:`deck_frequency`), else the deck's frequency line
    ``source.frequencies[0]``.
    """
    if frequencies is not None:
        return float(np.max(frequencies))
    return deck_frequency(source, None)


def refuse_too_few_wavenumbers(nk: int, rmax: float, f_deck: float,
                               c_low: float, c_high: float) -> None:
    """Refuse a deck whose wavenumber count ``scooter.f90`` cannot space:
    ``Nk < 2`` runs to completion at exit 0 (:func:`_nk_consequence`)."""
    if nk >= 2:
        return
    raise ConfigurationError(
        f"This deck asks Scooter for Nk = {nk} wavenumber sample(s): "
        f"scooter.f90:69 derives Nk = INT(2000 * RMax_km * "
        f"(kMax - kMin) / pi) from RMax = {rmax:g} m at "
        f"{f_deck:.6g} Hz with "
        f"c_low = {c_low:.1f} and c_high = {c_high:.1f} m/s. "
        f"{_nk_consequence(nk)}",
        remediation=(
            "Nk grows with RMax, frequency and the width of the "
            "phase-speed window: raise rmax_factor (RMax = "
            "receiver.ranges.max() x rmax_factor), raise the "
            "source frequency, or widen c_low/c_high. Lengthening "
            "the receiver ranges also raises RMax; shortening them "
            "lowers it."
        ),
    )


def refuse_taper_on_too_few_wavenumbers(taper: float, nk: int) -> None:
    """Refuse a ``taper > 0`` on a deck of fewer than 4 wavenumbers before
    it is written: the Green's function's phase-speed grid holds ``Nk``
    values (``scooter.f90:67-69``, one ``cVec`` per ``k``), and the taper
    needs four to place a roll-off at each edge
    (:func:`~uacpy.models.scooter._extract.taper_bounds`), which would
    otherwise refuse it after the launch."""
    if not taper > 0.0 or nk >= 4:
        return
    raise ConfigurationError(
        f"Scooter(taper={taper:.4g}): this deck asks for Nk = {nk} "
        f"wavenumber sample(s), too few to place a roll-off at each edge "
        f"(the taper needs 4), so the taper cannot be applied.",
        remediation=("Pass taper=0 to transform the Green's function "
                     "untapered, or give the deck more wavenumbers (a wider "
                     "c_low/c_high window or a longer RMax), so a roll-off "
                     "fits at each edge."),
    )


def green_cube_axes(source, receiver,
                    settings) -> Tuple[int, int, int, int]:
    """``(n_frequencies, n_source_depths, n_receiver_depths, n_ranges)`` of
    the Green's-function cube and transform kernel ONE launch of this
    call holds.

    The ``.grn`` holds every frequency of a band of two or more entries,
    the deck's ``'B'`` vector (``write_broadband_freqs``), and otherwise
    one: the deck's frequency line, which is a one-entry band's own
    entry (:func:`deck_frequency`). A per-depth loop launches one source
    depth at a time.
    """
    n_frequencies = 1
    if settings.run_mode in BAND_MODES and settings.frequencies.size > 1:
        n_frequencies = int(settings.frequencies.size)
    n_source_depths = (1 if settings.depth_loop == 'per_depth' else
                       int(np.atleast_1d(np.asarray(source.depths)).size))
    return (n_frequencies, n_source_depths,
            int(np.atleast_1d(np.asarray(receiver.depths)).size),
            int(np.atleast_1d(np.asarray(receiver.ranges)).size))


def green_cube_detail(nk: int, n_frequencies: int, n_source_depths: int,
                      n_receiver_depths: int, n_ranges: int, *,
                      rmax: float, f_deck: float, c_low: float,
                      c_high: float) -> Tuple[int, int, str]:
    """``(cube, peak, detail)``: the bytes of the complex64
    Green's-function cube and of the peak the read and transform reach,
    and the sentence that states them.

    ``scooter.exe`` holds one frequency's ``Green(NSz, NRz, Nk)`` at a
    time, but the ``.grn`` accumulates every frequency and
    ``read_grn_file`` allocates the whole ``(nfreq, nsd, nrd, nk)``
    complex64 cube in one ``np.zeros`` — the Python process, not the
    binary, takes the hit. ``Nk`` grows linearly with RMax
    (``receiver.ranges.max() × rmax_factor``), the top deck frequency
    and the phase-speed span, so a plausible broadband deck reaches tens
    of GB with no single knob looking unreasonable.

    The cube is not the whole bill, so counting it alone under-reads the
    peak: :func:`~uacpy.core.acoustics.hankel_transform` also builds
    ``outer(k, r)`` in double and exponentiates it in place, then casts the
    result down, so the kernel costs another ``nk × nr × 24`` bytes (16 for
    the complex128 phase, 8 for the complex64 copy it becomes) on top of a
    second copy of the cube. All of that is estimated here. Measured
    against peak RSS on an ``nk x nr`` of 120000 x 499, the estimate is
    1.17x the real peak — tight, and on the safe side.
    """
    cube = (8 * int(n_frequencies) * int(n_source_depths)
            * int(n_receiver_depths) * int(nk))
    kernel = (_TRANSFORM_BYTES_PER_ELEMENT * int(nk)
              * max(int(n_ranges), 1))
    peak = 2 * cube + kernel
    detail = (
        f"Nk = {int(nk)} wavenumber samples: a "
        f"{cube / 1024 ** 3:.1f} GiB complex64 Green's-function cube "
        f"({int(n_frequencies)} frequencies x {int(n_source_depths)} source "
        f"depth(s) x {int(n_receiver_depths)} receiver depth(s) x Nk x "
        f"8 B) and a {kernel / 1024 ** 3:.1f} GiB transform kernel "
        f"({int(nk)} x {int(n_ranges)} ranges), about "
        f"{peak / 1024 ** 3:.1f} GiB at peak. scooter.f90:69 derives "
        f"Nk = INT(2000 * RMax_km * (kMax - kMin) / pi) from "
        f"RMax = {rmax:g} m at {f_deck:.6g} Hz with "
        f"c_low = {c_low:.1f} and c_high = {c_high:.1f} m/s."
    )
    return cube, peak, detail


#: Wavenumber samples (frequencies × Nk) past which a Scooter run states its
#: cost when its settings are resolved. uacpy guidance: the order of a 5 km
#: TIME_SERIES run (1353 frequencies × Nk = 81 896, 1.1e8 samples, 1.77 GB
#: at peak) that the memory notice, keyed on the host's free memory, does not
#: announce on a large host.
LARGE_SOLVE_WORK = 1e8


def solve_work_notice(n_wavenumbers: int, n_frequencies: int,
                      peak_bytes: float) -> Optional[Notice]:
    """The notice of a run whose wavenumber samples (``n_frequencies`` ×
    ``n_wavenumbers``) reach :data:`LARGE_SOLVE_WORK`: what it solves and
    the peak memory it reaches; ``None`` below."""
    work = int(n_frequencies) * int(n_wavenumbers)
    if work < LARGE_SOLVE_WORK:
        return None
    return Notice(
        f"{int(n_frequencies)} frequencies × Nk = {int(n_wavenumbers)}",
        f"Scooter: this run solves {int(n_frequencies)} frequencies with "
        f"Nk = {int(n_wavenumbers)} wavenumbers each ({work:.3g} wavenumber "
        f"samples, about {peak_bytes / 1024 ** 3:.2f} GiB at peak in this "
        f"process); run_settings(...) states it without running. Fewer "
        f"frequencies (a shorter output_duration= or a Source listing a "
        f"coarser grid) or a shorter range (fewer wavenumbers) cost less.",
        NumericsWarning)


def launch_cost_line(engine, n_frequencies: int, n_source_depths: int,
                     n_receiver_depths: int, work_dir) -> str:
    """The line a launch logs before it starts: the frequencies it solves,
    the ``Nk`` wavenumbers each solve integrates (``scooter.f90:69``), the
    ``.grn`` it writes into ``work_dir`` and the peak memory the read and
    transform reach, from the settings record ``engine``
    (:class:`~uacpy.models.scooter.ScooterSettings`) and the cube axes of
    :func:`green_cube_axes`.

    The ``.grn`` is a direct-access file of ``10`` header records and one
    record per (frequency, source depth, receiver depth) Green's function
    (``scooter.f90:588``), each ``4·LRecl`` bytes with ``LRecl =
    MAX(41, 2·Nfreq, NSz, NRz, 2·Nk)`` words: the phase speeds stand in
    for the ranges, so ``NRr = Nk`` (``scooter.f90:134-136``,
    ``misc/RWSHDFile.f90:100-113``; the bearing and source x/y axes are
    one dummy each)."""
    nk = int(engine.n_wavenumbers)
    n_records = int(n_frequencies) * int(n_source_depths) * int(
        n_receiver_depths)
    words = max(41, 2 * int(n_frequencies), 2, int(n_source_depths),
                int(n_receiver_depths), 2 * nk)
    grn = 4 * words * (10 + n_records)
    return (
        f"{int(n_frequencies)} frequencies × Nk = {nk} wavenumbers each "
        f"(scooter.f90:69, RMax = {engine.rmax:g} m, top deck frequency "
        f"{engine.deck_max_frequency:g} Hz): a {grn / 1024 ** 2:.1f} MiB "
        f".grn in {work_dir} and about "
        f"{engine.peak_memory_bytes / 1024 ** 2:.1f} MiB at peak in this "
        f"process; run_settings(...) states engine.n_wavenumbers and "
        f"engine.peak_memory_bytes without running.")


def reject_oversized_green_cube(
    nk: int, n_frequencies: int, n_source_depths: int,
    n_receiver_depths: int, n_ranges: int, *, rmax: float,
    f_deck: float, c_low: float, c_high: float,
    shear_c_low: Optional[str] = None,
) -> Tuple[int, Optional[Notice]]:
    """``(peak, headroom)``: the deck's peak memory in bytes
    (:func:`green_cube_detail`) and the notice
    :func:`~uacpy.models._budget.memory_budget` gives for it (``None`` when
    it says nothing). Raises when the peak is more than the host reports
    free.

    ``shear_c_low`` is where a ``c_low`` an elastic medium set came from
    (the derived window's origin; ``None`` otherwise): the remediation then
    says so and names the routes to a fluid seabed
    (:data:`~uacpy.models._checks.FLUID_SEABED_ROUTES`).
    """
    cube, peak, detail = green_cube_detail(
        nk, n_frequencies, n_source_depths, n_receiver_depths, n_ranges,
        rmax=rmax, f_deck=f_deck, c_low=c_low, c_high=c_high)
    return peak, memory_budget(
        peak, model_name='Scooter', what='peak memory',
        detail=f"This deck asks for {detail}",
        remediation=(
            "Peak memory scales with Nk, which grows with RMax = "
            "receiver.ranges.max() x rmax_factor, with the top deck "
            "frequency and with the width of the c_low/c_high phase-speed "
            "window. Fewer receiver depths or ranges shrink it too."
            + (f" The elastic seabed sets c_low = {c_low:.1f} m/s "
               f"({shear_c_low}). {FLUID_SEABED_ROUTES}"
               if shear_c_low is not None else "")))


def mesh_floor_notice(freq0, freqs, *,
                      n_mesh) -> Optional[Notice]:
    """The :class:`~uacpy.core.run_settings.Notice` when ``scooter.f90``
    replaces a pinned ``n_mesh`` (one count, or one per medium) at some of
    ``freqs``, else ``None``.

    ``scooter.f90:106-111`` meshes each medium with
    ``N = MAX(INT(freq/freq0 * NG), 100)``, so wherever the scaled count
    falls below 100 the binary runs 100 points and the ``.prt`` still
    echoes the ``NG`` asked for. A convergence study over such values
    measures one mesh (scooter.md: ``n_mesh`` 34, 40, 70 and 100 give
    bit-identical TL at 50 Hz). The smallest pinned count of a medium
    list is the first to fall under the floor.
    """
    counts = [int(n) for n in np.atleast_1d(n_mesh) if int(n) > 0]
    if not counts:
        return None
    smallest = min(counts)
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    scaled = (freqs / freq0 * smallest).astype(int)
    floored = freqs[scaled < 100]
    if floored.size == 0:
        return None
    where = (f"at {floored[0]:g} Hz" if floored.size == 1 else
             f"at {floored.size} of {freqs.size} frequencies "
             f"({floored.min():g}-{floored.max():g} Hz)")
    pinned = (f"Scooter(n_mesh={n_mesh})" if np.ndim(n_mesh) == 0 else
              f"The count {smallest} of Scooter(n_mesh="
              f"{tuple(int(n) for n in n_mesh)})")
    return Notice(
        f"n_mesh {smallest} is under the binary's 100-point floor "
        f"{where}",
        f"{pinned} has no effect {where}: "
        f"scooter.f90:106-111 meshes each medium with "
        f"N = MAX(INT(freq/freq0 * n_mesh), 100), so the binary runs 100 "
        f"points there while the .prt echoes n_mesh. Step n_mesh above "
        f"100 (or leave it at 0) for a mesh that changes the answer.",
        FallbackWarning,
    )


def steep_path_notice(env, source, receiver,
                      c_high: float) -> Optional[Notice]:
    """The :class:`~uacpy.core.run_settings.Notice` when a receiver's direct
    or surface-reflected path is steeper than a pinned ``c_high``
    integrates, else ``None``
    (:func:`~uacpy.models._window.steep_path_notice`); an unpinned
    ``c_high`` is unbounded and keeps every path.

    A steeper path is simply absent from the field, with no sign of it in
    the result: a component at grazing angle ``theta`` has the horizontal
    wavenumber ``k*cos(theta)``, below the ``k_min = omega/c_high`` the
    integral starts at. As an illustration, a Lloyd geometry over a
    transparent bottom read 23 dB of error at 0.2 km with ``c_high`` at
    1.05 x the water speed. Jensen et al. (*Computational Ocean
    Acoustics*, ch. 4 App. 1) recommend the unbounded ``k_min = 0``."""
    return _steep_path_notice(
        env, source, receiver, c_high, model_name='Scooter',
        kept='paths', summed_in='integral',
        evidence=('a component at grazing angle theta has the horizontal '
                  'wavenumber k*cos(theta), below the integral\'s k_min = '
                  'omega/c_high'),
        remediation=("Leave c_high unset to integrate from k = 0 (Jensen et "
                     "al., Computational Ocean Acoustics, ch. 4 App. 1: "
                     "\"it is recommended to initially include these "
                     "components by choosing k min = 0\")."),
        pinned=True)
