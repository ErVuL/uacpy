"""The phase-speed window ``[c_low, c_high]`` an Acoustics-Toolbox deck
searches or integrates over: the default rule the engines derive an
unpinned bound from, the window a wavenumber integral resolves with the
origin of each bound, the check that a pinned pair is ordered, and what a
window leaves out — the steep paths its ``c_high`` cuts, a Scholte wave
below its lower edge, the modes or wavenumbers a ``c_low`` above the
propagation floor of the source and receivers cuts — with the notices that
state it.

The rules an engine derives on its own (Kraken's ``c_low`` of 0 and its
reflection-table ``c_high``, BOUNCE's ``min(SSP)``) stay in that engine, and
OASES' integration edges in ``models/oases/_sampling.py``; what is here is
what more than one engine reads. The steep-path geometry
(:func:`steep_path_cut`, :func:`steep_path_clear_range`) also checks RAM's
PE angular band (``models/ram/_grid.py``), on the direct and
surface-reflected paths.
"""

from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np

from uacpy.core.boundary import BoundaryType
from uacpy.core.engine_defaults import default_c_low, scholte_waves
from uacpy.core.environment import Environment
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)
from uacpy.core.run_settings import Notice, RunMode
from uacpy.models._knobs import non_negative_finite, positive_finite

# The unpinned ``c_low`` is the wavenumber-integration default every engine
# shares (:func:`uacpy.core.engine_defaults.default_c_low`, with its sources):
# Scooter / SPARC pin ``k_max = omega/c_low``, so a positive floor is required
# (c_low=0 blows up the integral).
#
# ``C_HIGH_FACTOR`` pads the upper bound of the mode search over a half-space:
# :func:`resolve_phase_speed_bounds` takes ``c_high = 1.05 · max(c_max, bottom
# cp)`` so the fastest speed in the problem sits strictly inside the interval
# rather than on its edge. The 1.05 is uacpy guidance, measured on Kraken
# (models/kraken/_window.py); doc/kraken.htm leaves CHIGH to "a matter of
# experience". The wavenumber integrals (Scooter, SPARC) do not use it: their
# unpinned c_high is unbounded, k_min = 0, as Jensen et al. (*Computational
# Ocean Acoustics*, ch. 4 App. 1) recommend (:func:`resolve_window`).
# Kraken only searches [c_low, c_high] for roots, so
# there the pad means a default run returns a few modes with a phase speed
# above the bottom speed: on kraken.exe roots of a rigid seabed
# (``Kraken/BCImpedanceMod.f90:83-88``), which a run that chose kraken.exe or
# a c_high above the seabed speed says (``models/kraken/_checks.py``,
# ``kraken_exe_above_seabed_notice``; a default run says nothing), on krakenc
# leaky modes. ``models/kraken/_modes.py`` logs the count, and a field run whose
# every mode is one of them warns (``models/kraken/_model.py``, ``_warn_leaky``).
# (KRAKEN's modal-solver c_low default is the literal 0.0 written at its use
# site in ``models/kraken/_window.py`` — 0 makes KRAKEN compute the bound
# itself, per
# kraken.htm, Phase Speed Limits.)
C_HIGH_FACTOR = 1.05

# "No upper phase-speed limit" for the AT family. A vacuum / rigid boundary
# traps every mode, so the mode search must not be capped on a half-space
# speed that does not exist. Acoustics-Toolbox/doc/bounce.htm prescribes the
# value: "For a full 90 degree calculation set CMin to the lowest speed in the
# problem (say 1400.0) CMax to 1.0E9." bounce.f90:47 takes kMin = 0 above 1e6.
# Kraken's ``leaky_modes`` uses 10 x the fastest speed instead
# (``models/kraken/_window.py``, ``_LEAKY_C_HIGH_FACTOR``).
DEFAULT_C_MAX_UNBOUNDED = 1.0e9


def resolve_phase_speed_bounds(
    env: Environment,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
) -> Tuple[float, float]:
    """Resolve effective ``(c_low, c_high)`` for an AT-family run.

    Precedence:
      1. Explicit caller values win.
      2. Otherwise: ``c_low`` from
         :func:`~uacpy.core.engine_defaults.default_c_low` and
         ``c_high = max(c_max, env.bottom.halfspace_at(range=0).sound_speed) · C_HIGH_FACTOR``.

    A **non-geoacoustic** bottom (vacuum, rigid, or a reflection table —
    'file'/'precalc') carries no physical sound speed — modes above the
    half-space speed are leaky only when there *is* a half-space to leak into,
    and a parameter-free ``BoundaryProperties`` still carries the placeholder
    ``sound_speed`` its constructor defaults to. Capping on that placeholder
    silently truncates the mode spectrum (a 100 m rigid-bottom guide at 50 Hz
    keeps 3 of its 7 modes, a 10.6 dB error; a 'file' bottom's 1600 m/s
    placeholder capped cHigh at 1680 m/s), so those boundaries resolve to
    :data:`DEFAULT_C_MAX_UNBOUNDED` instead — the AT idiom for "no upper
    limit".

    The derived ``c_low`` is the documented rule: 0.90 × the slowest wave
    of the problem — every medium's speed, shear speeds and half-spaces
    included, and every Scholte wave solved from Brekhovskikh
    & Lysanov eq. 3.4.29 (``scooter.f90:258``; Jensen et al.,
    *Computational Ocean Acoustics*, ch. 4 App. 1 step 1, "the lowest wave
    speed in the problem"; :func:`~uacpy.core.engine_defaults.default_c_low`).
    Over an elastic seabed the Scholte wave is then in the window, at
    the cost of wavenumbers: ``Nk`` grows as ``1/c_low``
    (docs/models/scooter.md, "Layered and elastic seabeds", measures the
    run on elastic sand against a water-only window).
    """
    if c_low is not None and c_high is not None:
        return float(c_low), float(c_high)
    ssp_pairs = env.ssp.to_pairs()
    halfspace = env.bottom.halfspace_at(range=0.0)
    if not BoundaryType.from_string(halfspace.acoustic_type).is_geoacoustic:
        c_high_auto = DEFAULT_C_MAX_UNBOUNDED
    else:
        c_max = max(float(ssp_pairs[:, 1].max()),
                    float(halfspace.sound_speed))
        c_high_auto = c_max * C_HIGH_FACTOR
    return (
        float(c_low) if c_low is not None else default_c_low(env)[0],
        float(c_high) if c_high is not None else c_high_auto,
    )


class PhaseSpeedWindow(NamedTuple):
    """A resolved phase-speed window (m/s) and where each bound came
    from, as the engine settings record it."""
    c_low: float
    c_high: float
    c_low_origin: str
    c_high_origin: str


def check_pinned_window(model_name: str, *, c_low, c_high,
                        zero_c_low: bool = False) -> None:
    """Refuse a pinned bound that is not a positive finite speed (the
    integral's ``k_max = omega/c_low`` and ``k_min = omega/c_high`` need
    one), and two pinned bounds with ``c_low >= c_high``. A single pinned
    bound is held to the other once a run derives it
    (:func:`refuse_inverted_window`). An unbounded ``c_high`` is ``None``,
    which each engine resolves to the number its deck carries; ``inf`` is
    not a speed a deck can carry.

    ``zero_c_low`` takes a ``c_low`` of 0 as a value: KRAKEN computes its
    lower limit itself when the deck's is zero (``doc/kraken.htm``, the
    phase speed limits)."""
    if zero_c_low:
        non_negative_finite(f"{model_name}: c_low (m/s)", c_low,
                            optional=True)
    else:
        positive_finite(f"{model_name}: c_low (m/s)", c_low, optional=True)
    positive_finite(f"{model_name}: c_high (m/s)", c_high, optional=True)
    if (c_low is not None and c_high is not None
            and c_low >= c_high):
        raise ConfigurationError(
            f"{model_name} spectral phase-velocity band requires "
            f"c_low < c_high; got c_low={c_low} m/s, "
            f"c_high={c_high} m/s.",
            code='c_low.not_below_c_high', parameter='c_low')


def refuse_inverted_window(model_name: str, cl: float, ch: float, *,
                           c_low, c_high, c_low_origin: Optional[str] = None,
                           c_high_origin: Optional[str] = None) -> None:
    """Refuse a resolved window ``[cl, ch]`` with ``cl >= ch``, naming the
    bound the caller pinned (``c_low`` / ``c_high``, ``None`` when derived),
    since that is the one to move, and where a derived bound came from
    (``c_low_origin`` / ``c_high_origin``, when the caller has it)."""
    if cl < ch:
        return

    def derived(value: float, origin: Optional[str]) -> str:
        return f"{value:.1f} m/s" + (f" ({origin})" if origin else "")

    parameter = None
    if c_low is not None and c_high is None:
        parameter = 'c_low'
        pinned = (f"the pinned c_low={c_low} m/s is at or above "
                  f"the env-derived c_high = {derived(ch, c_high_origin)}")
    elif c_high is not None and c_low is None:
        parameter = 'c_high'
        pinned = (f"the pinned c_high={c_high} m/s is at or "
                  f"below the env-derived c_low = {derived(cl, c_low_origin)}")
    else:
        pinned = (f"the env-derived band collapsed to c_low = "
                  f"{derived(cl, c_low_origin)}, c_high = "
                  f"{derived(ch, c_high_origin)}")
    raise ConfigurationError(
        f"{model_name} spectral phase-velocity band requires "
        f"c_low < c_high: {pinned}.",
        remediation="Widen the pinned bound, or leave both unset to "
                    "derive the band from the SSP and bottom.",
        code='c_low.not_below_c_high', parameter=parameter)


def resolve_window(env, *, c_low, c_high, c_high_unbounded: float,
                   model_name: str) -> PhaseSpeedWindow:
    """The window of a wavenumber integral (Scooter, SPARC): the pinned
    bounds; an unpinned ``c_low`` from :func:`resolve_phase_speed_bounds`
    on the projected ``env`` (0.90 × the slowest wave of the problem,
    Scholte waves included,
    :func:`~uacpy.core.engine_defaults.default_c_low`); an unpinned ``c_high``
    of ``c_high_unbounded`` over every seabed — the engine's own "no upper
    limit", which puts ``k_min = omega/c_high`` at 0 to every grazing angle
    short of 90° — as Jensen et al. (*Computational Ocean Acoustics*, ch. 4
    App. 1 step 1) recommend: "it is recommended to initially include these
    components by choosing k min = 0"; with the origin of each.

    The constructor can only compare two pinned bounds
    (:func:`check_pinned_window`). A single pinned bound is only comparable
    once the other has been derived from this env, and an inverted pair
    reaches ReadEnvironmentMod.f90:135, which stops the binary after the
    deck has been written and the process spawned. It is refused here
    instead, naming the bound the user pinned, since that is the one to
    move.
    """
    cl, ch = resolve_phase_speed_bounds(
        env, c_low, c_high_unbounded if c_high is None else c_high)
    if c_high is not None:
        high_origin = f"{model_name}(c_high=…)"
    else:
        high_origin = (f"unbounded ({c_high_unbounded:g} m/s): k_min = 0, "
                       f"every phase speed (Jensen et al., Computational "
                       f"Ocean Acoustics, ch. 4 App. 1)")
    low_origin = (f"{model_name}(c_low=…)" if c_low is not None
                  else default_c_low(env)[1])
    refuse_inverted_window(model_name, cl, ch, c_low=c_low, c_high=c_high,
                           c_low_origin=low_origin, c_high_origin=high_origin)
    return PhaseSpeedWindow(
        c_low=cl, c_high=ch, c_low_origin=low_origin,
        c_high_origin=high_origin)


def steep_path_cut(c_water: float, c_high: float, source_depths,
                   receiver_depths, receiver_ranges
                   ) -> Optional[Tuple[float, float]]:
    """``(cut, steepest)`` in degrees when a receiver's direct or
    surface-reflected path is steeper than ``c_high`` keeps, else ``None``.

    A path at grazing angle ``θ`` in water of speed ``c`` has horizontal
    phase speed ``c / cos θ``; a spectrum cut at ``c_high`` keeps it only
    while that is below ``c_high``, i.e. ``θ <= arccos(c / c_high)`` (the
    fastest water speed makes this the tightest cut). A steeper path is
    simply absent from the field, with no sign of it in the result. One
    rule for every engine, so the geometry cannot drift between them.

    ``cut`` is ``arccos(c_water / c_high)``; ``steepest`` is the steepest
    direct or surface-reflected path from any source depth to any receiver
    at the closest positive range. ``None`` also when ``c_high`` is not
    above ``c_water`` or no receiver range is positive.
    """
    if not (c_high > c_water):
        return None
    cut = float(np.degrees(np.arccos(c_water / c_high)))
    zs = np.atleast_1d(np.asarray(source_depths, dtype=float))
    zr = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
    rr = rr[rr > 0.0]
    if not rr.size:
        return None
    steepest = 0.0
    for s in zs:
        direct = np.abs(zr[:, None] - s)
        surface = zr[:, None] + s
        depth_span = np.maximum(direct, surface)
        steepest = max(steepest, float(np.degrees(np.arctan(
            depth_span.max() / rr.min()))))
    if not steepest > cut:
        return None
    return cut, steepest


def steep_path_clear_range(source_depths, receiver_depths, cut: float,
                           water_depth: Optional[float] = None) -> int:
    """The range (m, rounded up to a whole metre) from which no path
    between ``source_depths`` and ``receiver_depths`` is steeper than
    ``cut`` degrees: among the direct and surface-reflected paths, and with
    ``water_depth`` (m) among those with one seabed reflection too.

    A path steeper than the cut of a phase-speed window has a phase speed
    above every water speed, so it does not turn in the water: it runs
    from boundary to boundary, and reaches the range of its depth span over
    ``tan(cut)``. In refracting water it is steeper than ``cut`` everywhere
    but at the fastest depth, so that range is an upper bound. The deepest
    span that misses the seabed is the surface-reflected one,
    ``z_s + z_r``; with one seabed reflection it is that of the path
    leaving the source upward and reaching the receiver from the surface,
    ``2 * water_depth + z_s + z_r``. A receiver below the seabed counts at
    the seabed.
    """
    zs = np.atleast_1d(np.asarray(source_depths, dtype=float))
    zr = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    if water_depth is None:
        span = float(zr.max() + zs.max())
    else:
        span = float(2.0 * water_depth
                     + np.minimum(zr, water_depth).max() + zs.max())
    return int(np.ceil(span / np.tan(np.radians(cut))))


def _seabed_critical_angle(env, c_water: float) -> Optional[float]:
    """The grazing angle (degrees) up to which the seabed half-space under
    the source reflects a path totally: ``arccos(c_water / c_seabed)`` at
    its compressional speed, 0 for a half-space slower than the water (it
    has no critical angle), ``None`` for a floor with no speed to read
    (rigid, vacuum, a reflection table)."""
    halfspace = env.bottom.halfspace_at(range=0.0)
    if not BoundaryType.from_string(halfspace.acoustic_type).is_geoacoustic:
        return None
    c_seabed = float(halfspace.sound_speed)
    if c_seabed <= c_water:
        return 0.0
    return float(np.degrees(np.arccos(c_water / c_seabed)))


def steep_path_notice(env, source, receiver, c_high: float, *,
                      model_name: str, kept: str, summed_in: str,
                      evidence: str, remediation: str,
                      pinned: bool = False) -> Optional[Notice]:
    """A :class:`~uacpy.core.run_settings.Notice` when a receiver's direct
    or surface-reflected path is steeper than ``c_high`` keeps (:func:`steep_path_cut`, at the
    fastest water speed), else ``None``.

    The engine names what its window keeps (``kept``: Scooter's paths,
    Kraken's modes carrying them), what the energy is missing from
    (``summed_in``), where the claim is shown (``evidence``: a measurement,
    or the docs that hold one) and its remediation, and whether the user
    pinned ``c_high`` (``pinned``: Scooter's notice concerns a pinned bound
    only, Kraken's its derived one).

    The message states two ranges (:func:`steep_path_clear_range`). Within
    the first the cut direct and surface-reflected paths arrive, and the
    field is unreliable. Past it the cut paths arrive only off the seabed:
    the modes above the limit are the leaky ones, whose paths meet the
    bottom above its critical angle and are weakly reflected (Jensen,
    Kuperman, Porter & Schmidt, *Computational Ocean Acoustics*, §5.6, on
    the Munk profile), and kraken.htm (CHIGH) leaves it to experience
    whether the rays that enter the bottom "may contribute significantly to
    the field". So the message says they are missing, weak, and where they
    count — a shadow zone or a low frequency, where the rest of the field
    is weak — with the reach of one seabed reflection as the second range;
    more reflections reach farther, each weaker, and no range clear of all
    of them is claimed. The reach is stated over a flat seabed only: over
    one that varies along the track the span of a reflected path depends on
    where it meets the seabed, and the sentence stands without a number. On
    a 5000 m Munk profile at 50 Hz (source 1000 m,
    seabed 1600 m/s, a derived cut of 22.5°, receivers at 100, 1000 and
    3000 m) the two ranges are 9.6 and 33.8 km; Kraken's TL against
    ``leaky_modes=True`` differed by 11.8, 5.4 and 2.8 dB (mean absolute
    difference) over 9.6-21.5 km, by 1.6, 2.1 and 0.9 dB over 21.5-33.8 km,
    and by 0.7, 0.5 and 0.7 dB from there to 60 km.

    That reading holds for a cut at or above the seabed's critical angle
    (what a derived ``c_high``, above the half-space speed, gives). A cut
    below it (a pinned ``c_high`` under the seabed speed) leaves out paths
    the seabed reflects totally, its absorption aside, and a floor with no
    half-space (rigid, vacuum, a reflection table) is taken to reflect
    every path: those reach every range, so the message states none."""
    c_water = float(np.nanmax(np.asarray(env.ssp.sound_speed, dtype=float)))
    reach = steep_path_cut(c_water, c_high, source.depths,
                           receiver.depths, receiver.ranges)
    if reach is None:
        return None
    cut, steepest = reach
    critical = _seabed_critical_angle(env, c_water)
    if critical is not None and cut >= critical:
        near = steep_path_clear_range(source.depths, receiver.depths, cut)
        once = "" if env.bathymetry.varies_with_range else (
            " (to %d m after one reflection)" % steep_path_clear_range(
                source.depths, receiver.depths, cut,
                water_depth=float(env.depth)))
        above = " above its critical angle" if critical > 0.0 else ""
        missing = (f"Steeper direct and surface-reflected paths are missing "
                   f"from the {summed_in} closer than {near} m, where the "
                   f"field is unreliable; steeper ones reflected off the "
                   f"seabed{above} are missing farther out{once} and, "
                   f"being weak, count in a shadow zone or at low frequency")
    else:
        reflected = ("The seabed is taken to reflect every path"
                     if critical is None else
                     f"The seabed reflects paths up to {critical:.1f}° "
                     f"totally")
        missing = (f"{reflected}, so steeper ones than the window keeps "
                   f"reach the receivers at every range and are missing "
                   f"from the {summed_in}")
    return Notice(
        f"c_high {c_high:.1f} m/s drops paths steeper than {cut:.1f}° "
        f"that the receiver geometry needs (up to {steepest:.1f}°)",
        f"{model_name}: the {'pinned' if pinned else 'auto-derived'} "
        f"c_high = {c_high:.1f} m/s keeps "
        f"{kept} up to {cut:.1f}° grazing. {missing} ({evidence}). "
        f"{remediation}", NumericsWarning,
    )


def scholte_waves_within_reach(env, source, receiver, frequency):
    """The Scholte waves of ``env``
    (:func:`~uacpy.core.engine_defaults.scholte_waves`), slowest first, whose
    interface the source or a receiver lies within one wavelength
    ``v / frequency`` of, each with that distance (m): the reach
    :func:`scholte_wave_notice` applies (its docstring states the grounding;
    the one-wavelength reach is uacpy guidance)."""
    depths = np.concatenate([
        np.atleast_1d(np.asarray(source.depths, dtype=float)),
        np.atleast_1d(np.asarray(receiver.depths, dtype=float))])
    reached = []
    for wave in sorted(scholte_waves(env), key=lambda w: w.speed):
        nearest = float(np.abs(depths - wave.depth).min())
        if nearest <= wave.speed / float(frequency):
            reached.append((wave, nearest))
    return reached


#: The Hann weight under which a tapered window counts a wavenumber as cut:
#: 0.9 lowers that wavenumber's term by 0.9 dB, about 1 dB. uacpy guidance,
#: the tolerance the window notices hold a tapered window to.
TAPER_WEIGHT_FLOOR = 0.9


def taper_weight(speed: float, *, taper_start: float,
                 taper_end: float) -> float:
    """The weight a tapered wavenumber window gives the wavenumber of phase
    speed ``speed`` (m/s): CALIN3's Hann taper ``0.5·(1 + cos πx)``
    (``oaseun31.f:2157-2158``; oassp2's, ``oasvun31.f:832-833``), full
    weight up to ``2πf/taper_start`` (the index ``ICW2``, ``2πf/c_low``)
    and none at ``2πf/taper_end`` (``WNMAX``, the window's last sample),
    with ``x = (1/speed − 1/taper_start) / (1/taper_end − 1/taper_start)``
    clipped to [0, 1]: 1 at or above ``taper_start``, 0 at or below
    ``taper_end``. A ``taper_end`` of 0 (no edge) weighs every speed 1; one
    at or above ``taper_start`` is a hard cut there."""
    speed, start, end = float(speed), float(taper_start), float(taper_end)
    if speed >= start or not end > 0.0:
        return 1.0
    if end >= start:
        return 0.0
    x = (1.0 / speed - 1.0 / start) / (1.0 / end - 1.0 / start)
    return float(0.5 * (1.0 + np.cos(np.pi * min(max(x, 0.0), 1.0))))


def _taper_floor_wavenumber(taper_start: float, taper_end: float,
                            k_end: float) -> float:
    """The wavenumber (rad/m) at which a window tapered from phase speed
    ``taper_start`` to ``taper_end`` (m/s), its last sample at ``k_end``
    (rad/m), weighs :data:`TAPER_WEIGHT_FLOOR`: on a window fixed in
    wavenumber for a band, the frequency below which a phase speed ``v``
    keeps that weight is ``v`` times it over 2π."""
    k_start = float(k_end) * float(taper_end) / float(taper_start)
    x = float(np.arccos(2.0 * TAPER_WEIGHT_FLOOR - 1.0) / np.pi)
    return k_start + x * (float(k_end) - k_start)


def _weight_text(weight: float) -> str:
    """A taper weight and the change (dB) it makes to a term."""
    return f"{weight:.3f} ({20.0 * np.log10(weight):+.1f} dB)"


def scholte_wave_notice(env, source, receiver, edge: float,
                        frequency: float, *, model_name: str,
                        edge_text: str, remediation: str,
                        wavenumber_edge: Optional[float] = None,
                        taper_start: Optional[float] = None,
                        ) -> Optional[Notice]:
    """A notice when the slowest phase speed the engine reaches, ``edge``
    (m/s), lies above a Scholte wave of ``env``
    (:func:`~uacpy.core.engine_defaults.scholte_waves`, Brekhovskikh &
    Lysanov §3.4.2, eq. 3.4.29) that the source or a receiver lies close
    to, else ``None``.

    ``edge`` is the engine's own — the lower edge of its wavenumber
    integral or the floor of its mode search — and the caller states it
    with its source in ``edge_text``, and the engine's remedy in
    ``remediation``. A derived
    :func:`~uacpy.core.engine_defaults.default_c_low` sits under every
    solved wave, so the notice concerns a pinned ``c_low`` and Kraken's
    window over shear. The wave's "amplitude decreases exponentially in
    both media with distance from the interface" (Brekhovskikh & Lysanov
    §3.4.2), and "interface waves can only be excited in a stratified
    waveguide by sources close in terms of wavelength to the interface"
    (Jensen et al., *Computational Ocean Acoustics*, §9.2.6.2): a wave
    counts when the source or a receiver lies within one of its
    wavelengths, ``v / f`` at the lowest frequency ``frequency``, of its
    interface. The one-wavelength reach is uacpy guidance, set by the
    measurement it rests on: far from the bed leaving the wave out costs
    nothing measurable (docs/models/scooter.md, "Layered and elastic
    seabeds": 0.004 dB median for a source 75 m above an elastic sand
    seabed); 1 m above it, up to 2.4 dB.

    Under automatic sampling OAST, OASP and OASN integrate the kernel past
    ``2πf/c_low`` under a Hann taper that falls to zero at their edge
    (CALIN3, ``oaseun31.f:2157-2159``); such a caller passes the start of
    the taper, ``taper_start`` (``c_low``), with ``edge`` its far end. A
    wave inside the taper is attenuated, not left out, by
    :func:`taper_weight`, and counts as cut under
    :data:`TAPER_WEIGHT_FLOOR`, which the notice states. An engine that
    fixes its window in wavenumber for the whole band (OASP,
    ``unoasp22.f:394``, :605-617) passes its top wavenumber
    ``wavenumber_edge`` (rad/m), ``edge`` being its phase speed at
    ``frequency``: the notice then says below which frequency, ``v ·
    wavenumber_edge / 2π`` (a tapered window: the wavenumber at which the
    taper weighs :data:`TAPER_WEIGHT_FLOOR`), the wave is inside the
    window.
    """
    for wave, nearest in scholte_waves_within_reach(env, source, receiver,
                                                    frequency):
        weight = (float(not wave.speed < edge) if taper_start is None else
                  taper_weight(wave.speed, taper_start=taper_start,
                               taper_end=edge))
        if not weight < TAPER_WEIGHT_FLOOR:
            return None
        wavelength = wave.speed / float(frequency)
        k_kept = (None if wavenumber_edge is None else
                  float(wavenumber_edge) if taper_start is None else
                  _taper_floor_wavenumber(taper_start, edge,
                                          wavenumber_edge))
        kept = ("is inside it" if taper_start is None else
                f"keeps a weight of at least {TAPER_WEIGHT_FLOOR:g}")
        inside = ('' if k_kept is None else
                  f" at {float(frequency):g} Hz; the window is fixed in "
                  f"wavenumber at {float(wavenumber_edge):.4g} rad/m, so "
                  f"the wave {kept} below "
                  f"{wave.speed * k_kept / (2 * np.pi):.1f} Hz")
        if taper_start is None:
            lead = (f"the slowest phase speed the run reaches is "
                    f"{edge_text}, above the Scholte wave")
            fate = "so the field leaves it out"
            note = (f"the window's edge {edge:.1f} m/s leaves out the "
                    f"Scholte wave")
        else:
            lead = (f"the window tapers to zero from "
                    f"{float(taper_start):.1f} m/s down to {edge_text}, and "
                    f"the Scholte wave")
            fate = ("lies past its end, so the field leaves it out"
                    if weight == 0.0 else
                    f"lies inside it, so the taper weighs it by "
                    f"{_weight_text(weight)}, under {TAPER_WEIGHT_FLOOR:g}")
            note = (f"the window's taper to {edge:.1f} m/s weighs the "
                    f"Scholte wave by {weight:.2f}")
        return Notice(
            f"{note} ({wave.speed:.0f} m/s) within {nearest:.3g} m of its "
            f"interface",
            f"{model_name}: {lead} "
            f"{wave.where}, {wave.speed:.1f} m/s (Brekhovskikh & Lysanov "
            f"§3.4.2, eq. 3.4.29, for the two media as half-spaces), "
            f"{fate}{inside}; the geometry reaches within "
            f"{nearest:.3g} m of that interface, inside the wave's "
            f"{wavelength:.3g} m wavelength at {float(frequency):g} Hz, "
            f"where it carries energy (up to 2.4 dB measured 1 m above an "
            f"elastic sand seabed; 33 dB at 1 km on the limestone preset "
            f"in 30 m of water, docs/models/scooter.md). {remediation}",
            NumericsWarning)
    return None


# ── the propagation floor of a geometry ────────────────────────────────────

class PropagationFloor(NamedTuple):
    """The slowest phase speed (m/s) at which a mode or a wavenumber
    propagates at both a source and a receiver of a run (``speed``,
    :func:`propagation_floor`) and the pair that sets it: each depth (m),
    the compressional speed there (m/s) and the medium holding it, and the
    range (m) of the profile both are read on (``None`` on a
    range-independent environment, alike at every range)."""
    speed: float
    source_depth: float
    source_speed: float
    source_medium: str
    receiver_depth: float
    receiver_speed: float
    receiver_medium: str
    range: Optional[float]


def _media_speeds(env, depths, ranges):
    """``(speeds, media)`` over the cells ``depths`` × ``ranges`` (m) of
    ``env``, each of shape ``(depths, ranges)``: the compressional speed
    (m/s) of the medium holding the cell, and its index (0 the water, ``i``
    the ``i``-th layer of the seabed column there, one past the last layer
    its half-space).

    At each range the seafloor is ``env.bathymetry`` there and the column
    the one ``env.bottom`` holds nearest; a cell on an interface belongs to
    the upper medium, the water at the seafloor (the convention of
    :func:`~uacpy.core.acoustics.modal.medium_density_at`). The water's
    speed is the profile's, linear in depth and range and held past its
    ends; a half-space with no geoacoustics (rigid, vacuum, a reflection
    table) holds no wave, NaN."""
    ssp = env.ssp
    held = np.clip(depths, ssp.depths[0], ssp.depths[-1])
    columns = np.stack([np.interp(held, ssp.depths, ssp.sound_speed[:, m])
                        for m in range(ssp.n_ranges)], axis=1)
    if ssp.is_range_dependent:
        speeds = np.stack([np.interp(ranges, ssp.ranges, row)
                           for row in columns])
    else:
        speeds = np.repeat(columns[:, :1], ranges.size, axis=1)
    media = np.zeros(speeds.shape, dtype=int)
    seafloor = np.broadcast_to(np.asarray(
        env.bathymetry.eval(range=ranges), dtype=float), ranges.shape)
    for j, r in enumerate(ranges):
        below = depths > seafloor[j]
        if not np.any(below):
            continue
        column = env.bottom.columns[
            env.bottom.column_index_at(range=float(r))]
        bounds = [seafloor[j]] + [bottom for _, bottom
                                  in column.layer_depths(seafloor[j])]
        medium = np.searchsorted(np.asarray(bounds), depths, side='left')
        halfspace = column.halfspace
        geoacoustic = BoundaryType.from_string(
            halfspace.acoustic_type).is_geoacoustic
        table = np.array(
            [np.nan] + [layer.sound_speed for layer in column.layers]
            + [halfspace.sound_speed if geoacoustic else np.nan],
            dtype=float)
        speeds[below, j] = table[medium[below]]
        media[:, j] = medium
    return speeds, media


def _medium_name(env, medium: int, range_: float) -> str:
    """The name of medium ``medium`` (:func:`_media_speeds`) at ``range_``
    (m)."""
    if medium == 0:
        return 'water'
    column = env.bottom.columns[env.bottom.column_index_at(range=range_)]
    if medium <= len(column.layers):
        return f'sediment layer {medium}'
    return 'seabed half-space'


def profiles_in_reach(profile_ranges, receiver_ranges) -> np.ndarray:
    """The ranges (m) of ``profile_ranges``, where an engine's deck carries
    a profile, that the field at ``receiver_ranges`` (m) is formed from:
    each one up to the first at or past the farthest receiver, sorted and
    once each."""
    profiles = np.unique(np.atleast_1d(np.asarray(profile_ranges,
                                                  dtype=float)))
    rr = np.atleast_1d(np.asarray(
        [] if receiver_ranges is None else receiver_ranges, dtype=float))
    past = np.flatnonzero(profiles >= (rr.max() if rr.size else 0.0))
    return profiles[:past[0] + 1] if past.size else profiles


def _floor_ranges(env, receiver_ranges, profile_ranges) -> np.ndarray:
    """The ranges (m) :func:`propagation_floor` reads ``env`` at: 0 on a
    range-independent environment; otherwise 0, every receiver range, and
    the deck's ``profile_ranges`` that the field there is formed from
    (:func:`profiles_in_reach`)."""
    if not env.is_range_dependent:
        return np.zeros(1)
    rr = np.atleast_1d(np.asarray(
        [] if receiver_ranges is None else receiver_ranges, dtype=float))
    ranges = [np.zeros(1), rr]
    if profile_ranges is not None and np.size(profile_ranges):
        ranges.append(profiles_in_reach(profile_ranges, rr))
    return np.unique(np.concatenate(ranges))


def propagation_floor(env, source_depths, receiver_depths,
                      receiver_ranges=None,
                      profile_ranges=None) -> Optional[PropagationFloor]:
    """The slowest phase speed at which a mode or a wavenumber propagates
    at both a source and a receiver of ``env``, with the pair that sets it;
    ``None`` without a source or a receiver in a medium.

    A phase speed below the sound speed at a depth is evanescent there: the
    WKB vertical wavenumber turns imaginary past the turning point (Jensen
    et al., *Computational Ocean Acoustics*, §2.5.2). A mode's term in the
    field scales with its amplitude at the source and, by reciprocity, at
    the receiver (§2.4.4.3), so it reaches a receiver from a source when it
    propagates at both: above the faster of the two speeds. On one profile
    the floor is the least of that over every (source, receiver) pair,
    which is the larger of the slowest source speed and the slowest
    receiver speed.

    Each speed is the compressional speed of the medium holding the depth
    (:func:`_media_speeds`): the water's, or that of the sediment layer or
    half-space below the seafloor, elastic ones included, since the
    pressure there is carried by the compressional potential.

    On a range-dependent ``env`` the floor is the least of the one-profile
    floor over the ranges :func:`_floor_ranges` names — 0, every one of
    ``receiver_ranges`` and the ``profile_ranges`` the deck carries (m) —
    the source and the receiver depths both read on the environment at that
    range. A mode's phase speed changes along range, and a modal engine
    cuts its window on every profile (KRAKEN), so a mode excited at the
    source and slowed past ``c_low`` on a later profile is lost there: on a
    100 m guide, source at 50 m and receivers at 20 and 50 m, 9-10 km out,
    water warming from 1490 to 1520 m/s gave a 1517 m/s floor read at the
    source and receivers' own ranges, yet ``Kraken(c_low=1515)`` moved the
    TL by 8.3 dB, and cooling from 1520 to 1490 m/s by 13.7 dB; read on
    every profile the floors are about 1490 and 1493 m/s.
    """
    zs = np.atleast_1d(np.asarray(source_depths, dtype=float))
    zr = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    if not (zs.size and zr.size):
        return None
    ranges = _floor_ranges(env, receiver_ranges, profile_ranges)
    source_speeds, source_media = _media_speeds(env, zs, ranges)
    receiver_speeds, receiver_media = _media_speeds(env, zr, ranges)
    held_s = np.where(np.isnan(source_speeds), np.inf, source_speeds)
    held_r = np.where(np.isnan(receiver_speeds), np.inf, receiver_speeds)
    cols = np.arange(ranges.size)
    i = np.argmin(held_s, axis=0)
    k = np.argmin(held_r, axis=0)
    per_range = np.maximum(held_s[i, cols], held_r[k, cols])
    if not np.isfinite(per_range).any():
        return None
    j = int(np.argmin(per_range))
    return PropagationFloor(
        speed=float(per_range[j]),
        source_depth=float(zs[i[j]]),
        source_speed=float(held_s[i[j], j]),
        source_medium=_medium_name(env, int(source_media[i[j], j]),
                                   float(ranges[j])),
        receiver_depth=float(zr[k[j]]),
        receiver_speed=float(held_r[k[j], j]),
        receiver_medium=_medium_name(env, int(receiver_media[k[j], j]),
                                     float(ranges[j])),
        range=float(ranges[j]) if env.is_range_dependent else None)


#: The relative margin past which a floor counts as above the propagation
#: floor: the float rounding of one speed read twice (the deck's and the
#: profile's). The floor reads the water linearly in ``c``; a deck that
#: interpolates its profile otherwise (a spline, ``n2linear``) puts its
#: speeds slightly off it, which the margin a ``c_low`` keeps under the
#: floor covers.
_FLOOR_ROUNDING = 1e-9


def c_low_floor_notice(env, source, receiver, c_low: float, *,
                       run_mode, model_name: str, spectrum: str,
                       edge_text: str, taper_end: Optional[float] = None,
                       taper_start: Optional[float] = None,
                       source_names: Optional[Sequence[str]] = None,
                       wavenumber_edge: Optional[float] = None,
                       profile_ranges=None,
                       unset_text: str = '') -> Optional[Notice]:
    """A notice when a field run's window cuts or weakens a mode or a
    wavenumber that propagates at both a source and a receiver: one whose
    phase speed lies above the propagation floor ``c_ref`` of its source
    and receivers (:func:`propagation_floor`); else ``None``.

    A hard window (Kraken's mode search, Scooter's and SPARC's ``k_max``, a
    pinned OASES count, OASS, the OASN noise blocks) leaves out every phase
    speed under ``c_low`` (m/s) and is told when ``c_low`` is above
    ``c_ref``. A tapered one — the automatic sampling of OAST, OASP, OASSP
    and OASN's discrete sources — runs past ``2πf/c_low`` under a Hann taper
    that starts at ``taper_start`` (m/s; ``c_low`` when ``None``, AUTSAM's
    ``WN2`` under OASP's and OASSP's option ``'A'``) and falls to zero at the
    phase speed ``taper_end`` (m/s; CALIN3,
    ``oaseun31.f:2157-2159``; oassp2's, ``oasvun31.f:830-833``): the
    wavenumbers in the taper are attenuated, not kept, the slowest that
    propagates at a source-receiver pair, at ``c_ref``, the most, by
    :func:`taper_weight`. It is told when that weight is under
    :data:`TAPER_WEIGHT_FLOOR` (0.9, a 0.9 dB change to that wavenumber's
    term, about 1 dB), so a ``c_low`` a little above ``c_ref`` stays silent
    while one that weakens what propagates does not.

    Above the floor the run cuts modes (``spectrum='modes'``) or
    wavenumbers (``'wavenumbers'``) that carry energy from a source to a
    receiver, and the field can be wrong unless a study of a subset of
    modes is meant; at or below it what is cut is evanescent at one end of
    every pair, the deep-water use of a floor just under the speeds at the
    source and receivers that skips the modes trapped round a channel axis
    (on a range-independent or a coupled-mode run; an adiabatic Kraken track
    pairs its modes by index, which
    :func:`~uacpy.models.kraken._window.adiabatic_floor_notice` holds to its
    own bound). A ``RunMode.MODES`` run asks for the modes of a phase-speed
    band and is told nothing, nor is a floor of 0, which hands the search
    to the binary (Kraken).

    The engine states what sets the window on its deck (``edge_text``), how
    to read its sources (``source_names``, one per depth of
    ``source.depths``; "the source" when ``None``), the ranges its deck
    carries a profile at (``profile_ranges``, range-dependent runs) and
    what an unset ``c_low`` takes (``unset_text``, appended to "leave it
    unset"). An engine that fixes its window in wavenumber for the whole
    band (SPARC, OASP, OASSP) passes its last sample ``wavenumber_edge``
    (rad/m): the cut then holds above the frequency at which ``c_ref``
    reaches the cut (a hard window, ``c_ref·k/2π``) or the taper's 0.9
    point, and the notice says so.
    """
    if run_mode == RunMode.MODES or not c_low > 0.0:
        return None
    floor = propagation_floor(env, source.depths, receiver.depths,
                              receiver.ranges, profile_ranges)
    if floor is None or not c_low > floor.speed * (1.0 + _FLOOR_ROUNDING):
        return None
    c_ref = floor.speed
    start = float(c_low) if taper_start is None else float(taper_start)
    tapered = taper_end is not None and float(taper_end) < start
    weight = (taper_weight(c_ref, taper_start=start, taper_end=taper_end)
              if tapered else 0.0)
    if not weight < TAPER_WEIGHT_FLOOR:
        return None
    depths = np.atleast_1d(np.asarray(source.depths, dtype=float))
    name = ('the source' if source_names is None else source_names[
        int(np.flatnonzero(depths == floor.source_depth)[0])])
    on = ('' if floor.range is None else
          f", both read on the environment at {floor.range:g} m range")
    if spectrum == 'modes':
        one = 'mode'
        terms = ("A mode's term in the field scales with its amplitude at "
                 "the source and, by reciprocity, at the receiver "
                 "(§2.4.4.3).")
    else:
        one = 'wavenumber'
        terms = ("The kernel of the wavenumber integral decays away from a "
                 "source at which its phase speed is evanescent (§4.5.2); "
                 "its poles are the modes, whose terms scale with their "
                 "amplitude at the source and, by reciprocity, at the "
                 "receiver (§2.4.4.3).")
    if not tapered:
        opening = (f"{model_name}: c_low = {c_low:.1f} m/s, {edge_text}, "
                   f"cuts the {spectrum} with a phase speed between "
                   f"{c_ref:.1f} and {c_low:.1f} m/s,")
        loss = 'miss it'
        note = (f"c_low {c_low:.1f} m/s cuts {spectrum} that propagate at a "
                f"source and a receiver (above {c_ref:.1f} m/s)")
    else:
        end = float(taper_end)
        at = '' if start == float(c_low) else f" at {start:.1f} m/s"
        lead = (f"{model_name}: c_low = {c_low:.1f} m/s starts a taper{at} "
                f"that falls to zero at {end:.1f} m/s ({edge_text}), so it ")
        opening = lead + (
            f"weakens the {spectrum} with a phase speed between "
            f"{c_ref:.1f} and {start:.1f} m/s, to a weight of "
            f"{_weight_text(weight)} at {c_ref:.1f} m/s, under "
            f"{TAPER_WEIGHT_FLOOR:g}," if weight > 0.0 else
            f"leaves out the {spectrum} with a phase speed between "
            f"{c_ref:.1f} and {end:.1f} m/s and weakens those up to "
            f"{start:.1f} m/s,")
        loss = 'lose part of it'
        note = (f"c_low {c_low:.1f} m/s tapers {spectrum} that propagate at "
                f"a source and a receiver to {weight:.2f} (at "
                f"{c_ref:.1f} m/s)")
    if wavenumber_edge is None:
        fixed = ''
    else:
        k_cut = (float(wavenumber_edge) if not tapered else
                 _taper_floor_wavenumber(start, taper_end, wavenumber_edge))
        fixed = (f" The window is fixed in wavenumber, its last sample at "
                 f"{float(wavenumber_edge):.4g} rad/m, so this holds above "
                 f"{c_ref * k_cut / (2.0 * np.pi):.1f} Hz; below it every "
                 f"phase speed that propagates at both depths is "
                 + ("inside the window." if not tapered else
                    f"weighed at least {TAPER_WEIGHT_FLOOR:g}."))
    return Notice(
        note,
        f"{opening} which propagate at both {name} at "
        f"{floor.source_depth:g} m ({floor.source_speed:.1f} m/s, "
        f"{floor.source_medium}) and the receiver at "
        f"{floor.receiver_depth:g} m ({floor.receiver_speed:.1f} m/s, "
        f"{floor.receiver_medium}){on}. A phase speed above the sound speed "
        f"at a depth propagates there and one below it is evanescent: the "
        f"vertical wavenumber turns imaginary past the turning point "
        f"(Jensen et al., Computational Ocean Acoustics, §2.5.2). {terms} "
        f"Any {one} in that band propagates at both ends and carries energy "
        f"from the one to the other, so the field can {loss} and be wrong "
        f"unless a study of a subset of modes is intended.{fixed} Lower "
        f"c_low to {c_ref:.1f} m/s or below, with a margin under it, or "
        f"leave it unset{unset_text}.",
        ValidityWarning)
