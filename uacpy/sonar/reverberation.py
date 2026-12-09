"""Cell-scattering boundary and volume reverberation (Urick 1983, Ch. 8).

Monostatic reverberation level versus range under the short-pulse
cell-scattering approximation:

    boundary: ``RL(r) = SL - 2*TL(r) + S_b + 10*log10(Phi * r * c*tau/2)``
    volume:   ``RL(r) = SL - 2*TL(r) + S_v + 10*log10(Psi * r^2 * c*tau/2)``

The reverberating cell has range extent ``c*tau/2`` (half the pulse travel).
``r`` is the SLANT range from the sonar to the cell. For a boundary cell that
makes ``Phi * r * c*tau/2`` exact at any grazing angle ``theta``: the cell's
horizontal extent ``c*tau/(2 cos theta)`` times its arc ``Phi * r cos theta``
is ``Phi * r * c*tau/2``. A horizontal range ``x`` in its place gives a cell
low by ``-10*log10(cos theta)`` — 0.29 dB at 20.6 deg, 1.5 dB at 45 deg — and
takes the default spreading to the wrong distance; pass
``sqrt(x**2 + h**2)`` for a sonar ``h`` above the boundary.
``TL`` defaults to spherical spreading ``20*log10(r)``; pass a model-derived
one-way TL array (e.g. from a uacpy Field) to use a real propagation field.

* ``Phi`` — equivalent two-way horizontal beamwidth (rad) of the array.
* ``Psi`` — equivalent two-way solid-angle beamwidth (sr) of the array.

Surface, bottom and volume components add incoherently:
:func:`uacpy.acoustics.sum_levels_dB` ``(RL_bottom, RL_surface, RL_volume)``.

References
----------
Urick, R.J. (1983). *Principles of Underwater Sound*, 3rd ed., Ch. 8.
Etter, P.C. *Underwater Acoustic Modeling and Simulation*, Sec. 10.3.
"""

from __future__ import annotations

import warnings

import numpy as np

from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import require_positive_finite_scalar


def _check_ranges(who: str, ranges) -> np.ndarray:
    """Slant ranges as a float array, refusing negatives.

    A negative slant range has no meaning, and the formulas do not report one:
    ``20*log10(r)`` and ``10*log10(cell)`` both go NaN, so the level would
    come back as NaN carrying a bare ``invalid value encountered in log10``
    from numpy rather than anything naming the argument. ``r == 0`` stays NaN — it is the
    package's no-data convention and the cell there genuinely has zero area —
    but it is produced deliberately below instead of falling out of inf - inf.
    """
    r = np.asarray(ranges, dtype=float)
    # ``~(r >= 0)`` rather than ``r < 0``: it keeps admitting r == 0 (the
    # zero-area cell handled below) while also refusing NaN and -inf, which
    # pass every ``<`` comparison and would produce a NaN level indistinguishable
    # from the deliberate zero-range one. ``isfinite`` carries the other half of
    # the message's "and finite", which the sign test alone does not: ``+inf >= 0``
    # is True, so an infinite range would reach the formula and come back as
    # exactly that ambiguous NaN — the spreading term's ``-2*20*log10(inf)`` against the
    # cell term's ``+10*log10(inf)`` is the inf - inf this guard exists to avoid.
    invalid = ~np.isfinite(r) | ~(r >= 0.0)
    if np.any(invalid):
        bad = r[invalid]
        raise ConfigurationError(
            f"{who}: ranges must be >= 0 and finite; got {bad.size} "
            f"invalid value(s), e.g. {float(bad.flat[0]):g} m.",
            remediation="Pass slant ranges as positive distances in metres.",
        )
    return r


def _warn_if_cell_is_not_short(who: str, r: np.ndarray,
                               sound_speed: float,
                               pulse_length: float,
                               cell_power: int) -> None:
    """Warn where the cell-scattering approximation has left its domain.

    With ``D = c*tau/2`` the cell's range extent, the published forms take
    the cell as ``Phi * r * D`` (boundary, ``cell_power=1``) or
    ``Psi * r**2 * D`` (volume, ``cell_power=2``): an annulus or a spherical
    shell of width ``D`` treated as if it sat entirely at range ``r``. The
    exact annulus between ``r`` and ``r + D`` has area
    ``Phi * ((r+D)**2 - r**2) / 2`` and the exact shell volume
    ``Psi * ((r+D)**3 - r**3) / 3``, so the approximation is low by exactly

        boundary: 10*log10(1 + D/(2*r))
        volume:   10*log10(1 + D/r + D**2/(3*r**2))

    — the boundary form verified against the closed-form annulus area to
    every digit: 0.022 dB at ``D = r/100``, 0.212 dB at ``r/10``, 0.969 dB at
    ``r/2`` and 1.761 dB once the cell is as long as the range to it (the
    volume form reads 3.68 dB there). That last case is the natural place to
    stop: the cell's inner edge has reached the source, so the geometry the
    formula describes no longer exists. Short ranges with a long pulse
    would otherwise give a confident number — 178.75 dB at r = 1 m with a
    75 m cell — with nothing to say it is meaningless.
    """
    extent = float(sound_speed) * float(pulse_length) / 2.0
    near = r[(r > 0.0) & (r < extent)]
    if near.size:
        r_min = float(near.min())
        ratio = extent / r_min
        err = 10.0 * np.log10(1.0 + ratio / 2.0 if cell_power == 1
                              else 1.0 + ratio + ratio ** 2 / 3.0)
        warnings.warn(
            f"{who}: the cell's range extent c*tau/2 = {extent:g} m is "
            f"longer than {near.size} of the requested range(s) (shortest "
            f"{r_min:g} m), so the short-pulse cell-scattering approximation "
            f"no longer holds there — the level is low by about {err:.2f} dB "
            f"at that range and worse closer in.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def _resolve_tl(ranges: np.ndarray, tl_dB) -> np.ndarray:
    """One-way TL (dB) at each range. ``None`` -> spherical ``20*log10(r)``."""
    r = np.asarray(ranges, dtype=float)
    if tl_dB is None:
        with np.errstate(divide="ignore"):
            return 20.0 * np.log10(r)
    if callable(tl_dB):
        return np.asarray(tl_dB(r), dtype=float)
    tl = np.asarray(tl_dB, dtype=float)
    if tl.shape != r.shape:
        raise ConfigurationError(
            f"reverberation: tl_dB shape {tl.shape} != ranges shape {r.shape}."
        )
    return tl


#: The largest beamwidth each cell can have, by ``cell_power``: the whole
#: circle (rad) for a boundary annulus, the whole sphere (sr) for a volume
#: shell. A larger value is a beamwidth in other units, most often degrees.
_BEAM_CEILING = {1: (2.0 * np.pi, "2π rad, the whole circle"),
                 2: (4.0 * np.pi, "4π sr, the whole sphere")}


def _reverberation(who, beam_name, beam_value, cell_power, ranges,
                   source_level_dB, scattering_strength_dB, pulse_length,
                   sound_speed, tl_dB):
    """``SL - 2*TL + S + 10*log10(beam_value * r**cell_power * c*tau/2)``
    (``cell_power`` 1 for a boundary annulus, 2 for a volume shell); the guards
    run pulse/beam, sound speed, ranges, short-cell warning, TL, so several
    bad arguments report the first (``beam_name`` names the caller's)."""
    # Negated admissible condition so NaN is refused: a NaN pulse length or
    # beamwidth would otherwise give an all-NaN reverberation level silently.
    # ``isfinite`` is the other half of the message's "and finite": the sign
    # test admits ``+inf``, and an infinite pulse length or beamwidth would
    # make the cell infinite and the level infinite just as silently.
    if (not np.isfinite(pulse_length) or not (pulse_length > 0.0)
            or not np.isfinite(beam_value) or not (beam_value > 0.0)):
        raise ConfigurationError(
            f"{who}: pulse_length and {beam_name}"
            f" must be > 0 and finite; got pulse_length={pulse_length!r}, "
            f"{beam_name}={beam_value!r}."
        )
    ceiling, whole = _BEAM_CEILING[cell_power]
    if beam_value > ceiling:
        raise ConfigurationError(
            f"{who}: {beam_name}={beam_value!r} exceeds {whole}, so the "
            f"cell would be wider than every direction there is.",
            remediation="Pass the beamwidth in radians (steradians for a "
                        "solid angle): np.radians(width_deg) for a width in "
                        "degrees.")
    # The range extent is c*tau/2, so c == 0 collapses the cell to zero area
    # (-inf level), c < 0 takes log10 of a negative cell (NaN) and c = inf
    # returns +inf; the shared positive-scalar guard refuses all three, as
    # ``target_strength`` does for the same argument.
    sound_speed = require_positive_finite_scalar(sound_speed, who,
                                                 "sound_speed", " m/s")
    r = _check_ranges(who, ranges)
    _warn_if_cell_is_not_short(who, r, sound_speed, pulse_length,
                               cell_power)
    tl = _resolve_tl(r, tl_dB)
    s = np.asarray(scattering_strength_dB, dtype=float)
    cell = beam_value * r ** cell_power * (sound_speed * pulse_length / 2.0)
    zero_range = r == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = source_level_dB - 2.0 * tl + s + 10.0 * np.log10(cell)
    return np.where(zero_range, np.nan, out)


def boundary_reverberation(
    ranges,
    source_level_dB: float,
    scattering_strength_dB,
    *,
    pulse_length: float,
    horizontal_beamwidth: float,
    sound_speed: float = DEFAULT_SOUND_SPEED,
    tl_dB=None,
):
    """Return the boundary (surface or bottom) reverberation level against range, dB.

    ``SL - 2*TL + S_b + 10*log10(Φ r c τ/2)``: the short-pulse cell, incident
    at one grazing angle; NaN (no data) at ``r = 0``.

    Parameters
    ----------
    ranges : array_like
        Slant ranges from the sonar to the cell, m, at least 0 and finite.
    source_level_dB : float
        Source level, dB re 1 µPa² m².
    scattering_strength_dB : float or array_like
        Boundary scattering strength ``S_b``, dB, one or one per range.
    pulse_length : float
        Transmit pulse length ``τ``, s, above 0: the duration before matched
        filtering.
    horizontal_beamwidth : float
        Equivalent two-way horizontal beamwidth ``Φ``, rad, above 0 and at
        most 2π.
    sound_speed : float, optional
        Sound speed setting the cell extent, m/s, above 0 and finite.
        Default is 1500.0.
    tl_dB : None, callable or array_like, optional
        One-way transmission loss, dB, at each range: an array the shape of
        ``ranges``, or ``tl_dB(ranges)``; a loss of ``+inf`` gives ``-inf``.
        Default is None: spherical spreading ``20*log10(r)``.

    Returns
    -------
    ndarray
        Reverberation level, dB, at each range.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sound_speed``); without a code: a range negative or not finite, a
        pulse length or beamwidth not above 0 or not finite, a beamwidth above
        the whole circle (2π rad), a ``tl_dB`` array not the shape of ``ranges``.

    Warns
    -----
    ValidityWarning
        The cell's range extent ``c*tau/2`` longer than a requested range,
        where the short-pulse cell no longer holds.

    See Also
    --------
    volume_reverberation : The volume form.
    uacpy.sonar.active_signal_excess : Takes it as ``reverberation_level_dB``.
    uacpy.acoustics.sum_levels_dB : Adds surface, bottom and volume terms.

    Examples
    --------
    >>> from uacpy.sonar import boundary_reverberation
    >>> rl = boundary_reverberation([1000.0, 2000.0], 220.0, -30.0,
    ...                             pulse_length=0.01, horizontal_beamwidth=0.1)
    >>> rl.round(2).tolist()
    [98.75, 89.72]
    """
    return _reverberation(
        "boundary_reverberation", "horizontal_beamwidth", horizontal_beamwidth,
        1, ranges, source_level_dB,
        scattering_strength_dB, pulse_length, sound_speed, tl_dB)


def volume_reverberation(
    ranges,
    source_level_dB: float,
    scattering_strength_dB,
    *,
    pulse_length: float,
    solid_angle_beamwidth: float,
    sound_speed: float = DEFAULT_SOUND_SPEED,
    tl_dB=None,
):
    """Return the volume reverberation level against range, dB.

    ``SL - 2*TL + S_v + 10*log10(Ψ r² c τ/2)``: the short-pulse shell; NaN
    (no data) at ``r = 0``.

    Parameters
    ----------
    ranges : array_like
        Slant ranges from the sonar to the cell, m, at least 0 and finite.
    source_level_dB : float
        Source level, dB re 1 µPa² m².
    scattering_strength_dB : float or array_like
        Volume scattering strength ``S_v``, dB re 1/m, one or one per range.
    pulse_length : float
        Transmit pulse length ``τ``, s, above 0, as on
        :func:`boundary_reverberation`.
    solid_angle_beamwidth : float
        Equivalent two-way solid-angle beamwidth ``Ψ``, sr, above 0 and at
        most 4π.
    sound_speed : float, optional
        Sound speed setting the cell extent, m/s, above 0 and finite.
        Default is 1500.0.
    tl_dB : None, callable or array_like, optional
        One-way transmission loss, dB, at each range: an array the shape of
        ``ranges``, or ``tl_dB(ranges)``; a loss of ``+inf`` gives ``-inf``.
        Default is None: spherical spreading ``20*log10(r)``.

    Returns
    -------
    ndarray
        Reverberation level, dB, at each range.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sound_speed``); without a code: a range negative or not finite, a
        pulse length or beamwidth not above 0 or not finite, a beamwidth above
        the whole sphere (4π sr), a ``tl_dB`` array not the shape of ``ranges``.

    Warns
    -----
    ValidityWarning
        The cell's range extent ``c*tau/2`` longer than a requested range,
        where the short-pulse cell no longer holds.

    See Also
    --------
    boundary_reverberation : The boundary form.
    uacpy.sonar.column_scattering_strength : A layer's ``S_v`` as an area strength.

    Examples
    --------
    >>> from uacpy.sonar import volume_reverberation
    >>> rl = volume_reverberation([1000.0, 2000.0], 220.0, -70.0,
    ...                           pulse_length=0.01, solid_angle_beamwidth=0.1)
    >>> rl.round(2).tolist()
    [88.75, 82.73]
    """
    return _reverberation(
        "volume_reverberation", "solid_angle_beamwidth", solid_angle_beamwidth,
        2, ranges, source_level_dB,
        scattering_strength_dB, pulse_length, sound_speed, tl_dB)

