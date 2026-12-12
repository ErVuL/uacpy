"""Closed-form reference fields for checking the numerical engines.

The four textbook solutions Jensen, Kuperman, Porter & Schmidt,
*Computational Ocean Acoustics* (2nd ed., 2011) present as benchmarks for
wave-equation codes, returned as the same complex-pressure :class:`Field`
an engine returns, so ``compare_models`` and :mod:`uacpy.metrics` take them
unchanged. They are not engine runs, so their results hold no
``location`` / ``transect`` / ``date`` / ``data_sources`` (``None`` /
``()``) unless given them through ``replace``:

========================  ====================================================
:func:`free_field`        point source in an unbounded medium (JKPS §2.3.2,
                          Eq. 2.50)
:func:`lloyd_mirror`      point source below a pressure-release surface —
                          the image solution (JKPS §1.4.2.1, Eq. 1.19)
:func:`ideal_waveguide`   pressure-release surface over a rigid or
                          pressure-release bottom, modal sum (JKPS §2.4.4,
                          Eq. 2.150)
:func:`pekeris`           isovelocity water over a lossless fluid half-space,
                          trapped-mode sum (JKPS §2.4.5)
========================  ====================================================

:func:`pekeris_modes` returns that waveguide's trapped modes themselves as a
:class:`~uacpy.core.results.Modes`, the textbook check of a mode solver's
eigenvalues and shapes.

Conventions are the engines': the travelling-wave phase ``exp(-i k R)``
(``phase_reference='travelling_wave'``), and a point source normalised to
unit pressure amplitude at 1 m, so ``Field.tl`` is transmission loss
re 1 m. A modal sum is ``p = (i pi / rho(z_s)) sum_m Psi_m(z_s) Psi_m(z)
H_0^(1)(k_rm r)`` (JKPS Eq. 5.13 times 4 pi for the 1 m normalisation),
conjugated to the travelling-wave form, with modes normalised to
``integral Psi_m^2 / rho dz = 1``.

A sample at zero distance from the source (free field, image), at range 0
(modal sums) or below the seabed of an ideal waveguide has no finite value
and is ``NaN``. So is every sample of an ideal waveguide at a mode's exact
cutoff frequency; see :func:`ideal_waveguide`.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import brentq

from uacpy.core.acoustics.boundaries import pekeris_root
from uacpy.core.acoustics.modal import (SAMPLES_PER_VERTICAL_WAVELENGTH,
                                        modal_field)
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._validate import (require_positive_finite_scalar,
                                  require_source_frequencies)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.results import Field, MediaTable, Modes, PhaseReference
from uacpy.core.results._superposition import _stack_fields

__all__ = ["free_field", "lloyd_mirror", "ideal_waveguide", "pekeris",
           "pekeris_modes"]


def __dir__():
    # The public names plus the module's dunders: the helpers imported at
    # module level stay out, as on the package facades.
    return sorted(set(__all__) | {n for n in globals() if n.startswith('__')})


# Evanescent modes kept by the ideal-waveguide sum: every mode whose
# exp(-|k_rm| r) at the nearest nonzero receiver range is above this.
_EVANESCENT_FLOOR = 1e-12
# Mode x range (or mode x depth) elements the ideal-waveguide sum evaluates
# at once: the sum keeps every mode it needs and adds them block by block,
# so each temporary stays near 64 MB of complex128 whatever the mode count
# (uacpy guidance).
_MODE_BLOCK_ELEMENTS = 2 ** 22


def _check_source(source, who):
    require_source_frequencies(source, who)
    if getattr(source, 'source_type', 'point') != 'point':
        raise ConfigurationError(
            f"{who}: the closed form is a point source; got "
            f"source_type={source.source_type!r}.")
    if source.beam_pattern is not None:
        raise ConfigurationError(
            f"{who}: the closed form is an omnidirectional source; this "
            f"Source carries a beam_pattern.")
    if not source.has_unit_weights:
        raise ConfigurationError(
            f"{who}: the closed form returns one unit-amplitude field per "
            f"source depth; superpose weights with Field.superpose.")


def _isovelocity_water(env, who):
    """Sound speed (m/s) and density (g/cm^3) of a range-independent
    isovelocity water column under a pressure-release surface, or raise."""
    if env.is_range_dependent:
        raise ConfigurationError(
            f"{who}: the closed form is range-independent; this "
            f"Environment varies with range.")
    c = np.asarray(env.ssp.sound_speed, dtype=float)
    if np.ptp(c) > 0.0:
        raise ConfigurationError(
            f"{who}: the closed form needs isovelocity water; the sound "
            f"speed spans {c.min():.6g}..{c.max():.6g} m/s.")
    surface = env.surface.nodes[0]
    if surface.acoustic_type != 'vacuum':
        raise ConfigurationError(
            f"{who}: the closed form has a pressure-release surface; got "
            f"surface acoustic_type={surface.acoustic_type!r}.")
    if env.absorption is not None:
        raise ConfigurationError(
            f"{who}: the closed form is lossless in the water; this "
            f"Environment carries volume absorption.")
    # ``is_range_dependent`` leaves altimetry out, so a rough surface is
    # refused here: the closed form's surface is the flat z = 0.
    if env.altimetry is not None and np.any(env.altimetry.heights != 0.0):
        raise ConfigurationError(
            f"{who}: the closed form has a flat surface at z = 0; this "
            f"Environment carries altimetry up to "
            f"{float(np.max(np.abs(env.altimetry.heights))):.3g} m.")
    # The closed forms' boundaries are smooth, so an interface roughness is
    # refused rather than left out of the answer.
    for where, roughness in (('surface', surface.roughness),
                             ('seabed', np.max(env.bottom.halfspace_roughness))):
        if roughness:
            raise ConfigurationError(
                f"{who}: the closed form has smooth boundaries; this "
                f"Environment carries a {where} roughness of "
                f"{float(roughness):.6g} m. Set it to 0.")
    return float(c.flat[0]), float(env.water_density)


def _assemble(pressure_of, source, receiver, *, backend, extra=None):
    """The field of each source depth — one Field over a leading
    ``source_depth`` axis for several, like an engine's run — from
    ``pressure_of(z_s, f)`` -> (n_depth, n_range)."""
    freqs = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    slabs = []
    for zs in np.atleast_1d(source.depths):
        planes = [pressure_of(float(zs), float(f)) for f in freqs]
        coords = {'depth': receiver.depths, 'range': receiver.ranges}
        if freqs.size == 1:
            data = planes[0]
        else:
            data = np.stack(planes, axis=-1)
            coords['frequency'] = freqs
        slabs.append(Field(
            data=data, coords=coords,
            model='analytic', backend=backend,
            source_depths=np.array([zs]), frequencies=freqs,
            phase_reference=PhaseReference.TRAVELLING_WAVE,
            source_level_dB=source.source_level_dB,
            metadata=dict(extra or {})))
    if len(slabs) == 1:
        return slabs[0]
    return _stack_fields(slabs, source.depths, coordinate_name='source_depth',
                         who=backend)


def _point_source(k, dz, r):
    """exp(-i k R) / R on the (depth, range) grid; NaN at R = 0."""
    big_r = np.hypot(dz[:, None], r[None, :])
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.exp(-1j * k * big_r) / big_r
    p[big_r == 0.0] = np.nan
    return p


def free_field(source, receiver, *, sound_speed=DEFAULT_SOUND_SPEED):
    """Point source in an unbounded homogeneous medium: spherical spreading.

    The loss is ``20 log10 R`` with ``R`` the distance to the source; NaN at
    ``R = 0``.

    Parameters
    ----------
    source : Source
        Point source(s) in the water, unit weights, no beam pattern; several
        depths give a leading ``source_depth`` axis.
    receiver : Receiver
        The depth x range grid (m).
    sound_speed : float, optional
        Sound speed of the medium (m/s), finite and positive. Default is 1500.0.

    Returns
    -------
    Field
        Complex pressure re a unit source at 1 m on ``(depth, range)``, with a
        trailing ``frequency`` axis for several frequencies;
        ``phase_reference='travelling_wave'``, ``model='analytic'``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``, ``value.not_positive``
        (``sound_speed``), ``source.no_frequencies``; without a code, a source that is not a point source, carries a ``beam_pattern`` or weights other than 1.

    See Also
    --------
    uacpy.analytic.lloyd_mirror : The same source under a pressure-release surface.
    uacpy.metrics.tl_rmse : The agreement of an engine's field with this one.

    Notes
    -----
    No field of this module is an engine run: it holds no ``location``,
    ``transect``, ``date`` or ``data_sources`` unless :meth:`uacpy.Field.replace`
    gives them.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import free_field
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[100.0, 1000.0])
    >>> free_field(source, receiver).dB.round(1)
    array([[40., 60.]])
    """
    _check_source(source, 'free_field')
    sound_speed = require_positive_finite_scalar(sound_speed, 'free_field',
                                                 'sound_speed', ' m/s')
    z = np.asarray(receiver.depths, dtype=float)
    r = np.asarray(receiver.ranges, dtype=float)
    return _assemble(
        lambda zs, f: _point_source(2 * np.pi * f / sound_speed, z - zs, r),
        source, receiver, backend='free_field',
        extra={'sound_speed': float(sound_speed)})


def lloyd_mirror(source, receiver, *, sound_speed=DEFAULT_SOUND_SPEED):
    """Point source below a pressure-release surface: the image solution.

    The source and its image at ``-z_s`` interfere into the Lloyd-mirror
    pattern of nulls; NaN at zero distance from either.

    Parameters
    ----------
    source : Source
        Point source(s) in the water, unit weights, no beam pattern; several
        depths give a leading ``source_depth`` axis.
    receiver : Receiver
        The depth x range grid (m).
    sound_speed : float, optional
        Sound speed of the medium (m/s), finite and positive. Default is 1500.0.

    Returns
    -------
    Field
        Complex pressure re a unit source at 1 m on ``(depth, range)``, with a
        trailing ``frequency`` axis for several frequencies;
        ``phase_reference='travelling_wave'``, ``model='analytic'``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``, ``value.not_positive``
        (``sound_speed``), ``source.no_frequencies``; without a code, a source that is not a point source, carries a ``beam_pattern`` or weights other than 1.

    See Also
    --------
    uacpy.analytic.free_field : The same source with no surface.
    uacpy.analytic.ideal_waveguide : A bottom added under the surface.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import lloyd_mirror
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[0.0, 50.0], ranges=[1000.0])
    >>> field = lloyd_mirror(source, receiver)
    >>> bool(abs(field.data[0, 0]) == 0.0), field.shape
    (True, (2, 1))
    """
    _check_source(source, 'lloyd_mirror')
    sound_speed = require_positive_finite_scalar(sound_speed, 'lloyd_mirror',
                                                 'sound_speed', ' m/s')
    z = np.asarray(receiver.depths, dtype=float)
    r = np.asarray(receiver.ranges, dtype=float)

    def pressure(zs, f):
        k = 2 * np.pi * f / sound_speed
        return _point_source(k, z - zs, r) - _point_source(k, z + zs, r)

    return _assemble(pressure, source, receiver, backend='lloyd_mirror',
                     extra={'sound_speed': float(sound_speed)})


def ideal_waveguide(env, source, receiver):
    """Isovelocity water between a pressure-release surface and a rigid or vacuum bottom.

    The modal sum of every propagating mode and the evanescent ones above
    ``1e-12`` at the nearest nonzero range: the full field there, not only
    its far field.

    Parameters
    ----------
    env : Environment
        Flat, isovelocity, lossless water; ``env.bottom`` is
        ``BoundaryProperties(acoustic_type='rigid')`` or ``'vacuum'``, no
        sediment layers; both boundaries smooth.
    source : Source
        Point source(s) in the water, unit weights, no beam pattern; several
        depths give a leading ``source_depth`` axis.
    receiver : Receiver
        The depth x range grid (m); depths below the bottom are NaN.

    Returns
    -------
    Field
        As :func:`free_field` returns it, NaN at range 0 and at a mode's exact
        cutoff; ``metadata`` holds ``'bottom'`` and ``'sound_speed'``.

    Raises
    ------
    ConfigurationError
        ``source.no_frequencies``. Without a code: an environment the closed form does not describe
        (range-dependent, not isovelocity, a surface other than vacuum, an absorption, altimetry, a non-zero roughness, a bottom other than rigid or vacuum, sediment layers), a
        source outside the water column, a source that is not a point source, carries a ``beam_pattern`` or weights other than 1.

    Warns
    -----
    ValidityWarning
        Frequencies on a mode's cutoff (``|k_r| r < 1`` out to the farthest
        receiver), named: the lossless guide resonates there.

    See Also
    --------
    uacpy.analytic.pekeris : The guide over a fluid half-space.
    uacpy.Kraken : The mode solver this checks.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import ideal_waveguide
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[25.0, 50.0], ranges=[500.0, 1000.0])
    >>> field = ideal_waveguide(env, source, receiver)
    >>> field.shape, field.metadata['bottom']
    ((2, 2), 'rigid')
    """
    who = 'ideal_waveguide'
    _check_source(source, who)
    c, rho = _isovelocity_water(env, who)
    kind = env.bottom.acoustic_type
    if kind not in ('rigid', 'vacuum'):
        raise ConfigurationError(
            f"{who}: needs a rigid or vacuum bottom; got acoustic_type="
            f"{kind!r}. A fluid half-space is pekeris().")
    # ``acoustic_type`` is the basement's; sediment layers above a rigid or
    # vacuum basement are a different waveguide.
    if env.bottom.is_layered:
        raise ConfigurationError(
            f"{who}: the closed form has the {kind} boundary at the "
            f"water's floor; this Environment has sediment layers above "
            f"it.")
    depth = float(env.depth)
    z = np.asarray(receiver.depths, dtype=float)
    r = np.asarray(receiver.ranges, dtype=float)
    offset = 0.5 if kind == 'rigid' else 0.0
    r_near = r[r > 0].min() if (r > 0).any() else np.inf

    def mode_counts(f):
        """``(n_prop, n)``: the propagating modes at ``f`` and the modes
        the sum keeps, propagating and evanescent."""
        k = 2 * np.pi * f / c
        n_prop = int(np.floor(k * depth / np.pi + offset))
        # Evanescent |k_r| ~ k_z beyond cutoff: keep k_z r_near <= -ln(floor).
        n_evan = (int(np.ceil(-np.log(_EVANESCENT_FLOOR) * depth
                              / (np.pi * r_near))) + 1
                  if np.isfinite(r_near) else 0)
        return n_prop, n_prop + n_evan

    def wavenumbers(f, modes):
        """``(k_z, k_r)`` of the mode numbers ``modes`` (1-based) at ``f``."""
        k = 2 * np.pi * f / c
        kz = (modes - offset) * np.pi / depth
        kr = np.sqrt((k ** 2 - kz ** 2).astype(complex))
        kr = np.where(kr.imag < 0, -kr, kr)             # decaying branch
        return kz, kr

    block = max(1, _MODE_BLOCK_ELEMENTS // max(r.size, z.size, 1))

    def pressure(zs, f):
        n = mode_counts(f)[1]
        amp = np.sqrt(2 * rho / depth)
        p = np.zeros((z.size, r.size), dtype=complex)
        for first in range(1, n + 1, block):
            kz, kr = wavenumbers(f, np.arange(first, min(first + block,
                                                         n + 1)))
            psi_z = amp * np.sin(np.outer(z, kz))
            psi_s = amp * np.sin(kz * zs)
            p += modal_field(kr, psi_s, psi_z, r, source_density=rho,
                             form='hankel')
        # modal_field's no-data marker at r <= 0, also when no mode is kept.
        p[:, r <= 0.0] = np.nan
        p[z > depth, :] = np.nan
        return p

    for zs in np.atleast_1d(source.depths):
        if not 0.0 < zs < depth:
            raise ConfigurationError(
                f"{who}: source depth {zs} m is not inside the water "
                f"(0, {depth}) m.")
    r_max = float(r.max()) if r.size else 0.0
    resonant = []
    for f in np.atleast_1d(np.asarray(source.frequencies, dtype=float)):
        n_prop, n = mode_counts(float(f))
        # The smallest |k_r| of the kept modes is the last propagating
        # mode's or the first evanescent one's.
        kr = wavenumbers(float(f), np.arange(max(n_prop, 1),
                                             min(n_prop + 1, n) + 1))[1]
        if r_max > 0.0 and kr.size and np.min(np.abs(kr)) * r_max < 1.0:
            resonant.append(float(f))
    if resonant:
        warnings.warn(
            f"{who}: {len(resonant)} frequency(ies) sit on a mode's "
            f"cutoff ({', '.join(f'{f:.9g}' for f in resonant[:8])}"
            f"{', ...' if len(resonant) > 8 else ''} Hz), where k_r * r < 1 "
            f"out to {r_max:g} m. The lossless guide resonates there: the "
            f"field is NaN at the exact cutoff and tens of dB too loud next "
            f"to it. Cutoffs fall at (m - 1/2) c / 2D (rigid) or m c / 2D "
            f"(pressure-release); move the frequencies off them.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return _assemble(pressure, source, receiver, backend='ideal_waveguide',
                     extra={'bottom': kind, 'sound_speed': c})


def _pekeris_kz(k, k1, depth, rho_w, rho_b):
    """Vertical wavenumbers of the trapped modes: roots of
    rho_w gamma sin(k_z D) + rho_b k_z cos(k_z D) = 0 on
    0 < k_z < sqrt(k^2 - k1^2), one per ((m - 1/2) pi / D, m pi / D)."""
    kz_max = np.sqrt(k ** 2 - k1 ** 2)

    def f(kz):
        gamma = np.sqrt(max(kz_max ** 2 - kz ** 2, 0.0))
        return rho_w * gamma * np.sin(kz * depth) + rho_b * kz * np.cos(kz * depth)

    roots = []
    m = 1
    while (m - 0.5) * np.pi / depth < kz_max:
        lo = (m - 0.5) * np.pi / depth
        hi = min(m * np.pi / depth, kz_max)
        roots.append(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
        m += 1
    return np.array(roots), kz_max


def _pekeris_waveguide(env, who):
    """``(c, rho_w, c_b, rho_b, D)`` of a Pekeris waveguide — isovelocity
    lossless water over a faster, lossless, unlayered fluid half-space —
    or raise."""
    c, rho_w = _isovelocity_water(env, who)
    bottom = env.bottom
    if (bottom.acoustic_type != 'half-space' or bottom.is_layered
            or bottom.is_elastic):
        raise ConfigurationError(
            f"{who}: needs a fluid half-space bottom; got acoustic_type="
            f"{bottom.acoustic_type!r}"
            + (", layered" if bottom.is_layered else "")
            + (", elastic" if bottom.is_elastic else "") + ".")
    c_b = float(np.atleast_1d(bottom.halfspace_sound_speed)[0])
    rho_b = float(np.atleast_1d(bottom.halfspace_density)[0])
    alpha = float(np.atleast_1d(bottom.halfspace_attenuation)[0])
    if alpha != 0.0:
        raise ConfigurationError(
            f"{who}: the closed form is the lossless Pekeris waveguide; "
            f"the half-space attenuation is {alpha}. Set it to 0.")
    if c_b <= c:
        raise ConfigurationError(
            f"{who}: a trapped mode needs the bottom faster than the "
            f"water; got {c_b} m/s under {c} m/s.")
    return c, rho_w, c_b, rho_b, float(env.depth)


def _pekeris_trapped_modes(f, c, rho_w, c_b, rho_b, depth, zz):
    """``(k_r, psi)`` of the trapped modes at ``f`` Hz: horizontal
    wavenumbers (rad/m) and shapes on depths ``zz``, ``(len(zz), n)``,
    normalised to ``∫ psi² / rho dz = 1`` over water and half-space. Water
    ``sin(k_z z)``, bottom ``sin(k_z D) exp(-gamma (z - D))``."""
    k = 2 * np.pi * f / c
    k1 = 2 * np.pi * f / c_b
    kz, kz_max = _pekeris_kz(k, k1, depth, rho_w, rho_b)
    gamma = np.real(pekeris_root(kz_max ** 2 - kz ** 2))
    norm = ((depth / 2 - np.sin(2 * kz * depth) / (4 * kz)) / rho_w
            + np.sin(kz * depth) ** 2 / (2 * gamma * rho_b))
    zz = np.asarray(zz, dtype=float)[:, None]
    water = np.sin(kz * zz)
    below = np.sin(kz * depth) * np.exp(-gamma * np.clip(zz - depth, 0, None))
    psi = np.where(zz <= depth, water, below) / np.sqrt(norm)
    return np.sqrt(k ** 2 - kz ** 2), psi


def pekeris(env, source, receiver):
    """Isovelocity water over a lossless fluid half-space: the Pekeris trapped-mode sum.

    The continuous spectrum is left out, so the field is accurate only where
    it is insignificant, from several water depths out (Jensen et al.,
    *Computational Ocean Acoustics*, §9.2.4).

    Parameters
    ----------
    env : Environment
        Flat, isovelocity, lossless water over a faster, lossless fluid
        half-space, both boundaries smooth.
    source : Source
        Point source(s) in the water, unit weights, no beam pattern; several
        depths give a leading ``source_depth`` axis.
    receiver : Receiver
        The depth x range grid (m); depths below the seabed take the bottom's
        evanescent form.

    Returns
    -------
    Field
        As :func:`free_field` returns it, NaN at range 0; ``metadata`` holds
        ``'sound_speed'``, ``'seabed_sound_speed'`` and ``'seabed_density'``.

    Raises
    ------
    ConfigurationError
        ``source.no_frequencies``. Without a code: an environment the closed form does not describe (range-dependent, not isovelocity, a surface other than vacuum, an absorption, altimetry, a non-zero roughness; a bottom other than a fluid half-space, layered or elastic, with an attenuation, or not faster than the water), a source outside the water
        column, a source that is not a point source, carries a ``beam_pattern`` or weights other than 1.

    See Also
    --------
    uacpy.analytic.pekeris_modes : The modes this sums.
    uacpy.Scooter : The wavenumber integration that includes the continuum.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import pekeris
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> source = uacpy.Source(depths=25.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[50.0, 150.0], ranges=[5000.0])
    >>> field = pekeris(env, source, receiver)
    >>> field.shape, field.metadata['seabed_sound_speed']
    ((2, 1), 1700.0)
    """
    who = 'pekeris'
    _check_source(source, who)
    c, rho_w, c_b, rho_b, depth = _pekeris_waveguide(env, who)
    z = np.asarray(receiver.depths, dtype=float)
    r = np.asarray(receiver.ranges, dtype=float)
    for zs in np.atleast_1d(source.depths):
        if not 0.0 < zs < depth:
            raise ConfigurationError(
                f"{who}: source depth {zs} m is not inside the water "
                f"(0, {depth}) m.")

    def pressure(zs, f):
        kr, psi = _pekeris_trapped_modes(f, c, rho_w, c_b, rho_b, depth,
                                         np.append(z, zs))
        return modal_field(kr, psi[-1], psi[:-1], r, source_density=rho_w,
                           form='hankel')

    return _assemble(pressure, source, receiver, backend='pekeris',
                     extra={'sound_speed': c, 'seabed_sound_speed': c_b,
                            'seabed_density': rho_b})


def pekeris_modes(env, frequency, *, depths=None):
    """Return the trapped modes of a Pekeris waveguide as a Modes set.

    The eigenvalues :func:`pekeris` sums and their shapes, normalised as
    Kraken's (``∫ psi² / rho dz = 1`` over water and half-space), so a
    solver's set compares with it entry for entry.

    Parameters
    ----------
    env : Environment
        Flat, isovelocity, lossless water over a faster, lossless fluid
        half-space, both boundaries smooth.
    frequency : float
        Frequency (Hz), positive and finite.
    depths : array_like, optional
        Depths (m) to tabulate the shapes at; below the seabed, the evanescent
        form. Default is None: 0 to the seabed, ``SAMPLES_PER_VERTICAL_WAVELENGTH``
        (8) samples per vertical wavelength of the highest mode.

    Returns
    -------
    Modes
        Real ``k`` (rad/m), ``phi`` on ``depths``, ``media`` with both
        densities, the seabed depth and speed (so every mode is ``trapped``);
        ``model='analytic'``, ``backend='pekeris'``.

    Raises
    ------
    ConfigurationError
        Without a code: a frequency not positive and finite, or below the first
        mode's cutoff; an environment the closed form does not describe (range-dependent, not isovelocity, a surface other than vacuum, an absorption, altimetry, a non-zero roughness; a bottom other than a fluid half-space, layered or elastic, with an attenuation, or not faster than the water).

    See Also
    --------
    uacpy.Modes.modal_pressure_field : The far-field sum of these modes.
    uacpy.Kraken : The mode solver whose sets this checks.

    Notes
    -----
    A modal sum reads a shape linearly between tabulated depths: tabulate at the
    source and receiver depths to evaluate a field.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> modes.n_modes, bool(modes.trapped.all())
    (6, True)
    """
    who = 'pekeris_modes'
    c, rho_w, c_b, rho_b, depth = _pekeris_waveguide(env, who)
    f = float(frequency)
    if not (np.isfinite(f) and f > 0.0):
        raise ConfigurationError(
            f"{who}: frequency must be a positive finite number of Hz; got "
            f"{frequency!r}.")
    if depths is None:
        k = 2 * np.pi * f / c
        k1 = 2 * np.pi * f / c_b
        kz_max = np.sqrt(k ** 2 - k1 ** 2)
        n = int(np.ceil(SAMPLES_PER_VERTICAL_WAVELENGTH * depth * kz_max
                        / (2 * np.pi))) + 1
        depths = np.linspace(0.0, depth, max(n, 2))
    zz = np.atleast_1d(np.asarray(depths, dtype=float))
    kr, psi = _pekeris_trapped_modes(f, c, rho_w, c_b, rho_b, depth, zz)
    if kr.size == 0:
        raise ConfigurationError(
            f"{who}: no mode is trapped at {f:g} Hz (the first cuts off at "
            f"{c_b * c / (4 * depth * np.sqrt(c_b ** 2 - c ** 2)):.6g} Hz, "
            f"JKPS Eq. 2.191).",
            remediation="Raise the frequency above the first cutoff.")
    media = MediaTable(water_density=rho_w, tops=(0.0,), densities=(rho_w,),
                       bottom_depth=depth, halfspace_density=rho_b,
                       halfspace_sound_speed=c_b, halfspace_attenuation=0.0)
    return Modes(k=kr.astype(complex), phi=psi, depths=zz, media=media,
                 model='analytic', backend='pekeris', frequencies=f,
                 metadata={'sound_speed': c})
