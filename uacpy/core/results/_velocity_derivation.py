"""The particle velocity of a complex pressure :class:`Field`, by Euler's
equation on its grid: what :meth:`Field.particle_velocity` returns.

``v = (i / (ωρ)) ∇p`` in uacpy's ``exp(+iωt)`` convention (Fahy, *Sound
Intensity*, §4.4), ``v_r`` positive away from the source and ``v_z``
positive down. The gradient is the stencil rule of
:mod:`uacpy.core.acoustics.velocity`, which this module feeds with what a
Field does not carry: the medium of every cell and its density, read off the
environment at the cell's own range. A difference never spans two media,
since ``∂p/∂z`` jumps with ``ρ`` across a fluid–fluid interface while ``p``
and the normal velocity do not (Jensen et al., *Computational Ocean
Acoustics*, §5.12.2, eq. 5.290).

Every warning holds the velocity to one accuracy target, a worst-case error
of :data:`TARGET_DB` (0.5 dB) against the local velocity scale: the
magnitude of the velocity vector, about ``|p|/(ρc)`` (``|∇p|/(ωρ)``, which
is not zero where ``p`` is). Each bound takes the field's curvature at most
``k²|p|`` and states its error on a component relative to ``k|p|``, that
scale times ``ωρ``, so every check holds the same measure; a component much
weaker than the vector (``v_z`` in near-horizontal propagation) has a larger
error relative to its own size, which no check reports. The checks
(:class:`_Checks`) read the
per-cell stencil record the array-level function returns, at the output
cells, one group of slices at a time: the formula's own error at the
spacing used (:func:`_formula_error`), and what the run record the field
carries says limits its derivative beyond the stencil
(:class:`_EngineChecks`: the engine's interpolation cell, the stencils read
off the positions an engine resampled in a way no bound covers, the error of
the positions it labels, the precision of the delays it synthesised the
field from), each evaluated on the stencil the cell used.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from uacpy.core._validate import rounded_down, rounded_up
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics.velocity import (
    _CENTRAL, _NO_FORMULA, _ONE_SIDED, _TWO_POINT, _particle_velocity,
)
from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.receiver import Receiver
from uacpy.core._grid import axis_match_tolerance
from uacpy.core.results.vector import VectorField
from uacpy.core.run_settings import _ON_SAMPLE, RunSettings

#: The accuracy target of every warning of the derivation: a worst-case
#: error of 0.5 dB either way against the local velocity scale
#: (:func:`_decibels`).
TARGET_DB = 0.5


def _require_environment(env, who: str) -> None:
    """Refuse an ``env`` that is not an :class:`Environment`
    (``velocity.not_an_environment``): the density and the media of a
    velocity or of an energy density come from it."""
    if not isinstance(env, Environment):
        raise ConfigurationError(
            f"{who}: env must be the Environment the field was computed in; "
            f"got {type(env).__name__}. The density and the media come from "
            f"it: a result carries no Environment.",
            remediation="Pass the environment the engine ran on, "
                        "model.projected_environment(env, source, receiver, "
                        "run_mode, ...) where the run collapsed anything.",
            code='velocity.not_an_environment', parameter='env')


def derive(field, env, *, receiver=None, who: str) -> VectorField:
    """The particle velocity of ``field`` in ``env``, on its grid or on
    ``receiver``'s cells of it: :meth:`Field.particle_velocity`, whose
    refusals name ``who``."""
    frequency = _refuse_unusable(field, who)
    _require_environment(env, who)
    if receiver is not None and not isinstance(receiver, Receiver):
        raise ConfigurationError(
            f"{who}: receiver must be a Receiver whose depths and ranges are "
            f"on the field's grid, or None for every cell; got "
            f"{type(receiver).__name__}.",
            remediation="Pass the Receiver of the sensors the stencil grid "
                        "was laid around.",
            code='velocity.not_a_receiver', parameter='receiver')
    depths = field.coords['depth']
    ranges = field.coords['range']
    rows, cols, off_grid = _receiver_cells(depths, ranges, receiver)
    media = _media_on_grid(env, depths, ranges)
    _refuse_elastic_cells(field, media, depths, ranges, rows, cols, who)
    if off_grid:
        raise ConfigurationError(
            f"{who}: {'; '.join(off_grid)}. The velocity is derived where the "
            f"field was computed, and these positions are not on its grid.",
            remediation="Run the model on receiver.with_gradient_stencil("
                        "depth_spacing=..., range_spacing=...) of these "
                        "sensors and derive with the same receiver, or pass "
                        "receiver=None for every cell of the grid.",
            code='velocity.receiver_off_grid', parameter='receiver')

    f_max = float(np.max(frequency))
    frequencies = np.atleast_1d(np.asarray(frequency, dtype=float))
    density, speed = _cell_media(env, media, depths, ranges, rows, cols)
    checks = _Checks(_Derivative(
        depths=depths, ranges=ranges, rows=rows, cols=cols,
        wavenumber=2.0 * np.pi * f_max / speed,
        void=media.void[np.ix_(rows, cols)], f_max=f_max, env=env,
        run_settings=field.run_settings, who=who, frequencies=frequencies,
        limits=_engine_limits(field, env, depths, ranges, frequencies,
                              who)))
    v_r, v_z = _differentiate(field, frequency, media, depths, ranges,
                              checks, who)
    checks.warn()
    return _vector(field, v_r, v_z, rows, cols, (density, speed))


# ── refusals ────────────────────────────────────────────────────────────────

def _refuse_unusable(field, who: str):
    """Refuse a Field the gradient of a complex pressure cannot be taken on,
    the specific refusal ahead of the generic one; return its frequency
    (Hz), the one it states (``Field._stated_frequency``): the
    ``frequency`` axis, else the one frequency it holds."""
    if 'time' in field.coords or 'time' in field.pinned:
        held = ("a 'time' axis" if 'time' in field.coords else
                f"sliced at time {field.pinned['time']:g} s")
        raise ConfigurationError(
            f"{who}: this Field is a time-domain trace ({held}); the "
            f"velocity is derived from the transfer function H(f), bin by "
            f"bin, v = (i/(ωρ))·∇p.",
            remediation="Derive it on the RunMode.BROADBAND H(f) the trace "
                        "was synthesised from, then synthesise the "
                        "vector-sensor traces from the result: "
                        "H.particle_velocity(env).synthesize_time_series("
                        "source_waveform=w, sample_rate=fs).",
            code='velocity.time_domain', parameter='coords')
    if field.kind == 'received_spectrum':
        raise ConfigurationError(
            f"{who}: this Field is a received spectrum (the transform of a "
            f"received pressure trace: source spectrum × channel transfer "
            f"function), not the pressure of a unit source.",
            remediation="Derive the velocity on the transfer function H(f) "
                        "of the run (RunMode.BROADBAND); the velocity a "
                        "source sends is then synthesize_time_series("
                        "source_waveform=w, sample_rate=fs) of the result.",
            code='velocity.received_spectrum', parameter='kind')
    if field.kind != 'pressure':
        raise ConfigurationError(
            f"{who}: this Field is kind={field.kind!r}; Euler's equation "
            f"takes the gradient of a complex pressure.",
            remediation="Call it on the complex pressure Field the model "
                        "returned.",
            code='velocity.no_phase', parameter='kind')
    if not field.is_complex or field.unit == 'dB':
        held = ("a level in dB" if field.unit == 'dB' else
                f"real values in {field.unit}")
        raise ConfigurationError(
            f"{who}: this Field holds {held}, with no phase; the gradient "
            f"of a pressure needs its phase (a TL or level map has none).",
            remediation="Run the model in RunMode.COHERENT_TL or "
                        "RunMode.BROADBAND and derive on the complex "
                        "pressure it returns, before .to_dB().",
            code='velocity.no_phase', parameter='data')
    if field.resampled is not None:
        raise ConfigurationError(
            f"{who}: this Field was resampled by uacpy (Field.resample_to, "
            f"method={field.resampled!r}), so its samples are uacpy's "
            f"interpolant of the run's, and the gradient of that interpolant "
            f"is not the field's: no check bounds its error.",
            remediation="Derive on the run's own grid, before resample_to: "
                        "vf = field.particle_velocity(env, receiver=...). "
                        "For the velocity on another grid, resample the "
                        "vector's parts, vf.radial.resample_to(depths=..., "
                        "ranges=...) and likewise vf.vertical and "
                        "vf.pressure, or run the model on that grid.",
            code='velocity.resampled_field', parameter='resampled')
    if 'depth' not in field.coords and 'receiver_depth' in field.aux_coords:
        raise ConfigurationError(
            f"{who}: this Field pairs each range with its own depth "
            f"(aux_coords['receiver_depth'], an irregular receiver line), "
            f"so it has no depth axis to differentiate along.",
            remediation="Run on a rectilinear depth × range grid of "
                        "sensors.with_gradient_stencil(depth_spacing=h, "
                        "range_spacing=h), h about λ/50, and derive with "
                        "receiver=sensors.",
            code='velocity.paired_grid', parameter='coords')
    short = {axis: (field.coords[axis].size if axis in field.coords else 0)
             for axis in ('depth', 'range')}
    if min(short.values()) < 2:
        held = ', '.join(f"{n} along {axis}" if axis in field.coords
                         else f"no {axis} axis" for axis, n in short.items())
        raise ConfigurationError(
            f"{who}: the gradient needs at least 2 samples along depth and "
            f"along range; this Field has {held} (axes "
            f"{list(field.coords)}).",
            remediation="Run the model on sensors.with_gradient_stencil("
                        "depth_spacing=h, range_spacing=h), h about λ/50 at "
                        "the highest frequency and the slowest sound speed, "
                        "and derive with receiver=sensors.",
            code='velocity.axis_too_short', parameter='coords')
    for axis in ('depth', 'range'):
        labels = field.coords[axis]
        if np.any(np.diff(labels) <= 0.0):
            shown = ', '.join(f"{x:g}" for x in labels[:6])
            raise ConfigurationError(
                f"{who}: this Field's {axis} axis does not increase "
                f"([{shown}{', ...' if labels.size > 6 else ''}] m); the "
                f"gradient reads the samples of each axis in increasing "
                f"order.",
                remediation=f"Put it in increasing order first, "
                            f"field.reindex({axis}=np.sort("
                            f"field.coords['{axis}'])), once any repeated "
                            f"label is dropped.",
                code='axis.not_increasing', parameter='coords')
    frequency = field._stated_frequency()
    if frequency is None:
        listed = (0 if field.frequencies is None
                  else int(np.size(field.frequencies)))
        raise ConfigurationError(
            f"{who}: ω = 2πf turns the gradient into a velocity, and this "
            f"Field has no frequency axis, no pinned frequency and "
            f"{listed} frequencies in its identity, not one.",
            remediation="Build the field with frequencies=[f], or slice one "
                        "frequency of a band with at(frequency=f).",
            code='velocity.no_frequency', parameter='frequencies')
    return frequency


def _receiver_cells(depths, ranges, receiver):
    """The output cells: the indices of ``receiver``'s depths and ranges on
    the axes (each nearest sample, once, in axis order) and a description
    of every position farther from its nearest sample than
    :func:`axis_match_tolerance`; every cell for ``receiver=None``."""
    if receiver is None:
        return np.arange(depths.size), np.arange(ranges.size), []
    off_grid, cells = [], []
    for name, axis, wanted in (('depth', depths, receiver.depths),
                               ('range', ranges, receiver.ranges)):
        wanted = np.asarray(wanted, dtype=float)
        nearest = np.abs(wanted[:, None] - axis[None, :]).argmin(axis=1)
        far = (np.abs(axis[nearest] - wanted)
               > axis_match_tolerance(axis, wanted))
        if np.any(far):
            shown = ', '.join(f"{w:g} m (nearest {axis[i]:g} m)"
                              for w, i in zip(wanted[far][:4],
                                              nearest[far][:4]))
            more = ', ...' if np.count_nonzero(far) > 4 else ''
            off_grid.append(f"receiver {name}s {shown}{more} are not "
                            f"{name} samples of the field")
        cells.append(np.unique(nearest))
    return cells[0], cells[1], off_grid


def _refuse_elastic_cells(field, media, depths, ranges, rows, cols, who):
    """Refuse output cells that hold a pressure in an elastic medium: the
    motion of a solid is not the gradient of its pressure. A cell with no
    finite value in any slice holds no data and is left out."""
    data = np.moveaxis(field.data, [list(field.coords).index(a)
                                    for a in ('depth', 'range')], [-2, -1])
    held = np.any(np.isfinite(data), axis=tuple(range(data.ndim - 2)))
    out = np.zeros(held.shape, dtype=bool)
    out[np.ix_(rows, cols)] = True
    elastic = (media.shear > 0.0) & held & out
    if not np.any(elastic):
        return
    top = float(depths[np.any(elastic, axis=1)].min())
    above = depths[depths < top]
    window = (f"field.window(depth=({depths[0]:g}, {above.max():g})), "
              if above.size else "")
    raise ConfigurationError(
        f"{who}: {np.count_nonzero(elastic)} cell(s) holding a pressure lie "
        f"in an elastic medium (shear speed up to "
        f"{float(media.shear[elastic].max()):g} m/s), from {top:g} m down "
        f"at ranges {float(ranges[np.any(elastic, axis=0)].min()):g}–"
        f"{float(ranges[np.any(elastic, axis=0)].max()):g} m. Euler's "
        f"equation gives the velocity of a fluid; a solid's motion is not "
        f"the gradient of its pressure.",
        remediation=f"Keep the fluid part: {window}or the cells above the "
                    f"seafloor, field.mask_below_seafloor(env.bathymetry), "
                    f"when the elastic medium starts there, or "
                    f"receiver= the sensors in the fluid.",
        code='velocity.elastic_medium', parameter='env')


# ── media and density ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Media:
    """Per cell of a ``(depth, range)`` grid: the medium ``label`` (0 the
    water, one per seabed layer and half-space of each column, a negative
    label of its own for each cell in no medium), its ``density`` (g/cm³),
    ``speed`` (m/s; NaN in the water, whose speed the profile gives, and in
    no medium), ``shear`` speed (m/s), and ``void``: a cell in no medium,
    which holds no field — above the sea surface, or in a basement with no
    geoacoustics (vacuum, rigid, a reflection table)."""

    label: np.ndarray
    density: np.ndarray
    speed: np.ndarray
    shear: np.ndarray
    void: np.ndarray


def _media_on_grid(env, depths, ranges) -> _Media:
    """The medium of every cell of ``depths`` × ``ranges`` in ``env``.

    At each range the seafloor is ``env.bathymetry`` there and the seabed
    the column ``env.bottom`` holds nearest to it (where the decks switch),
    its layers stacked down from the seafloor over its half-space. A cell on
    an interface belongs to the upper medium, the water at the seafloor (the
    convention of :func:`~uacpy.core.acoustics.modal.medium_density_at`).
    A cell above the sea surface at its range, ``depth < −η(r)`` with ``η``
    the height of ``env.altimetry`` (positive up; 0 on a flat surface), is in
    no medium, so no difference crosses the pressure-release surface; one
    on it is water. A cell in no medium carries a label no other cell has:
    alone in it, it takes no difference (NaN) and no other cell's difference
    reads it, whatever the pressure array holds there."""
    columns = env.bottom.columns
    first = np.cumsum([0] + [len(c.layers) + 1 for c in columns])
    tables = [_column_table(column, 1 + int(start), env.water_density)
              for column, start in zip(columns, first)]
    seafloor = np.broadcast_to(np.asarray(
        env.bathymetry.eval(range=ranges), dtype=float), ranges.shape)
    shape = (depths.size, ranges.size)
    out = {name: np.empty(shape, dtype=table.dtype)
           for name, table in tables[0].items()}
    for j, r in enumerate(ranges):
        column = env.bottom.column_index_at(range=float(r))
        bounds = [seafloor[j]] + [bottom for _, bottom
                                  in columns[column].layer_depths(seafloor[j])]
        # 0 at or above the seafloor, i within layer i (1-based) down to its
        # bottom, the half-space below the last.
        medium = np.searchsorted(np.asarray(bounds), depths, side='left')
        for name, table in tables[column].items():
            out[name][:, j] = table[medium]
    surface = (np.zeros(ranges.shape) if env.altimetry is None else
               -np.broadcast_to(np.asarray(env.altimetry.eval(range=ranges),
                                           dtype=float), ranges.shape))
    void = out['void']
    void |= depths[:, None] < surface[None, :]
    out['label'][void] = -1 - np.arange(np.count_nonzero(void))
    out['speed'][void] = np.nan
    return _Media(**out)


def _column_table(column, first_label: int, water_density: float):
    """One entry per medium of a seabed column, the water first, then its
    layers, then its half-space: the arrays :class:`_Media` reads per
    cell, its seabed media labelled from ``first_label`` on."""
    halfspace = column.halfspace
    geoacoustic = halfspace.acoustic_type == 'half-space'
    n = len(column.layers)
    return {
        'label': np.array([0] + list(range(first_label,
                                           first_label + n + 1))),
        'density': np.array([water_density]
                            + [layer.density for layer in column.layers]
                            + [halfspace.density], dtype=float),
        'speed': np.array([np.nan]
                          + [layer.sound_speed for layer in column.layers]
                          + [halfspace.sound_speed if geoacoustic
                             else np.nan], dtype=float),
        'shear': np.array([0.0]
                          + [layer.shear_speed for layer in column.layers]
                          + [halfspace.shear_speed if geoacoustic else 0.0],
                          dtype=float),
        'void': np.array([False] * (n + 1) + [not geoacoustic]),
    }


def _cell_media(env, media, depths, ranges, rows, cols
                ) -> Tuple[np.ndarray, np.ndarray]:
    """``(density, sound speed)`` of the output cells ``rows`` × ``cols``
    of the ``depths`` × ``ranges`` grid whose media are ``media``
    (:func:`_media_on_grid`), each of shape ``(len(rows), len(cols))``: the
    density in g/cm³ (the water's, or the seabed layer's) and the speed in
    m/s (:func:`_sound_speed`). A cell in no medium (:class:`_Media`'s
    ``void``) is NaN in both. The record a derived velocity carries, and
    the speed its wavenumber checks read."""
    cells = np.ix_(rows, cols)
    density = np.where(media.void[cells], np.nan, media.density[cells])
    return density, _sound_speed(env, media, depths, ranges, rows, cols)


def _sound_speed(env, media, depths, ranges, rows, cols) -> np.ndarray:
    """The sound speed (m/s) at the output cells: the profile's at the
    cell's depth and range in the water, the medium's below. Depths are held
    inside the profile, whose end values a deeper cell would read."""
    speed = media.speed[np.ix_(rows, cols)].copy()
    profile = env.ssp.depths
    for jj, j in enumerate(cols):
        water = media.label[rows, j] == 0
        if np.any(water):
            held = np.clip(depths[rows][water], profile[0], profile[-1])
            speed[water, jj] = env.ssp.sound_speed_at(held,
                                                      range=float(ranges[j]))
    return speed


# ── the gradient ────────────────────────────────────────────────────────────

def _differentiate(field, frequency, media, depths, ranges, checks, who):
    """``(v_r, v_z)``: the velocity on the whole grid, in the field's axis
    order; each group of slices differentiated together hands its stencil
    record and the frequency bins it holds to ``checks``
    (:meth:`_Checks.add`), which keeps only what it reads at the output
    cells.

    The data is arranged ``(frequency, other leading axes..., depth,
    range)`` for the array function and put back after it. A delay
    :meth:`Field.remove_delay` recorded is put back first, as every
    synthesis does: the derivative of a per-range advance would otherwise
    enter ``∂/∂r``; the velocity is then advanced by the same delay, so it
    carries the record of the pressure it was taken from. Slices that are
    finite on the same samples are differentiated together, each group
    around its own missing samples: one call of the array function, on a
    view of the data, when every slice is finite on the same ones."""
    axes = list(field.coords)
    lead = [a for a in axes if a not in ('depth', 'range')]
    if 'frequency' in lead:
        lead.remove('frequency')
        lead.insert(0, 'frequency')
    order = [axes.index(a) for a in lead + ['depth', 'range']]
    pressure = np.transpose(field.data, order)
    shape = pressure.shape
    delay = _removed_delay(field, ranges)
    if delay is not None:
        pressure = _advance(pressure, frequency, -delay)
    stencil = dict(depths=depths, ranges=ranges, density=media.density,
                   medium=media.label, who=who)
    groups = _slices_finite_alike(pressure)
    n_bins = 1 if np.ndim(frequency) == 0 else frequency.size
    # The frequency axis leads, so the flattened slices run through the
    # other leading axes at each frequency in turn.
    per_bin = int(np.prod(shape[:-2], dtype=int)) // n_bins
    if len(groups) == 1:
        hertz = (frequency if np.ndim(frequency) == 0 else
                 frequency.reshape((-1,) + (1,) * (len(shape) - 1)))
        v_r, v_z, record = _particle_velocity(pressure, frequency=hertz,
                                              **stencil)
        checks.add(record, groups[0][1], np.arange(n_bins))
    else:
        flat = pressure.reshape((-1,) + shape[-2:])
        hertz = (frequency if np.ndim(frequency) == 0 else
                 np.repeat(frequency, per_bin).reshape(-1, 1, 1))
        v_r = np.empty(flat.shape, dtype=np.complex128)
        v_z = np.empty(flat.shape, dtype=np.complex128)
        for indices, finite in groups:
            v_r[indices], v_z[indices], record = _particle_velocity(
                flat[indices],
                frequency=hertz if np.ndim(hertz) == 0 else hertz[indices],
                **stencil)
            checks.add(record, finite, np.unique(indices // per_bin))
            del record
        v_r, v_z = v_r.reshape(shape), v_z.reshape(shape)
    if delay is not None:
        v_r = _advance(v_r, frequency, delay)
        v_z = _advance(v_z, frequency, delay)
    back = np.argsort(order)
    return np.transpose(v_r, back), np.transpose(v_z, back)


def _removed_delay(field, ranges) -> Optional[np.ndarray]:
    """The delay (s) :attr:`Field.removed_delay` records, ``τ0 + r/c`` per
    range, or ``None`` without a record."""
    record = field.removed_delay
    if record is None:
        return None
    delay = np.full(ranges.shape, float(record['delay']))
    if record['sound_speed'] is not None:
        delay = delay + ranges / record['sound_speed']
    return delay


def _advance(data, frequency, delay):
    """``data``, arranged ``(frequency, ..., depth, range)``, times
    ``exp(+2πi·f·τ(r))``: advanced by ``delay`` per range (a negative one
    puts it back), the factor :meth:`Field.remove_delay` applies."""
    from uacpy.acoustic_signal.channel import remove_delay
    return remove_delay(data, frequency, delay, axis=0)


def _slices_finite_alike(pressure) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The slices of ``pressure`` (``(..., depth, range)``) grouped by the
    samples they are finite on, as ``(indices, finite)`` pairs, the indices
    into the slices flattened, so a sample missing from one slice (a
    no-mode bin, a NaN at one source's own position) leaves the other
    slices' stencils as they are."""
    finite = np.isfinite(pressure).reshape((-1,) + pressure.shape[-2:])
    if np.all(finite == finite[:1]):
        return [(np.arange(finite.shape[0]), finite[0])]
    keys = np.packbits(finite.reshape(finite.shape[0], -1), axis=1)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = np.ravel(group)
    out = []
    for g in range(int(group.max()) + 1):
        indices = np.flatnonzero(group == g)
        out.append((indices, finite[indices[0]]))
    return out


# ── what the engine's record says limits the derivative ────────────────────

def _engine_limits(field, env, depths, ranges, frequencies, who):
    """What the run record ``field`` carries says limits a derivative of it
    beyond the stencil (``EngineSettings._derivative_limits``: the
    engine's interpolation cells, the error of the positions it labels, the
    precision of the delays it synthesised the field from), on the field's
    whole grid at its ``frequencies``; ``None`` for a field with no record,
    a record with no engine part, or an engine whose field is its own value
    at every position it labels.

    The record reads the call's ``env`` (the media an engine meshed) and the
    field's own axes. A field cut in
    range reads the limits of the run it was cut from: a record that holds
    the run's whole receiver range axis reads its position errors off it
    and reports them at the ranges the field holds.

    A record that does not describe the field — another environment's media,
    a frequency no launch of the run solved — refuses; the refusal is said
    again in the caller's terms, with its code and the remedy a caller of
    ``who`` has."""
    settings = field.run_settings
    engine = None if settings is None else settings.engine
    if engine is None:
        return None
    try:
        return engine._derivative_limits(env, depths, ranges, frequencies)
    except ConfigurationError as error:
        code = getattr(error, 'code', None)
        if code == 'velocity.environment_mismatch':
            raise ConfigurationError(
                f"{who}: env is not the environment this field's run used, "
                f"according to the run record the field carries: "
                f"{error.message.rstrip('.')}.",
                remediation="Pass the environment the engine ran on: "
                            "model.projected_environment(env, source, "
                            "receiver, run_mode, ...) with the "
                            "call the run was given.",
                code='velocity.environment_mismatch',
                parameter='env') from error
        if code == 'velocity.frequency_mismatch':
            shown = ', '.join(f"{f:g}" for f in frequencies[:6])
            raise ConfigurationError(
                f"{who}: this field's frequencies ({shown}"
                f"{', ...' if frequencies.size > 6 else ''} Hz) are not "
                f"the ones its run solved, according to the run record the "
                f"field carries: {error.message.rstrip('.')}.",
                remediation="Derive on the field the run returned, or on a "
                            "selection of it (at(frequency=f), window(...)); "
                            "a field remade at other frequencies no longer "
                            "matches its record: replace(run_settings=None) "
                            "drops the record, and the engine checks with "
                            "it.",
                code='velocity.frequency_mismatch',
                parameter='frequencies') from error
        raise


# ── accuracy checks ─────────────────────────────────────────────────────────

#: The largest error :data:`TARGET_DB` allows either way, relative to the
#: local velocity scale (:func:`_decibels`): the deficit ``−20·log10(1 − e)``
#: reaches it first,
#: at ``e`` ≈ 0.0559. A centred difference's chord-slope error, up to
#: ``k·H/2``, meets it at ``H`` ≤ λ/56; a one-sided one's, up to ``k·H``,
#: at ``H`` ≤ λ/112.
_TARGET_ERROR = 1.0 - 10.0 ** (-TARGET_DB / 20.0)


@dataclass(frozen=True)
class _Derivative:
    """What the accuracy checks read besides the stencil records: the
    ``depths`` × ``ranges`` grid, its output cells (``rows`` × ``cols``),
    the wavenumber ``ω/c`` at them for the highest frequency ``f_max``,
    those in no medium (``void``), the environment ``env``, the field's
    ``run_settings``, the call ``who``, the field's ``frequencies`` (Hz,
    1-D, one per bin) and ``limits``, what the engine record says limits
    the derivative beyond the stencil (:func:`_engine_limits`; ``None``
    when nothing does)."""

    depths: np.ndarray
    ranges: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    wavenumber: np.ndarray
    void: np.ndarray
    f_max: float
    env: Environment
    run_settings: Optional[RunSettings]
    who: str
    frequencies: np.ndarray
    limits: Optional[object] = None

    def on_output(self, values) -> np.ndarray:
        """``values``, per cell of the grid (any trailing axes after the
        two), at the output cells; the array itself when they are every
        cell."""
        if (self.rows.size, self.cols.size) == values.shape[:2]:
            return values
        return values[np.ix_(self.rows, self.cols)]


class _Checks:
    """The accuracy checks of one derivation. Each group of slices adds
    what its stencil record shows at the output cells (:meth:`add`), so no
    group's record outlives its group, and :meth:`warn` says each finding
    once per call: the stencil spacing (check 1), what the engine's record
    says limits the derivative (:class:`_EngineChecks`: its interpolation
    cell, the error of the positions it labels, the precision of the
    delays it synthesised the field from), the two-point cells and the
    cells left with no velocity. The first group's formulas and offsets at
    the output cells are kept, so a later group's spacing error is
    evaluated only where its stencil differs."""

    def __init__(self, derivative: _Derivative):
        self.d = derivative
        self._engine = (None if derivative.limits is None
                        else _EngineChecks(derivative))
        shape = (derivative.rows.size, derivative.cols.size)
        self._coarse = np.zeros(shape, dtype=bool)
        self._worst = 0.0
        self._coarse_step: Dict[str, float] = {}
        self._two_point = {axis: np.zeros(shape, dtype=bool)
                           for axis in ('depth', 'range')}
        self._two_point_error = 0.0
        self._two_point_step = 0.0
        self._alone = {axis: np.zeros(shape, dtype=bool)
                       for axis in ('depth', 'range')}
        self._first: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def add(self, record, finite, bins) -> None:
        """Take in one group's stencil record (``{'range': ..., 'depth':
        ...}`` over the grid), the samples its slices are finite on and the
        indices of the frequency bins its slices hold."""
        d = self.d
        held = d.on_output(finite) & ~d.void
        for axis in ('depth', 'range'):
            formula = d.on_output(record[axis]['formula'])
            offsets = d.on_output(record[axis]['offsets'])
            weights = d.on_output(record[axis]['weights'])
            if self._engine is not None:
                self._engine.add(axis, formula, weights, offsets, bins)
            if axis not in self._first:
                self._first[axis] = (formula.copy(), offsets.copy())
                self._add_spacing(axis, formula, weights, offsets,
                                  d.wavenumber)
            else:
                first_formula, first_offsets = self._first[axis]
                differs = ((formula != first_formula)
                           | np.any(offsets != first_offsets, axis=-1))
                if np.any(differs):
                    self._add_spacing(axis, formula[differs],
                                      weights[differs], offsets[differs],
                                      d.wavenumber[differs], differs)
            two = formula == _TWO_POINT
            if np.any(two):
                self._two_point[axis] |= two
                h = _steps(offsets, formula)[two]
                self._two_point_error = max(self._two_point_error, float(
                    np.max(d.wavenumber[two] * h / 2.0)))
                self._two_point_step = max(self._two_point_step,
                                           float(np.max(h)))
            self._alone[axis] |= (formula == _NO_FORMULA) & held

    def _add_spacing(self, axis, formula, weights, offsets, wavenumber,
                     cells=None) -> None:
        """Check 1: the second-order formulas' own error at the spacing
        used, at the highest frequency and the cell's speed, on the output
        cells or on those ``cells`` (a mask of them) the arrays hold."""
        error = _formula_error(weights, offsets, formula, wavenumber)
        over = (((formula == _CENTRAL) | (formula == _ONE_SIDED))
                & (_decibels(np.nan_to_num(error)) > TARGET_DB))
        if np.any(over):
            if cells is None:
                self._coarse |= over
            else:
                self._coarse[cells] |= over
            self._worst = max(self._worst, float(np.max(error[over])))
            self._coarse_step[axis] = max(
                self._coarse_step.get(axis, 0.0),
                float(np.max(_steps(offsets, formula)[over])))

    def warn(self) -> None:
        """One ``NumericsWarning`` per check that found a cell."""
        self._warn_spacing()
        if self._engine is not None:
            self._engine.warn()
        self._warn_two_point()
        self._warn_alone()

    def _warn_spacing(self) -> None:
        d = self.d
        if not np.any(self._coarse):
            return
        k_max = float(np.nanmax(d.wavenumber))
        fix = rounded_down(_largest_one_sided_kh() / k_max, 2)
        wavelength = 2.0 * np.pi / k_max
        spacings = ' and '.join(f"{h:.3g} m in {axis}" for axis, h
                                in sorted(self._coarse_step.items()))
        warnings.warn(
            f"{d.who}: the finite-difference error of the velocity "
            f"{_reach(self._worst)} at "
            f"{np.count_nonzero(self._coarse)} of {self._coarse.size} cells "
            f"(spacings up to {spacings}; λ = {wavelength:.3g} m at "
            f"{d.f_max:g} Hz and {d.f_max * wavelength:.6g} m/s, the slowest "
            f"sound speed of the cells). A spacing of {fix:g} m meets the "
            f"target there even where the difference is one-sided: run on "
            f"sensors.with_gradient_stencil(depth_spacing={fix:g}, "
            f"range_spacing={fix:g}) and derive with receiver=sensors; about "
            f"λ/50, {rounded_down(wavelength / 50.0, 2):g} m, leaves room for "
            f"the engine's own error.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _warn_two_point(self) -> None:
        """The cells that took the two-point first-order difference, its
        error about ``k·h/2`` of the local velocity scale whatever the
        target."""
        counts = {axis: int(np.count_nonzero(two))
                  for axis, two in self._two_point.items() if np.any(two)}
        if not counts:
            return
        cells = ' and '.join(f"{n} cell(s) along {axis}"
                             for axis, n in counts.items())
        estimate = self._two_point_error
        warnings.warn(
            f"{self.d.who}: {cells} have a single usable neighbour on that "
            f"axis (in their medium, finite) and take the two-point "
            f"first-order difference, whose error is about k·h/2 of the "
            f"local velocity scale, {estimate:.2g} with h up to "
            f"{self._two_point_step:g} m at {self.d.f_max:g} Hz: the "
            f"velocity error {_reach(estimate)} at those cells. Give those "
            f"cells two samples on one side "
            f"in their medium: Receiver.with_gradient_stencil lays them at "
            f"the sea surface, the seafloor and a layer interface.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _warn_alone(self) -> None:
        """The cells that hold a pressure but get no velocity on an axis: no
        finite sample of their own medium beside them along it."""
        counts = {axis: int(np.count_nonzero(alone))
                  for axis, alone in self._alone.items() if np.any(alone)}
        if not counts:
            return
        lone = self._alone['depth'] | self._alone['range']
        cells = ' and '.join(f"{n} along {axis}"
                             for axis, n in counts.items())
        warnings.warn(
            f"{self.d.who}: {np.count_nonzero(lone)} cell(s) hold a pressure "
            f"but get no velocity (NaN) on an axis: {cells} have no usable "
            f"neighbour there, no finite sample of their own medium beside "
            f"them (a medium one sample thick, or a sample cut off by missing "
            f"ones). Sample those positions more finely: "
            f"Receiver.with_gradient_stencil(depth_spacing=h, "
            f"range_spacing=h) about them, h under half the thickness of "
            f"their medium, gives each two samples in it.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)


class _EngineChecks:
    """Checks 2 and 3 of one derivation: what the engine's record
    (:attr:`_Derivative.limits`) says limits the velocity beyond the
    stencil, each error evaluated on the stencil each output cell used and
    held to :data:`TARGET_DB` against the local velocity scale (``k|p|`` on
    the gradient), each said once per call with what meets the target.

    - **Interpolation** (check 2): between its own samples ``H`` apart the
      engine's field is their linear interpolant, which the stencil reads
      at an error of ``(M/2)·k``, per frequency bin with that bin's cell
      and wavenumber ``k = 2π f/c``: :func:`_interpolation_error` gives
      ``M``, the worst over where the samples fall, for a curvature of at
      most ``k²|p|``. ``M`` is at most ``c·H`` (:func:`_cell_factor`: ``c``
      1 for the centred formula, 2 for the one-sided one a cell within two
      steps of the sea surface, the seafloor or an interface takes), so a
      cell of ``2e/(c·k)`` (``e`` the :data:`_TARGET_ERROR`) meets the
      target: about 56 points per wavelength of the slowest speed at the
      field's highest frequency, 112 where a cell is one-sided. A cell
      several intervals cover takes the largest of their cells; the remedy
      is the largest cell meeting the target for every used cell, which the
      engine's record turns into its own knobs
      (``EngineSettings._derivative_remedy``).
    - **Resampled** (check 2): along an axis the record lists as resampled
      in a way no bound covers, a cell whose own position and stencil
      points (those of nonzero weight) all lie on the positions the engine
      computed the field at, the whole multiples of its step, reads the
      engine's own samples and carries no error from the resampling. A
      cell off them takes its pressure and the velocity across the axis
      from resampled samples; a stencil point off them, its velocity along
      the axis. Both are flagged in one warning with no figure, saying
      which quantities of how many cells, how the engine resampled and how
      to put the cells on its positions. A point within ``_ON_SAMPLE``
      (:mod:`uacpy.core.run_settings`) of a step from one is on it.
    - **Position** (check 2): the engine computed the field up to ``δ``
      from the positions it labels, short of them and never past them (a
      marching engine stops within a tolerance before a position), so the
      samples' errors ``ε_i`` lie in ``[−δ, 0]`` and the stencil reads
      ``Σ w_i·ε_i`` times the gradient on top of it: at most
      ``δ·max(Σw⁺, Σ|w⁻|)`` of the gradient (``w`` in 1/m, ``δ``
      in m; to first order ``p(x + ε) = p(x) + ε·p'(x)``, so the error is
      ``|Σ w_i ε_i|·|p'|``, whatever the wavenumber, and ``|p'|`` is at most
      the local velocity scale times ``ωρ``).
    - **Precision** (check 3): delays stored to a relative precision ``ε``
      put a phase error of up to ``ε·k·R`` on each sample at range ``R``.
      Taken at its worst on every sample, the stencil reads it as a gradient
      error of up to ``ε·k·R·Σ|w_i|·|p|`` against ``k·|p|``:
      ``ε·R·Σ|w_i|``, ``ε·R/h`` for the centred formula and ``4ε·R/h`` for
      the one-sided one (Sauer, *Numerical Analysis*, §5.1.2, whose
      analysis of the centred difference bounds its rounding error by the
      sum of its weights' magnitudes times the rounding). It falls as
      ``1/h``: the remedy is a minimum spacing.
    - **Unreliable** (check 3): along an axis the record lists as
      unreliable, the engine's field holds a structure of its own
      construction, so the velocity component along it is unreliable
      whatever the stencil; one warning per call states the record's
      reason, with no cell count, since no bound decides which cells.
    """

    def __init__(self, derivative: _Derivative):
        d = self.d = derivative
        self._shape = (d.rows.size, d.cols.size)
        self._along = {'depth': d.depths[d.rows][:, None],
                       'range': d.ranges[d.cols][None, :]}
        self._intervals = {
            axis: [(lower, upper, np.asarray(cells, dtype=float), knob)
                   for name, lower, upper, cells, knob
                   in d.limits.interpolation if name == axis]
            for axis in ('depth', 'range')}
        self._interpolated = np.zeros(self._shape, dtype=bool)
        self._interpolation_worst = (0.0, 0.0)          # (error, Hz)
        self._findings: Dict[Tuple[str, str], dict] = {}
        self._needs: Dict[Tuple[str, str], dict] = {}
        self._off_samples = np.zeros(self._shape, dtype=bool)
        self._off_axes: Dict[str, dict] = {}
        self._shifted = np.zeros(self._shape, dtype=bool)
        self._shift_worst = 0.0
        self._shift_spacing: Dict[str, float] = {}
        self._noisy = np.zeros(self._shape, dtype=bool)
        self._noise_worst = 0.0
        self._noise_spacing = 0.0
        self._noise_range = 0.0

    def add(self, axis, formula, weights, offsets, bins) -> None:
        """Take in one group's stencil along ``axis`` at the output cells
        and the indices of the frequency bins its slices hold."""
        used = formula != _NO_FORMULA
        if not np.any(used):
            return
        limits = self.d.limits
        if self._intervals[axis]:
            self._add_interpolation(axis, used, weights, offsets, bins)
        if axis in limits.resampled:
            self._add_resampled(axis, used, weights, offsets, formula, bins)
        delta = limits.position_error.get(axis, (0.0, ''))[0]
        if delta > 0.0:
            self._add_position(axis, delta, used, weights, offsets, formula)
        if limits.delay_precision:
            self._add_precision(used, weights, offsets, formula)

    def _cells_read(self, axis, bins) -> np.ndarray:
        """``(positions, bins)``: the cell each output position along
        ``axis`` reads at each of ``bins``, the largest among the intervals
        covering it, 0 where none does."""
        line = self._along[axis].ravel()
        cells = np.zeros((line.size, len(bins)))
        for lower, upper, sizes, _knob in self._intervals[axis]:
            inside = (line >= lower) & (line <= upper)
            cells[inside] = np.maximum(cells[inside], sizes[bins][None, :])
        return cells

    def _shapes(self, axis, used, weights, offsets) -> dict:
        """What a group's stencils along ``axis`` give every bound: the
        distinct stencil shapes of the used cells (a grid holds few, so
        each bound is evaluated once per shape and cell size), the shape and
        the position along the axis of each used cell, each shape's
        large-cell factor (:func:`_cell_factor`), and each used cell's
        wavenumber per hertz (rad/m/Hz)."""
        rows = np.ascontiguousarray(
            np.concatenate([weights[used], offsets[used]], axis=1))
        # One byte string per row: a 1-D unique sorts far faster than a
        # row-wise one.
        _, first, shape_of = np.unique(
            rows.view(np.dtype((np.void, rows.dtype.itemsize * 6))).ravel(),
            return_index=True, return_inverse=True)
        shapes = rows[first]
        return {'used': used, 'shapes': shapes, 'shape_of': np.ravel(shape_of),
                'position_of': np.nonzero(used)[0 if axis == 'depth' else 1],
                'factor': _cell_factor(shapes[:, :3], shapes[:, 3:]),
                'per_hertz': self.d.wavenumber[used] / self.d.f_max}

    def _curvature(self, shapes, cell) -> Tuple[np.ndarray, np.ndarray]:
        """``(bound, size_of)``: :func:`_interpolation_error` at a unit
        wavenumber for each used cell's shape and the cell it reads, from
        the cell each position reads (``cell``), and the index of that cell
        among the distinct ones."""
        sizes, size_at = np.unique(cell, return_inverse=True)
        size_of = np.ravel(size_at)[shapes['position_of']]
        table = _interpolation_error(
            np.repeat(shapes['shapes'][:, :3], sizes.size, axis=0),
            np.repeat(shapes['shapes'][:, 3:], sizes.size, axis=0),
            np.tile(sizes, len(shapes['shapes'])), 1.0)
        return table[shapes['shape_of'] * sizes.size + size_of], size_of

    def _add_interpolation(self, axis, used, weights, offsets, bins):
        """The field interpolated linearly between the engine's samples, per
        pattern of the group's bins: the bins reading the same cells are
        evaluated once, at the highest of their frequencies, where the error
        (which grows with ``k``) is largest."""
        d = self.d
        bins = np.asarray(bins)
        cells = self._cells_read(axis, bins)
        hertz = d.frequencies[bins]
        shapes = self._shapes(axis, used, weights, offsets)
        patterns, which = np.unique(cells.T, axis=0, return_inverse=True)
        which = np.ravel(which)
        for p, cell in enumerate(patterns):
            top = bins[np.argmax(np.where(which == p, hertz, -np.inf))]
            bound, _ = self._curvature(shapes, cell)
            k = shapes['per_hertz'] * float(d.frequencies[top])
            meets = 2.0 * _TARGET_ERROR / (
                shapes['factor'][shapes['shape_of']] * k)
            self._note_interpolation(axis, shapes, bound * k, meets, top,
                                     cell)

    def _add_resampled(self, axis, used, weights, offsets, formula, bins):
        """The used cells read off the positions the engine computed the
        field at along ``axis``, at any of ``bins``: those whose own
        position is off them (their pressure and the velocity across
        ``axis`` come from resampled samples) and those with a stencil
        point of nonzero weight off them (their velocity along ``axis``
        does). Noted per axis: the largest stencil spacing among them, and
        each written step that flagged a cell with the highest frequency
        (Hz) it flagged at."""
        d = self.d
        steps = np.asarray(d.limits.resampled[axis][0], dtype=float)
        along = np.broadcast_to(self._along[axis], self._shape)[used]
        points = along[:, None] + offsets[used]
        read = weights[used] != 0.0
        bins = np.asarray(bins)
        own = np.zeros(along.size, dtype=bool)
        stencil = np.zeros(along.size, dtype=bool)
        noted = self._off_axes.setdefault(axis, {
            'spacing': 0.0, 'steps': {},
            'own': np.zeros(self._shape, dtype=bool),
            'stencil': np.zeros(self._shape, dtype=bool)})
        for step in np.unique(steps[bins]):
            if not step > 0.0:
                continue

            def off(x):
                return np.abs(x / step - np.round(x / step)) > _ON_SAMPLE

            here_own = off(along)
            here_stencil = np.any(read & off(points), axis=-1)
            if np.any(here_own | here_stencil):
                hertz = float(np.max(d.frequencies[bins[steps[bins] == step]]))
                noted['steps'][float(step)] = max(
                    noted['steps'].get(float(step), 0.0), hertz)
                own |= here_own
                stencil |= here_stencil
        if np.any(own | stencil):
            for name, mask in (('own', own), ('stencil', stencil)):
                cells = np.zeros(self._shape, dtype=bool)
                cells[used] = mask
                noted[name] |= cells
                self._off_samples |= cells
            noted['spacing'] = max(
                noted['spacing'],
                float(np.max(_steps(offsets, formula)[used][own | stencil])))
        elif not noted['steps']:
            del self._off_axes[axis]

    def _note_interpolation(self, axis, shapes, error, meets, top,
                            cell) -> None:
        """Take in one evaluation at bin ``top``: the estimated ``error``
        at each used cell, and the engine cell that ``meets`` the target
        there. Every interval whose own cell is read notes, whether a cell
        warned or not, what its remedy needs: the smallest of its cells'
        ``meets`` and its largest wavenumber at the field's highest
        frequency. The cells over the target are marked, and each interval
        that set one notes its cell and the frequencies at which its medium
        has no point."""
        d = self.d
        along = self._along[axis]
        used = shapes['used']
        f = float(d.frequencies[top])
        cell_used = cell[shapes['position_of']]
        live = cell_used > 0.0
        reading = np.broadcast_to(cell.reshape(along.shape), self._shape)
        for lower, upper, sizes, knob in self._intervals[axis]:
            if not sizes[top] > 0.0:
                continue
            inside = np.broadcast_to((along >= lower) & (along <= upper),
                                     self._shape)
            # The used cells reading this interval's own cell.
            own = (inside & (reading == sizes[top]))[used]
            if not np.any(own):
                continue
            span = (lower, upper)
            need = self._needs.setdefault((axis, knob), {})
            k_high = self._wavenumbers(axis, lower, upper, used)[0]
            held = need.get(span, (np.inf, 0.0))
            need[span] = (min(held[0], float(np.nanmin(meets[own]))),
                          max(held[1], k_high))
        # The level error grows with the relative one, so the target is the
        # error _TARGET_ERROR (NaN, a cell with no wavenumber, is not over
        # it).
        over_used = live & (error > _TARGET_ERROR)
        if not np.any(over_used):
            return
        over = np.zeros(self._shape, dtype=bool)
        over[used] = over_used
        self._interpolated |= over
        worst = float(np.nanmax(error[over_used]))
        if worst > self._interpolation_worst[0]:
            self._interpolation_worst = (worst, f)
        factor = float(np.max(shapes['factor'][shapes['shape_of'][over_used]]))
        cell = cell.reshape(along.shape)
        for lower, upper, sizes, knob in self._intervals[axis]:
            inside = (along >= lower) & (along <= upper)
            # The intervals whose own cell is the one read there.
            if not np.any(over & inside & (cell == sizes[top])):
                continue
            finding = self._findings.setdefault((axis, knob), {
                'cell': 0.0, 'spans': set(), 'unmeshed': [], 'factor': 0.0})
            finding['factor'] = max(finding['factor'], factor)
            finding['spans'].add((lower, upper))
            if np.isinf(sizes[top]):
                finding['unmeshed'].append((lower, upper, f))
            else:
                finding['cell'] = max(finding['cell'], float(sizes[top]))

    def _wavenumbers(self, axis, lower, upper, used) -> Tuple[float, float]:
        """The largest and the smallest wavenumber (rad/m) at the field's
        highest frequency (at the slowest and at the fastest speed) among
        the ``used`` output cells within ``[lower, upper]`` along
        ``axis``."""
        along = self._along[axis]
        inside = np.broadcast_to((along >= lower) & (along <= upper),
                                 self._shape)
        held = self.d.wavenumber[used & inside]
        return float(np.nanmax(held)), float(np.nanmin(held))

    def _add_position(self, axis, delta, used, weights, offsets, formula):
        w = weights[used]
        error = delta * np.maximum(np.sum(np.clip(w, 0.0, None), axis=-1),
                                   np.sum(np.clip(-w, 0.0, None), axis=-1))
        over = error > _TARGET_ERROR
        if not np.any(over):
            return
        cells = np.zeros(self._shape, dtype=bool)
        cells[used] = over
        self._shifted |= cells
        self._shift_worst = max(self._shift_worst, float(error[over].max()))
        # The error falls as 1/spacing for one shape of formula.
        need = _steps(offsets, formula)[used][over] * error[over]
        self._shift_spacing[axis] = max(self._shift_spacing.get(axis, 0.0),
                                        float(need.max()) / _TARGET_ERROR)

    def _add_precision(self, used, weights, offsets, formula):
        epsilon = self.d.limits.delay_precision
        ranges = np.broadcast_to(self._along['range'], self._shape)[used]
        error = epsilon * ranges * np.sum(np.abs(weights[used]), axis=-1)
        over = error > _TARGET_ERROR
        if not np.any(over):
            return
        cells = np.zeros(self._shape, dtype=bool)
        cells[used] = over
        self._noisy |= cells
        self._noise_worst = max(self._noise_worst, float(error[over].max()))
        need = _steps(offsets, formula)[used][over] * error[over]
        self._noise_spacing = max(self._noise_spacing,
                                  float(need.max()) / _TARGET_ERROR)
        self._noise_range = max(self._noise_range,
                                float(ranges[over].max()))

    def warn(self) -> None:
        """One ``NumericsWarning`` per limit that found a cell."""
        self._warn_interpolation()
        self._warn_resampled()
        self._warn_position()
        self._warn_precision()
        self._warn_unreliable()

    def _cells(self, mask) -> str:
        return f"{np.count_nonzero(mask)} of {mask.size} cells"

    def _warn_interpolation(self) -> None:
        if not np.any(self._interpolated):
            return
        d = self.d
        worst, hertz = self._interpolation_worst
        remedies = [self._interpolation_remedy(axis, knob, finding)
                    for (axis, knob), finding in self._findings.items()]
        found = (f"at the worst position of those samples the velocity error "
                 f"{_reach(worst)} at {self._cells(self._interpolated)} (at "
                 f"{hertz:g} Hz)")
        warnings.warn(
            f"{d.who}: the engine interpolated the field between its own "
            f"samples, so a difference reads the interpolant's slope: "
            f"{found}. " + ' '.join(remedies),
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _interpolation_remedy(self, axis, knob, finding) -> str:
        """The sentences of one knob: the cells it set, the cell that meets
        the target for every used cell (``2e/(c·k)``, :func:`_cell_factor`,
        the smallest an interval's cells noted at any bin), and the
        engine's own way to get it (``EngineSettings._derivative_remedy``)."""
        d = self.d
        f_max = d.f_max
        cell = finding['cell']
        spans = [f"at {f:g} Hz the engine meshed the medium at {lower:g}-"
                 f"{upper:g} m on no point, so no mesh lies behind the "
                 f"gradient there"
                 for lower, upper, f in sorted(set(finding['unmeshed']))]
        if cell > 0.0:
            spans.insert(0, f"the cells are up to {cell:.3g} m")
        needs_noted = self._needs.get((axis, knob), {})
        needs = []
        for span in sorted(finding['spans']):
            meets, k_high = needs_noted.get(span, (np.inf, 0.0))
            needs.append((span[0], span[1], meets,
                          2.0 * np.pi * f_max / k_high if k_high > 0.0
                          else np.nan))
        binding = min(needs, key=lambda n: n[2])
        need = rounded_down(binding[2], 2)
        per_wavelength = ("" if not np.isfinite(binding[3]) else
                          f", about {binding[3] / (f_max * binding[2]):.0f} "
                          f"points per wavelength of the slowest speed at "
                          f"{f_max:g} Hz,")
        boundary = (" (twice what a cell away from a boundary needs: a "
                    "cell within two steps of the sea surface, the seafloor "
                    "or an interface takes the one-sided formula)"
                    if finding['factor'] > 1.0 else "")
        lowest = min((f for _lo, _hi, f in finding['unmeshed']),
                     default=None)
        engine = d.run_settings.engine._derivative_remedy(
            'interpolation', axis, knob, tuple(needs), frequency=f_max,
            cell=need, unmeshed=lowest, frequencies=d.frequencies)
        return (f"In {axis} ({knob}), {'; '.join(spans)}: cells of at most "
                f"{need:g} m{per_wavelength} meet the target for every cell "
                f"derived here{boundary}{'; ' + engine if engine else ''}.")

    def _warn_resampled(self) -> None:
        """One warning, with no figure, for what is read off the positions
        an engine resampled between in a way no bound covers: at a cell off
        them, the pressure and the velocity across the axis; through a
        stencil reading off them, the velocity along it."""
        if not np.any(self._off_samples):
            return
        d = self.d
        sentences = []
        for axis, noted in self._off_axes.items():
            _steps_, how = d.limits.resampled[axis]
            component = {'range': ('v_r', 'v_z'),
                         'depth': ('v_z', 'v_r')}[axis]
            read = []
            if np.any(noted['own']):
                read.append(f"the pressure and {component[1]} of "
                            f"{self._cells(noted['own'])}, which lie off "
                            f"them")
            if np.any(noted['stencil']):
                read.append(f"{component[0]} of "
                            f"{self._cells(noted['stencil'])}, whose {axis} "
                            f"stencil reads off them")
            flagged = noted['steps']
            # The step of the highest frequency that flagged a cell, the
            # one a remedy for the whole band must meet.
            step, hertz = max(flagged.items(), key=lambda item: item[1])
            if len(flagged) == 1:
                lattice = f"whole multiples of {step:g} m at {hertz:g} Hz"
            else:
                lattice = (f"whole multiples of the step each frequency was "
                           f"written at ({min(flagged):g}–{max(flagged):g} m "
                           f"over the {len(flagged)} steps that flagged a "
                           f"cell)")
            engine = d.run_settings.engine._derivative_remedy(
                'resampled', axis, '', (step, noted['spacing']),
                frequency=hertz)
            sentences.append(
                f"Along {axis}, {how}; it computed the field only at "
                f"{lattice}, so no figure is given for "
                f"{', and for '.join(read)}. A cell whose {axis}, and every "
                f"{axis} its stencil reads, lies on those positions reads "
                f"the engine's own samples and carries no error from that "
                f"resampling{': ' + engine if engine else ''}.")
        warnings.warn(
            f"{d.who}: the engine resampled the field in a way the "
            f"derivation cannot bound. " + ' '.join(sentences),
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _warn_position(self) -> None:
        if not np.any(self._shifted):
            return
        d = self.d
        found = [(axis, *d.limits.position_error[axis])
                 for axis in self._shift_spacing]
        where = '; '.join(f"up to {delta:.3g} m from the {axis}s it labels "
                          f"it with (set by the {cause})"
                          for axis, delta, cause in found)
        fixes = ' and '.join(
            f"a {axis} spacing of at least "
            f"{rounded_up(self._shift_spacing[axis], 2):g} m"
            for axis, _delta, _cause in found)
        engine = '; '.join(filter(None, (
            d.run_settings.engine._derivative_remedy(
                'position', axis, cause,
                rounded_up(self._shift_spacing[axis], 2), frequency=d.f_max)
            for axis, _delta, cause in found)))
        warnings.warn(
            f"{d.who}: the engine computed the field {where}, so a "
            f"difference reads samples off its spacing: the velocity error "
            f"{_reach(self._shift_worst)} at {self._cells(self._shifted)}. "
            f"{fixes[0].upper()}{fixes[1:]} meets the target at that error, "
            f"which falls as 1/spacing; a position the engine computes the "
            f"field at exactly has none{'; ' + engine if engine else ''}.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _warn_precision(self) -> None:
        if not np.any(self._noisy):
            return
        d = self.d
        epsilon = d.limits.delay_precision
        single = (" (2⁻²⁴, single precision)"
                  if epsilon == np.finfo(np.float32).eps / 2.0 else "")
        need = rounded_up(self._noise_spacing, 2)
        engine = d.run_settings.engine._derivative_remedy(
            'precision', 'range', '', need, frequency=d.f_max)
        warnings.warn(
            f"{d.who}: the field was synthesised from travel times stored "
            f"to a relative precision of {epsilon:.3g}{single}, a phase "
            f"error growing with range, which a difference over spacings "
            f"this fine reads as noise: the velocity error "
            f"{_reach(self._noise_worst)} at {self._cells(self._noisy)}, "
            f"out to {self._noise_range:g} m. A spacing of at least "
            f"{need:g} m meets the target there: run on "
            f"sensors.with_gradient_stencil("
            f"depth_spacing={need:g}, range_spacing={need:g}) and derive "
            f"with receiver=sensors{'; ' + engine if engine else ''}.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def _warn_unreliable(self) -> None:
        """One warning for the axes the record lists as unreliable: the
        velocity component along each, and the record's reason."""
        unreliable = self.d.limits.unreliable
        if not unreliable:
            return
        found = ' and '.join(f"{axis} ({_ALONG[axis]})" for axis in unreliable)
        why = ' '.join(f"{text[0].upper()}{text[1:]}."
                       for text in unreliable.values())
        warnings.warn(
            f"{self.d.who}: the velocity along {found} of this field is "
            f"unreliable whatever the stencil, by an amount the derivation "
            f"cannot bound. {why}",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)


#: The velocity component along each axis of a field.
_ALONG = {'depth': 'v_z', 'range': 'v_r'}

#: How every figure of a warning is measured.
_AGAINST = "against the local velocity scale |p|/(ρc)"

def _reach(error: float) -> str:
    """How far an error relative to the local velocity scale goes against
    :data:`TARGET_DB`, in words: its level error in dB, over or within the
    target, or, from an error the size of the scale on, where no level
    error describes it, that size."""
    if np.isinf(error):
        return "is unbounded"
    if error >= 1.0:
        return (f"reaches {error:.2g} times the local velocity scale "
                f"|p|/(ρc), past any level figure,")
    level = _decibels(error)
    side = "over" if level > TARGET_DB else "within"
    return (f"reaches {_level_text(level)} dB {_AGAINST}, {side} the "
            f"{TARGET_DB:g} dB target,")


def _level_text(level: float) -> str:
    """``level`` (dB) at two decimals, or with as many more as it takes for
    a level over :data:`TARGET_DB` to print over it (0.503 as ``0.503``,
    not ``0.50``)."""
    for digits in range(2, 7):
        text = f"{level:.{digits}f}"
        if not level > TARGET_DB or float(text) > TARGET_DB:
            break
    return text


def _interpolation_error(weights, offsets, cell, wavenumber) -> np.ndarray:
    """The gradient error, against the local velocity scale, each cell's
    stencil reads off a field the engine interpolated linearly between
    samples ``cell`` (m) apart, at
    the worst position of those samples, for a wave of ``wavenumber``
    (rad/m) along the axis: ``(k/2)·max_j |Σ_i w_i·u_ij·(H − u_ij)|``,
    ``u_ij = (o_i − o_j) mod H``.

    The derivation. Between samples ``a`` and ``a + H`` the linear
    interpolant departs from the field by ``e(t) = −(f''/2)·u·(H − u)``,
    ``u = t − a`` (Sauer, *Numerical Analysis*, §3.2.1: the
    error of linear interpolation, with ``f''`` taken as constant over the
    stencil). A stencil ``Σ w_i f(x + o_i)`` reads the interpolant's
    gradient as the field's plus ``Σ w_i e(x + o_i)``, on top of its own
    error. With every ``u_i`` a linear function of where the samples fall,
    and ``Σ w_i = 0`` (a gradient formula ignores a constant), the
    quadratic terms cancel and that sum is linear in the samples' position
    between two positions at which a sample meets a stencil point; its
    largest magnitude is therefore at one of those, where the ``u_i`` are
    ``u_ij``, each point's distance past a sample on point ``j``. Against
    ``k|p|``, the local velocity scale times ``ωρ``, with ``|f''|`` at
    most ``k²|p|`` (a wave of wavenumber ``k``), that is the bound above.

    It needs no position of the engine's samples: the maximum is taken
    over all of them, so it holds wherever the engine put its nodes, and
    rounding of the node positions in a deck cannot move it. Only the cell
    size enters, which the decks carry to 1 µm (``DECK_DEPTH_RESOLUTION``)
    or at full precision, far under the size of any cell. Inside one cell
    the centred formula reads the chord slope, and as the spacing shrinks
    its error tends to ``k·H/2`` (Sauer §5.1.1: the chord slope
    is the centred difference about the cell's midpoint); the one-sided
    formula, with a sample on its middle point, reads twice that, ``k·H``
    (:func:`_cell_factor`); a stencil spanning more of the cell reads less
    — ``(k/2)(H − 2h)`` for the centred formula while ``2h ≤ H`` — and one
    whose points all fall on samples, none. A
    ``cell`` of 0 is no interpolation (0); an infinite one, no samples
    (infinite). ``weights`` and ``offsets`` are ``(n, 3)``, ``cell`` and
    ``wavenumber`` ``(n,)``."""
    cell = np.asarray(cell, dtype=float)
    spacing = cell[:, None, None]
    with np.errstate(invalid='ignore'):
        past = np.mod(offsets[:, :, None] - offsets[:, None, :], spacing)
        bump = np.sum(weights[:, :, None] * past * (spacing - past), axis=1)
        error = (0.5 * np.asarray(wavenumber, dtype=float)
                 * np.max(np.abs(bump), axis=-1))
    error = np.where(np.isinf(cell), np.inf, error)
    return np.where(cell > 0.0, error, 0.0)


def _cell_factor(weights, offsets) -> np.ndarray:
    """Each stencil's large-cell factor ``c = max_j |Σ_i w_i·|o_i − o_j||``
    (``weights`` and ``offsets`` ``(n, 3)``): :func:`_interpolation_error`
    tends to ``(k/2)·c·H`` as the cell ``H`` outgrows the stencil, and that
    is its supremum over ``H`` — 1 for the centred formula (the limit
    ``k·H/2``, the chord slope's), 2 for the even one-sided one (``k·H``:
    with a sample on its middle point it reads twice the chord-slope
    error), 1 for the two-point one. A cell of ``2e/(c·k)`` therefore meets
    an error ``e`` whatever the cell's position and the stencil's spacing.
    """
    w = np.asarray(weights, dtype=float)
    o = np.asarray(offsets, dtype=float)
    apart = np.abs(o[:, :, None] - o[:, None, :])
    return np.max(np.abs(np.sum(w[:, :, None] * apart, axis=1)), axis=-1)


def _formula_error(weights, offsets, formula, wavenumber) -> np.ndarray:
    """The relative error of each cell's formula on a wave ``exp(ikx)``
    along its axis, ``|Σ w·exp(ik·offset)/(ik) − 1|`` (the formulas are
    Sauer's, *Numerical Analysis*, §5.1.1; on ``exp(ikx)`` the even central
    one reads ``ik·sin(kh)/(kh)`` in closed form, so its error is
    ``1 − sin(kh)/kh``); NaN where the cell has none. ``weights`` and
    ``offsets`` are ``(..., 3)`` with 0 in an unused slot, ``wavenumber``
    (rad/m) per cell."""
    k = np.asarray(wavenumber, dtype=float)
    with np.errstate(invalid='ignore'):
        read = np.sum(weights * np.exp(1j * k[..., None] * offsets), axis=-1)
        error = np.abs(read / (1j * k) - 1.0)
    error[formula == _NO_FORMULA] = np.nan
    return error


def _steps(offsets, formula) -> np.ndarray:
    """The grid step each cell's formula spans: the largest distance (m)
    between two consecutive samples it uses, the cell among them (``h``
    of an even formula, the larger of ``h1``, ``h2`` of an uneven one)."""
    first = offsets[..., 1] - offsets[..., 0]
    return np.where(formula == _TWO_POINT, first,
                    np.maximum(first, offsets[..., 2] - offsets[..., 1]))


def _decibels(error):
    """The level error (dB) an error ``err`` against the local velocity
    scale can make, either way: ``max(20·log10(1 + err),
    −20·log10(1 − err))``, the deficit of a central difference
    ``20·log10(sin(kh)/kh)`` included; unbounded from ``err`` = 1 on, where
    the velocity read can vanish."""
    e = np.asarray(error, dtype=float)
    deficit = np.full(e.shape, np.inf)
    below = e < 1.0
    deficit[below] = -20.0 * np.log10(1.0 - e[below])
    level = np.maximum(20.0 * np.log10(1.0 + e), deficit)
    return float(level) if level.ndim == 0 else level


@functools.lru_cache(maxsize=None)
def _largest_one_sided_kh() -> float:
    """The largest ``kh`` at which the even one-sided formula, the larger
    error of the two second-order ones, meets :data:`TARGET_DB`: about
    0.412 (the even central formula's is 0.584)."""
    def error(kh):
        return abs((-3.0 + 4.0 * np.exp(1j * kh) - np.exp(2j * kh))
                   / (2j * kh) - 1.0)
    low, high = 1e-6, 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = ((mid, high) if _decibels(error(mid)) <= TARGET_DB
                     else (low, mid))
    return low


# ── the result ──────────────────────────────────────────────────────────────

def _position_record(axes, density, sound_speed) -> dict:
    """The ``density`` and ``sound_speed`` keywords of the vector whose
    parts are on ``axes``, from the two ``(depth, range)`` arrays of its
    cells: shaped over the position axes in the order the parts hold them."""
    if [name for name in axes if name in ('depth', 'range')] == [
            'range', 'depth']:
        density, sound_speed = density.T, sound_speed.T
    return {'density': density, 'sound_speed': sound_speed}


def _vector(field, v_r, v_z, rows, cols, medium) -> VectorField:
    """The ``VectorField`` of the pressure and the two components on the
    output cells, each part carrying the field's identity, speeds and
    derivation record (:meth:`Field.replace`), and recording ``medium``,
    the ``(density, sound speed)`` of those cells as the derivation read
    them (:func:`_cell_media`'s values)."""
    axes = list(field.coords)
    coords = dict(field.coords)
    changes = {}
    if rows.size != coords['depth'].size or cols.size != coords['range'].size:
        keep = {}
        for axis, index in zip(('depth', 'range'), (rows, cols)):
            keep[axis] = np.zeros(coords[axis].size, dtype=bool)
            keep[axis][index] = True
            coords[axis] = coords[axis][index]
        changes['aux_coords'] = field._aux_coords_on(coords, keep)

    def cut(values):
        if 'aux_coords' not in changes:
            return values
        for axis, index in zip(('depth', 'range'), (rows, cols)):
            values = np.take(values, index, axis=axes.index(axis))
        return values

    parts = {'pressure': field.replace(data=cut(field.data), coords=coords,
                                       **changes)}
    for name, kind, v in (('radial', 'velocity_radial', v_r),
                          ('vertical', 'velocity_vertical', v_z)):
        parts[name] = field.replace(data=cut(v), coords=coords, kind=kind,
                                    unit='m/s', coherent=None, **changes)
    density, speed = medium
    return VectorField(parts, frame='cylindrical',
                       **_position_record(axes, density, speed))
