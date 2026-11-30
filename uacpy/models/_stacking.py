"""The source depths of a run: one engine run per source depth
(:func:`run_per_source_depth`) joined into one result, the weight of a
one-depth source (:func:`apply_single_source_weight`), the slabs of a
result, the scratch subdirectory of each depth, the weights stamp, and the
common time axis of time-domain fields."""

import dataclasses
from types import SimpleNamespace
from typing import List

import numpy as np

from uacpy._log import log_message
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field, ResultStack
from uacpy.core.run_settings import RunMode, RunSettings
from uacpy.core.results._superposition import (_check_field_weightable,
                                               _check_sources_weightable,
                                               _stack_fields, _weighted_sum)
from uacpy.core.source import Source


def _slabs_of(result):
    """The slabs of a ``ResultStack``, or ``[result]`` for any other result
    (one Field over several source depths included) — so a wrapper's
    post-assembly steps (stamping, output paths) run on every result object
    the run returns."""
    return result.slabs if isinstance(result, ResultStack) else [result]


def _source_depth_subdirs(depths) -> List[str]:
    """One scratch subdirectory name per source depth,
    ``source_depth_<z>m``. ``<z>`` is the short ``:g`` form (six significant
    digits); when two depths share that form (1000.001 and 1000.004) every
    name takes the full ``repr`` of its depth, so no two depths share a
    directory and no slab's ``*_file`` paths point at another's files."""
    depths = [float(z) for z in np.atleast_1d(depths)]
    names = [f"source_depth_{z:g}m" for z in depths]
    if len(set(names)) < len(names):
        names = [f"source_depth_{z!r}m" for z in depths]
    return names


def _stamp_source_weights(slabs, source: 'Source') -> None:
    """Record ``source.weights`` on the result of a multi-depth run (each
    slab of a sparse stack) so ``Field.superpose()`` finds them without the
    ``Source``."""
    for slab in slabs:
        slab.source_weights = source.weights.copy()


def _pad_time_slabs_to_common_axis(slabs):
    """Zero-pad time-domain ``Field`` slabs at the end to the longest time
    axis. An engine that sizes its window from the arrivals (Bellhop's
    delay-and-sum) gives each source depth its own record length while
    every record starts at the same instant and rate, so padding the
    shorter tails with silence puts the slabs on one axis; a cell with no
    data (all NaN) is padded with NaN. Slabs that are not time-domain
    fields, or whose clocks differ, are returned unchanged."""
    if not all(isinstance(s, Field) and 'time' in s.coords
               and s.coords['time'].size > 1 for s in slabs):
        return slabs
    axes = [s.coords['time'] for s in slabs]
    lengths = [t.size for t in axes]
    if len(set(lengths)) == 1:
        return slabs
    t0 = axes[0][0]
    dt = axes[0][1] - axes[0][0]
    for t in axes[1:]:
        if (abs(t[0] - t0) > 1e-9 * max(abs(t0), dt)
                or abs((t[1] - t[0]) - dt) > 1e-9 * dt):
            return slabs
    n_max = max(lengths)
    # The longest record's own axis is the common one: every record starts
    # at the same instant and rate, so the shorter axes are its prefixes.
    common_time = axes[int(np.argmax(lengths))]
    padded = []
    for slab in slabs:
        n = slab.coords['time'].size
        if n == n_max:
            padded.append(slab)
            continue
        axis = list(slab.coords).index('time')
        data = np.asarray(slab.data)
        pad_shape = list(data.shape)
        pad_shape[axis] = n_max - n
        tail = np.zeros(pad_shape, dtype=data.dtype)
        no_data = np.all(np.isnan(data), axis=axis, keepdims=True)
        tail = np.where(no_data, np.nan, tail)
        coords = dict(slab.coords)
        coords['time'] = common_time
        padded.append(slab.replace(
            data=np.concatenate([data, tail], axis=axis), coords=coords,
            aux_coords=None))
    return padded


def _one_time_axis(slabs) -> bool:
    """Whether the time-domain ``Field`` slabs share one time axis (any
    other slabs are taken as sharing it)."""
    if not all(isinstance(s, Field) and 'time' in s.coords for s in slabs):
        return True
    first = slabs[0].coords['time']
    return all(s.coords['time'].shape == first.shape
               and np.array_equal(s.coords['time'], first) for s in slabs[1:])


def run_per_source_depth(source, settings: RunSettings, run_one, *,
                         pad_time_axes: bool, model_name: str, verbose,
                         scratch_subdir, resynthesize_at=None):
    """One single-depth engine run, ``run_one(single_depth_source,
    settings)``, per ``source.depths`` entry, joined over ``source_depth``,
    and the settings the runs used. The same env, receiver, mode and
    keywords go to every depth.

    Fields are joined into one Field whose leading ``source_depth`` axis
    holds each depth's unit-amplitude field
    (:func:`~uacpy.core.results.stack_fields`); sparse
    results (rays, arrivals) into a ``ResultStack``. The result records
    ``source.weights`` for :meth:`Field.superpose` to read as its default.
    A pinned ``work_dir`` gets one ``source_depth_<z>m`` subdirectory per
    depth, so the ``*_file`` paths of each depth stay its own (one entry
    per depth in the joined field's metadata).

    Time-domain fields must share one time axis. Records whose window the
    engine sized from each depth's own arrivals are zero-padded at the end
    to the longest (``pad_time_axes``, set when the caller gave no
    ``output_duration``). Records that open at different instants — an
    engine that starts each just before that depth's earliest arrival —
    are summed again from each depth's own output, with ``t_start`` the
    earliest of those starts, when the caller gave no ``t_start``:
    ``resynthesize_at(i, slab, settings)`` returns depth ``i``'s trace under
    ``settings`` with no launch, ``None`` when the engine cannot, which is
    refused. The settings returned say so in a note.
    ``scratch_subdir(name)`` is the model's redirect of its pinned work
    directory (:func:`~uacpy.models._workspace.scratch_subdir`);
    ``model_name`` and ``verbose`` name the model in the log and the
    refusal."""
    n = int(source.depths.size)
    log_message(model_name,
                f"multi-depth Source: {n} single-depth runs, one per "
                f"depth {source.depths.tolist()}",
                verbose=verbose, level='info')
    subdirs = _source_depth_subdirs(source.depths)

    def run_every_depth(ran: RunSettings):
        slabs = []
        for i in range(n):
            single = source.at_depth(i)
            with scratch_subdir(subdirs[i]):
                slabs.append(run_one(single, ran))
            # The weights are applied by ``superpose``, not here — but a
            # field they could never scale (a dB-only mode, or a real trace
            # under a complex weight) is refused now rather than after the
            # remaining n-1 runs, so the one-source and many-source paths
            # refuse the same input at the same point.
            if i == 0 and not source.has_unit_weights and isinstance(
                    slabs[0], Field):
                _check_sources_weightable(
                    slabs[0], source.weights,
                    where=f"{model_name}: Source(weights="
                          f"{source.weights.tolist()})")
        if pad_time_axes:
            slabs = _pad_time_slabs_to_common_axis(slabs)
        return slabs

    slabs = run_every_depth(settings)
    if (not _one_time_axis(slabs) and settings.run_mode == RunMode.TIME_SERIES
            and settings.time is not None and settings.time.t_start is None):
        starts = [float(s.coords['time'][0]) for s in slabs]
        t_start = min(starts)
        note = (f"t_start: every source depth's record opens at "
                f"{t_start:.6g} s, the earliest of the depths' own starts "
                f"({', '.join(f'{t:.6g}' for t in starts)} s), each depth's "
                f"trace summed again there from its own run's output, so "
                f"the depths share one time axis")
        log_message(model_name,
                    f"the {n} depths' records open at different instants; "
                    f"summing every depth again at t_start={t_start:.6g} s",
                    verbose=verbose, level='info')
        settings = settings._replace(
            time=dataclasses.replace(settings.time, t_start=t_start),
            notes=settings.notes + (note,))
        retimed = [None if resynthesize_at is None
                   else resynthesize_at(i, slab, settings)
                   for i, slab in enumerate(slabs)]
        if any(slab is None for slab in retimed):
            raise ConfigurationError(
                f"{model_name}.run: the source depths' records open at "
                f"different instants ({', '.join(f'{t:.6g}' for t in starts)}"
                f" s), and {model_name} cannot sum them again on one time "
                f"axis without a second launch.",
                remediation="Pass t_start= (one record start for every "
                            "depth).")
        for old, new in zip(slabs, retimed):
            new.__dict__.setdefault(
                '_run_notes', old.__dict__.get('_run_notes', ()))
        slabs = (_pad_time_slabs_to_common_axis(retimed) if pad_time_axes
                 else retimed)
    _stamp_source_weights(slabs, source)
    if isinstance(slabs[0], Field):
        result = _stack_fields(slabs, source.depths,
                               coordinate_name='source_depth',
                               who=f"{model_name}.run")
        return result, settings
    return ResultStack.from_slabs(slabs, source.depths,
                                  coordinate_name='source_depth'), settings


def apply_single_source_weight(result, source: 'Source', *, model_name: str):
    """A one-depth ``Source`` with a non-unit weight scales its
    ``Field`` by that weight — the ``n = 1`` case of
    :meth:`Field.superpose` — and records it as the Field's
    ``superposed_sources``. Unit weight leaves the result untouched; a
    complex weight on a real time-domain trace is refused for the reason
    ``superpose`` gives."""
    if not isinstance(result, Field):
        return result
    w = complex(source.weights[0])
    data, _ = _weighted_sum(
        result, [result.data], [w], where=f"{model_name}: Source(weights={w})")
    return result.replace(data=data, superposed_sources={
        'depths': source.depths.tolist(),
        'weights': [w.real if not result.is_complex else w]})


def refuse_a_weight_the_output_cannot_take(source: 'Source',
                                           settings: RunSettings, *,
                                           model_name: str) -> None:
    """Refuse, before the engine runs, a ``Source`` weight the run's
    declared output (``settings.output``) can never take, by the rule and
    with the words the result itself would get: a one-depth weight
    (:func:`apply_single_source_weight`) through
    :func:`_check_field_weightable`, a several-depth one through
    :func:`_check_sources_weightable` — a dB field takes no one-depth
    weight, and no output without phase takes a complex weight (a real
    TIME_SERIES trace, a dB field). The declared output stands in for the
    field: a time axis on TIME_SERIES, complex pressure on any other Pa
    mode, real values in dB."""
    out = settings.output
    if (settings.source_weights is None or not settings.weights_applied
            or out is None or out.result_type != 'Field'):
        return
    time_domain = settings.run_mode == RunMode.TIME_SERIES
    declared = SimpleNamespace(
        coords={'time': None} if time_domain else {}, pinned={},
        is_complex=out.unit == 'Pa' and not time_domain,
        unit=out.unit, phase_reference=out.phase_reference)
    if source.depths.size == 1:
        _check_field_weightable(
            declared, source.weights,
            where=f"{model_name}: Source(weights="
                  f"{complex(source.weights[0])})")
    else:
        _check_sources_weightable(
            declared, source.weights,
            where=f"{model_name}: Source(weights="
                  f"{source.weights.tolist()})")


def run_depth_loop(source, settings: RunSettings, run_one, *,
                   pad_time_axes: bool, model_name: str, verbose,
                   scratch_subdir, resynthesize_at=None):
    """The source-depth loop and the weights of stages 4-5 around
    ``run_one(source, settings) -> result``, which launches the engine for
    the ``Source`` it is handed under ``settings``: once per depth, joined
    into one result (``settings.depth_loop == 'per_depth'``, see
    :func:`run_per_source_depth`), once with the unit copy of a weighted
    one-depth source (:func:`apply_single_source_weight`), or once with the
    whole source. Returns the result and the settings the run used.
    ``model_name``, ``verbose``, ``scratch_subdir`` and ``resynthesize_at``
    are the model's (see :func:`run_per_source_depth`)."""
    if settings.depth_loop == 'per_depth':
        return run_per_source_depth(
            source, settings, run_one, pad_time_axes=pad_time_axes,
            model_name=model_name, verbose=verbose,
            scratch_subdir=scratch_subdir, resynthesize_at=resynthesize_at)
    n_depths = int(source.depths.size)
    if (n_depths == 1 and settings.source_weights is not None
            and settings.weights_applied):
        # The engine sees a unit source — as it does for every depth of
        # a multi-depth run — and the weight is applied here, once,
        # whatever the engine's launches do with the source they are
        # handed.
        result = run_one(source.at_depth(0), settings)
        return apply_single_source_weight(result, source,
                                          model_name=model_name), settings
    result = run_one(source, settings)
    # A multi-depth result the engine built itself (Bellhop's .shd / .ray /
    # .arr readers, Kraken's and Scooter's TL) carries the same weight
    # stamp — and the same refusal — as a looped one.
    if n_depths > 1:
        if isinstance(result, Field) and 'source_depth' in result.coords:
            if settings.source_weights is not None:
                _check_sources_weightable(
                    result, source.weights,
                    where=f"{model_name}: Source(weights="
                          f"{source.weights.tolist()})")
            _stamp_source_weights([result], source)
        elif (isinstance(result, ResultStack)
              and result.coordinate_name == 'source_depth'
              and result.n_slabs == n_depths):
            _stamp_source_weights(result.slabs, source)
    return result, settings
