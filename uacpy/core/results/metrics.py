"""Quantitative agreement metrics between TL fields.

Stand-alone helpers used by tests, examples, and end-user comparison
scripts. Keeps numeric-comparison logic out of plotting and IO modules.

Public helpers: :func:`tl_rmse`, :func:`tl_max_error`, :func:`tl_bias`,
:func:`tl_rmse_on_shared_ranges`, :func:`tl_difference` (the difference map
as a Field), :func:`field_statistics` (per-field statistics and the pairwise
RMS table of several fields at one depth) and :func:`same_grid` (the one
"same grid" rule they all apply). Every one takes ``(field, reference)``
(``field_statistics`` a set of fields) and every signed difference is
``field - reference``.
:func:`tl_rmse_on_shared_ranges` takes two Fields, read at one depth or
already cut there, or two ``(ranges, tl_dB)`` curves (a measurement, another
code's output).

:func:`tl_rmse`, :func:`tl_max_error` and :func:`tl_bias` take either two
plain dB arrays of one shape (a measured TL curve, a table from another
code) or two :class:`~uacpy.Field` instances on the same ``depth`` and/or
``range`` axes — a 2-D ``(depth, range)`` grid, or a 1-D cut such as
``field.at(depth=z)``. The Field form checks the pair is one quantity on one
grid, reads TL via ``field.dB`` (complex pressure or real dB alike) and
hands the two arrays to the same computation the array form runs.

A cell either field reports as carrying **no energy** (a loss of ``+inf``)
holds no level to compare, and is left out of every metric the way a NaN
is; a ``FallbackWarning`` counts the cells dropped. A receiver row at the pressure-release surface still
compares genuine nulls — a model's 76 dB against another's 325 dB of
round-off — so window it out (``depth_window``) when the models' null
depths are not the question.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dataclass_field
from typing import Optional, Tuple

import warnings

import numpy as np

from uacpy.core.results.field import Field
from uacpy.core.results._base import (_POSITION_AXES, _window_pair,
                                     joint_environment_identity,
                                     joint_model_source,
                                     model_source_id_attr, saved_model_source,
                                     source_ids)
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   ValidityWarning)
from uacpy.core._export import ExportRecord
from uacpy.core._grid import edge_sample_past_axis
from uacpy.core._provenance import coerce_data_sources, dedupe_records
from uacpy.core._plotting import plotter
from uacpy.core._warn_frames import USER_FRAME_SKIP


def _warn_no_energy_cells(n: int, fname: str) -> None:
    """Say how many no-energy cells a metric left out, so an agreement is
    never silently computed over fewer cells than the caller thinks."""
    if n:
        warnings.warn(
            f"{fname}: {n} cell(s) where a field reports no energy (an "
            f"infinite loss) are left out, as NaN cells are; the metric is "
            f"over the remaining cells.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _resolve_window(
    coords: np.ndarray, window: Optional[Tuple[float, float]], who: str,
    name: str
) -> np.ndarray:
    """Boolean mask selecting ``coords`` inside ``window`` (inclusive),
    read as every ``window`` on a result reads its pair (:func:`_window_pair`:
    either end ``None`` leaves it open, an inverted pair is refused).
    ``window=None`` returns an all-True mask."""
    if window is None:
        return np.ones_like(coords, dtype=bool)
    lo, hi = _window_pair(who, name, window)
    keep = np.ones_like(coords, dtype=bool)
    if lo is not None:
        keep &= coords >= lo
    if hi is not None:
        keep &= coords <= hi
    return keep


#: Fraction of an axis' own smallest cell within which two samples are one
#: position (uacpy guidance): the sub-millimetre rounding two engines leave on
#: one requested receiver grid agrees, while a shift of a whole fraction of a
#: cell does not, whatever the coordinate's magnitude.
_GRID_AGREEMENT_FRACTION = 1e-3


def _axes_agree(a, b) -> bool:
    """Whether two coordinate axes sample the same positions: one length,
    and every pair of samples within :data:`_GRID_AGREEMENT_FRACTION` of the
    axis' smallest cell. A length-1 axis has no cell and compares with
    numpy's default tolerance."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    if a.size < 2:
        return bool(np.allclose(a, b))
    cell = float(np.min(np.abs(np.diff(a))))
    return bool(np.allclose(a, b, rtol=0.0,
                            atol=_GRID_AGREEMENT_FRACTION * cell))


def same_grid(field, reference) -> bool:
    """Return whether two Fields sample the same positions.

    The same axes in the same order and lengths, every coordinate within a
    thousandth of that axis' smallest cell of the other's (uacpy guidance):
    the one rule the metrics refuse a pair by.

    Parameters
    ----------
    field, reference : Field
        The two fields.

    Returns
    -------
    bool
        True on one grid.

    Raises
    ------
    ConfigurationError
        An argument that is not a Field.

    See Also
    --------
    uacpy.Field.resample_to : One field put on the other's grid.
    uacpy.plot.compare_models : Warns on a pair this rejects.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.metrics import same_grid
    >>> def sampled(first_range):
    ...     return uacpy.Field(data=np.full((1, 3), 60.0),
    ...                        coords={'depth': [50.0],
    ...                                'range': [first_range, 80.0, 120.0]})
    >>> same_grid(sampled(40.0), sampled(40.0004)), same_grid(sampled(40.0), sampled(40.05))
    (True, False)
    """
    for label, f in (('field', field), ('reference', reference)):
        if not isinstance(f, Field):
            raise ConfigurationError(
                f"same_grid: {label} must be a Field; got "
                f"{type(f).__name__}.")
    if list(field.coords) != list(reference.coords):
        return False
    return all(_axes_agree(field.coords[name], reference.coords[name])
               for name in field.coords)


# The coordinate axes a TL metric compares over. A Field on any other axis
# (frequency, time, receiver) is not one TL value per cell of a grid.
_TL_AXES = _POSITION_AXES


def _refuse_axes_beyond_tl(f, label: str, fname: str) -> None:
    """Refuse a Field ``f`` with an axis besides depth and range, naming
    the step that removes it: one source, or the sources' sum, for the
    ``source_depth`` axis of a multi-depth run; one value of any other."""
    axes = list(f.coords)
    extra = [a for a in axes if a not in _TL_AXES]
    if axes and not extra:
        return
    others = ', '.join(f'{a}=...' for a in extra if a != 'source_depth')
    raise ConfigurationError(
        f"{fname}: {label} must be a Field on depth and/or range axes (a "
        f"(depth, range) grid or a 1-D cut); got coords {axes}.",
        remediation=(
            "Compare one source with field.at(source_depth=...), or the "
            "sources driven together with field.superpose()."
            + (f" Select one value of each other axis with field.at("
               f"{others})." if others else "")
            if 'source_depth' in extra else
            f"Select one value of each other axis with field.at({others})."
            if others else "Pass a Field on depth and/or range axes."))


def _refuse_unlike_tl_fields(field, reference, fname: str) -> None:
    """Refuse two Fields that are not one TL quantity: an axis besides depth
    and range, two different ``kind``s, or a field with no dB form
    (:meth:`Field._require_dB_form`). The one check every Field form of the
    metrics makes, in one order."""
    for label, f in (('field', field), ('reference', reference)):
        _refuse_axes_beyond_tl(f, label, fname)
    # Compare the QUANTITY, not the representation: complex pressure and real
    # TL are the same quantity written two ways and ``.dB`` reconciles them,
    # while reverberation shares TL's dB representation exactly and is a
    # different quantity. Same rule ``compare_models`` applies before it puts
    # two fields on one colour scale.
    if field.kind != reference.kind:
        raise ConfigurationError(
            f"{fname}: field is a {field.kind!r} field but reference is "
            f"{reference.kind!r} — these are different physical quantities "
            f"and their difference is not an agreement metric.",
            remediation="Compare like with like (two TL fields, or two "
                        "reverberation fields).",
        )
    # Matching the kind above is not enough to make the pair a dB pair — a
    # probability-of-detection field passes it. Whether a field has a dB
    # form is the Field's own rule, asked here before ``Field.dB`` is read
    # so that the refusal names this function and the argument.
    for label, f in (('field', field), ('reference', reference)):
        f._require_dB_form(f"{fname}, {label}")


def _tl_difference(
    tl_field: np.ndarray,
    tl_reference: np.ndarray,
    region: np.ndarray,
    fname: str,
    window_note: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """``(diff, kept)``: the signed difference ``tl_field - tl_reference``
    and the mask of cells inside ``region`` where both are finite (neither
    a NaN no-data cell nor an infinite no-energy one). The one computation
    both the array and the Field forms of the metrics run."""
    # Two no-energy cells difference to inf - inf, NaN: those cells are
    # left out below, and numpy's warning about them is not the caller's.
    with np.errstate(invalid='ignore'):
        diff = tl_field - tl_reference
    silent = np.isinf(tl_field) | np.isinf(tl_reference)
    _warn_no_energy_cells(int(np.count_nonzero(silent & region)), fname)
    kept = np.isfinite(diff) & ~silent & region
    if not np.any(kept):
        raise ConfigurationError(
            f"{fname}: the comparison contains no finite cells{window_note}."
        )
    return diff, kept


def _tl_arrays(field, reference, fname):
    """Two plain dB arrays as float64 of one shape; complex refused."""
    arrays = []
    for label, x in (('field', field), ('reference', reference)):
        if np.iscomplexobj(x):
            raise ConfigurationError(
                f"{fname}: {label} is a complex array; the metrics compare "
                f"dB values, and a complex number has no one dB reading.",
                remediation="Pass the loss, e.g. "
                            "uacpy.acoustics.transmission_loss_dB(p), or pass "
                            "two Fields.")
        try:
            arrays.append(np.asarray(x, dtype=float))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"{fname}: {label} must be a Field or an array of dB values; "
                f"got {type(x).__name__} ({exc})") from None
    tl_field, tl_reference = arrays
    if tl_field.shape != tl_reference.shape:
        raise ConfigurationError(
            f"{fname}: shape mismatch — field {tl_field.shape} vs reference "
            f"{tl_reference.shape}.")
    if tl_field.size == 0:
        raise ConfigurationError(f"{fname}: the arrays are empty.")
    return tl_field, tl_reference


def _tl_fields(field, reference, range_window, depth_window, fname):
    """The Field form: check the pair is one dB quantity on one grid, and
    return its two TL arrays and the window's region mask."""
    for label, f in (('field', field), ('reference', reference)):
        if not isinstance(f, Field):
            raise ConfigurationError(
                f"{fname}: field and reference must both be Fields or both "
                f"be dB arrays; {label} is a {type(f).__name__}.")
    _refuse_unlike_tl_fields(field, reference, fname)
    if list(field.coords) != list(reference.coords):
        raise ConfigurationError(
            f"{fname}: field is on axes {list(field.coords)} but reference "
            f"is on {list(reference.coords)}; the cells do not correspond.")

    # dtype=float, not the field's own: ``Field.dB`` hands back the stored
    # dtype, and a ``.shd``-backed result is float32. The differences are
    # reduced to one RMSE / bias scalar, and that accumulation is done in
    # float64 whichever engine produced either side.
    tl_field = np.asarray(field.dB, dtype=float)
    tl_reference = np.asarray(reference.dB, dtype=float)
    if tl_field.shape != tl_reference.shape:
        _refuse_different_grids(
            f"{fname}: shape mismatch — field {tl_field.shape} vs reference "
            f"{tl_reference.shape}.")

    region = np.ones(tl_field.shape, dtype=bool)
    windows = {'depth': depth_window, 'range': range_window}
    for i, axis in enumerate(field.coords):
        values = np.asarray(field.coords[axis], dtype=float)
        values_ref = np.asarray(reference.coords[axis], dtype=float)
        if values.shape != values_ref.shape:
            raise ConfigurationError(
                f"{fname}: {axis} axes must have matching shapes.")
        if not _axes_agree(values, values_ref):
            _refuse_different_grids(
                f"{fname}: {axis} axes differ — sample-cells are not "
                f"aligned.")
        shape = [1] * tl_field.ndim
        shape[i] = values.size
        region = region & _resolve_window(
            values, windows[axis], fname, f"{axis}_window").reshape(shape)
    for axis, window in windows.items():
        if window is not None and axis not in field.coords:
            raise ConfigurationError(
                f"{fname}: {axis}_window was given but the fields have no "
                f"{axis} axis (coords {list(field.coords)}).")
    return tl_field, tl_reference, region


def _refuse_different_grids(message):
    """Raise ``message`` for two Fields on different grids, with the one
    remedy every such refusal shares."""
    raise ConfigurationError(
        message,
        remediation="Resample one field onto the other's grid "
                    "(Field.resample_to) before comparing, or use "
                    "tl_rmse_on_shared_ranges to compare two models at one "
                    "depth over the ranges both reach.")


def _tl_pair(field, reference, range_window, depth_window, fname):
    """Dispatch to the Field or the array form; returns ``(diff, kept)``."""
    as_fields = isinstance(field, Field) or isinstance(reference, Field)
    if as_fields:
        tl_field, tl_reference, region = _tl_fields(
            field, reference, range_window, depth_window, fname)
    else:
        if range_window is not None or depth_window is not None:
            raise ConfigurationError(
                f"{fname}: plain arrays carry no depth or range axis, so "
                f"range_window/depth_window cannot select from them.",
                remediation="Slice the arrays to the window first, or pass "
                            "two Fields.")
        tl_field, tl_reference = _tl_arrays(field, reference, fname)
        region = np.ones(tl_field.shape, dtype=bool)
    window_note = ("" if range_window is None and depth_window is None else
                   f" (range_window={range_window}, "
                   f"depth_window={depth_window})")
    return _tl_difference(tl_field, tl_reference, region, fname, window_note)


def tl_rmse(
    field,
    reference,
    range_window: Optional[Tuple[float, float]] = None,
    depth_window: Optional[Tuple[float, float]] = None,
) -> float:
    """Return the root-mean-square difference (dB) between two TL fields.

    Over the cells both carry, non-finite and no-energy cells left out; two
    Fields must sample one grid (:func:`same_grid`).

    Parameters
    ----------
    field, reference : Field or array_like
        Two Fields of one ``kind`` (complex pressure or real dB) on one grid, or
        two real dB arrays of one shape.
    range_window : (float, float), optional
        ``(rmin, rmax)`` (m), inclusive, an end None to leave it open; Fields
        only. Default is None: every range.
    depth_window : (float, float), optional
        ``(zmin, zmax)`` (m), read the same way; Fields only. Default is None:
        every depth.

    Returns
    -------
    float
        The RMS of ``field - reference`` (dB) over the windowed cells.

    Raises
    ------
    ConfigurationError
        Without a code: Fields of two ``kind`` or on two grids (resample one, or
        use :func:`tl_rmse_on_shared_ranges`), a Field on an axis besides depth
        and range, a real Field not in dB, a Field with an array, complex or
        unequal arrays, a window on arrays or on a missing axis, an inverted
        window, no finite cell.

    Warns
    -----
    FallbackWarning
        Cells either field reports as carrying no energy (a loss of ``+inf``),
        left out and counted.

    See Also
    --------
    uacpy.metrics.tl_rmse_on_shared_ranges : Two fields on different range axes.
    uacpy.metrics.tl_difference : The difference as a map.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import metrics
    >>> model = np.array([[60.0, 70.0, 80.0]])
    >>> reference = np.array([[61.0, 69.0, 77.0]])
    >>> round(metrics.tl_rmse(model, reference), 3)
    1.915
    """
    diff, kept = _tl_pair(field, reference, range_window, depth_window,
                          fname='tl_rmse')
    return float(np.sqrt(np.mean(diff[kept] ** 2)))


def tl_max_error(
    field,
    reference,
    range_window: Optional[Tuple[float, float]] = None,
    depth_window: Optional[Tuple[float, float]] = None,
) -> float:
    """Return the largest absolute difference (dB) between two TL fields.

    The inputs, windows and cell rules of :func:`tl_rmse`.

    Parameters
    ----------
    field, reference : Field or array_like
        Two Fields of one ``kind`` (complex pressure or real dB) on one grid, or
        two real dB arrays of one shape.
    range_window : (float, float), optional
        ``(rmin, rmax)`` (m), inclusive, an end None to leave it open; Fields
        only. Default is None: every range.
    depth_window : (float, float), optional
        ``(zmin, zmax)`` (m), read the same way; Fields only. Default is None:
        every depth.

    Returns
    -------
    float
        The largest ``|field - reference|`` (dB) over the windowed cells.

    Raises
    ------
    ConfigurationError
        Without a code: Fields of two ``kind`` or on two grids (resample one, or
        use :func:`tl_rmse_on_shared_ranges`), a Field on an axis besides depth
        and range, a real Field not in dB, a Field with an array, complex or
        unequal arrays, a window on arrays or on a missing axis, an inverted
        window, no finite cell.

    Warns
    -----
    FallbackWarning
        Cells either field reports as carrying no energy (a loss of ``+inf``),
        left out and counted.

    See Also
    --------
    uacpy.metrics.tl_rmse : The RMS of the same difference.
    uacpy.metrics.tl_bias : Its mean, signed.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import metrics
    >>> model = np.array([[60.0, 70.0, 80.0]])
    >>> reference = np.array([[61.0, 69.0, 77.0]])
    >>> float(metrics.tl_max_error(model, reference))
    3.0
    """
    diff, kept = _tl_pair(field, reference, range_window, depth_window,
                          fname='tl_max_error')
    return float(np.max(np.abs(diff[kept])))


def tl_bias(
    field,
    reference,
    range_window: Optional[Tuple[float, float]] = None,
    depth_window: Optional[Tuple[float, float]] = None,
) -> float:
    """Return the mean signed difference ``field - reference`` (dB), the bias.

    Positive where ``field`` reads higher: more loss for TL, a louder cell for
    a ``kind='level'`` field. The inputs, windows and cell rules of
    :func:`tl_rmse`.

    Parameters
    ----------
    field, reference : Field or array_like
        Two Fields of one ``kind`` (complex pressure or real dB) on one grid, or
        two real dB arrays of one shape.
    range_window : (float, float), optional
        ``(rmin, rmax)`` (m), inclusive, an end None to leave it open; Fields
        only. Default is None: every range.
    depth_window : (float, float), optional
        ``(zmin, zmax)`` (m), read the same way; Fields only. Default is None:
        every depth.

    Returns
    -------
    float
        The mean of ``field - reference`` (dB) over the windowed cells.

    Raises
    ------
    ConfigurationError
        Without a code: Fields of two ``kind`` or on two grids (resample one, or
        use :func:`tl_rmse_on_shared_ranges`), a Field on an axis besides depth
        and range, a real Field not in dB, a Field with an array, complex or
        unequal arrays, a window on arrays or on a missing axis, an inverted
        window, no finite cell.

    Warns
    -----
    FallbackWarning
        Cells either field reports as carrying no energy (a loss of ``+inf``),
        left out and counted.

    See Also
    --------
    uacpy.metrics.tl_rmse : The RMS of the same difference.
    uacpy.metrics.tl_difference : The difference as a map.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import metrics
    >>> model = np.array([[60.0, 70.0, 80.0]])
    >>> reference = np.array([[61.0, 69.0, 77.0]])
    >>> float(metrics.tl_bias(model, reference))
    1.0
    """
    diff, kept = _tl_pair(field, reference, range_window, depth_window,
                          fname='tl_bias')
    return float(np.mean(diff[kept]))


def _rmse_on_coarser_shared_axis(r_a, tl_a, r_b, tl_b, fname: str) -> float:
    """RMS of ``tl_a - tl_b`` (dB) on the coarser of two increasing range
    axes clipped to their shared span, each curve read there by
    ``np.interp``; no-energy cells are NaN (those the interpolation reads
    counted by a FallbackWarning) and drop out with the other non-finite
    cells. ``nan`` when the axes share no range or no finite cell."""
    def _spacing(r):
        return float(np.median(np.diff(r))) if r.size > 1 else float('inf')
    common = r_a if _spacing(r_a) >= _spacing(r_b) else r_b
    common = common[(common >= max(r_a[0], r_b[0]))
                    & (common <= min(r_a[-1], r_b[-1]))]

    def _silent_read(r, tl):
        # np.interp returns a sample a point falls on as it is, and reads
        # the next sample only for a point strictly between two.
        j = np.clip(np.searchsorted(r, common, side='right') - 1,
                    0, r.size - 1)
        between = (common > r[j]) & (j + 1 < r.size)
        read = np.unique(np.concatenate([j, j[between] + 1]))
        return int(np.count_nonzero(np.isinf(tl[read])))
    _warn_no_energy_cells(_silent_read(r_a, tl_a) + _silent_read(r_b, tl_b),
                          fname)
    if common.size == 0:
        return float('nan')
    tl_a = np.where(np.isinf(tl_a), np.nan, tl_a)
    tl_b = np.where(np.isinf(tl_b), np.nan, tl_b)
    residual = np.interp(common, r_a, tl_a) - np.interp(common, r_b, tl_b)
    finite = np.isfinite(residual)
    return (float(np.sqrt(np.mean(residual[finite] ** 2)))
            if finite.any() else float('nan'))


def _range_curve(curve, label: str, fname: str):
    """A ``(ranges, tl_dB)`` pair as two float64 1-D arrays of one length,
    the ranges finite and strictly increasing."""
    try:
        ranges, tl = curve
        ranges = np.asarray(ranges, dtype=float)
        tl = np.asarray(tl, dtype=float)
    except (TypeError, ValueError):
        raise ConfigurationError(
            f"{fname}: {label} must be a Field or a (ranges, tl_dB) pair of "
            f"1-D arrays; got {type(curve).__name__}.") from None
    if ranges.ndim != 1 or tl.shape != ranges.shape or ranges.size == 0:
        raise ConfigurationError(
            f"{fname}: {label}'s ranges and tl_dB must be 1-D arrays of one "
            f"non-zero length; got shapes {ranges.shape} and {tl.shape}.")
    if not (np.all(np.isfinite(ranges)) and np.all(np.diff(ranges) > 0)):
        raise ConfigurationError(
            f"{fname}: {label}'s ranges must be finite and strictly "
            f"increasing (m).")
    return ranges, tl


def tl_rmse_on_shared_ranges(field, reference, *,
                             depth: Optional[float] = None) -> float:
    """Return the RMS difference (dB) at one depth over the ranges both fields reach, on the coarser range axis.

    For two models on their own range axes, where :func:`tl_rmse` refuses;
    also two ``(ranges, tl_dB)`` curves, a measurement or another code's
    table.

    Parameters
    ----------
    field, reference : Field or (ndarray, ndarray)
        TL-like Fields on a range axis (a grid or a range cut) with a ``dB``
        view, or two ``(ranges, tl_dB)`` pairs of 1-D arrays; both of one form.
    depth : float, optional
        Receiver depth (m), required when a Field has a depth axis, refused
        otherwise. Default is None.

    Returns
    -------
    float
        The RMSE (dB), or NaN when the two share no range, which is not
        agreement.

    Raises
    ------
    ConfigurationError
        Without a code: two ``kind``, a real field not in dB, no range axis, an
        axis besides depth and range (pass ``field.at(source_depth=...)`` or
        ``field.superpose()``), ``depth`` missing or out of place or over half
        a step outside a depth axis, a Field with a pair, ranges not finite and
        strictly increasing.

    Warns
    -----
    FallbackWarning
        The two read at different depths, both named; no-energy cells left out,
        counted.

    See Also
    --------
    uacpy.metrics.tl_rmse : The same number on one shared grid.
    uacpy.metrics.field_statistics : This for every pair of several fields.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.metrics import tl_rmse_on_shared_ranges
    >>> measured = (np.array([100.0, 200.0, 300.0]), np.array([60.0, 66.0, 70.0]))
    >>> model = (np.arange(50.0, 400.0, 50.0), np.full(7, 65.0))
    >>> round(tl_rmse_on_shared_ranges(measured, model), 3)
    4.123
    """
    fname = 'tl_rmse_on_shared_ranges'
    are_fields = [isinstance(f, Field) for f in (field, reference)]
    if not any(are_fields):
        if depth is not None:
            raise ConfigurationError(
                f"{fname}: depth= selects a depth of a Field; a (ranges, "
                f"tl_dB) pair is one depth's curve already.",
                remediation="Drop depth=, or pass two Fields.")
        r_a, tl_a = _range_curve(field, 'field', fname)
        r_b, tl_b = _range_curve(reference, 'reference', fname)
        return _rmse_on_coarser_shared_axis(r_a, tl_a, r_b, tl_b, fname)
    if not all(are_fields):
        raise ConfigurationError(
            f"{fname}: field and reference must both be Fields or both be "
            f"(ranges, tl_dB) pairs.")
    _refuse_unlike_tl_fields(field, reference, fname)
    for label, f in (('field', field), ('reference', reference)):
        if 'range' not in f.coords:
            raise ConfigurationError(
                f"{fname}: {label} has no range axis (coords "
                f"{list(f.coords)}); the RMS is taken over range.",
                remediation="Pass a (depth, range) Field with depth=, or a "
                            "range cut such as field.at(depth=z).")
    with_depth = ['depth' in f.coords for f in (field, reference)]
    if any(with_depth) and depth is None:
        raise ConfigurationError(
            f"{fname}: a Field on a depth axis is compared at one depth; "
            f"pass depth= (m).")
    if not any(with_depth) and depth is not None:
        raise ConfigurationError(
            f"{fname}: depth= selects a depth of a Field; two range cuts "
            f"are one depth's curve already.",
            remediation="Drop depth=, or pass the (depth, range) Fields.")
    for label, f in (('field', field), ('reference', reference)):
        z = np.asarray(f.coords.get('depth', ()), dtype=float)
        if z.size < 2:
            continue
        if edge_sample_past_axis(z, depth) is not None:
            raise ConfigurationError(
                f"{fname}: depth={depth:g} m is outside {label}'s depth axis "
                f"[{z.min():g}, {z.max():g}] m, so its nearest sample would "
                f"be {z[np.argmin(np.abs(z - depth))]:g} m.",
                remediation="Pass a depth inside both fields' depth axes "
                            "(in metres).")
    # A range cut is used as it is: the depth it was read at, when it
    # records one, is the depth it compares.
    cut_a, cut_b = (f.at(depth=depth) if 'depth' in f.coords else f
                    for f in (field, reference))
    z_a = cut_a.pinned.get('depth', depth)
    z_b = cut_b.pinned.get('depth', depth)
    if (z_a is not None and z_b is not None
            and not np.isclose(float(z_a), float(z_b), rtol=1e-6, atol=1e-6)):
        warnings.warn(
            f"{fname}: the RMS compares {float(z_a):g} m in `field` and "
            f"{float(z_b):g} m in `reference` (each field's nearest sample "
            f"to the depth asked, or the depth its range cut was read at). "
            f"Put both on a common depth grid (Field.resample_to) to compare "
            f"one depth.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return _rmse_on_coarser_shared_axis(
        np.asarray(cut_a.coords['range'], dtype=float),
        np.asarray(cut_a.dB, dtype=float),
        np.asarray(cut_b.coords['range'], dtype=float),
        np.asarray(cut_b.dB, dtype=float), fname)


def tl_difference(field, reference) -> Field:
    """Return the signed difference ``field - reference`` (dB), cell by cell, as a Field.

    The inputs and cell rules of :func:`tl_rmse`; a no-energy or NaN cell of
    either field is NaN, drawn blank, and no warning counts them.

    Parameters
    ----------
    field, reference : Field
        The two fields; positive where ``field`` reads higher (more loss for
        TL, a louder cell for a level).

    Returns
    -------
    Field
        ``kind='difference'``, ``unit='dB'``, on ``field``'s axes and pinned
        labels, with the ``frequencies`` and ``source_depths`` both share and
        both engines as ``model_source``.

    Raises
    ------
    ConfigurationError
        An argument that is not a Field, and the refusals of :func:`tl_rmse`.

    See Also
    --------
    uacpy.plot.plot_field_difference : The map, symmetric about zero.
    uacpy.metrics.same_grid : The grid rule the pair must meet.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.analytic import free_field, lloyd_mirror
    >>> from uacpy.metrics import tl_difference
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0])
    >>> gap = tl_difference(lloyd_mirror(source, receiver), free_field(source, receiver))
    >>> gap.kind, gap.unit, gap.shape
    ('difference', 'dB', (1, 2))
    """
    fname = 'tl_difference'
    for label, f in (('field', field), ('reference', reference)):
        if not isinstance(f, Field):
            raise ConfigurationError(
                f"{fname}: field and reference must both be Fields; {label} "
                f"is a {type(f).__name__}.",
                remediation="For two dB arrays of one shape, subtract them: "
                            "tl_field - tl_reference.")
    tl_field, tl_reference, _region = _tl_fields(field, reference, None,
                                                 None, fname)
    silent = np.isinf(tl_field) | np.isinf(tl_reference)
    with np.errstate(invalid='ignore'):        # inf - inf at silent cells
        diff = tl_field - tl_reference
    # The two share one grid (``_tl_fields``), its auxiliary coordinates
    # (each receiver's depth along a paired grid's range axis) included.
    return Field(data=np.where(silent, np.nan, diff),
                 coords=dict(field.coords), pinned=dict(field.pinned or {}),
                 aux_coords=dict(field.aux_coords) or None,
                 kind='difference', unit='dB',
                 model_source=joint_model_source((field, reference)),
                 **joint_environment_identity((field, reference)),
                 **_shared_identity(field, reference))


def _shared_identity(field: Field, reference: Field) -> dict:
    """The ``frequencies`` and ``source_depths`` two fields share, as
    constructor keywords of a field derived from both (each left out when
    the two differ, or neither states it)."""
    shared = {}
    for name in ('frequencies', 'source_depths'):
        mine, theirs = getattr(field, name), getattr(reference, name)
        if (mine is not None and theirs is not None
                and np.shape(mine) == np.shape(theirs) and np.size(mine)
                and np.array_equal(mine, theirs)):
            shared[name] = np.array(mine, dtype=float)
    return shared


@dataclass(frozen=True, eq=False)
class FieldStatistics(ExportRecord):
    """Several fields compared at one depth, what :func:`field_statistics` returns.

    Each field's mean and standard deviation of its dB view along range, and
    the pairwise RMS difference; ``to_dict`` and ``to_xarray`` export it.

    Parameters
    ----------
    labels : tuple of str
        One name per field, in order.
    mean_dB : ndarray
        Mean (dB) of each field's range cut over its finite cells carrying
        energy, shape ``(n,)``.
    std_dB : ndarray
        Standard deviation (dB) over the same cells, shape ``(n,)``.
    rms_dB : ndarray
        ``rms_dB[i, j]``, :func:`tl_rmse_on_shared_ranges` of field ``i``
        against ``j`` (dB), shape ``(n, n)``; 0 on the diagonal, NaN unshared.
    depth : float
        The depth (m) every field was cut at.
    kinds : tuple of str
        Each field's ``Field.kind`` (``'pressure'``: transmission loss).
    model_source : ModelProvenance or tuple of ModelProvenance, optional
        The fields' engines, which the figure credits; ``to_xarray`` writes
        their ids. Default is None.
    data_sources : tuple of DataProvenance, optional
        Every field's data records, each once, which the figure credits.
        Default is ().

    Raises
    ------
    ConfigurationError
        ``mean_dB``, ``std_dB``, ``rms_dB`` or ``kinds`` not of the label
        count.

    See Also
    --------
    uacpy.metrics.field_statistics : What builds it.
    uacpy.plot.plot_field_statistics : Its figure.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.metrics import FieldStatistics
    >>> stats = FieldStatistics(labels=('a', 'b'), mean_dB=[60.0, 61.0],
    ...                         std_dB=[3.0, 3.5], rms_dB=[[0.0, 1.2], [1.2, 0.0]],
    ...                         depth=50.0, kinds=('pressure', 'pressure'))
    >>> float(stats.rms_dB[0, 1])
    1.2
    """

    labels: Tuple[str, ...]
    mean_dB: np.ndarray
    std_dB: np.ndarray
    rms_dB: np.ndarray
    depth: float
    kinds: Tuple[str, ...]
    model_source: Optional[object] = _dataclass_field(default=None,
                                                      repr=False)
    data_sources: tuple = ()

    _ARRAY_FIELDS = ('mean_dB', 'std_dB', 'rms_dB')
    _XARRAY_FIELDS = {'mean_dB': 'mean_dB', 'std_dB': 'std_dB',
                      'rms_dB': 'rms_dB'}

    def __post_init__(self):
        object.__setattr__(self, 'labels', tuple(str(s) for s in self.labels))
        object.__setattr__(self, 'kinds', tuple(str(s) for s in self.kinds))
        object.__setattr__(self, 'depth', float(self.depth))
        object.__setattr__(self, 'model_source',
                           saved_model_source(self.model_source))
        object.__setattr__(self, 'data_sources', coerce_data_sources(
            self.data_sources, 'FieldStatistics data_sources'))
        for name in self._ARRAY_FIELDS:
            object.__setattr__(self, name,
                               np.asarray(getattr(self, name), dtype=float))
        n = len(self.labels)
        if (self.mean_dB.shape != (n,) or self.std_dB.shape != (n,)
                or self.rms_dB.shape != (n, n) or len(self.kinds) != n):
            raise ConfigurationError(
                f"FieldStatistics: {n} labels need mean_dB and std_dB of "
                f"shape ({n},), rms_dB of shape ({n}, {n}) and {n} kinds; "
                f"got {self.mean_dB.shape}, {self.std_dB.shape}, "
                f"{self.rms_dB.shape} and {len(self.kinds)}.")
        super().__post_init__()

    def _payload(self):
        return {'mean_dB': (self.mean_dB, ('field',), 'dB'),
                'std_dB': (self.std_dB, ('field',), 'dB'),
                'rms_dB': (self.rms_dB, ('field', 'other_field'), 'dB')}

    def _coords(self):
        return {'field': (np.asarray(self.labels), ''),
                'other_field': (np.asarray(self.labels), '')}

    def to_xarray(self):
        """Return these statistics as an ``xarray.Dataset``, the engines as ids.

        The ids go in ``attrs['model_source_id']``: the records themselves do not
        travel through a file.

        Returns
        -------
        xarray.Dataset
            The statistics, labelled.
        """
        import dataclasses
        dataset = super(FieldStatistics, dataclasses.replace(
            self, model_source=None)).to_xarray()
        ids = source_ids(self.model_source)
        if ids is not None:
            dataset.attrs['model_source_id'] = model_source_id_attr(ids)
        return dataset

    def plot(self, **kwargs):
        """Draw these statistics with :func:`uacpy.plot.plot_field_statistics`.

        Parameters
        ----------
        **kwargs
            Passed to it.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : numpy.ndarray of matplotlib.axes.Axes
            Its two panels.
        """
        return plotter('plot_field_statistics')(self, **kwargs)


def field_statistics(fields, labels=None, *, depth: float) -> FieldStatistics:
    """Compare several fields at one depth: each one's mean and spread along range, and every pair's RMS difference.

    Each field is cut at ``depth``, statistics over its finite cells; a pair's
    entry is :func:`tl_rmse_on_shared_ranges`, NaN for no shared range or two
    quantities.

    Parameters
    ----------
    fields : sequence of Field, or dict of str to Field
        The fields, or ``{label: Field}``; a None entry (a model that did not
        run) is dropped with its label.
    labels : sequence of str, optional
        One name per field. Default is None: a dict's keys, else each ``model``
        (``#i`` without one), numbered where two share it.
    depth : float
        The receiver depth (m) every field is cut at.

    Returns
    -------
    FieldStatistics
        ``.plot()`` draws its two panels; ``model_source`` holds the fields'
        engines, ``data_sources`` every field's records, each once.

    Raises
    ------
    ConfigurationError
        Without a code: no fields, a label count other than one per field, an
        entry that is not a Field, a cut that still spans an axis besides
        range, and the refusals of ``Field.at``.

    Warns
    -----
    FallbackWarning
        A range cut read at another depth than ``depth``, used as given.
    ValidityWarning
        A pair of two different quantities, one per pair: NaN.

    See Also
    --------
    uacpy.metrics.FieldStatistics : What it returns.
    uacpy.plot.plot_field_statistics : Its figure.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import free_field, lloyd_mirror
    >>> from uacpy.metrics import field_statistics
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[25.0, 50.0],
    ...                           ranges=np.linspace(500.0, 5000.0, 10))
    >>> stats = field_statistics({'free': free_field(source, receiver),
    ...                           'image': lloyd_mirror(source, receiver)},
    ...                          depth=50.0)
    >>> stats.labels, stats.rms_dB.shape
    (('free', 'image'), (2, 2))
    """
    fname = 'field_statistics'
    if isinstance(fields, dict):
        if labels is None:
            labels = list(fields.keys())
        fields = list(fields.values())
    fields = list(fields)
    if labels is not None and len(labels) != len(fields):
        raise ConfigurationError(
            f"{fname}: got {len(labels)} labels for {len(fields)} fields; "
            f"one label per field.")
    if labels is None:
        labels = [getattr(f, 'model', '') or f"#{i}"
                  for i, f in enumerate(fields)]
        for name in set(labels):
            group = [i for i, label in enumerate(labels) if label == name]
            if len(group) > 1:
                for n, i in enumerate(group, start=1):
                    labels[i] = f"{name} ({n})"
    kept = [(str(lbl), f) for lbl, f in zip(labels, fields) if f is not None]
    if not kept:
        raise ConfigurationError(
            f"{fname}: no fields to compare — pass one Field per model, as a "
            f"list or as a {{label: field}} dict.",
            remediation="Pass at least one Field; entries that are None are "
                        "dropped as models that did not run.")
    for name, f in kept:
        if not isinstance(f, Field):
            raise ConfigurationError(
                f"{fname}: {name!r} is a {type(f).__name__}, not a Field.")
    means, stds = [], []
    for name, f in kept:
        # A range cut (no depth axis) is used as it is, as the pair metric
        # uses it; ``depth`` then selects none of its cells.
        if 'depth' in f.coords:
            cut = f.at(depth=depth)
        else:
            cut = f
            at = cut.pinned.get('depth')
            if at is None or not np.isclose(float(at), float(depth),
                                            rtol=1e-6, atol=1e-6):
                warnings.warn(
                    f"{fname}: {name!r} has no depth axis (a range cut"
                    + ("" if at is None else f" read at {float(at):g} m")
                    + f"), so depth={depth:g} m selects none of its cells; "
                    f"its statistics are over the cut as given.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        spread = [axis for axis, values in cut.coords.items()
                  if np.size(values) > 1 and axis != 'range']
        if spread:
            raise ConfigurationError(
                f"{fname}: {name!r} cut at depth={depth:g} m spans {spread}; "
                f"the statistics are over range only.",
                remediation=f"Select one value of each first, e.g. "
                            f"field.at({spread[0]}=...).")
        level = np.asarray(cut.dB, dtype=float)
        level = level[np.isfinite(level)]
        means.append(float(np.mean(level)) if level.size else float('nan'))
        stds.append(float(np.std(level)) if level.size else float('nan'))
    n = len(kept)
    rms = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            (name_i, f_i), (name_j, f_j) = kept[i], kept[j]
            if f_i.kind != f_j.kind:
                warnings.warn(
                    f"{fname}: {name_i!r} is a {f_i.kind!r} field and "
                    f"{name_j!r} a {f_j.kind!r} field, different physical "
                    f"quantities, so their RMS difference is not an "
                    f"agreement metric; that entry is NaN.",
                    ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
                rms[i, j] = rms[j, i] = np.nan
                continue
            rms[i, j] = rms[j, i] = tl_rmse_on_shared_ranges(
                f_i, f_j, depth=depth)
    return FieldStatistics(labels=tuple(name for name, _ in kept),
                           mean_dB=np.array(means), std_dB=np.array(stds),
                           rms_dB=rms, depth=float(depth),
                           kinds=tuple(f.kind for _, f in kept),
                           model_source=joint_model_source(
                               f for _, f in kept),
                           data_sources=dedupe_records(
                               record for _, f in kept
                               for record in f.data_sources))


__all__ = ["tl_rmse", "tl_max_error", "tl_bias",
           "tl_rmse_on_shared_ranges", "tl_difference", "same_grid",
           "field_statistics", "FieldStatistics"]
