"""Passive and active sonar equations (Urick 1983, Ch. 2; Etter Ch. 11).

All terms are in decibels. The terms are Urick's sonar parameters
(reproduced in Etter, Table 11.1) and the combinations follow Etter,
Table 11.2 (echo signal level, signal excess, figure of merit), with the
implementation loss ``L_sp`` added:

* Echo level (active):            ``EL = SL - 2*TL + TS``
* Noise background:               ``NL - DI`` (or ``NL - AG``)
* Passive signal excess:          ``SE = SL - TL - (NL - DI) - DT - L_sp``
* Active, noise-limited:          ``SE = SL - 2*TL + TS - (NL - DI) - DT - L_sp``
* Active, reverberation-limited:  ``SE = SL - 2*TL + TS - RL - DT - L_sp``
* Figure of merit (passive):      ``FOM = SL - (NL - DI) - DT - L_sp``
* Transition curve:               ``P_D = Phi(SE / sigma)`` (Urick Fig. 12.10)

``SE = 0`` means the detector achieves its design ``(P_D, P_F)`` operating
point. ``DT`` is the detection threshold (recognition differential) — see
:mod:`uacpy.sonar.detection`. ``L_sp`` is the optional implementation loss
(``processing_loss_dB``); ``AG`` optionally replaces ``DI`` for
non-isotropic noise.

``SL``, ``NL`` and ``RL`` must all share one band reference — see
:func:`noise_background`, which states the rule for the whole module.

:class:`SonarBudget` holds the terms of one budget (everything but the TL)
and evaluates them through the array functions above; the ``*_field``
variants (:func:`passive_signal_excess_field`,
:func:`active_signal_excess_field`) build one at the source level a model TL
:class:`~uacpy.core.results.Field` carries and evaluate it over that field,
so performance maps over ``(depth, range)`` come straight from a propagation
run.
:func:`transition_probability_field` and :func:`detection_ranges_field`
are the Field forms of :func:`transition_probability` and
:func:`detection_ranges`.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Optional, Union

import numpy as np

from uacpy.core.acoustics.levels import sum_levels_dB
from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)
from uacpy.core._validate import (
    normalize_axis, require_positive_finite_scalar)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.results import Field


def echo_level(source_level_dB, tl_dB, target_strength_dB):
    """Return the active echo level ``SL - 2*TL + TS`` at the receiver, dB.

    Parameters
    ----------
    source_level_dB : float or array_like
        Source level SL, dB re 1 µPa² m², in the band reference of the noise
        and reverberation levels.
    tl_dB : float or array_like
        One-way transmission loss TL, dB.
    target_strength_dB : float or array_like
        Target strength TS, dB re 1 m².

    Returns
    -------
    float or ndarray
        Echo level, dB, the broadcast shape.

    See Also
    --------
    active_signal_excess : The echo level against its background.

    Examples
    --------
    >>> from uacpy.sonar import echo_level
    >>> float(echo_level(200.0, 60.0, 10.0))
    90.0
    """
    return (np.asarray(source_level_dB, float)
            - 2.0 * np.asarray(tl_dB, float)
            + np.asarray(target_strength_dB, float))[()]


def noise_background(noise_level_dB, directivity_index_dB=None, *, array_gain_dB=None):
    """Return the noise masking background ``NL - DI``, or ``NL - AG``, dB.

    ``NL`` shares its band reference with the ``SL`` and ``RL`` it is
    differenced against: all spectral levels, or all band levels.

    Parameters
    ----------
    noise_level_dB : float or array_like
        Noise level NL, dB, in the band reference of the source level.
    directivity_index_dB : float or array_like, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI against noise (never against RL);
        refused beside a DI. Default is None: DI is used.

    Returns
    -------
    float or ndarray
        The background, dB.

    Raises
    ------
    ConfigurationError
        Without a code: both ``directivity_index_dB`` and ``array_gain_dB``.

    See Also
    --------
    uacpy.noise.WenzNoise.band_level : A band level from a spectral noise model.
    detection_threshold_energy : A threshold valid for a matched pair.

    Examples
    --------
    >>> from uacpy.sonar import noise_background
    >>> float(noise_background(70.0, 15.0)), float(noise_background(70.0, array_gain_dB=12.0))
    (55.0, 58.0)
    """
    if array_gain_dB is not None:
        if directivity_index_dB is not None:
            raise ConfigurationError(
                "noise_background: pass either directivity_index_dB or "
                "array_gain_dB, not both — AG replaces DI. Got "
                f"directivity_index_dB={directivity_index_dB!r} and "
                f"array_gain_dB={array_gain_dB!r}."
            )
        return np.asarray(noise_level_dB, float) - np.asarray(array_gain_dB, float)
    di = 0.0 if directivity_index_dB is None else directivity_index_dB
    return np.asarray(noise_level_dB, float) - np.asarray(di, float)


def passive_signal_excess(
    source_level_dB, tl_dB, noise_level_dB, directivity_index_dB=None, *,
    detection_threshold_dB, array_gain_dB=None, processing_loss_dB=0.0,
):
    """Return the passive signal excess ``SE = SL - TL - (NL - DI) - DT - L_sp``, dB.

    ``SE >= 0`` means the detector achieves the ``(P_D, P_F)`` its DT was
    designed at; ``source_level_dB`` is the target's radiated level.

    Parameters
    ----------
    source_level_dB : float or array_like
        Source level SL, dB re 1 µPa² m², in the band reference of the noise
        and reverberation levels.
    tl_dB : float or array_like
        One-way transmission loss TL, dB.
    noise_level_dB : float or array_like
        Noise level NL, dB, in the band reference of the source level.
    directivity_index_dB : float or array_like, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI against noise (never against RL);
        refused beside a DI. Default is None: DI is used.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Returns
    -------
    float or ndarray
        Signal excess, dB, the broadcast shape.

    Raises
    ------
    ConfigurationError
        Without a code: both ``directivity_index_dB`` and
        ``array_gain_dB``; a Field in place of an array (the ``*_field``
        function takes it).

    See Also
    --------
    passive_signal_excess_field : The same over a model TL Field.
    SonarBudget : The terms held once, evaluated on any TL.

    Examples
    --------
    >>> from uacpy.sonar import passive_signal_excess
    >>> float(passive_signal_excess(160.0, 70.0, 60.0, detection_threshold_dB=10.0))
    20.0
    """
    _reject_field(tl_dB, 'passive_signal_excess', 'tl_dB',
                  'passive_signal_excess_field')
    received = np.asarray(source_level_dB, float) - np.asarray(tl_dB, float)
    background = noise_background(noise_level_dB, directivity_index_dB,
                                  array_gain_dB=array_gain_dB)
    with np.errstate(invalid='ignore'):
        se = (received - background
              - np.asarray(detection_threshold_dB, float)
              - np.asarray(processing_loss_dB, float))
    return _undetectable_without_signal(se, received)


def active_signal_excess(
    source_level_dB,
    tl_dB,
    target_strength_dB,
    *,
    detection_threshold_dB,
    noise_level_dB=None,
    directivity_index_dB=None,
    reverberation_level_dB=None,
    array_gain_dB=None,
    processing_loss_dB=0.0,
):
    """Return the active signal excess, dB, noise- or reverberation-limited.

    ``SE = SL - 2*TL + TS - B - DT - L_sp``, ``B`` the noise background
    ``NL - DI``, the reverberation level ``RL``, or their incoherent sum.

    Parameters
    ----------
    source_level_dB : float or array_like
        Source level SL, dB re 1 µPa² m², in the band reference of the noise
        and reverberation levels.
    tl_dB : float or array_like
        One-way transmission loss TL, dB.
    target_strength_dB : float or array_like
        Target strength TS, dB re 1 m².
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    noise_level_dB : float or array_like, optional
        Noise level NL, dB: the noise-limited budget; with RL the two add
        incoherently. Default is None: none.
    directivity_index_dB : float or array_like, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    reverberation_level_dB : float or array_like, optional
        Reverberation level RL, dB: the reverberation-limited budget. Default
        is None: none.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI against noise (never against RL);
        refused beside a DI. Default is None: DI is used.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Returns
    -------
    float or ndarray
        Signal excess, dB, the broadcast shape.

    Raises
    ------
    ConfigurationError
        Without a code: both ``directivity_index_dB`` and
        ``array_gain_dB``; a Field in place of an array (the ``*_field``
        function takes it). Neither ``noise_level_dB`` nor
        ``reverberation_level_dB``; either of length zero.

    See Also
    --------
    active_signal_excess_field : The same over a model TL Field.
    uacpy.sonar.boundary_reverberation : An RL per range.
    echo_level : The echo term.

    Examples
    --------
    >>> from uacpy.sonar import active_signal_excess
    >>> round(float(active_signal_excess(220.0, 70.0, 10.0, detection_threshold_dB=10.0,
    ...                                  noise_level_dB=70.0, directivity_index_dB=20.0)), 2)
    30.0
    """
    _reject_field(tl_dB, 'active_signal_excess', 'tl_dB',
                  'active_signal_excess_field')
    if noise_level_dB is None and reverberation_level_dB is None:
        raise ConfigurationError(
            "active_signal_excess: provide noise_level_dB and/or reverberation_level_dB."
        )
    # A zero-length background broadcasts every other term of the budget
    # away: the result would be an empty array, silently.
    for name, level in (('noise_level_dB', noise_level_dB),
                        ('reverberation_level_dB', reverberation_level_dB)):
        if level is not None and np.size(level) == 0:
            raise ConfigurationError(
                f"active_signal_excess: received a zero-length {name} array; "
                f"every term of the budget must carry at least one sample.",
                remediation=f"Pass {name} as a scalar or an array matching "
                            f"the other terms, or leave it None.")
    el = echo_level(source_level_dB, tl_dB, target_strength_dB)
    backgrounds = []
    if noise_level_dB is not None:
        backgrounds.append(noise_background(noise_level_dB, directivity_index_dB,
                                            array_gain_dB=array_gain_dB))
    if reverberation_level_dB is not None:
        backgrounds.append(np.asarray(reverberation_level_dB, float))
    # The backgrounds add incoherently; an empty budget (no noise and no
    # reverberation) is refused above.
    background = sum_levels_dB(*backgrounds)
    with np.errstate(invalid='ignore'):
        se = (el - background - np.asarray(detection_threshold_dB, float)
              - np.asarray(processing_loss_dB, float))
    return _undetectable_without_signal(se, el)


def figure_of_merit(
    source_level_dB, noise_level_dB, directivity_index_dB=None, *,
    detection_threshold_dB, array_gain_dB=None, processing_loss_dB=0.0,
):
    """Return the figure of merit ``FOM = SL - (NL - DI) - DT - L_sp``, dB.

    The largest one-way TL a passive sonar tolerates, or two-way TL an active
    one does when ``TS = 0``.

    Parameters
    ----------
    source_level_dB : float or array_like
        Source level SL, dB re 1 µPa² m², in the band reference of the noise
        level.
    noise_level_dB : float or array_like
        Noise level NL, dB, in the band reference of the source level.
    directivity_index_dB : float or array_like, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI against noise (never against RL);
        refused beside a DI. Default is None: DI is used.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Returns
    -------
    float or ndarray
        FOM, dB.

    Raises
    ------
    ConfigurationError
        Without a code: both ``directivity_index_dB`` and ``array_gain_dB``.

    See Also
    --------
    SonarBudget.figure_of_merit : The FOM of a held budget, active included.
    detection_ranges : Where a TL curve crosses it.

    Examples
    --------
    >>> from uacpy.sonar import figure_of_merit
    >>> float(figure_of_merit(160.0, 60.0, 10.0, detection_threshold_dB=10.0))
    100.0
    """
    return (
        np.asarray(source_level_dB, float)
        - noise_background(noise_level_dB, directivity_index_dB,
                           array_gain_dB=array_gain_dB)
        - np.asarray(detection_threshold_dB, float)
        - np.asarray(processing_loss_dB, float)
    )


def _tl_array_from_field(tl_field, who: str) -> np.ndarray:
    """One-way TL (dB) at the field's grid, from a real-dB or complex Field.

    The field must carry a propagation loss: ``Field.kind`` names the
    quantity, so a received level (already ``SL - TL``), a signal excess (the
    output of this budget) or a reverberation loss (a different loss) is
    refused rather than read as TL — each is a dB grid that would pass for one.

    A coherent field's TL carries the interference fringes a detection budget
    should not see; it is accepted with a warning naming the incoherent
    routes. Whether it is coherent is :attr:`Field.coherent`'s answer, the
    one decider the package has: it reads a producer's stamp first (an
    incoherent ``superpose`` of coherent sources and
    :meth:`~Field.broadband_loss` say ``False``), then a phase reference (a
    ``BROADBAND`` result sliced at one frequency) or a ``COHERENT_TL`` run
    mode (OAST's coherent TL, stored as real dB). A derived Field inherits
    the answer, so coherent pressure after :meth:`~Field.to_dB` is still
    coherent.
    """
    if not isinstance(tl_field, Field):
        raise ConfigurationError(
            f"{who}: expected a Field, got {type(tl_field).__name__}."
        )
    if 'time' in tl_field.coords:
        raise ConfigurationError(
            f"{who}: a time-domain Field is not transmission "
            "loss; pass a TL / pressure Field (e.g. from "
            f"run_mode=COHERENT_TL). Got axes {list(tl_field.coords)}."
        )
    tl_field._require_family(
        who, "the one-way transmission loss the budget reads",
        remediation=("Pass the propagation result itself (a model run, or "
                     "Field.broadband_loss()). A 'level' field is SL - TL "
                     "already; a 'signal_excess' field is what this "
                     "function returns."))
    # Checked before coherence: a field that holds no transmission loss is
    # refused outright, without the coherent-TL advice first.
    tl_field._require_dB_form(who)
    if tl_field.coherent:
        warnings.warn(
            f"{who}: tl_field is coherent TL, so it carries the "
            f"interference fringes, and a detection range read off it can "
            f"land on a constructive fringe past the last reliable crossing. "
            f"Run with run_mode=RunMode.INCOHERENT_TL, or pass "
            f"Field.broadband_loss(), for a budget; filter this warning when "
            f"the coherent field is intended.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    return tl_field.dB


def _require_se_field(se_field, who: str, *, remediation: str) -> None:
    """Raise unless ``se_field`` is a signal-excess :class:`Field`.

    Every dB grid passes for signal excess by its values alone: a TL of
    60 dB read as SE is +60 dB of excess, so a detection range of ``inf``
    and ``P_D = 1``. ``Field.kind`` is what tells them apart.
    """
    if not isinstance(se_field, Field):
        raise ConfigurationError(
            f"{who}: expected a Field, got {type(se_field).__name__}.")
    if se_field.kind != 'signal_excess':
        raise ConfigurationError(
            f"{who}: se_field is a {se_field.kind!r} field, not signal "
            f"excess — its dB values would be read as SE, and a TL of "
            f"60 dB as +60 dB of excess.",
            remediation=remediation)


def _reject_field(value, who: str, label: str, twin: str) -> None:
    """Raise a typed error naming ``twin`` when ``value`` is a ``Field``.

    The scalar sonar-equation functions take arrays and the ``*_field``
    functions take a :class:`~uacpy.core.results.Field`; handing a Field to the
    scalar one reaches ``float()`` and raises
    ``TypeError: float() argument must be … not 'Field'``, which names neither
    the argument nor the function one suffix away.
    """
    if isinstance(value, Field):
        raise ConfigurationError(
            f"{who}: {label} is a Field; this function takes dB arrays. "
            f"Use {twin}(...) for a Field, or pass np.asarray(field.dB, "
            f"float) as {label} to stay here (field.dB is the loss in dB; the "
            f"raw payload is complex pressure).")


def _require_scalar_dB(value, who: str, label: str) -> float:
    """Validate a sonar-budget term documented as a scalar and return it.

    ``reverberation_level_dB`` is the one term of the budget that may be
    per-range; the rest are scalars. Without this check an array would reach
    ``float()`` at the budget dict *after* the signal excess is computed,
    raising ``TypeError: only 0-dimensional arrays can be converted to
    Python scalars`` — no function name, no argument name, and the work
    thrown away.
    A ``None`` or non-finite term is refused: ``float(None)`` through numpy
    is ``nan``, which would turn every cell of the budget into ``nan``.
    """
    if value is None:
        raise ConfigurationError(
            f"{who}: {label} is None; the budget needs a finite dB level.")
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 0:
        raise ConfigurationError(
            f"{who}: {label} must be a scalar dB level; got shape "
            f"{arr.shape}. reverberation_level_dB is the one per-range term of "
            f"this budget — for a range-varying background, pass the profile "
            f"there, or evaluate the field once per {label} value.")
    if not np.isfinite(arr):
        raise ConfigurationError(
            f"{who}: {label} must be a finite dB level; got {float(arr)!r}.")
    return float(arr)


def _require_per_range(values: np.ndarray, tl_field, who: str) -> None:
    """Refuse a 1-D per-range ``reverberation_level_dB`` that does not run
    along ``tl_field``'s range axis."""
    if 'range' not in tl_field.coords:
        raise ConfigurationError(
            f"{who}: per-range reverberation_level_dB requires the Field "
            f"to carry a 'range' axis; got {list(tl_field.coords)}."
        )
    n_r = tl_field.coords['range'].size
    if values.size != n_r:
        raise ConfigurationError(
            f"{who}: reverberation_level_dB length ({values.size}) must "
            f"match the field's range axis ({n_r})"
        )


def _undetectable_without_signal(se, signal):
    """``se`` set to ``-inf`` wherever ``signal``, the level the receiver
    gets from the target (``SL - TL`` passive, the echo level active), is
    ``-inf``: a signal that carries no energy is undetectable whatever the
    background, a background of ``-inf`` included, where the difference
    alone would be ``-inf - -inf``, NaN, the package's no-data value."""
    return np.where(np.isneginf(signal), -np.inf, se)[()]


def _spawn_se_field(tl_field, se: np.ndarray, budget: dict) -> Field:
    """Wrap ``se`` in a Field carrying the TL field's identity, the band
    it averaged and its no-mode bins, and the budget
    (:meth:`SonarBudget.to_dict`) as its ``sonar_budget``.

    The ``kind`` matters: signal excess is dB but it is not pressure and
    not a loss, so leaving it to derive would both mislabel it and make
    :meth:`Field.max` report the *worst* cell as the best. The map's
    ``source_level_dB`` is the budget's, the level it was computed at,
    whatever the TL field's run recorded."""
    kwargs = tl_field.id_kwargs()
    kwargs['source_level_dB'] = budget['source_level_dB']
    kwargs['kind'] = 'signal_excess'
    # A complex TL field's unit is Pa; the excess built from it is dB.
    kwargs['unit'] = 'dB'
    return Field(
        data=np.asarray(se, dtype=float),
        coords={k: v.copy() for k, v in tl_field.coords.items()},
        pinned=dict(tl_field.pinned),
        band=tl_field.band,
        no_mode_bins=tl_field.no_mode_bins,
        sonar_budget=budget,
        **kwargs,
    )


def _require_gain_fits(gain: np.ndarray, tl_dB, who: str) -> None:
    """Refuse an array ``array_gain_dB`` that does not broadcast to the TL
    grid.

    A beamformer's realised gain is a grid whenever the signal is not a
    single plane wave: in a waveguide each trapped mode arrives at its own
    grazing angle, so the share of the signal a beam collects changes with
    target depth and range. Such a grid must cover the TL grid it is
    evaluated against.
    """
    try:
        fits = (np.broadcast_shapes(gain.shape, np.shape(tl_dB))
                == np.shape(tl_dB))
    except ValueError:
        fits = False
    if not fits:
        raise ConfigurationError(
            f"{who}: array_gain_dB must be a scalar dB gain, or an array "
            f"broadcasting to the TL grid {np.shape(tl_dB)}; got shape "
            f"{gain.shape}. A per-sample AG is what a beamformer realises on "
            f"a modelled field — see Field.data for the grid it must match."
        )


_BUDGET_MODES = ('passive', 'active')


def _budget_terms(who: str, mode, source_level_dB, detection_threshold_dB,
                  noise_level_dB=None, target_strength_dB=None,
                  reverberation_level_dB=None, directivity_index_dB=None,
                  array_gain_dB=None, processing_loss_dB=0.0) -> dict:
    """The terms of one sonar budget, checked, in the form
    :class:`SonarBudget` holds them; every refusal names ``who``.

    The scalar terms become floats. ``reverberation_level_dB`` becomes a
    float or a read-only 1-D per-range array, ``array_gain_dB`` a float or a
    read-only array of any shape (a grid is checked against the TL grid it
    is evaluated on, which is not known here)."""
    if mode not in _BUDGET_MODES:
        raise ConfigurationError(
            f"{who}: mode must be 'passive' or 'active'; got {mode!r}.")
    if mode == 'passive':
        active_only = [name for name, value in (
            ('target_strength_dB', target_strength_dB),
            ('reverberation_level_dB', reverberation_level_dB))
            if value is not None]
        if active_only:
            one = len(active_only) == 1
            raise ConfigurationError(
                f"{who}: {' and '.join(active_only)} "
                f"{'belongs' if one else 'belong'} to an active (echo) "
                f"budget; a passive budget takes "
                f"{'no target strength or reverberation level' if one else 'neither'}.",
                remediation="Pass mode='active' for an echo budget, or leave "
                            "the active terms out of a passive one.")
    if noise_level_dB is not None:
        noise_level_dB = _require_scalar_dB(noise_level_dB, who,
                                            'noise_level_dB')
    source_level_dB = _require_scalar_dB(source_level_dB, who,
                                         'source_level_dB')
    if target_strength_dB is not None:
        target_strength_dB = _require_scalar_dB(target_strength_dB, who,
                                                'target_strength_dB')
    detection_threshold_dB = _require_scalar_dB(
        detection_threshold_dB, who, 'detection_threshold_dB')
    processing_loss_dB = _require_scalar_dB(processing_loss_dB, who,
                                            'processing_loss_dB')
    if directivity_index_dB is not None:
        directivity_index_dB = _require_scalar_dB(
            directivity_index_dB, who, 'directivity_index_dB')
    if reverberation_level_dB is not None:
        rl = np.array(reverberation_level_dB, dtype=float)
        if rl.ndim > 1:
            raise ConfigurationError(
                f"{who}: reverberation_level_dB must be a scalar or a 1-D "
                f"per-range array; got shape {rl.shape}.")
        if rl.ndim == 0:
            reverberation_level_dB = float(rl)
        else:
            rl.setflags(write=False)
            reverberation_level_dB = rl
    if array_gain_dB is not None:
        ag = np.array(array_gain_dB, dtype=float)
        if ag.ndim == 0:
            array_gain_dB = float(ag)
        else:
            ag.setflags(write=False)
            array_gain_dB = ag
    if mode == 'passive' and noise_level_dB is None:
        raise ConfigurationError(
            f"{who}: a passive budget needs noise_level_dB, the background "
            f"the target's radiated level is detected against.")
    if mode == 'active' and target_strength_dB is None:
        raise ConfigurationError(
            f"{who}: an active budget needs target_strength_dB, the echo "
            f"the target returns.")
    if mode == 'active' and noise_level_dB is None \
            and reverberation_level_dB is None:
        raise ConfigurationError(
            f"{who}: provide noise_level_dB and/or reverberation_level_dB.")
    return dict(mode=mode, source_level_dB=source_level_dB,
                detection_threshold_dB=detection_threshold_dB,
                noise_level_dB=noise_level_dB,
                target_strength_dB=target_strength_dB,
                reverberation_level_dB=reverberation_level_dB,
                directivity_index_dB=directivity_index_dB,
                array_gain_dB=array_gain_dB,
                processing_loss_dB=processing_loss_dB)


def _level_span(values: np.ndarray, unit: str = 'dB') -> str:
    """``'6-14 dB (median 10 dB) over 35 samples'`` for an array term."""
    return (f"{np.nanmin(values):g}-{np.nanmax(values):g} {unit} (median "
            f"{np.nanmedian(values):g} {unit}) over {values.size} samples")


@dataclasses.dataclass(frozen=True, eq=False)
class SonarBudget(ExportRecord):
    """The terms of one sonar-equation budget: everything but the transmission loss.

    ``'passive'`` is ``SE = SL - TL - (NL - DI) - DT - L_sp``, ``'active'``
    ``SE = SL - 2*TL + TS - B - DT - L_sp`` as :func:`active_signal_excess`.
    Every term is keyword-only and dB, in one band reference, checked when the
    budget is built.

    Parameters
    ----------
    mode : {'passive', 'active'}
        The equation.
    source_level_dB : float
        SL at 1 m: the target's radiated level, or the projector's.
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    noise_level_dB : float, optional
        NL; required by a passive budget, an active one needs it or RL or
        both. Default is None.
    target_strength_dB : float, optional
        TS; required by an active budget, refused by a passive one. Default is
        None.
    reverberation_level_dB : float or array_like, optional
        RL, active only: a scalar or a 1-D per-range array, stored read-only.
        Default is None.
    directivity_index_dB : float, optional
        DI. Default is None: 0 dB.
    array_gain_dB : float or array_like, optional
        AG, replacing DI against noise: one number, or a grid over the TL grid,
        stored read-only. Default is None.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``mode``; a term missing or not belonging
        to the mode; a term ``None``, not finite or not a scalar where a scalar
        is due; an RL array not 1-D.

    See Also
    --------
    passive_signal_excess : The passive budget on arrays.
    active_signal_excess : The active budget on arrays.

    Notes
    -----
    It exports as every record does: ``to_dict`` / ``from_dict`` (an array
    term as an array), ``to_xarray`` / ``from_xarray``, ``to_netcdf`` /
    ``from_netcdf`` (the terms as the ``uacpy_fields`` attribute). A
    signal-excess Field records ``to_dict()`` as its ``sonar_budget``.

    Examples
    --------
    >>> from uacpy.sonar import SonarBudget
    >>> budget = SonarBudget('passive', source_level_dB=160.0,
    ...                      noise_level_dB=60.0, detection_threshold_dB=10.0)
    >>> float(budget.signal_excess(70.0)), float(budget.figure_of_merit())
    (20.0, 90.0)
    """

    mode: str
    _: dataclasses.KW_ONLY
    source_level_dB: float
    detection_threshold_dB: float
    noise_level_dB: Optional[float] = None
    target_strength_dB: Optional[float] = None
    reverberation_level_dB: Union[float, np.ndarray, None] = None
    directivity_index_dB: Optional[float] = None
    array_gain_dB: Union[float, np.ndarray, None] = None
    processing_loss_dB: float = 0.0

    #: The terms that may be arrays. ``_budget_terms`` stores an array term
    #: read-only and a number as a number, so the record's own checks run
    #: in place of the base class's freeze, which would turn a number into
    #: a 0-d array.
    _ARRAY_FIELDS = ('reverberation_level_dB', 'array_gain_dB')

    def __post_init__(self):
        self._set_terms(_budget_terms('SonarBudget', **self._terms()))

    @classmethod
    def _checked(cls, who: str, **terms) -> 'SonarBudget':
        """The budget of ``terms``, its refusals naming ``who`` (the
        public function the terms were passed to)."""
        return cls(**_budget_terms(who, **terms))

    def _terms(self) -> dict:
        return {f.name: getattr(self, f.name)
                for f in dataclasses.fields(self)}

    def _set_terms(self, terms: dict) -> None:
        for name, value in terms.items():
            object.__setattr__(self, name, value)

    def __setstate__(self, state):
        # Unpickling hands arrays back writeable; the terms are read-only.
        self._set_terms(state)
        for value in state.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def signal_excess(self, tl_dB, *, range_axis=-1):
        """Return the signal excess (dB) at each one-way TL of ``tl_dB``.

        :func:`passive_signal_excess` or :func:`active_signal_excess` with this
        budget's terms; an ``array_gain_dB`` grid broadcasts against ``tl_dB``.

        Parameters
        ----------
        tl_dB : float or array_like
            One-way transmission loss TL, dB.
        range_axis : int, optional
            The axis of ``tl_dB`` a per-range ``reverberation_level_dB`` runs
            along. Default is -1.

        Returns
        -------
        float or ndarray
            Signal excess, dB.

        Raises
        ------
        ConfigurationError
            Without a code: both ``directivity_index_dB`` and
            ``array_gain_dB``; a Field in place of an array (the ``*_field``
            function takes it). A ``range_axis`` outside ``tl_dB``.
        """
        _reject_field(tl_dB, 'SonarBudget.signal_excess', 'tl_dB',
                      'SonarBudget.signal_excess_field')
        rl = self.reverberation_level_dB
        ndim = np.ndim(tl_dB)
        if isinstance(rl, np.ndarray) and ndim > 0:
            axis = range_axis + ndim if range_axis < 0 else range_axis
            if not 0 <= axis < ndim:
                raise ConfigurationError(
                    f"SonarBudget.signal_excess: range_axis={range_axis} is "
                    f"outside a {ndim}-D tl_dB.")
            shape = [1] * ndim
            shape[axis] = rl.size
            rl = rl.reshape(shape)
        if self.mode == 'passive':
            return passive_signal_excess(
                self.source_level_dB, tl_dB, self.noise_level_dB,
                directivity_index_dB=self.directivity_index_dB,
                detection_threshold_dB=self.detection_threshold_dB,
                array_gain_dB=self.array_gain_dB,
                processing_loss_dB=self.processing_loss_dB,
            )
        return active_signal_excess(
            self.source_level_dB, tl_dB, self.target_strength_dB,
            noise_level_dB=self.noise_level_dB,
            directivity_index_dB=self.directivity_index_dB,
            reverberation_level_dB=rl,
            detection_threshold_dB=self.detection_threshold_dB,
            array_gain_dB=self.array_gain_dB,
            processing_loss_dB=self.processing_loss_dB,
        )

    def figure_of_merit(self):
        """Return the largest loss (dB) this budget tolerates, the TL at which ``SE = 0``.

        Passive, the one-way TL; active, the two-way ``2*TL``, which is
        ``SL + TS - B - DT - L_sp``, per range when RL is.

        Returns
        -------
        float or ndarray
            FOM, dB; a grid for an ``array_gain_dB`` grid.

        Raises
        ------
        ConfigurationError
            Without a code: both ``directivity_index_dB`` and ``array_gain_dB``.
        """
        if self.mode == 'passive':
            return figure_of_merit(
                self.source_level_dB, self.noise_level_dB,
                self.directivity_index_dB,
                detection_threshold_dB=self.detection_threshold_dB,
                array_gain_dB=self.array_gain_dB,
                processing_loss_dB=self.processing_loss_dB,
            )
        return self.signal_excess(0.0)

    def signal_excess_field(self, tl_field) -> Field:
        """Return this budget over a model TL Field, at this budget's own source level.

        The map :func:`passive_signal_excess_field` or
        :func:`active_signal_excess_field` gives, whatever level ``tl_field`` carries.

        Parameters
        ----------
        tl_field : Field
            One-way TL of any model run.

        Returns
        -------
        Field
            Signal excess, dB, ``kind='signal_excess'``, on the TL field's grid;
            ``SE >= 0`` is detectable. ``sonar_budget`` is the budget's
            ``to_dict()``, ``source_level_dB`` its SL.

        Raises
        ------
        ConfigurationError
            ``field.not_pressure``; without a code: not a Field, a time-domain
            Field, an RL that does not run along the field's range axis.

        Warns
        -----
        ValidityWarning
            A coherent ``tl_field``: its interference fringes move the detection
            range.
        """
        who = 'SonarBudget.signal_excess_field'
        return _signal_excess_map(
            tl_field, _tl_array_from_field(tl_field, who), self, who)

    def summary(self) -> str:
        """Return one line naming each supplied term, an array term by its span.

        Returns
        -------
        str
            ``'<mode>: SL 160 dB, NL 60 dB, ...'``.
        """
        labels = (('source_level_dB', 'SL'), ('noise_level_dB', 'NL'),
                  ('target_strength_dB', 'TS'),
                  ('reverberation_level_dB', 'RL'),
                  ('directivity_index_dB', 'DI'), ('array_gain_dB', 'AG'),
                  ('detection_threshold_dB', 'DT'),
                  ('processing_loss_dB', 'L_sp'))
        bits = []
        for name, label in labels:
            value = getattr(self, name)
            if value is None:
                continue
            bits.append(f"{label} {_level_span(value)}"
                        if isinstance(value, np.ndarray)
                        else f"{label} {value:g} dB")
        return f"{self.mode}: " + ', '.join(bits)

    def __eq__(self, other):
        # Term by term: an array term equals an array of the same shape and
        # values only, never a number.
        if type(other) is not type(self):
            return NotImplemented
        mine, theirs = self._terms(), other._terms()
        return all(
            np.array_equal(mine[name], theirs[name])
            if isinstance(mine[name], np.ndarray)
            or isinstance(theirs[name], np.ndarray)
            else mine[name] == theirs[name]
            for name in mine)

    def __hash__(self):
        return hash(tuple(
            (name, (value.shape, value.tobytes())
             if isinstance(value, np.ndarray) else value)
            for name, value in self._terms().items()))


def _field_source_level(tl_field, who: str) -> float:
    """The source level ``tl_field`` carries
    (:attr:`~uacpy.core.results.Field.source_level_dB`, the
    ``Source(source_level_dB=...)`` of its run), refused when it carries
    none: the level the ``*_field`` functions evaluate their budget at."""
    source_level_dB = tl_field.source_level_dB
    if source_level_dB is None:
        raise ConfigurationError(
            f"{who}: tl_field carries no source level to evaluate the "
            f"budget at.",
            remediation="Set Source(source_level_dB=...) on the run so its "
                        "results carry it, or state the level on a budget: "
                        "SonarBudget(mode, source_level_dB=...)"
                        ".signal_excess_field(tl_field).",
            code='field.no_source_level', parameter='source_level_dB')
    return source_level_dB


def _signal_excess_map(tl_field, tl_dB, budget: SonarBudget,
                       who: str) -> Field:
    """``budget`` evaluated over the TL grid of ``tl_field``, as a
    signal-excess Field recording ``budget.to_dict()``."""
    if isinstance(budget.reverberation_level_dB, np.ndarray):
        _require_per_range(budget.reverberation_level_dB, tl_field, who)
    if isinstance(budget.array_gain_dB, np.ndarray):
        _require_gain_fits(budget.array_gain_dB, tl_dB, who)
    axes = list(tl_field.coords)
    se = budget.signal_excess(
        tl_dB, range_axis=axes.index('range') if 'range' in axes else -1)
    return _spawn_se_field(tl_field, se, budget.to_dict())


def passive_signal_excess_field(
    tl_field,
    *,
    noise_level_dB,
    detection_threshold_dB,
    directivity_index_dB=None,
    array_gain_dB=None,
    processing_loss_dB=0.0,
) -> Field:
    """Return the passive signal excess over a model TL grid, ``SL - TL - (NL - DI) - DT``.

    The sonar equation at every sample of ``tl_field`` (real dB TL, or complex
    pressure), SL being the source level the field carries.

    Parameters
    ----------
    tl_field : Field
        One-way TL of any model run, carrying its source level; a budget wants
        ``RunMode.INCOHERENT_TL`` or ``Field.broadband_loss()``.
    noise_level_dB : float
        Noise level NL, dB, in the band reference of the source level.
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    directivity_index_dB : float, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI: one number or a grid broadcasting to
        the TL grid, recorded in full. Default is None: DI is used.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Returns
    -------
    Field
        Signal excess, dB, ``kind='signal_excess'``, on the TL field's grid;
        ``SE >= 0`` is detectable. ``sonar_budget`` is the budget's
        ``to_dict()``, ``source_level_dB`` its SL.

    Raises
    ------
    ConfigurationError
        ``field.no_source_level`` (no source level on
        ``tl_field``), ``field.not_pressure`` (a field that is not a
        propagation loss: a level, a signal excess); without a code: not a
        Field, a time-domain Field, the budget refusals of
        :class:`SonarBudget`, an ``array_gain_dB`` grid that does not broadcast
        to the TL grid.

    Warns
    -----
    ValidityWarning
        A coherent ``tl_field``: its interference fringes move the detection
        range.

    See Also
    --------
    SonarBudget.signal_excess_field : The map at another source level.
    transition_probability_field : The map as a detection probability.
    detection_ranges_field : The detection range per depth.
    uacpy.plot.plot_signal_excess : Draws it.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> tl = uacpy.Field(data=np.array([[60.0, 70.0, 95.0], [62.0, 72.0, 100.0]]),
    ...                  coords={'depth': [10.0, 50.0],
    ...                          'range': [1000.0, 2000.0, 3000.0]},
    ...                  unit='dB', source_level_dB=160.0)
    >>> from uacpy.sonar import passive_signal_excess_field
    >>> se = passive_signal_excess_field(tl, noise_level_dB=60.0,
    ...                                  detection_threshold_dB=10.0)
    >>> se.data.tolist()
    [[30.0, 20.0, -5.0], [28.0, 18.0, -10.0]]
    """
    who = 'passive_signal_excess_field'
    tl_dB = _tl_array_from_field(tl_field, who)
    budget = SonarBudget._checked(
        who, mode='passive',
        source_level_dB=_field_source_level(tl_field, who),
        noise_level_dB=noise_level_dB,
        detection_threshold_dB=detection_threshold_dB,
        directivity_index_dB=directivity_index_dB,
        array_gain_dB=array_gain_dB, processing_loss_dB=processing_loss_dB)
    return _signal_excess_map(tl_field, tl_dB, budget, who)


def active_signal_excess_field(
    tl_field,
    *,
    target_strength_dB,
    detection_threshold_dB,
    noise_level_dB=None,
    reverberation_level_dB=None,
    directivity_index_dB=None,
    array_gain_dB=None,
    processing_loss_dB=0.0,
) -> Field:
    """Return the active (monostatic) signal excess over a model TL grid.

    :func:`active_signal_excess` at every sample, the same TL out and back, SL
    being the projector's source level the field carries.

    Parameters
    ----------
    tl_field : Field
        One-way TL of any model run, carrying its source level; a budget wants
        ``RunMode.INCOHERENT_TL`` or ``Field.broadband_loss()``.
    target_strength_dB : float or array_like
        Target strength TS, dB re 1 m².
    detection_threshold_dB : float
        Detection threshold DT, dB, the detector's own; ``0.0`` for the bare
        ``SNR = 0 dB`` boundary.
    noise_level_dB : float, optional
        Noise level NL, dB, in the band reference of SL and RL; this or
        ``reverberation_level_dB`` or both. Default is None.
    reverberation_level_dB : float or array_like, optional
        Reverberation level RL, dB: a scalar, or 1-D along the field's
        ``range`` axis. Default is None.
    directivity_index_dB : float, optional
        Receiving directivity index DI, dB. Default is None: 0 dB.
    array_gain_dB : float or array_like, optional
        Array gain AG, dB, replacing DI against noise, never against RL: one
        number or a grid over the TL grid. Default is None: DI is used.
    processing_loss_dB : float, optional
        Implementation loss L_sp, dB, subtracted from the budget. Default is
        0.0.

    Returns
    -------
    Field
        Signal excess, dB, ``kind='signal_excess'``, on the TL field's grid;
        ``SE >= 0`` is detectable. ``sonar_budget`` is the budget's
        ``to_dict()``, ``source_level_dB`` its SL.

    Raises
    ------
    ConfigurationError
        ``field.no_source_level`` (no source level on
        ``tl_field``), ``field.not_pressure`` (a field that is not a
        propagation loss: a level, a signal excess); without a code: not a
        Field, a time-domain Field, the budget refusals of
        :class:`SonarBudget`, an ``array_gain_dB`` grid that does not broadcast
        to the TL grid, an RL that does not run along the field's range
        axis.

    Warns
    -----
    ValidityWarning
        A coherent ``tl_field``: its interference fringes move the detection
        range.

    See Also
    --------
    passive_signal_excess_field : The passive map.
    uacpy.sonar.boundary_reverberation : RL on ``tl_field.coords['range']``.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> tl = uacpy.Field(data=np.array([[60.0, 70.0, 95.0], [62.0, 72.0, 100.0]]),
    ...                  coords={'depth': [10.0, 50.0],
    ...                          'range': [1000.0, 2000.0, 3000.0]},
    ...                  unit='dB', source_level_dB=160.0)
    >>> from uacpy.sonar import active_signal_excess_field
    >>> se = active_signal_excess_field(tl, target_strength_dB=10.0,
    ...                                 detection_threshold_dB=10.0,
    ...                                 noise_level_dB=0.0)
    >>> se.data[:, 0].tolist()
    [40.0, 36.0]
    """
    who = 'active_signal_excess_field'
    tl_dB = _tl_array_from_field(tl_field, who)
    budget = SonarBudget._checked(
        who, mode='active',
        source_level_dB=_field_source_level(tl_field, who),
        target_strength_dB=target_strength_dB,
        detection_threshold_dB=detection_threshold_dB,
        noise_level_dB=noise_level_dB,
        reverberation_level_dB=reverberation_level_dB,
        directivity_index_dB=directivity_index_dB,
        array_gain_dB=array_gain_dB, processing_loss_dB=processing_loss_dB)
    return _signal_excess_map(tl_field, tl_dB, budget, who)


def transition_probability(signal_excess_dB, *, sigma_dB):
    """Return Urick's transition curve ``P_D = Φ(SE / sigma_dB)`` on signal excess (dB).

    ``Φ`` the standard normal CDF: the detector statistic taken log-normal,
    ``P_D = 0.5`` on ``SE = 0``.

    Parameters
    ----------
    signal_excess_dB : array_like
        Signal excess, dB; NaN stays NaN.
    sigma_dB : float
        Standard deviation of the signal-excess fluctuation, dB, above 0 and
        finite; no default, it is a claim about the channel.

    Returns
    -------
    ndarray
        ``P_D`` in [0, 1], the shape of ``signal_excess_dB``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sigma_dB``); without a code, a Field (the ``_field`` function
        takes it).

    See Also
    --------
    transition_probability_field : Its Field form.
    uacpy.sonar.square_law_detection_probability : ``P_D`` from the detector statistics.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.sonar import transition_probability
    >>> np.round(transition_probability([-5.6, 0.0, 5.6], sigma_dB=5.6), 3).tolist()
    [0.159, 0.5, 0.841]
    """
    from scipy.stats import norm
    if isinstance(signal_excess_dB, Field):
        raise ConfigurationError(
            "transition_probability: signal_excess_dB is a Field; this "
            "function takes dB arrays. Use transition_probability_field(...) "
            "for a signal-excess Field, or pass its .data.")
    sigma = require_positive_finite_scalar(
        sigma_dB, "transition_probability", "sigma_dB", " dB")
    return norm.cdf(np.asarray(signal_excess_dB, dtype=float) / sigma)


def transition_probability_field(se_field, *, sigma_dB) -> Field:
    """Return the detection-probability Field of a signal-excess Field.

    :func:`transition_probability` at every sample: an absolute ``P_D`` only
    when the budget's DT was designed at ``P_D = 0.5``.

    Parameters
    ----------
    se_field : Field
        Signal excess, dB, from :func:`passive_signal_excess_field` or
        :func:`active_signal_excess_field`, any axes.
    sigma_dB : float
        Standard deviation of the signal-excess fluctuation, dB, above 0 and
        finite; no default, it is a claim about the channel.

    Returns
    -------
    Field
        ``P_D`` in [0, 1], ``kind='probability_of_detection'``, on the same
        grid; ``sigma_dB`` records the fluctuation.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sigma_dB``); without a code, not a Field, a field not real signal
        excess in dB.

    See Also
    --------
    uacpy.plot.plot_detection_probability : Draws it.
    uacpy.sonar.probability_of_detection : The Gaussian detector, another model.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> tl = uacpy.Field(data=np.array([[60.0, 70.0, 95.0], [62.0, 72.0, 100.0]]),
    ...                  coords={'depth': [10.0, 50.0],
    ...                          'range': [1000.0, 2000.0, 3000.0]},
    ...                  unit='dB', source_level_dB=160.0)
    >>> from uacpy.sonar import passive_signal_excess_field
    >>> se = passive_signal_excess_field(tl, noise_level_dB=60.0,
    ...                                  detection_threshold_dB=10.0)
    >>> from uacpy.sonar import transition_probability_field
    >>> pd = transition_probability_field(se, sigma_dB=5.6)
    >>> pd.kind, round(float(pd.data[1, 2]), 3)
    ('probability_of_detection', 0.037)
    """
    if isinstance(se_field, Field) and se_field.is_complex:
        raise ConfigurationError(
            "transition_probability_field: field must carry real "
            "signal excess in dB — build it with "
            "passive/active_signal_excess_field. Got dtype "
            f"{se_field.data.dtype}."
        )
    _require_se_field(
        se_field, 'transition_probability_field',
        remediation="Build it with passive_signal_excess_field / "
                    "active_signal_excess_field, which tag their result "
                    "kind='signal_excess'.")
    sigma = require_positive_finite_scalar(
        sigma_dB, "transition_probability_field", "sigma_dB", " dB")
    pd = transition_probability(se_field.data, sigma_dB=sigma)
    kwargs = se_field.id_kwargs()
    # A probability is dimensionless, not dB; inheriting the SE field's unit
    # would put a 0–1 array on a decibel axis.
    kwargs['kind'] = 'probability_of_detection'
    kwargs['unit'] = '1'
    return Field(
        data=pd,
        coords={k: v.copy() for k, v in se_field.coords.items()},
        pinned=dict(se_field.pinned),
        band=se_field.band,
        no_mode_bins=se_field.no_mode_bins,
        sonar_budget=se_field.sonar_budget,
        sigma_dB=sigma,
        **kwargs,
    )


def detection_ranges_field(se_field, *, crossing='outermost'):
    """Return the detection ranges (m) of a signal-excess Field.

    :func:`detection_ranges` reading the range axis and data off the Field:
    one float for a ``['range']`` Field, one per depth for a map.

    Parameters
    ----------
    se_field : Field
        A signal-excess Field with a ``range`` axis.
    crossing : {'outermost', 'first'}, optional
        The largest range still detectable, or the first loss of detection
        from the nearest range. Default is ``'outermost'``.

    Returns
    -------
    float or ndarray
        Detection range, m, per cell of the other axes; ``inf`` beyond the
        grid, NaN where never detectable.

    Raises
    ------
    ConfigurationError
        Without a code: not a signal-excess Field, no ``range`` axis, the
        refusals of :func:`detection_ranges`.

    Warns
    -----
    NumericsWarning
        An ``inf`` where the excess went negative inside the grid.

    See Also
    --------
    detection_ranges : The same on arrays.
    detection_annuli : Every detectable interval.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> tl = uacpy.Field(data=np.array([[60.0, 70.0, 95.0], [62.0, 72.0, 100.0]]),
    ...                  coords={'depth': [10.0, 50.0],
    ...                          'range': [1000.0, 2000.0, 3000.0]},
    ...                  unit='dB', source_level_dB=160.0)
    >>> from uacpy.sonar import passive_signal_excess_field
    >>> se = passive_signal_excess_field(tl, noise_level_dB=60.0,
    ...                                  detection_threshold_dB=10.0)
    >>> from uacpy.sonar import detection_ranges_field
    >>> np.round(detection_ranges_field(se), 1).tolist()
    [2800.0, 2642.9]
    """
    who = 'detection_ranges_field'
    _require_se_field(
        se_field, who,
        remediation="Build it with passive_signal_excess_field / "
                    "active_signal_excess_field, which tag their result "
                    "kind='signal_excess'.")
    coords = list(se_field.coords)
    if 'range' not in coords:
        raise ConfigurationError(
            f"{who}: the Field has no range axis; got axes {coords}.",
            remediation="Pass a signal-excess Field over range (and depth).")
    others = [name for name in coords if name != 'range']
    labels = ((others[0], se_field.coords[others[0]]) if len(others) == 1
              else None)
    return _detection_ranges(se_field.coords['range'],
                             np.asarray(se_field.data, dtype=float),
                             coords.index('range'), crossing, who=who,
                             labels=labels)


def detection_ranges(ranges, *, signal_excess_dB, axis=-1,
                     crossing='outermost'):
    """Return the detection range (m) of each signal-excess-versus-range curve along ``axis``.

    Each slice along ``axis`` is one curve over ``ranges``: a float for one
    curve, the shape of ``signal_excess_dB`` without ``axis`` otherwise.

    Parameters
    ----------
    ranges : array_like
        Ranges, m, 1-D and strictly increasing, shape ``(n_r,)``.
    signal_excess_dB : array_like
        Signal excess, dB, ``n_r`` samples along ``axis``; NaN is no data,
        ``-inf`` a cell no energy reached.
    axis : int, optional
        The range axis of ``signal_excess_dB``. Default is -1.
    crossing : {'outermost', 'first'}, optional
        The largest range still detectable, or the first loss of detection
        from the nearest range. Default is ``'outermost'``.

    Returns
    -------
    float or ndarray
        Detection range, m, the zero crossing by linear interpolation: ``inf``
        when SE >= 0 at the last range with data, NaN when SE < 0 everywhere.

    Raises
    ------
    ConfigurationError
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``; without a
        code: ``ranges`` not 1-D or not strictly increasing, a scalar
        ``signal_excess_dB`` or one of another length, an unknown ``crossing``.

    Warns
    -----
    NumericsWarning
        An ``inf`` where the excess went negative inside the grid (a shadow
        before a convergence zone), once per call with the count of such
        curves.

    See Also
    --------
    detection_annuli : Every detectable interval.
    detection_ranges_field : The same on a Field.

    Examples
    --------
    A convergence-zone return: first loss of detection at 4.5 km, outermost
    detection at 7.25 km.

    >>> import numpy as np
    >>> from uacpy.sonar import detection_ranges
    >>> ranges = np.linspace(0.0, 10_000.0, 11)
    >>> se = np.array([10, 8, 6, 3, 1, -1, -2, 1, -3, -4, -5.0])
    >>> detection_ranges(ranges, signal_excess_dB=se, crossing='first')
    4500.0
    >>> detection_ranges(ranges, signal_excess_dB=se)
    7250.0
    """
    return _detection_ranges(ranges, signal_excess_dB, axis, crossing,
                             who='detection_ranges')


def _require_increasing_ranges(r, who: str) -> None:
    """Refuse a range axis that is not strictly increasing: the crossings
    are found walking outward from the first sample, so a reversed axis
    reports the wrong crossing (1667 m instead of inf on [3, 2, 1] m)."""
    if r.size > 1 and not np.all(np.diff(r) > 0):
        raise ConfigurationError(
            f"{who}: ranges must be strictly increasing (m); got "
            f"{r[0]:g} … {r[-1]:g} m, not in increasing order.",
            remediation="Sort the ranges and reorder signal_excess_dB with "
                        "them: order = np.argsort(ranges).")


def _detection_ranges(ranges, signal_excess_dB, axis, crossing, *, who,
                      labels=None):
    """:func:`detection_ranges` reporting as ``who``; ``labels``, a
    ``(name, values)`` pair over the slices, names a slice in the warning."""
    r = np.asarray(ranges, dtype=float)
    se = np.asarray(signal_excess_dB, dtype=float)
    if r.ndim != 1:
        raise ConfigurationError(
            f"{who}: ranges must be 1-D; got shape {r.shape}.")
    _require_increasing_ranges(r, who)
    if se.ndim == 0:
        raise ConfigurationError(
            f"{who}: signal_excess_dB must have a range axis; got a "
            "scalar.")
    axis = normalize_axis(se, axis, who)
    moved = np.moveaxis(se, axis, -1)
    if moved.shape[-1] != r.size:
        raise ConfigurationError(
            f"{who}: signal_excess_dB has {moved.shape[-1]} "
            f"samples along axis {axis}, ranges has {r.size}.")
    if crossing not in ('outermost', 'first'):
        raise ConfigurationError(
            f"{who}: crossing must be 'outermost' or 'first'; got "
            f"{crossing!r}.")
    rows = moved.reshape(-1, r.size)
    found = [_detection_range(r, row, crossing) for row in rows]
    shadowed = [(i, shadow) for i, (_, shadow) in enumerate(found)
                if shadow is not None]
    if shadowed:
        i, (edge, start, end) = shadowed[0]
        if moved.ndim == 1:
            what = (f"signal excess is >= 0 at the outermost sampled range "
                    f"with data ({edge:.6g} m), so the outermost crossing "
                    f"lies beyond the grid and inf is returned — but SE goes "
                    f"negative inside the grid, first between {start:.6g} "
                    f"and {end:.6g} m, so the target is NOT detectable at "
                    f"every range.")
        else:
            label = (f"{labels[0]} {labels[1][i]:g}" if labels is not None
                     else f"slice {i}")
            what = (f"{len(shadowed)} of {len(found)} "
                    f"{'rows' if labels is not None else 'slices'} have "
                    f"signal excess >= 0 at their outermost sampled range, "
                    f"so their outermost crossing lies beyond the grid and "
                    f"inf is returned — but SE goes negative inside the grid "
                    f"on each, so the target is NOT detectable at every "
                    f"range (at {label}: SE >= 0 at {edge:.6g} m, negative "
                    f"first between {start:.6g} and {end:.6g} m).")
        warnings.warn(f"{who}: {what} {_BEYOND_GRID_REMEDY}",
                      NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    out = np.array([value for value, _ in found], dtype=float)
    if moved.ndim == 1:
        return float(out[0])
    return out.reshape(moved.shape[:-1])


def detection_annuli(ranges, *, signal_excess_dB):
    """Return every range interval (m) over which the signal excess is at least 0.

    ``(start, end)`` pairs, the edges by linear interpolation between samples,
    a sample's own range at a no-data hole or the grid's edge.

    Parameters
    ----------
    ranges : array_like
        Ranges, m, strictly increasing.
    signal_excess_dB : array_like
        Signal excess, dB, at each range, the shape of ``ranges``; NaN is no
        data (skipped), ``-inf`` a cell no energy reached.

    Returns
    -------
    list of tuple of float
        The detectable intervals, m, in increasing range.

    Raises
    ------
    ConfigurationError
        Without a code: ``ranges`` not strictly increasing, shapes that differ.

    See Also
    --------
    detection_ranges : One range per curve.

    Examples
    --------
    >>> from uacpy.sonar import detection_annuli
    >>> detection_annuli([0.0, 1000.0, 2000.0, 3000.0, 4000.0],
    ...                  signal_excess_dB=[2.0, -2.0, -1.0, 1.0, -1.0])
    [(0.0, 500.0), (2500.0, 3500.0)]
    """
    r = np.asarray(ranges, dtype=float)
    se = np.asarray(signal_excess_dB, dtype=float)
    if r.shape != se.shape:
        raise ConfigurationError(
            "detection_annuli: ranges and signal_excess shape mismatch; got "
            f"ranges shape {r.shape} and signal_excess_dB shape {se.shape}.")
    _require_increasing_ranges(r.ravel(), 'detection_annuli')
    known = ~np.isnan(se)
    idx = np.where(known)[0]
    r, se = r[idx], se[idx]
    annuli, start = [], None
    for i in range(r.size):
        if se[i] >= 0.0 and start is None:
            if i == 0 or idx[i] - idx[i - 1] > 1:
                start = float(r[i])
            else:
                start = _zero_crossing(r[i - 1], r[i], se[i - 1], se[i])
        elif se[i] < 0.0 and start is not None:
            if idx[i] - idx[i - 1] > 1:
                end = float(r[i - 1])
            else:
                end = _zero_crossing(r[i - 1], r[i], se[i - 1], se[i])
            annuli.append((start, end))
            start = None
    if start is not None:
        annuli.append((start, float(r[-1])))
    return annuli


def _zero_crossing(r0, r1, se0, se1) -> float:
    """The range (m) where the signal excess crosses zero between the
    samples ``(r0, se0)`` and ``(r1, se1)``, of opposite signs: the linear
    interpolation's root. Beside an infinite excess (``-inf`` is a cell no
    energy reached) that root sits at the finite sample, the limit of the
    line as the other end runs off; between two infinite ones the line has
    no root to place, and the crossing is the detectable sample's own
    range, as at a no-data hole."""
    if np.isfinite(se0) and np.isfinite(se1):
        frac = se0 / (se0 - se1)
    elif np.isfinite(se0):
        frac = 0.0
    elif np.isfinite(se1):
        frac = 1.0
    else:
        frac = 0.0 if se0 >= 0.0 else 1.0
    return float(r0 + frac * (r1 - r0))


#: What to do about an ``inf`` detection range whose curve dips below zero
#: inside the grid.
_BEYOND_GRID_REMEDY = (
    "detection_annuli(...) lists every detectable interval, crossing='first' "
    "gives the first loss of detection, and a wider receiver.ranges locates "
    "the outermost crossing.")


def _detection_range(r, se, crossing):
    """``(range, shadow)``: the detection range of one validated 1-D curve,
    and ``(outermost range with data, shadow start, shadow end)`` when the
    range is ``inf`` although SE goes negative inside the grid (else
    ``None``), for the caller to report."""
    if crossing == 'first':
        annuli = detection_annuli(r, signal_excess_dB=se)
        if not annuli:
            return np.nan, None
        first = annuli[0]
        known = ~np.isnan(se)
        if first[0] > float(r[known][0]):
            # The nearest sampled range is already in shadow: there is no
            # first-loss range from the source outward.
            return np.nan, None
        if len(annuli) == 1 and first[1] == float(r[known][-1]) \
                and se[known][-1] >= 0.0:
            return np.inf, None
        return first[1], None
    # NaN marks a cell the propagation model never filled (no data), not a
    # cell where the target is undetectable (-inf, no energy reached it),
    # so the crossing is sought among the sampled ranges only — the same
    # no-data handling as :meth:`Field.max`.
    known = ~np.isnan(se)
    if not known.any():
        return np.nan, None
    idx = np.where(known)[0]
    full_r, full_se = r, se
    r, se = r[idx], se[idx]
    positive = se >= 0.0
    if positive.all():
        return np.inf, None
    if not positive.any():
        return np.nan, None
    # Largest range with SE >= 0 is the outermost positive sample — this
    # captures a far-edge recovery (e.g. a convergence zone giving +,-,+).
    last_pos = int(np.where(positive)[0][-1])
    if last_pos == r.size - 1:
        # SE is >= 0 at the far edge, so the outermost crossing lies beyond
        # the grid: inf, as for SE >= 0 everywhere. ``positive.all()`` above
        # took that case, so reaching here means SE went negative inside the
        # grid and came back — a shadow zone the inf alone does not show.
        # The first in-grid shadow: before the first detectable interval when
        # the nearest sample is already negative, else between the first two.
        annuli = detection_annuli(full_r, signal_excess_dB=full_se)
        if annuli[0][0] > float(r[0]):
            shadow_start, shadow_end = float(r[0]), annuli[0][0]
        else:
            shadow_start, shadow_end = annuli[0][1], annuli[1][0]
        return np.inf, (float(r[-1]), shadow_start, shadow_end)
    # ``idx`` keeps each sample's position in the unmasked array: a step > 1
    # between consecutive known samples is a no-data hole, and a crossing
    # inside it has no modeled location to interpolate.
    if idx[last_pos + 1] - idx[last_pos] > 1:
        return float(r[last_pos]), None
    return _zero_crossing(r[last_pos], r[last_pos + 1], se[last_pos],
                          se[last_pos + 1]), None
