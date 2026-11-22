"""Result base class, phase-reference enum and the metadata registries shared
by every result type."""

from __future__ import annotations

import contextvars
from enum import Enum
import operator
from pathlib import Path
import warnings
from types import MappingProxyType

import numpy as np
from typing import Optional, Dict, Any, Mapping, Tuple, Union

from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   FileFormatError, MissingFileError)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._plotting import plotter
from uacpy.core._carrier import DeepCopyMixin
from uacpy.core._repr import axis, build, plural
from uacpy.core.results.quantities import coordinate_unit
from uacpy.core._export import (ACDD_ATTRS, ACDD_CONVENTION,
                                GLOBAL_ATTRS_KEY, Exportable, _decode,
                                _encode, without_convention, _resolve_class,
                                acdd_attrs, checked_global_attrs,
                                decode_attrs, take_global_attrs,
                                write_netcdf_groups, _from_json, _to_json,
                                encode_attrs, read_archive, saved_class_path,
                                write_archive)
from uacpy.core._provenance import coerce_data_sources, dedupe_records
from uacpy.core._validate import checked_location, checked_transect
from uacpy.core.geo import parse_date
from uacpy.core.run_settings import RunMode, RunSettings


def _integer_index(value, where: str) -> int:
    """``value`` as a positional index, refusing anything that is not an
    integer: ``int(1.7)`` would select sample 1 of an axis without a word."""
    try:
        return operator.index(value)
    except TypeError:
        raise ConfigurationError(
            f"{where}={value!r} is not an integer index; isel takes a "
            f"position. Select by coordinate label with .at() instead."
        ) from None


def _count(n, who: str) -> int:
    """``n`` as a count of items to keep, refusing what a slice ``[:n]``
    would misread: a negative ``n`` slices from the END (``[:-1]`` keeps all
    but the last) and a float is truncated, both without a word. The rule
    every ``first n`` / ``top n`` selection on a result applies."""
    try:
        n = operator.index(n)
    except TypeError:
        raise ConfigurationError(
            f"{who}({n!r}): the count must be an integer.") from None
    if n < 1:
        raise ConfigurationError(
            f"{who}({n}): need n >= 1 — a negative n would slice from the "
            f"end and silently return a different subset than requested.")
    return n


def _window_pair(who: str, name: str, pair):
    """``(lo, hi)`` of a window bound ``name=pair``, either end ``None`` to
    leave it open, refusing what is not a pair and an inverted pair. The
    rule every ``window`` on a result applies."""
    try:
        low, high = pair
    except (TypeError, ValueError):
        raise ConfigurationError(
            f"{who}: {name}={pair!r} is not a (lo, hi) pair.",
            remediation="Pass two bounds, either of which may be None "
                        "to leave that end where it is.") from None
    if low is not None and high is not None and float(low) > float(high):
        raise ConfigurationError(
            f"{who}: {name}=({low}, {high}) is inverted.",
            remediation="Give the bounds low end first.")
    return (None if low is None else float(low),
            None if high is None else float(high))


#: ``(class name, component names)`` the xarray export has said it leaves
#: out, so the note is given once per process for each.
_SAID_COMPONENTS_LEFT_OUT: set = set()


#: Set while :meth:`Result.to_netcdf` gathers a file's parts: the
#: components go into groups, so :meth:`Result._identity_attrs` does not
#: warn that one xarray object leaves them out.
_WRITING_GROUPS = contextvars.ContextVar('uacpy_writing_netcdf_groups',
                                         default=False)

#: Set while :meth:`Result.save` gathers ``to_dict`` for an archive: the
#: engine record does not travel through a file, so
#: :meth:`Result._identity_dict` writes the engine as its id, as
#: :meth:`Result._identity_attrs` does for NetCDF.
_SAVING_AN_ARCHIVE = contextvars.ContextVar('uacpy_saving_an_archive',
                                            default=False)

#: The file formats :meth:`Result.save` writes and :func:`load` reads, by
#: the suffix that names each.
_SAVE_SUFFIXES = ('.npz', '.nc')


def _named_by_a_file(klass) -> bool:
    """Whether a file can name ``klass``: :func:`load` and
    :meth:`Result.from_netcdf` rebuild the result classes
    :func:`~uacpy.core._export._resolve_class` finds, uacpy's own."""
    try:
        return _resolve_class(saved_class_path(klass), Result) is klass
    except ConfigurationError:
        return False


def _refuse_a_class_no_file_names(result, who: str) -> None:
    """Refuse to save ``result`` when it, one of its components, one of
    its slabs or one of its parts (a vector's) is of a class no file can
    name (a subclass defined outside uacpy): the file would be written and
    then refused by every reader."""
    parts = [result]
    while parts:
        part = parts.pop()
        klass = type(part)
        if not _named_by_a_file(klass):
            base = next(k for k in klass.__mro__ if _named_by_a_file(k))
            raise ConfigurationError(
                f"{who}: {klass.__name__} ({klass.__module__}) is not a "
                f"result class of uacpy, and a file names the class that "
                f"reads it back: nothing could load what this would write.",
                remediation=f"Save the {base.__name__} it extends — "
                            f"{base.__name__}.from_dict(x.to_dict()).save("
                            f"path), for a subclass that adds nothing to "
                            f"to_dict — or keep to_dict() and rebuild your "
                            f"class from it.")
        parts.extend(part.components.values())
        parts.extend(getattr(part, 'slabs', ()))
        parts.extend(getattr(part, 'parts', {}).values())


def _save_format(path: Path, who: str) -> str:
    """The suffix of ``path`` when it names a format of
    :data:`_SAVE_SUFFIXES`; any other is refused naming ``who``."""
    suffix = path.suffix.lower()
    if suffix not in _SAVE_SUFFIXES:
        raise ConfigurationError(
            f"{who}: {str(path)!r} ends in {suffix!r}, and the suffix names "
            f"the file format: '.npz' or '.nc'.",
            remediation="Name the file '<name>.npz' (a NumPy archive, "
                        "which needs no optional package) or '<name>.nc' "
                        "(NetCDF: pip install 'uacpy[xarray]').")
    return suffix


class PhaseReference(str, Enum):
    """Phase convention of a complex transfer function ``H(f)`` or of a
    reflection coefficient ``R(θ)``'s phase.

    Every uacpy wrapper normalises its native phase convention before
    storing data on a broadband :class:`Field`; downstream consumers
    (IFFT, time-series synthesis) only need to know whether the payload
    is in the engineering travelling-wave form or whether it lives in
    the time domain already. Inherits from ``str`` so
    ``ref == 'travelling_wave'`` works directly.

    Members
    -------
    TRAVELLING_WAVE
        ``H(f)`` carries the engineering propagator ``exp(-i k0 r)``;
        ``2*Re[ifft(H)]`` lands the causal arrival at ``t = r/c0``.
        Used by Bellhop, Scooter, OASES OAST/OASP, Kraken, and RAM
        (mpiramS / Collins backends bake the carrier into the data). Also
        the sign of :class:`~uacpy.core.results.ReflectionCoefficient`'s
        ``phi`` (Bounce, OASR): positive below the critical angle on a
        lossy fluid half-space.
    TIME_DOMAIN_NATIVE
        The payload is ``p(t)``, or is the transform of one, so there is
        no travelling-wave carrier left to interpret. Two producers tag
        it: SPARC, whose ``H(f)`` is the FFT of an already-time-domain
        trace — consumers wanting a time series should read the
        ``RunMode.TIME_SERIES`` :class:`Field` rather than IFFT it back —
        and the synthesis helpers, which stamp it on every trace they
        build whatever convention the source ``H(f)`` carried.
    """
    TRAVELLING_WAVE = 'travelling_wave'
    TIME_DOMAIN_NATIVE = 'time_domain_native'


# ─────────────────────────────────────────────────────────────────────────────
# Documented metadata-key registry
# ─────────────────────────────────────────────────────────────────────────────

# Per ``(model_name, key)``: ``(expected_type, one-line description)``.
# ``Result.list_metadata()`` consults this so users get the type + meaning
# for every documented entry on ``result.metadata`` without grepping the
# source. Keep this synchronised with what each wrapper actually attaches
# (grep ``attach_output_paths`` and ``result_kwargs(`` calls per model).
_UNIVERSAL_METADATA: Dict[str, Tuple[type, str]] = {
    'work_dir': (
        str, 'The directory holding the run\'s files (only when its '
        'scratch survives, i.e. cleanup=False — the default whenever '
        'work_dir is pinned); every *_file key points inside it.'
    ),
    'prt_file': (
        str, "Acoustics-Toolbox diagnostic .prt log (only when the run's "
        'scratch survives, i.e. cleanup=False — which is the default '
        'whenever work_dir is pinned). The RAM and OASES families write no '
        'print file.'
    ),
    'run_settings_summary': (
        str, 'The one-line RunSettings.summary() of the producing run, as '
        'to_xarray writes it beside the full record (the JSON attribute '
        'run_settings, read back as result.run_settings); a result read back '
        'by from_xarray carries the line here.'
    ),
}

_DOCUMENTED_METADATA: Dict[Tuple[str, str], Tuple[type, str]] = {
    # ───────── Bellhop ─────────
    ('Bellhop', 'shd_file'): (str, 'Bellhop pressure-field output (.shd).'),
    ('Bellhop', 'arr_file'): (str, 'Bellhop arrivals output (.arr).'),
    ('Bellhop', 'ray_file'): (str, 'Bellhop ray paths (.ray).'),
    ('Bellhop', 'fc'): (
        float, 'Carrier (centre) frequency fc (Hz) used to build H(f) '
        'from a single arrivals run.'
    ),
    # ───────── Kraken (modes + field pipeline, backend=kraken/krakenc) ─────────
    ('Kraken', 'mod_file'): (str, 'Kraken modes file (.mod).'),
    ('Kraken', 'shd_file'): (
        str, 'Kraken pressure-field output (.shd) from the field.exe step.'
    ),
    ('Kraken', 'field_prt_file'): (
        str, "field.exe's own diagnostic log — field.f90 hard-codes the "
        "name field.prt, so it is distinct from the modes run's "
        '<base_name>.prt recorded as prt_file. Attached only when '
        'cleanup=False and the log exists.'
    ),
    ('Scooter', 'grn_file'): (
        str, "Scooter Green's-function output (.grn)."
    ),
    ('Scooter', 'transform_method'): (
        str, "Hankel-transform method used by GreensFunction.to_field to "
        "map k-domain G(k) → r-domain p(r): 'direct_dft', the "
        "trapezoidal-rule matrix-product DFT (there is no FFT on this path)."
    ),
    # A Scooter run records these two as its settings
    # (run_settings.source_type, run_settings.engine.knobs[
    # 'wavenumber_spectrum']); a GreensFunction transform called by hand on a
    # Scooter .grn has no run record, so its Field carries them.
    ('Scooter', 'source_type'): (
        str, "Source type the hand-called GreensFunction transform took "
        "('point' = point/cylindrical, 'line' = line/Cartesian, 'scaled' = "
        "point with cylindrical spreading removed)."
    ),
    ('Scooter', 'spectrum'): (
        str,
        "Wavenumber-branch selector the hand-called GreensFunction "
        "transform took: 'positive' branch, 'negative' branch, or 'both'."
    ),
    # ───────── SPARC (time-domain FFP) ─────────
    ('SPARC', 'grn_file'): (
        str, "SPARC Green's-function snapshot (.grn, output_mode='S')."
    ),
    ('SPARC', 'rts_file'): (
        str, "SPARC received-time-series output (.rts, output_mode='R'/'D')."
    ),
    # Snapshot-mode SPARC attaches the GreensFunction transform keys when
    # the snapshot path computes p(z, r) via time-FFT + Hankel transform.
    # The ``snapshot_*`` / ``normalize`` keys come from :meth:`uacpy.core.results.GreensFunction.snapshot_to_field`,
    # which users call directly on a .grn (the SPARC wrapper itself runs the
    # time-evolving path); the Field it returns carries the .grn's model.
    ('SPARC', 'transform_method'): (
        str, "Hankel-transform method used to convert the k-domain "
        "snapshot to r-domain pressure: 'hankel_per_snapshot_time' for "
        "the time-evolving snapshot, 'time_fft+hankel' for the "
        "single-frequency steady-state snapshot."
    ),
    ('SPARC', 'source_type'): (
        str, "Source type ('point' / 'line' / 'scaled') consumed by the "
        "Hankel transform."
    ),
    ('SPARC', 'spectrum'): (
        str,
        "Wavenumber-branch selector the Hankel transform consumed: "
        "'positive' branch, 'negative' branch, or 'both'."
    ),
    ('SPARC', 'snapshot_freq_bin'): (
        float, "Nearest FFT-bin frequency (Hz) to the source frequency; "
        "the field itself is evaluated at the source frequency."
    ),
    ('SPARC', 'snapshot_dt'): (
        float, "Time-step (s) used in the snapshot FFT."
    ),
    ('SPARC', 'snapshot_nt'): (
        int, "Number of time samples in the snapshot FFT."
    ),
    ('SPARC', 'normalize'): (
        "str or None", "Source-spectrum deconvolution applied to the "
        "snapshot: 'source' (divide by the spectrum of the source_waveform "
        "passed; the TL is then on the absolute scale of Scooter / Kraken) "
        "or None (raw field)."
    ),
    # ───────── Bounce → ReflectionCoefficient ─────────
    ('Bounce', 'brc_file'): (
        str, '.brc bottom-reflection-coefficient file written by Bounce.'
    ),
    ('Bounce', 'irc_file'): (
        str, '.irc internal-reflection-coefficient file written by Bounce.'
    ),
    ('RAM', 'tl_grid_file'): (str, 'tl.grid TL output from Collins backends.'),
    ('RAM', 'tl_line_file'): (
        str, "tl.line, the Collins backends' ASCII ``range  TL`` trace at the "
        'single deck receiver depth. Written every MARCH step, not every '
        'ndr-th one like tl.grid (``ramgeo1.5.f:420-425``: the write sits '
        'above the ``if(mdr.eq.ndr)`` block), so it is a finer range axis '
        'than the Field. uacpy builds its Field from tl.grid; read this with '
        'uacpy.io.read_tl_line.'
    ),
    ('RAM', 'pcomplex_file'): (str, 'pcomplex.bin complex-pressure output.'),
    ('RAM', 'in_file'): (str, 'ram.in input file consumed by the backend.'),
    ('RAM', 'psif_file'): (str, 'psif.dat broadband output from mpiramS.'),
    # ───────── OAST (TL via wavenumber integration) ─────────
    ('OAST', 'plt_file'): (str, 'OAST .plt output.'),
    ('OAST', 'oast_grid_shape'): (
        tuple,
        '(n_depths, n_ranges) of the native OAST output grid before any '
        'interpolation onto the user-supplied receiver grid.'
    ),
    ('OAST', 'interpolated'): (
        bool,
        'True when the returned field was resampled onto the user '
        "receiver grid (OAST's own samples are then "
        "``components['native']``); absent when the native grid was kept."
    ),
    ('OAST', 'plotted_frequencies'): (
        object,
        'Frequencies the .plp curves were plotted at, read back from their '
        'Freq: labels (one entry per frequency block).'
    ),
    ('OAST', 'n_frequencies'): (
        int,
        'Number of frequency blocks in the .plt file (multi-frequency '
        'decks stack NFREQ curve sets; the model path always writes 1).'
    ),
    # ───────── OASN (covariance / replicas) ─────────
    ('OASN', 'xsm_file'): (
        str, 'Covariance output (.xsm) — RunMode.COVARIANCE.'
    ),
    ('OASN', 'rpo_file'): (
        str, 'Replica output (.rpo) — RunMode.REPLICA.'
    ),
    ('OASN', 'n_receivers'): (
        int, 'Number of receivers (NRCV) in the OASN array.'
    ),
    ('OASN', 'title'): (
        str, 'Title string from the OASN output file header.'
    ),
    ('OASN', 'surface_noise_level_dB'): (
        float, 'Surface noise level (dB re 1 µPa²/Hz) from the .xsm header '
               '(RunMode.COVARIANCE).'
    ),
    ('OASN', 'white_noise_level_dB'): (
        float, 'White (sensor) noise level (dB re 1 µPa²/Hz) from the .xsm '
               'header; -200 when none was configured (RunMode.COVARIANCE).'
    ),
    # ───────── OASR (reflection coefficients) ─────────
    ('OASR', 'trc_file'): (
        str, 'Reflection-coefficient table (.trc).'
    ),
    ('OASR', 'rco_file'): (
        str, 'Complex reflection-coefficient output (.rco).'
    ),
    # ───────── OASP (pulse / broadband transfer function) ─────────
    ('OASP', 'trf_file'): (
        str, 'Transfer-function output (.trf).'
    ),
    ('OASP', 'fc'): (
        float, 'OASP carrier (centre) frequency (Hz).'
    ),
    ('OASP', 'frequencies_available'): (
        'ndarray',
        'Full frequency axis available in the .trf, kept on a '
        'single-frequency slice result so the caller can recover the '
        'broadband context.'
    ),
    ('OASP', 'source_depth'): (
        float, 'Source depth (m) read from the .trf header.'
    ),
    # ───────── a file read by hand (a uacpy.io reader: model '') ─────────
    ('', 'title'): (
        str, 'Title line of the file header the result was read from.'
    ),
    ('', 'fc'): (
        float, 'OASP carrier (centre) frequency (Hz) read from the .trf '
               'header (uacpy.io.read_oasp_trf).'
    ),
    # ───────── OASS (reverberation from a rough interface) ─────────
    ('OASS', 'plt_file'): (
        str, 'Reverberation-vs-range curve data (.plt).'
    ),
    ('OASS', 'xsm_file'): (
        str, 'Reverberation covariance (.xsm) — RunMode.COVARIANCE.'
    ),
    ('OASS', 'cor_file'): (
        str, 'Normalised spatial correlation the binary dumps as ASCII on '
        'unit 24 (oassun26.f:1068), useful as a cross-check on the .xsm.'
    ),
    ('OASS', 'rhs_file'): (
        str, 'Mean-field boundary operators consumed as FOR045 (.045), '
        'written by the OAST/OASR producer run with option "s".'
    ),
    ('OASS', 'oass_quantity'): (
        str, "Long name of the quantity on the Field: "
        "'reverberation_loss_dB'."
    ),
    ('OASS', 'n_integrated_wavenumbers'): (
        int, 'Wavenumber count OASS derived from the .rhs sampling '
        '(unoass21.f:209-215), which overrides the deck value.'
    ),
    ('OASS', 'n_receivers'): (
        int, 'Number of receivers (NRCV) in the OASS array.'
    ),
    ('OASS', 'title'): (
        str, 'Title string from the .xsm header. OASS leaves the COMMON the '
        'writer reads unfilled (unoass21.f:34 declares TITLE locally), so it '
        'is empty.'
    ),
    # ───────── OASSP (scattered-field realizations) ─────────
    ('OASSP', 'trf_file'): (
        str, 'Scattered-field transfer functions (.trf), in OASP format.'
    ),
    ('OASSP', 'rhs_file'): (
        str, 'Mean-field boundary operators consumed as FOR045 (.045), '
        'written by the OASP producer run with option "s".'
    ),
    ('OASSP', 'vol_file'): (
        str, 'Mean field inside the scattering layer, consumed as FOR046 '
        '(.046); OASSP opens it unconditionally (unoassp30.f:128).'
    ),
    ('OASSP', 'fc'): (
        float, 'Carrier (centre) frequency (Hz) read from the .trf header.'
    ),
    ('OASSP', 'freq_max'): (
        float, 'Upper band edge FR2, from the same .rhs record as NT.'
    ),
    ('OASSP', 'source_depth'): (
        float, 'Source depth (m) read from the .trf header — the realization '
        'is returned in OASP\'s .trf format, so it carries OASP\'s header '
        'fields.'
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Base
# ─────────────────────────────────────────────────────────────────────────────


def coordinate_axis(name: str, values) -> str:
    """The coordinate ``name`` as a repr axis, in its unit: ``'12 depths
    5–95 m'``, ``'receiver depth 50 m'``; a ``_deg`` name reads as its stem
    (``'91 angles 0–90 deg'``)."""
    word = name.removesuffix('_deg').replace('_', ' ')
    return axis(values, plural(word), coordinate_unit(name), singular=word)


#: A value matches an axis entry within this fraction of the axis span, the
#: value or 1, whichever is largest (:func:`axis_match_tolerance`).
_AXIS_MATCH_RTOL = 1e-6


def saved_model_source(value):
    """A ``model_source`` as a save handed it back: ``np.savez`` stores a
    tuple of records as a 1-D object array (and a lone record as a 0-d
    one), which is the tuple (the record) again."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return value.item() if value.ndim == 0 else tuple(value.tolist())
    return value


#: How a NetCDF attribute writes a tuple of engine ids (an id holds none).
_MODEL_SOURCE_ID_SEPARATOR = ', '


def source_ids(model_source):
    """The engine id of ``model_source`` — a record's ``id``, the tuple of
    the ids of a tuple of records — or ``None``."""
    records = (model_source if isinstance(model_source, tuple)
               else (model_source,))
    ids = tuple(str(r.id) for r in records
                if getattr(r, 'id', None) is not None)
    if not ids:
        return None
    return ids if isinstance(model_source, tuple) else ids[0]


def model_source_id_attr(source_id) -> str:
    """The NetCDF attribute that writes ``source_id`` (one engine id, or a
    tuple of them joined by :data:`_MODEL_SOURCE_ID_SEPARATOR`), which
    :func:`checked_model_source_id` splits back."""
    return (source_id if isinstance(source_id, str)
            else _MODEL_SOURCE_ID_SEPARATOR.join(source_id))


def checked_model_source_id(value, model_source, who: str):
    """``model_source_id`` as a result stores it: ``None``, one id, or a
    tuple of ids (a save's string array or a NetCDF attribute's
    separator-joined text read back as that tuple); ``None`` when a
    ``model_source`` is attached, whose ids it then is. Refuses another
    type, and ids that contradict the attached record(s)."""
    if isinstance(value, np.ndarray):
        value = value.item() if value.ndim == 0 else tuple(value.tolist())
    if isinstance(value, str) and _MODEL_SOURCE_ID_SEPARATOR in value:
        value = tuple(value.split(_MODEL_SOURCE_ID_SEPARATOR))
    if isinstance(value, list):
        value = tuple(value)
    if value is not None and not (
            isinstance(value, str) or (
                isinstance(value, tuple) and value
                and all(isinstance(v, str) for v in value))):
        raise ConfigurationError(
            f"{who}: model_source_id={value!r} must be an engine id (str) "
            f"or a tuple of them.")
    if model_source is not None:
        if value is not None and value != source_ids(model_source):
            raise ConfigurationError(
                f"{who}: model_source_id={value!r} contradicts the "
                f"model_source given, whose id is "
                f"{source_ids(model_source)!r}.",
                remediation="Pass one of them: the id is read off the "
                            "record when the record is attached.")
        return None
    return value


def joint_model_source(results):
    """The ``model_source`` of a result derived from ``results``: their
    engine records in order, a tuple's flattened, each once and ``None``
    left out — ``None`` when none carries one, the one record when they
    share it, else the tuple of records."""
    records = []
    for result in results:
        source = getattr(result, 'model_source', None)
        for record in (source if isinstance(source, tuple) else (source,)):
            if record is not None and record not in records:
                records.append(record)
    if not records:
        return None
    return records[0] if len(records) == 1 else tuple(records)


def environment_identity(result) -> Dict[str, Any]:
    """``result``'s ``location``, ``transect``, ``date`` and
    ``data_sources`` (:data:`Result._ENVIRONMENT_IDENTITY`) as constructor
    keywords, for a result derived from it alone."""
    return {name: getattr(result, name)
            for name in Result._ENVIRONMENT_IDENTITY}


def joint_environment_identity(results) -> Dict[str, Any]:
    """The ``location``, ``transect``, ``date`` and ``data_sources`` of a
    result derived from ``results``, as constructor keywords: each of the
    first three the value every one of them holds, else ``None`` — the
    ``location`` else the great-circle midpoint of the transect they share,
    as an unset location is derived (:func:`checked_location`); the
    ``data_sources`` every record of theirs, in order, each once
    (:func:`~uacpy.core._provenance.dedupe_records`)."""
    results = list(results)
    joint: Dict[str, Any] = {}
    for name in ('location', 'transect', 'date'):
        values = [getattr(result, name) for result in results]
        joint[name] = (values[0] if values
                       and all(value == values[0] for value in values[1:])
                       else None)
    if joint['location'] is None:
        joint['location'] = checked_location(None, joint['transect'],
                                             'joint_environment_identity')
    joint['data_sources'] = dedupe_records(
        record for result in results for record in result.data_sources)
    return joint


def axis_match_tolerance(axis_values, value):
    """How far ``value`` may sit from a point of ``axis_values`` and still
    be that point: a coordinate written to an engine's deck and read back
    from its output file carries the deck's rounding.

    A float for a scalar ``value``; for an array of values, the array of
    their tolerances, the axis span taken once."""
    axis_values = np.asarray(axis_values, dtype=float).ravel()
    tol = _AXIS_MATCH_RTOL * np.maximum(
        max(float(np.ptp(axis_values)), 1.0),
        np.abs(np.asarray(value, dtype=float)))
    return float(tol) if tol.ndim == 0 else tol


class Result(DeepCopyMixin, Exportable):
    """Common base for every model output.

    Carries identification (``model``, ``backend``), the source context
    (``source_depths``, ``frequencies``), and a free-form ``metadata``
    dict for model-specific extras. Subclasses add the shape-specific
    payload and methods.

    A result carries **no carriers**: never an
    :class:`~uacpy.core.environment.Environment`,
    :class:`~uacpy.core.source.Source` or
    :class:`~uacpy.core.receiver.Receiver`, and none may be added. Only the
    scalar/array identification above crosses over, with where, when and
    from which data the environment the run read was (its ``location``,
    ``transect``, ``date`` and ``data_sources``), so a result stays a
    self-contained record of what the model returned and the geometry keeps
    a single source of truth — the carrier the caller still holds.
    Everything that needs the geometry takes it explicitly, plotters
    included (``plot_result(result, env=…)``).

    Parameters
    ----------
    model : str
        Name of the wrapper class that produced this result (e.g. ``'RAM'``,
        ``'Bellhop'``, ``'Kraken'``).
    backend : str, optional
        The engine that actually ran, as the wrapper resolved it (e.g.
        ``'mpirams'``, ``'kraken'``, ``'krakenc'``, ``'cuda'``). Defaults to
        ``model.lower()`` when the wrapper is not a dispatcher.

        It is the *resolved* engine, which need not be the one a
        ``backend=`` argument asked for, and the relation differs per
        dispatcher: ``RAM(backend=…)`` and ``Kraken(backend=…)`` round-trip
        (Kraken's is the modes binary, whichever route sums the modes);
        ``Bellhop`` stamps the engine family
        it resolved (``'fortran'``, ``'cxx'``, ``'cuda'``, ``'custom'``),
        which ``backend=None`` picks among the installed binaries. Read this field, not the constructor
        argument, to know what produced the numbers.
    source_depths : array-like, optional
        Source depths used in the run (m). Stored as a 1-D ndarray.
    frequencies : array-like, optional
        Frequency vector in Hz, always stored as 1-D ndarray; length-1 for
        narrowband. ``result.f0`` is the first of them as a scalar — for
        narrowband, the only one.
    phase_reference : PhaseReference or str, optional
        The phase convention of complex data (:class:`PhaseReference`); an
        unknown value is refused. ``None`` for a result with no phase to
        reference (TL in dB, rays, arrivals).
    model_source : ModelProvenance or tuple of ModelProvenance, optional
        Authorship, licence and citation of the engine that ran
        (:class:`~uacpy.models.provenance.ModelProvenance`), stamped by the
        model: a record, or a tuple of records for a result derived from
        several models (:func:`~uacpy.metrics.tl_difference` of two runs),
        each credited. ``None`` when the engine declares none. A NetCDF
        file records the id(s) (:attr:`model_source_id`); :meth:`to_dict`
        keeps the record or the tuple itself.
    model_source_id : str or tuple of str, optional
        The engine id(s) of a result whose record is not attached — what
        :meth:`from_netcdf` reads back, since the record does not travel
        through a file. The ids are the catalogue's
        (``uacpy.models.provenance.MODEL_PROVENANCE``: ``'acoustics_toolbox'``,
        ``'collins_ram'``, …), by which a figure credits the engine; an id the
        catalogue does not hold is kept and credited by itself. Refused when
        it contradicts ``model_source``, whose id(s) :attr:`model_source_id`
        reads instead.
    run_mode : RunMode or str, optional
        The :class:`~uacpy.core.run_settings.RunMode` of the model run this
        result came from, stamped by ``PropagationModel.run`` on every result
        it returns and carried onto every result derived from it. It says what
        the numbers are regardless of storage: an OAST ``COHERENT_TL`` field
        stores real dB and is still a coherent field. ``RunMode`` members are
        ``str``, so a value read back from a file as ``'coherent_tl'``
        compares equal to ``RunMode.COHERENT_TL``. ``None`` for a result not
        produced by a model run.
    source_level_dB : float, optional
        The drive level of the ``Source`` that produced this result, in dB re
        1 µPa² m² (``Source.source_level_dB``), so
        :meth:`Field.at_source_level` needs no argument. ``None`` when the
        source stated none.
    source_weights : ndarray, optional
        The ``Source`` weights of a multi-depth run, one per source depth,
        recorded on its result so :meth:`Field.superpose` applies them by
        default. ``None`` on a result no weighted multi-depth run
        produced.
    metadata : dict, optional
        Model-specific extras no setting states: reader outputs (OAST's
        ``oast_grid_shape``) and the output-file paths
        a pinned ``work_dir`` keeps; the settings a run resolved (RAM's
        grid, Kraken's phase-speed window) are in :attr:`run_settings`. It
        never carries an identity field: a ``metadata`` holding
        ``source_level_dB`` or ``source_weights`` is refused.
    run_settings : RunSettings, optional
        The settings the run that produced this result actually used
        (:class:`uacpy.core.run_settings.RunSettings`), stamped by
        ``PropagationModel.run`` and carried onto every result derived from
        it; read it back as the read-only :attr:`run_settings`. ``None`` for
        a result not produced by a model run.
    location : (float, float), optional
        Representative site as ``(lat, lon)`` in WGS84 decimal degrees: the
        ``location`` of the :class:`~uacpy.core.environment.Environment`
        the run read. Default ``None``; falls back to the great-circle
        midpoint of the ``transect`` when only a transect is given. Stored
        as given: the longitude in either sign convention within one full
        wrap (``|lon| <= 360``); a lookup wraps it
        (:func:`uacpy.core.geo.normalize_lon`).
    transect : ((float, float), (float, float)), optional
        Great-circle path as ``((lat, lon) start, (lat, lon) end)`` in WGS84
        decimal degrees, for a range-dependent environment fetched along a
        track: the environment's ``transect``, stored as given. Default
        ``None``.
    date : str, datetime.date, datetime.datetime or numpy.datetime64, optional
        The time the environment represents, stored as its UTC calendar
        date (:func:`uacpy.core.geo.parse_date`): no data source reads a
        finer time. Default ``None``.
    data_sources : tuple of DataProvenance, optional
        Provenance of the data the environment holds: its ``data_sources``,
        which a figure of this result credits. Default ``()``.

        ``PropagationModel.run`` stamps these four from the environment it
        is given, on every result it returns (each slab of a
        :class:`ResultStack`, each component); a result derived from one
        result keeps them, and one built from several (``stack_fields``,
        ``tl_difference``, a :class:`ResultStack`) holds each of
        ``location``, ``transect`` and ``date`` when all of them hold the
        same, else ``None`` (the ``location`` else the midpoint of the
        transect they share), and every one of their ``data_sources``
        records, each once; ``replace(transect=…)`` moves a location derived
        from the transect with it, as on an Environment. A result built by hand or by an engine-output
        reader holds ``None`` / ``()`` unless given them. Read back as the
        read-only attributes of the same names.
    components : mapping, optional
        The results this one was built from that are results in their own
        right, by name (:data:`COMPONENT_NAMES`): ``'arrivals'``, the
        :class:`Arrivals` a broadband or time-series field was synthesised
        from; ``'bounce'``, the :class:`ReflectionCoefficient` table a
        routed seabed used; ``'depth_average'``, the depth-averaged TL an
        OAST run computes under option ``'A'``; ``'mean_field'``, the OASES
        mean field a reverberation run scattered; ``'native'``, the field on
        the engine's own grid when the result is resampled onto the
        receiver's (OAST's FFT range grid). Read back as the read-only
        :attr:`components`; a derived result does not inherit them, except
        through :meth:`Field.replace` on the same quantity.
    """

    #: The source's identity fields a result carries as attributes.
    _SOURCE_IDENTITY = ('source_level_dB', 'source_weights')

    #: The environment's identity fields a result carries as attributes,
    #: under the names and with the types of the Environment's own.
    _ENVIRONMENT_IDENTITY = ('location', 'transect', 'date', 'data_sources')

    def __init__(
        self,
        *,
        model: str = "",
        backend: Optional[str] = None,
        source_depths: Optional[np.ndarray] = None,
        frequencies: Optional[Union[float, np.ndarray]] = None,
        phase_reference: Optional[str] = None,
        model_source: Optional[Any] = None,
        model_source_id: Optional[Union[str, Tuple[str, ...]]] = None,
        run_mode: Optional[str] = None,
        source_level_dB: Optional[float] = None,
        source_weights: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
        run_settings: Optional[Any] = None,
        location: Optional[Tuple[float, float]] = None,
        transect: Optional[Tuple[Tuple[float, float],
                                 Tuple[float, float]]] = None,
        date: Optional[Any] = None,
        data_sources: tuple = (),
        components: Optional[Mapping[str, 'Result']] = None,
    ):
        # An identity field held in metadata would be a second decider.
        carried = sorted(set(metadata or {}) & {*self._SOURCE_IDENTITY,
                                                *self._ENVIRONMENT_IDENTITY})
        if carried:
            raise ConfigurationError(
                f"{type(self).__name__}: metadata carries {carried}, which "
                f"are attributes of the result, not metadata.",
                remediation="Pass them as keywords: "
                            + ", ".join(f"{t}=..." for t in carried) + ".")
        self.model = model
        # Membership-checked for the reason phase_reference is below: a typo
        # ('cohernt_tl') compares unequal to every mode downstream, so each
        # consumer that branches on the run mode silently takes its
        # not-this-mode path.
        if run_mode is not None and (not isinstance(run_mode, str)
                                     or run_mode not in tuple(RunMode)):
            raise ConfigurationError(
                f"{type(self).__name__}: run_mode={run_mode!r} must be a "
                f"RunMode member or its string value, one of "
                f"{[m.value for m in RunMode]}.")
        self.run_mode: Optional[str] = run_mode
        self.backend = backend if backend is not None else (model.lower() if model else "")
        # Provenance of the engine that produced this result (a
        # ``uacpy.models.provenance.ModelProvenance``, a tuple of them for a
        # result derived from several models, or ``None``). Injected centrally
        # by ``models._extract.result_kwargs``; rendered on plots alongside
        # the data-source credit. Mirrors how ``env.data_sources`` carries
        # dataset provenance.
        self.model_source = model_source
        # The id(s) of an engine whose record is not attached (a result read
        # from a file); read through the model_source_id property.
        self._model_source_id = checked_model_source_id(
            model_source_id, model_source, type(self).__name__)
        # Copy on ingest so a caller mutating their source array (e.g. the
        # ``Source.depths`` a model passed straight through) can't silently
        # corrupt this result.
        self.source_depths = (
            np.atleast_1d(np.array(source_depths, dtype=float))
            if source_depths is not None else np.array([], dtype=float)
        )
        # Plural-only rule: ``frequencies`` is always a 1-D ndarray of length
        # ≥ 1, or ``None`` for results that have no frequency axis (e.g.
        # SPARC native time-domain). Scalar input auto-wraps to length 1.
        if frequencies is not None:
            self.frequencies: Optional[np.ndarray] = np.atleast_1d(
                np.array(frequencies, dtype=float)
            )
        else:
            self.frequencies = None
        # Membership-checked but stored unchanged: the consumers compare it
        # against the plain strings (``field.py``'s IFFT guard reads
        # ``== 'time_domain_native'``), which the enum members satisfy through
        # their str base, so both a member and its value are accepted and
        # neither is rewritten into the other. A value outside the enum would
        # pass that comparison silently and defeat the guard.
        if phase_reference is not None:
            try:
                PhaseReference(phase_reference)
            except (ValueError, TypeError):
                raise ConfigurationError(
                    f"{type(self).__name__}: phase_reference="
                    f"{phase_reference!r} is not a known phase convention; "
                    f"pass one of "
                    f"{[m.value for m in PhaseReference]} (or the "
                    f"PhaseReference member). An unrecognised value reads as "
                    f"'not time_domain_native' everywhere downstream, so the "
                    f"IFFT/synthesis guards would let a time-domain payload "
                    f"through as a transfer function."
                ) from None
        self.phase_reference: Optional[str] = phase_reference
        self.source_level_dB: Optional[float] = (
            None if source_level_dB is None else float(source_level_dB))
        # Copied on ingest, as source_depths is.
        self.source_weights: Optional[np.ndarray] = (
            None if source_weights is None else np.array(source_weights))
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}
        self._run_settings = run_settings
        self._record_environment(location, transect, date, data_sources)
        if components:
            unknown = sorted(set(components) - set(self.COMPONENT_NAMES))
            if unknown:
                raise ConfigurationError(
                    f"{type(self).__name__}: components {unknown} are not "
                    f"component names; the names are "
                    f"{list(self.COMPONENT_NAMES)}.")
            wrong = sorted(name for name, value in components.items()
                           if not isinstance(value, Result))
            if wrong:
                raise ConfigurationError(
                    f"{type(self).__name__}: components {wrong} are not "
                    f"results; a component is a Result (Arrivals, "
                    f"ReflectionCoefficient, Field ...).")
            self._components = dict(components)

    @property
    def model_source_id(self):
        """The id of the engine behind this result — ``model_source.id``
        when the record is attached, else the id read from a file (the
        record does not travel through one) — or a tuple of ids for a result
        derived from several models (:func:`~uacpy.metrics.tl_difference`
        of two runs); ``None`` when the result names no engine. Read-only:
        :meth:`to_netcdf` writes it, :meth:`from_netcdf` reads it back, and
        a figure credits the engine by it."""
        source = getattr(self, 'model_source', None)
        if source is not None:
            return source_ids(source)
        return getattr(self, '_model_source_id', None)

    #: The names :attr:`components` may carry.
    COMPONENT_NAMES = ('arrivals', 'bounce', 'depth_average', 'mean_field',
                       'native')

    @property
    def components(self) -> Mapping[str, 'Result']:
        """The results this one was built from, by name (see the
        ``components`` parameter), as a read-only mapping; empty when there
        are none. The values are the component objects themselves."""
        return MappingProxyType(getattr(self, '_components', {}))

    @property
    def run_settings(self):
        """The :class:`~uacpy.core.run_settings.RunSettings` the producing
        run used — what ``model.run_settings(...)`` returns for the same
        call — or ``None`` for a result no model run produced. Read-only:
        the record is what the run did, not a knob."""
        return self._run_settings

    def _record_environment(self, location, transect, date,
                            data_sources) -> None:
        """Store the environment identity (see the ``location`` parameter),
        each value checked as an Environment checks its own: what the
        constructor and the stamp of a run
        (:func:`~uacpy.models._extract.stamp_environment`) store."""
        who = type(self).__name__
        self._transect = checked_transect(transect, who)
        self._location = checked_location(location, self._transect, who)
        self._date = (None if date is None
                      else parse_date(date, label=f"{who}: date"))
        self._data_sources = coerce_data_sources(data_sources,
                                                 f"{who} data_sources")

    @property
    def location(self) -> Optional[Tuple[float, float]]:
        """The ``(lat, lon)`` site, WGS84 decimal degrees, of the
        environment the run read, or ``None`` (the ``location``
        parameter). Read-only, as every field of what the run read."""
        return self._location

    @property
    def transect(self):
        """The ``((lat, lon) start, (lat, lon) end)`` great-circle path,
        WGS84 decimal degrees, of the environment the run read, or ``None``
        (the ``transect`` parameter). Read-only."""
        return self._transect

    @property
    def date(self):
        """The UTC calendar date (:class:`datetime.date`) the environment
        the run read represents, or ``None`` (the ``date`` parameter).
        Read-only."""
        return self._date

    @property
    def data_sources(self) -> tuple:
        """The :class:`~uacpy.core.provenance.DataProvenance` records of
        the environment the run read, ``()`` when it holds none (the
        ``data_sources`` parameter); a figure of this result credits them.
        Read-only."""
        return self._data_sources

    # Convenience ------------------------------------------------------------

    @property
    def n_frequencies(self) -> int:
        return 0 if self.frequencies is None else int(len(self.frequencies))

    @property
    def f0(self) -> Optional[float]:
        """First frequency in Hz — the only one for a narrowband result, the
        first sample of a band otherwise, never its centre — or ``None`` when
        the result carries no frequencies."""
        if self.frequencies is None or len(self.frequencies) == 0:
            return None
        return float(self.frequencies[0])

    def id_kwargs(self) -> dict:
        """The identification fields as a kwargs dict, for cloning them onto a
        result derived from this one.

        The single home for the identity surface every ``Result`` carries, so
        adding a field to :meth:`__init__` reaches every derived-result spawn
        path at once. Public so downstream toolkits (e.g. :mod:`uacpy.sonar`)
        can carry provenance without hand-copying. Override a single entry with
        ``dict(self.id_kwargs(), frequencies=…)``."""
        return dict(
            model=self.model,
            backend=self.backend,
            source_depths=self.source_depths,
            frequencies=self.frequencies,
            phase_reference=self.phase_reference,
            model_source=self.model_source,
            model_source_id=getattr(self, '_model_source_id', None),
            run_mode=self.run_mode,
            source_level_dB=self.source_level_dB,
            source_weights=self.source_weights,
            metadata=dict(self.metadata),
            run_settings=self.run_settings,
            **environment_identity(self),
        )

    # Persistence ------------------------------------------------------------

    def _identity_dict(self) -> Dict[str, Any]:
        """The identity block every result's ``to_dict`` writes: arrays
        copied, the phase reference and run mode as their plain string
        values. ``np.savez`` sizes a ``str``-subclass scalar by its value but
        fills it from ``str(member)``, so a member would be stored as
        ``'PhaseReference.'``. The components, when there are any, are
        nested under ``'components'``, each its own ``to_dict`` under its
        public class path. For the archive :meth:`save` writes, the engine
        is its id (``model_source_id``) and ``model_source`` is ``None``."""
        out = {
            'model': self.model,
            'backend': self.backend,
            'source_depths': self.source_depths.copy(),
            'frequencies': (None if self.frequencies is None
                            else self.frequencies.copy()),
            'phase_reference': (None if self.phase_reference is None
                                else PhaseReference(self.phase_reference).value),
            **({'model_source': None,
                'model_source_id': self.model_source_id}
               if _SAVING_AN_ARCHIVE.get() else
               {'model_source': self.model_source,
                'model_source_id': getattr(self, '_model_source_id', None)}),
            'run_mode': (None if self.run_mode is None
                         else str(getattr(self.run_mode, 'value',
                                          self.run_mode))),
            'source_level_dB': self.source_level_dB,
            'source_weights': (None if self.source_weights is None
                               else self.source_weights.copy()),
            'metadata': dict(self.metadata),
            # Plain types, like everything else here; from_dict rebuilds it.
            'run_settings': (None if self.run_settings is None
                             else self.run_settings.to_dict()),
            # The environment identity as it is held: tuples of degrees, a
            # date and the provenance records, as model_source is kept.
            **environment_identity(self),
        }
        if self.components:
            out['components'] = {
                name: {'__class__': saved_class_path(type(component)),
                       **component.to_dict()}
                for name, component in self.components.items()}
        return out

    def save(self, path) -> Path:
        """Write this result to one file at ``path``, which
        :func:`uacpy.load` reads back as a result of this class.

        The suffix of ``path`` names the format:

        ``.npz``
            A NumPy archive of what :meth:`to_dict` holds: each array a
            member of the archive, with its dtype and shape, and
            everything else (the identity, the metadata, the run settings,
            the components) one JSON record. It needs no optional package
            and holds no pickle. What it holds reads back as the same type
            with the same dtype and value — a numpy scalar, a tuple, a
            date, a carrier kept in ``metadata`` — and a value it could
            not give back so is refused here, naming where it sits: a
            dict key that is not text, a masked array, an array of Python
            objects, an object of your own. The one substitution is the
            engine's catalogue record (:attr:`model_source`), which is not
            data: the file keeps its id, as a NetCDF file does.
        ``.nc``
            NetCDF, as :meth:`to_netcdf` writes it: the labelled file other
            tools open. Needs ``pip install 'uacpy[xarray]'``. Its
            attributes hold less than an archive does: a ``metadata``
            entry no attribute holds (a nested dict, an array of more than
            one dimension) is left out with a warning.

        Parameters
        ----------
        path : str or path-like
            The file to write (replaced if it exists), ending in ``.npz``
            or ``.nc``. An archive replaces the file there once it is
            wholly written, keeping that file's permissions, and is
            written to the target of a symbolic link; in a directory that
            takes no new file, a writable file is written in place.

        Returns
        -------
        pathlib.Path
            ``path``.

        Raises
        ------
        ConfigurationError
            Another suffix; a value an ``.npz`` file cannot give back as
            it is, in which case nothing is written and a file already at
            ``path`` is left as it was; an ``.npz`` path that names a
            write-protected file, or one in a directory that does not
            exist or takes no new file; a result, a component or a slab of a
            class defined outside uacpy, which no file can name; ``.nc``
            without the ``xarray`` extra.

        Examples
        --------
        The file is written beside the script, so the lines are shown
        and not run here::

            result.save('tl_200Hz.npz')
            result = uacpy.load('tl_200Hz.npz')
        """
        who = f"{type(self).__name__}.save"
        path = Path(path)
        suffix = _save_format(path, who)
        _refuse_a_class_no_file_names(self, who)
        if suffix == '.nc':
            self.to_netcdf(path)
            return path
        token = _SAVING_AN_ARCHIVE.set(True)
        try:
            saved = {'__class__': saved_class_path(type(self)),
                     **self.to_dict()}
        finally:
            _SAVING_AN_ARCHIVE.reset(token)
        write_archive(saved, path, who)
        return path

    #: The identity block :meth:`_identity_dict` writes, which every
    #: result's ``to_dict`` carries and its ``from_dict`` therefore requires.
    _IDENTITY_KEYS = ('model', 'backend', 'source_depths', 'frequencies',
                      'phase_reference', 'model_source', 'model_source_id',
                      'run_mode', 'source_level_dB', 'source_weights',
                      'metadata', 'run_settings', 'location', 'transect',
                      'date', 'data_sources')

    @classmethod
    def _unwrap_saved(cls, d, payload=(), required=(),
                      identity: bool = True) -> Dict[str, Any]:
        """``d`` with the 0-d arrays ``np.load(f, allow_pickle=True)`` hands
        back for a pickled dict, ``None`` or string unwrapped to their value.
        The ``payload`` keys are left alone: a fully reduced payload is
        itself a 0-d array. ``from_dict`` reads exactly what :meth:`to_dict`
        writes, so a mapping that lacks a ``payload`` key, one of the other
        keys it always writes (``required``) or, with ``identity``, one of
        :data:`_IDENTITY_KEYS` is refused."""
        missing = [k for k in (*payload, *required,
                               *(cls._IDENTITY_KEYS if identity else ()))
                   if k not in d]
        if missing:
            raise ConfigurationError(
                f"{cls.__name__}.from_dict: the mapping holds no {missing}; "
                f"it reads what {cls.__name__}.to_dict writes.",
                remediation=f"Pass the dict {cls.__name__}.to_dict returned "
                            f"(or np.load of the .npz it was saved to).")
        return {k: (v.item() if k not in payload and isinstance(v, np.ndarray)
                    and v.ndim == 0 else v)
                for k, v in d.items()}

    @staticmethod
    def _identity_from_dict(d) -> Dict[str, Any]:
        """The constructor keywords for the identity :meth:`_identity_dict`
        wrote, the phase reference restored to its member and each component
        rebuilt by its own class's ``from_dict``. The run settings are the
        record's plain-type dict, or the record itself as
        :meth:`_identity_from_attrs` rebuilds it. The environment identity
        goes to the constructor as saved; it reads the arrays an npz file
        holds for its tuples back into tuples."""
        phase_reference = d.get('phase_reference')
        if phase_reference in {m.value for m in PhaseReference}:
            phase_reference = PhaseReference(phase_reference)
        run_settings = d.get('run_settings')
        if run_settings is not None and not isinstance(run_settings,
                                                       RunSettings):
            run_settings = RunSettings.from_dict(run_settings)
        metadata = dict(d.get('metadata') or {})
        source = {tag: d.get(tag) for tag in Result._SOURCE_IDENTITY}
        components = {}
        for name, saved in dict(d.get('components') or {}).items():
            saved = dict(saved)
            klass = _resolve_class(saved.pop('__class__'), Result)
            components[name] = klass.from_dict(saved)
        return dict(
            components=components or None,
            model=d.get('model', ''),
            backend=d.get('backend'),
            source_depths=d.get('source_depths'),
            frequencies=d.get('frequencies'),
            phase_reference=phase_reference,
            model_source=saved_model_source(d.get('model_source')),
            model_source_id=d.get('model_source_id'),
            run_mode=d.get('run_mode'),
            **source,
            metadata=metadata or None,
            run_settings=run_settings,
            location=d.get('location'),
            transect=d.get('transect'),
            date=d.get('date'),
            data_sources=d.get('data_sources'),
        )

    #: ``attrs`` keys the xarray export writes for the identity surface;
    #: every other attr reads back into ``metadata``.
    _IDENTITY_ATTRS = ('model', 'backend', 'phase_reference', 'run_mode',
                       'frequencies', 'source_depths', 'model_source_id',
                       'run_settings', 'location', 'transect', 'date',
                       'data_sources')

    #: The attrs :meth:`to_netcdf` adds to each part of a file: the class
    #: that reads the part back, and the names of its components (each in
    #: the group ``components/<name>`` below the part).
    _FILE_ATTRS = ('uacpy_class', 'uacpy_components')

    def _identity_attrs(self) -> Dict[str, Any]:
        """The identity as NetCDF attributes: ``model``, ``backend``,
        ``phase_reference`` and ``run_mode`` as strings, ``frequencies`` and
        ``source_depths`` as arrays, the producing engine as
        ``model_source_id``, and the run settings as the JSON record
        ``run_settings`` (read back as :attr:`run_settings`) beside the
        one-line ``run_settings_summary`` (which reads back as metadata),
        and the environment identity: ``location`` as the array ``[lat,
        lon]``, ``transect`` as ``[lat0, lon0, lat1, lon1]``, ``date`` as
        ISO text and ``data_sources`` as the JSON of the records; unset
        entries are left out."""
        attrs: Dict[str, Any] = {'model': self.model,
                                 'backend': self.backend or ''}
        if self.phase_reference is not None:
            attrs['phase_reference'] = str(getattr(
                self.phase_reference, 'value', self.phase_reference))
        if self.run_mode is not None:
            attrs['run_mode'] = str(getattr(self.run_mode, 'value',
                                            self.run_mode))
        if self.frequencies is not None:
            attrs['frequencies'] = np.asarray(self.frequencies, dtype=float)
        if self.source_depths.size:
            attrs['source_depths'] = np.asarray(self.source_depths,
                                                dtype=float)
        source_id = self.model_source_id
        if source_id is not None:
            attrs['model_source_id'] = model_source_id_attr(source_id)
        if self.run_settings is not None:
            import json
            attrs['run_settings'] = json.dumps(
                _to_json(self.run_settings.to_dict()))
            attrs['run_settings_summary'] = self.run_settings.summary()
        if self.location is not None:
            attrs['location'] = np.asarray(self.location, dtype=float)
        if self.transect is not None:
            attrs['transect'] = np.asarray(self.transect, dtype=float).ravel()
        if self.date is not None:
            attrs['date'] = self.date.isoformat()
        if self.data_sources:
            import json
            attrs['data_sources'] = json.dumps(
                _to_json(_encode(self.data_sources)))
        names = tuple(sorted(self.components))
        said = (type(self).__name__, names)
        if (names and not _WRITING_GROUPS.get()
                and said not in _SAID_COMPONENTS_LEFT_OUT):
            # A routine export note: said once per process for each class
            # and set of components.
            _SAID_COMPONENTS_LEFT_OUT.add(said)
            warnings.warn(
                f"{type(self).__name__}: components {list(names)} are not "
                f"held by one xarray object, so this export leaves them out; "
                f"read each as result.components[{names[0]!r}], "
                f"to_netcdf() writes each as a NetCDF group and "
                f"from_netcdf() reads them back, and to_dict() nests them. "
                f"Said once per process.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return attrs

    def to_netcdf(self, path, *, global_attrs=None, **kwargs) -> None:
        """Write this result to a NetCDF file at ``path``: its
        :meth:`to_xarray` at the file's root, and each of its
        :attr:`components` (with their own) in the group
        ``components/<name>`` below it. Each part records its class
        (``uacpy_class``) and its components' names
        (``uacpy_components``), so :meth:`from_netcdf` rebuilds the whole
        result. Each part holds its complex values as real and imaginary
        parts on a trailing ``_pfnc_complex`` dimension and its boolean
        attributes as ``int8`` — what every backend stores and any netCDF
        reader opens — and its coordinate variables with no
        ``_FillValue``. The file's global
        attributes also state the result's site and date as ACDD 1.3
        discovery attributes (external: Attribute Convention for Data
        Discovery 1.3), for any NetCDF reader: ``geospatial_lat_min`` /
        ``_max`` and ``geospatial_lon_min`` / ``_max`` with their units, from
        :attr:`location` and the :attr:`transect`'s end points (a stack's:
        every slab's), and
        ``time_coverage_start``, the ISO :attr:`date`, each only when the
        value is set, with ``Conventions='ACDD-1.3'``;
        :meth:`from_netcdf` reads the result's own attributes, not them.
        The user's global attributes — ``metadata['global_attrs']`` (what
        :meth:`from_netcdf` read from a file's root), updated by the
        ``global_attrs`` given here — are written at the root beside them.

        Parameters
        ----------
        path : str or path-like
            The file to write (replaced if it exists).
        global_attrs : dict, optional
            Global attributes of the file, ``{'title': 'Site A TL, 200 Hz',
            'institution': 'My lab'}``: text, numbers, or lists of numbers or
            of text (a catalogue's string-array attribute).
            A ``Conventions`` among them is the file's list, ``'ACDD-1.3'``
            appended when the file states the site or date. Refused: an
            ACDD attribute uacpy writes from :attr:`location`,
            :attr:`transect` and :attr:`date`, a ``uacpy_`` name, and a
            name the root already holds from the result's own record (a
            result exported as a Dataset writes its metadata there).
        **kwargs
            Passed to xarray's ``to_netcdf`` (an ``engine=``, for one).

        """
        who = f"{type(self).__name__}.to_netcdf"
        held = (self.metadata or {}).get(GLOBAL_ATTRS_KEY)
        user_attrs = {
            **checked_global_attrs(held, f"{who} (metadata"
                                         f"[{GLOBAL_ATTRS_KEY!r}])"),
            **checked_global_attrs(global_attrs, who)}
        parts = []
        token = _WRITING_GROUPS.set(True)
        try:
            self._netcdf_parts(None, parts)
        finally:
            _WRITING_GROUPS.reset(token)
        write_netcdf_groups(
            parts, path,
            global_attrs=acdd_attrs(self.location, self.transect, self.date,
                                    sites=self._part_sites()),
            user_attrs=user_attrs, who=who, **kwargs)

    def _part_sites(self) -> tuple:
        """The ``(location, transect)`` of each result this one holds as a
        part (a stack's slabs), whose points the file's ACDD box also holds
        (:meth:`to_netcdf`); none for a single result."""
        return ()

    def _netcdf_parts(self, group, parts) -> None:
        """Append ``(group, xarray object)`` for this result and, below it,
        each component."""
        obj = self.to_xarray()
        obj.attrs['uacpy_class'] = saved_class_path(type(self))
        obj.attrs['uacpy_components'] = ','.join(self.components)
        parts.append((group, obj))
        for name, component in self.components.items():
            below = f'components/{name}' if group is None \
                else f'{group}/components/{name}'
            component._netcdf_parts(below, parts)

    @classmethod
    def from_netcdf(cls, path, **kwargs) -> 'Result':
        """The result :meth:`to_netcdf` wrote to ``path``, its components
        read back from their groups, and the file's global attributes other
        than the ones uacpy writes itself (the ACDD site and date, the
        ``'ACDD-1.3'`` of ``Conventions``) in ``metadata['global_attrs']``:
        those ``to_netcdf(global_attrs=)`` wrote, and, on a Field's file,
        any a catalogue added to the root afterwards. ``to_netcdf`` writes
        them again.

        The class each part names (``uacpy_class``) rebuilds it, and must be
        this class (or a subclass) for the root and a :class:`Result` for a
        component. The complex values the file stored as real and
        imaginary parts are joined back, and the booleans it stored as
        ``int8`` come back booleans through each class's ``from_xarray``. A file written by
        :meth:`to_xarray` and xarray alone, which names no class, is read by
        this class's :meth:`from_xarray`; one whose one variable is an array
        (``Field.to_xarray().to_netcdf(path)``) is read as the
        :class:`Field` it holds by ``Result`` and ``Field``, unless the array
        carries neither a ``kind`` nor a ``units`` attribute: nothing then
        says what its numbers are, and the file is refused, naming
        ``Field.from_xarray`` with those attributes set. uacpy reads the
        files this version writes, and no other format.

        Parameters
        ----------
        path : str or path-like
            The file to read.
        **kwargs
            Passed to ``xarray.open_dataset``. Without an ``engine``, the
            one that also reads a file holding complex values natively
            (h5netcdf, else netCDF4 1.7.1 or later with
            ``auto_complex=True``).

        Returns
        -------
        Result
            The result, of the class the file names, with its components.

        Raises
        ------
        ConfigurationError
            A root of another class, a class path outside uacpy, one array
            naming no class with neither a ``kind`` nor a ``units``
            attribute, or a variable that comes back as netCDF4's
            ``(r, i)`` compound
            record because no backend that reads complex values is
            installed.
        """
        from uacpy.core._export import complex_netcdf_backend, require_extra
        xarray = require_extra('xarray', f'{cls.__name__}.from_netcdf')
        if 'engine' not in kwargs:
            backend = complex_netcdf_backend()
            if backend is not None:
                kwargs['engine'] = backend
        if kwargs.get('engine') == 'netcdf4':
            kwargs.setdefault('auto_complex', True)
        return cls._from_netcdf_group(xarray, path, None, cls, kwargs,
                                      f'{cls.__name__}.from_netcdf')

    @staticmethod
    def _from_netcdf_group(xarray, path, group, base, kwargs,
                           who) -> 'Result':
        """The result in ``group`` of the file at ``path``, of the class the
        part names, which must be a ``base``. A part naming no class is read
        as a :class:`Field` when it is one array and ``base`` admits a
        Field, and by ``base`` itself when ``base`` is a concrete class
        other than a Field. Anything else is refused naming what the file holds and the call
        that reads it (:func:`~uacpy.core._export.netcdf_holding`)."""
        from uacpy.core._export import (join_complex, netcdf_holding,
                                        refuse_complex_without_backend,
                                        untagged_array)
        with xarray.open_dataset(path, group=group, **kwargs) as ds:
            ds = join_complex(ds.load())
        # Read before the class attributes are taken off below.
        what, reader = netcdf_holding(ds)

        article = 'an' if base.__name__[:1] in 'AEIOU' else 'a'

        def refuse():
            raise ConfigurationError(
                f"{who}: {str(path)!r} holds {what}, not {article} "
                f"{base.__name__}.", remediation=f"Read it with {reader}.")

        # netCDF4 without auto_complex reads a complex variable as an
        # (r, i) compound record
        for name, variable in ds.variables.items():
            if variable.dtype.names is not None and \
                    set(variable.dtype.names) == {'r', 'i'}:
                refuse_complex_without_backend(who, str(name))
        if 'uacpy_class' in ds.attrs or len(ds.data_vars) != 1:
            obj = ds
        else:
            (name,) = ds.data_vars
            obj = ds[name]
            if name == '__xarray_dataarray_variable__':
                obj.name = None
        path_attr = obj.attrs.pop('uacpy_class', None)
        names = [n for n in str(obj.attrs.pop('uacpy_components', '') or '')
                 .split(',') if n]
        from uacpy.core.results.field import Field
        if path_attr is not None:
            klass = _resolve_class(path_attr, Result)
            if not issubclass(klass, base):
                refuse()
        elif ('uacpy_fields' in ds.attrs
              or 'uacpy_result_fields' in ds.attrs or not ds.data_vars):
            # A carrier or a signal result, which no result reads, or a file
            # holding no data at all.
            refuse()
        elif isinstance(obj, xarray.DataArray):
            # A file naming no class whose one variable is an array is what
            # Field.to_xarray and xarray alone write (the fields of several
            # sources side by side included): a Field.
            if not issubclass(Field, base) and not issubclass(base, Field):
                refuse()
            # One array whose attributes say nothing of what its numbers
            # are is not read as a Field: the constructor's defaults would
            # label it (a real map as TL in dB).
            if untagged_array(obj):
                refuse()
            klass = Field if base is Result else base
        elif base is Result or issubclass(base, Field):
            # Several variables naming no class: no Field is written so.
            refuse()
        else:
            klass = base
        # The file's own global attributes, at its root only: a Field's
        # root holds nothing of its record (the variable does), a Dataset
        # root is the result's record and names the user's attributes.
        file_attrs = (take_global_attrs(ds.attrs, record_at_root=obj is ds)
                      if group is None else {})
        try:
            result = klass._from_netcdf_part(xarray, path, group, obj,
                                             kwargs, who)
        except (KeyError, IndexError, ValueError) as exc:
            if path_attr is not None:
                raise
            # A file naming no class, read by this class's own reader: one
            # that lacks what the reader needs is not this class's file.
            raise ConfigurationError(
                f"{who}: {str(path)!r} holds {what}, which "
                f"{klass.__name__}.from_xarray cannot read "
                f"({type(exc).__name__}: {exc}).",
                remediation=f"Read it with {reader}.") from exc
        components = {
            name: Result._from_netcdf_group(
                xarray, path,
                f'components/{name}' if group is None
                else f'{group}/components/{name}', Result, kwargs, who)
            for name in names}
        if components:
            result._components = components
        if file_attrs:
            # A stack's metadata are its first slab's (ResultStack.metadata).
            from uacpy.core.results.stack import ResultStack
            owner = (result.slabs[0] if isinstance(result, ResultStack)
                     else result)
            owner.metadata[GLOBAL_ATTRS_KEY] = file_attrs
        return result

    @classmethod
    def _from_netcdf_part(cls, xarray, path, group, obj, kwargs,
                          who) -> 'Result':
        """This class's result from ``obj``, the part :meth:`to_netcdf`
        wrote to ``group`` of the file at ``path``: its :meth:`from_xarray`.
        A result that keeps parts of itself in the groups below its own (a
        :class:`ResultStack`'s slabs) reads them here too."""
        return cls.from_xarray(obj)

    def _export_attrs(self) -> Dict[str, Any]:
        """The identity (:meth:`_identity_attrs`) plus the source identity
        (:meth:`_source_identity`) and every metadata entry a NetCDF
        attribute can hold, both written by :func:`encode_attrs` (complex
        source weights as a real/imaginary pair)."""
        attrs = self._identity_attrs()
        # The file's global attributes are the file's: to_netcdf writes
        # them at the root.
        encode_attrs({**(self.metadata or {}), **self._source_identity()},
                     attrs, skip=(*self._IDENTITY_ATTRS, GLOBAL_ATTRS_KEY),
                     who=f"{type(self).__name__}.to_xarray")
        return attrs

    def _source_identity(self) -> Dict[str, Any]:
        """``source_level_dB`` and ``source_weights`` by name, as the
        exports write them beside the metadata; ``None`` when unset."""
        return {tag: getattr(self, tag) for tag in self._SOURCE_IDENTITY}

    def to_dataframe(self):
        """The table of :meth:`Exportable.to_dataframe
        <uacpy.core._export.Exportable.to_dataframe>`, its ``df.attrs``
        holding, beside ``'units'``, each of :attr:`location`,
        :attr:`transect`, :attr:`date` and :attr:`data_sources` that is set,
        under its name and as the result holds it.

        Raises
        ------
        ConfigurationError
            A result whose data are gridded rather than tabular (a
            :class:`Field`: its labelled form is ``to_xarray``).
        """
        frame = super().to_dataframe()
        frame.attrs.update({name: value for name, value
                            in environment_identity(self).items()
                            if value is not None and value != ()})
        return frame

    @classmethod
    def _identity_from_attrs(cls, attrs: Dict[str, Any],
                             reserved=()) -> Dict[str, Any]:
        """The identity constructor keywords from the attrs
        :meth:`_export_attrs` wrote: the source identity
        (``source_level_dB``, ``source_weights``), ``metadata`` every other
        attr outside ``reserved``, the encoded entries restored
        (:func:`decode_attrs`), the engine by its id(s) as
        ``model_source_id``, since the engine record does not travel through
        a file, the ``run_settings`` record rebuilt from its JSON, and the
        environment identity from its own attrs; the ACDD discovery
        attributes of a file's root (:data:`~uacpy.core._export.ACDD_ATTRS`)
        are passed over, ``Conventions`` only for the ``'ACDD-1.3'`` it
        lists (the other conventions it lists stay metadata). An identity
        attr that does not hold what
        :meth:`_export_attrs` writes there — a foreign array may carry an
        attr of the same name — is refused naming it."""
        import json
        import reprlib
        who = cls.__name__

        def read(name, written, decode):
            """``decode(attrs[name])``, refused naming the attr when it is
            not the ``written`` form uacpy writes there."""
            try:
                return decode(attrs[name])
            except (ConfigurationError, ValueError, TypeError, KeyError,
                    AttributeError) as error:
                raise ConfigurationError(
                    f"{who}: attrs[{name!r}] = {reprlib.repr(attrs[name])} "
                    f"is not {written}, the form uacpy writes there.",
                    remediation=(f"Rename or drop attrs[{name!r}] before "
                                 f"reading the array.")) from error

        metadata = decode_attrs(
            attrs, (*cls._IDENTITY_ATTRS, *cls._FILE_ATTRS, *ACDD_ATTRS,
                    *reserved))
        # ``Conventions`` loses only the 'ACDD-1.3' uacpy writes there: the
        # rest (a CF file's 'CF-1.8') is metadata like any attr, as written.
        foreign = without_convention(attrs.get('Conventions'),
                                     ACDD_CONVENTION)
        if foreign and 'Conventions' not in reserved:
            metadata['Conventions'] = foreign
        source = {tag: metadata.pop(tag, None)
                  for tag in cls._SOURCE_IDENTITY}
        # A one-element attribute reads back from a file as a scalar; the
        # weights are one per source depth.
        if source['source_weights'] is not None:
            source['source_weights'] = np.atleast_1d(source['source_weights'])
        phase_reference = attrs.get('phase_reference')
        if phase_reference in {m.value for m in PhaseReference}:
            phase_reference = PhaseReference(phase_reference)
        run_settings = None
        if attrs.get('run_settings'):
            run_settings = read(
                'run_settings', 'the JSON of a RunSettings record',
                lambda v: RunSettings.from_dict(_from_json(json.loads(v))))
        data_sources = ()
        if attrs.get('data_sources'):
            data_sources = read(
                'data_sources', 'the JSON of DataProvenance records',
                lambda v: coerce_data_sources(
                    _decode(_from_json(json.loads(v))),
                    f"{who} data_sources"))
        transect = location = date = None
        if attrs.get('transect') is not None:
            transect = read(
                'transect', 'a (lat, lon, lat, lon) path in degrees',
                lambda v: checked_transect(
                    np.reshape(np.asarray(v, dtype=float), (2, 2)), who))
        if attrs.get('location') is not None:
            location = read('location', 'a (lat, lon) pair in degrees',
                            lambda v: checked_location(v, None, who))
        if attrs.get('date') is not None:
            date = read('date', 'an ISO-8601 date',
                        lambda v: parse_date(v, label=f"{who}: date"))
        return dict(
            model=str(attrs.get('model', '')),
            backend=(str(attrs['backend']) if attrs.get('backend') else None),
            phase_reference=phase_reference,
            model_source_id=attrs.get('model_source_id'),
            run_mode=attrs.get('run_mode'),
            frequencies=attrs.get('frequencies'),
            source_depths=attrs.get('source_depths'),
            **source,
            metadata=metadata or None,
            run_settings=run_settings,
            location=location,
            transect=transect,
            date=date,
            data_sources=data_sources,
        )

    def __repr__(self) -> str:
        bits = [self.model or None]
        if self.frequencies is not None and len(self.frequencies):
            bits.append(axis(self.frequencies, 'frequencies', 'Hz'))
        return build(type(self).__name__, bits + self._repr_bits())

    def _repr_bits(self) -> list:
        """Override on subclasses to add what the result holds (``'12
        modes'``, the receiver axes, …) to :meth:`__repr__`."""
        return []

    #: The plotter of :mod:`uacpy.visualization.plots` that draws this result
    #: (read through :meth:`_plotter_name`); empty on a type with no view.
    _plotter = ''

    #: Whether that view takes ``env=`` and draws the environment under the
    #: result; ``env=`` on any other view is refused (:meth:`_env_refusal`),
    #: since accepting it silently would look like it had an effect.
    _draws_env = False

    def _plotter_name(self) -> str:
        """The name of the plotter that draws this result: :attr:`_plotter`.
        A type whose view depends on what it holds chooses here."""
        return self._plotter

    def _env_refusal(self, who: str) -> str:
        """The refusal of ``env=`` on a view that draws no environment,
        naming ``who``, the call the user made."""
        return (f"{who}: env= has no effect on this "
                f"view — only Field and Rays plots draw the environment. "
                f"Drop env=.")

    def plot(self, **kwargs):
        """Plot this result via :func:`uacpy.plot.plot_result`; returns
        ``(fig, ax)``.

        Dispatches on result type; concrete subclasses may override. ``kwargs``
        are forwarded to the selected plotter: the keywords each result type
        takes (``value='loss'`` on a :class:`ReflectionCoefficient`,
        ``value='dB'`` on :class:`Arrivals` …) are listed per type in the
        plotting guide (``docs/guide/plotting.md``, section 1 "Results"). A
        refusal names this call (e.g. ``ReflectionCoefficient.plot``), the
        one the user made.
        """
        return plotter('_draw_result')(
            f"{type(self).__name__}.plot", self, **kwargs)

    def list_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Describe every key currently in ``self.metadata``.

        For each key, return the runtime value type, the documented
        expected type (if uacpy knows about it), and a one-line
        description. ``Bounce``'s ``'brc_file'`` lookup (a pinned
        ``work_dir`` keeps the file), for example::

            ref = Bounce(work_dir=tmp).run(env, src, rcv)
            ref.list_metadata()['brc_file']
            # {'value_type': 'str',
            #  'documented_type': 'str',
            #  'description': '.brc bottom-reflection-coefficient file '
            #                 'written by Bounce.'}

        Undocumented keys still appear (with ``documented_type=None``
        and ``description=None``) so callers can see everything the
        wrapper attached.
        """
        out: Dict[str, Dict[str, Any]] = {}
        for key, value in self.metadata.items():
            doc = _DOCUMENTED_METADATA.get((self.model, key))
            if doc is None:
                doc = _UNIVERSAL_METADATA.get(key)
            if doc is not None:
                # ``documented_type`` may already be a string for
                # late-bound forward references (e.g. ``'ndarray'``,
                # ``'Arrivals'``); accept either a type or a name.
                documented_type = (
                    doc[0] if isinstance(doc[0], str) else doc[0].__name__
                )
                description = doc[1]
            else:
                documented_type = None
                description = None
            out[key] = {
                'value_type': type(value).__name__,
                'documented_type': documented_type,
                'description': description,
            }
        return out


def load(path) -> Result:
    """The result :meth:`Result.save` wrote to ``path``, of the class that
    saved it (a :class:`Field`, an ``Arrivals``, a ``ResultStack`` ...),
    its components included.

    The suffix names the format, as it did for ``save``: an ``.npz`` archive
    is read with no optional package and without unpickling anything, and
    an ``.nc`` file by :meth:`Result.from_netcdf` (``pip install
    'uacpy[xarray]'``). Either way the file names the class to rebuild, and
    only a result class of uacpy is accepted: no module is imported, and no
    code run, on the file's word.

    Parameters
    ----------
    path : str or path-like
        The file ``save`` wrote, ending in ``.npz`` or ``.nc``.

    Returns
    -------
    Result
        The result, equal to the one saved. Its engine is named by
        :attr:`Result.model_source_id`; the engine's catalogue record
        (``model_source``) does not travel through a file.

    Raises
    ------
    ConfigurationError
        Another suffix; a file naming a class that is not a uacpy result;
        ``.nc`` without the ``xarray`` extra.
    MissingFileError
        ``path`` names no file.
    FileFormatError
        An ``.npz`` file that is not an archive ``save`` wrote (one
        ``np.savez(path, **x.to_dict())`` wrote is read by its class's
        ``from_dict``), or one that is damaged or holds a pickle.

    Examples
    --------
    The file is the one ``save`` left beside the script, so the lines are
    shown and not run here::

        result.save('tl_200Hz.npz')
        result = uacpy.load('tl_200Hz.npz')
    """
    who = 'uacpy.load'
    path = Path(path)
    suffix = _save_format(path, who)
    if not path.is_file():
        raise MissingFileError(
            f"{who}: no file at {str(path)!r}.",
            remediation="Pass the path result.save(path) returned.")
    if suffix == '.nc':
        return Result.from_netcdf(path)
    saved = read_archive(path, who)
    klass = _resolve_class(saved.pop('__class__'), Result)
    # The record is a file's data: an entry of the wrong kind (text where
    # an array belongs, a number where a mapping does) fails in from_dict
    # as any of these.
    try:
        return klass.from_dict(saved)
    except (TypeError, ValueError, KeyError, IndexError,
            AttributeError) as error:
        raise FileFormatError(
            f"{who}: {str(path)!r} holds a record {klass.__name__}.from_dict "
            f"cannot rebuild; the file is damaged "
            f"({type(error).__name__}: {error}).") from error
