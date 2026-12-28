"""The unified :class:`Field` result."""

from __future__ import annotations

import json
import warnings
import numpy as np
from types import MappingProxyType
from typing import (Optional, Dict, Any, List, Mapping, Tuple, TYPE_CHECKING,
                    Union)

from uacpy.core._validate import (
    UNIFORM_STEP_RTOL, location_follows_transect, require_finite,
    require_positive_finite_scalar, require_real_array, reject_complex,
    steps_are_uniform,
)
from uacpy.core._weighting_inputs import (
    warn_in_air_group_in_water, warn_table_leaves_energy_out,
)
from uacpy.acoustic_signal._synthesis import (record_samples,
                                              require_source_waveform,
                                              waveform_spectrum_on,
                                              zero_no_mode_bins)
from uacpy.core.constants import (DEFAULT_SOUND_SPEED,
                                  REFERENCE_PRESSURE_WATER)
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning, UnavailableViewError,
)
from uacpy.core._plotting import plotter
from uacpy.core.geo import as_coordinates
from uacpy.core._grid import (INTERP_METHODS, axis_match_tolerance,
                              coarse_axes, nearest_index_on_axis,
                              collapse_axis, finite_scalar_label,
                              off_axis_notice, quarter_wavelength,
                              _resample_depth_range)
from uacpy.core.bathymetry import mask_below_seafloor
from uacpy.core.environment import Bathymetry, Environment
from uacpy.core._warn_frames import USER_FRAME_SKIP

from uacpy.core.acoustics.levels import (
    peak_level as _peak_level,
    received_level_dB as _received_level_dB,
    sound_exposure_level as _sound_exposure_level,
    track_exposure as _track_exposure,
    transmission_loss_dB,
)
from uacpy.core.acoustics.weighting import frequency_weighting
from uacpy.core.results import quantities as _quantities
from uacpy.core._export import (GLOBAL_ATTRS_KEY, _from_json, _to_json,
                                units_attrs, coordinate_attrs, encode_attrs,
                                join_complex, read_only, require_extra,
                                untagged_array)
from uacpy.core.results._base import (Result, _integer_index,
                                     _window_pair, coordinate_axis)
from uacpy.core._repr import build, qty
from uacpy.core.results._exposure_fans import (
    FAN_AXES, accumulate_energy, passage_steps)
from uacpy.core.results.speeds import SoundSpeeds

if TYPE_CHECKING:                      # vector.py imports this module
    from uacpy.core.receiver import Receiver
    from uacpy.core.results.vector import VectorField


#: How a label refusal of :meth:`Field.at` / :meth:`Field.eval` ends its
#: remedy: where several labels of one axis go.
_SEVERAL_LABELS = (", or keep several {name} labels with window(...) or "
                   "reindex(...)")


def _least_sample_count(n) -> int:
    """The least whole number of samples that covers ``n``.

    A producer may report its time-sample count as a real number (mpiramS
    writes ``Nsam = fs*T``, ``peramx.f90:356``), so ``int()`` could drop a
    sample from a count computed a few ULP below a whole number. The ceiling
    keeps every sample; the relative tolerance keeps a count computed a few
    ULP above a whole number (``1018.000000000011``) at that number.
    """
    x = float(n)
    return int(np.ceil(x - 1e-9 * max(1.0, abs(x))))

def _weighting_label(weighting) -> str:
    """The name an exposure map records for ``weighting``: a hearing-group
    name as given, ``'custom'`` for a function or a table."""
    return weighting if isinstance(weighting, str) else 'custom'


#: The Field classes whose ``from_xarray`` has said, this process, that an
#: array carrying neither a ``kind`` nor a ``units`` attribute was read with
#: the constructor's defaults: the note is given once per process for each.
_SAID_UNTAGGED_ARRAY: set = set()

#: The ``backend`` :func:`uacpy.io.read_shd_file` stamps on the Field it
#: reads: its values are the engine's own normalisation, which the model
#: layer converts after reading (``uacpy.models.kraken.shd_to_pressure`` for
#: a Kraken file), so the Field's printout says so while it carries no
#: phase reference.
SHD_FILE_BACKEND = 'shd file'

#: The remediation of a component refused where pressure is required, by
#: its family. A velocity component is a linear field like a pressure, so
#: its own received signal is synthesised from it. An intensity is a
#: product of pressure and velocity, real, and no pressure metric applies
#: to it; an active intensity has a time-domain form, the mean of
#: ``p(t)·v(t)``, while a reactive one exists only in the frequency domain,
#: so its remediation names that route and not the time average, which is
#: the active intensity.
_COMPONENT_REMEDIES: Mapping[str, str] = MappingProxyType({
    'velocity': ("Take it from the pressure Field. A velocity component's "
                 "received signal is Field.synthesize_time_series of it, "
                 "which keeps the kind and unit "
                 "(VectorField.synthesize_time_series for every component "
                 "of a vector)."),
    'intensity': ("Take it from the pressure Field; a pressure metric does "
                  "not apply to an intensity. The time-domain intensity "
                  "comes from a VectorField of traces: "
                  "VectorField.intensity(average='time')."),
    'reactive_intensity': (
        "Take it from the pressure Field; a pressure metric does not apply "
        "to an intensity. A reactive intensity exists only in the frequency "
        "domain: VectorField.reactive_intensity() of a frequency-domain "
        "vector gives it. The time average of p(t)·v(t) is the active "
        "intensity, not the reactive one."),
})


def _family_refusal(spec, velocity_remedy: str,
                    spectrum_remedy: str = '') -> Tuple[str, str]:
    """``(what the kind is, how to get the call's result instead)`` for a
    Field of the registered quantity ``spec`` refused where pressure is
    required (:meth:`Field._require_family`), both by its family: a
    component of a velocity or an intensity (``velocity_remedy`` opening a
    velocity's remediation with the call's own way out), a quantity of the
    medium record, the length, direction or energy density of a vector, a
    received spectrum (``spectrum_remedy``, the call's own way out, in
    place of the transfer function's route), or any other quantity."""
    if (spec.family in _quantities._FLOW_FAMILIES
            and spec.component is not None):
        remedy = _COMPONENT_REMEDIES[spec.family]
        if spec.family == 'velocity' and velocity_remedy:
            remedy = f"{velocity_remedy} {remedy}"
        return ("a component of a particle velocity or an intensity",
                remedy)
    if spec.family in _quantities._MEDIUM_FAMILIES:
        return ("a velocity in pressure units (ρc·v), a specific impedance "
                "(p/v) or a characteristic impedance (ρc) of a vector",
                "Take it from the pressure Field; ρc·v is a particle "
                "velocity scaled by the medium, not a pressure a pressure "
                "metric applies to.")
    if spec.family in (_quantities._FLOW_FAMILIES
                       + _quantities._DERIVED_FAMILIES):
        return ("the length, direction or energy density of a vector",
                "Take it from the pressure Field; a pressure metric does "
                "not apply to a quantity a VectorField method returns.")
    if spec.family == 'received_spectrum':
        return ("a received spectrum (the transform of a received pressure "
                "trace: source spectrum × channel transfer function), not "
                "a transfer function H",
                spectrum_remedy or (
                    "Take it of the transfer function H(f) the run "
                    "returned; the transform of an impulse response, "
                    "impulse_response(...).to_transfer_function(), is H."))
    return (f"a quantity other than pressure ({_trace_quantity(spec.name)})",
            "Take it from the pressure Field the model returns.")


def _trace_quantity(kind: str) -> str:
    """What a time trace of ``kind`` holds samples of, named for a message:
    ``'pressure'``, else the kind's CF long name in its first unit
    (``'radial particle velocity'``, ``'x intensity'``)."""
    if kind == 'pressure':
        return 'pressure'
    q = _quantities.quantity(kind)
    return q.long_names.get(next(iter(q.units)), kind)


class Field(Result):
    """Gridded result: one container for every spatially or spectrally gridded output.

    The axes are the keys of ``coords``, in ``data``'s axis order; :attr:`kind`
    and :attr:`unit`, set at construction, say what the values are, and every
    Field derived from this one inherits them.

    Parameters
    ----------
    data : array_like
        The values, shaped as the ``coords`` sizes in their order; copied.
    coords : dict of str to array_like
        Axis name to 1-D real finite labels: ``depth`` and ``source_depth``
        (m, positive down), ``range`` (m), ``frequency`` (Hz), ``time`` (s).
    pinned : dict of str to float, optional
        The label of each axis a slice dropped, in its units; never also an
        axis. Default is None.
    aux_coords : dict, optional
        ``name -> (axis, labels)``: real labels along an axis, NaN where
        unknown, as a receiver line's ``receiver_depth``. Default is None.
    kind : str, optional
        The quantity, a name of the ``quantities`` registry (``'level'``,
        ``'reverberation'``, ...). Default is None: ``'pressure'``.
    unit : str, optional
        The unit of ``data``, one registered for ``kind``. Default is None:
        read off the storage, as :attr:`unit` says.
    coherent : bool, optional
        Whether a pressure field is a coherent sum over paths. Default is None:
        decided from the storage, as :attr:`coherent` says.
    reference : float, optional
        The linear value 0 dB refers to (:attr:`reference`). Default is None.
    reference_unit : str, optional
        The unit of ``reference``. Default is None.
    speeds : SoundSpeeds, optional
        The medium's named speeds the syntheses place records by. Default is
        None.
    synthesis_floor : int, optional
        The time-sample count of the producer's own transform; a real count
        is rounded up. Default is None.
    band : (float, float), optional
        The ``(low, high)`` band (Hz) the field stands for. Default is None.
    synthesis_window : str, optional
        The band window a trace was synthesised through. Default is None.
    no_mode_bins : sequence of int, optional
        Indices on the ``frequency`` axis where a normal-mode binary found no
        mode. Default is None.
    sonar_budget : dict, optional
        The budget of a signal-excess map, as ``SonarBudget.to_dict()``
        writes it. Default is None.
    sigma_dB : float, optional
        The fluctuation spread (dB) of a detection-probability map. Default is
        None.
    weighting : str, optional
        The frequency weighting of an exposure map. Default is None.
    track_events : int, optional
        The number of events a track sum added. Default is None.
    reduction_speed : float, optional
        The speed (m/s, positive, finite) a reduced ``time`` axis is reduced
        by. Default is None.
    removed_delay : dict, optional
        ``{'delay': s, 'sound_speed': m/s or None}`` taken out of ``H(f)``.
        Default is None.
    superposed_sources : dict, optional
        ``{'depths': [...], 'weights': [...], 'coherent': bool}`` of a
        :meth:`superpose` sum. Default is None.
    resampled : str, optional
        The method of the :meth:`resample_to` that made the grid. Default is
        None.
    sample_rate : float, optional
        Rate (Hz) of the record a received spectrum came from; required there,
        refused on any other kind. Default is None.
    **kwargs
        The identity keywords of :class:`~uacpy.Result` (``model``,
        ``frequencies``, ``source_depths``, ``metadata``, ...).

    Attributes
    ----------
    data : ndarray
        The payload, writeable: ``field.data *= k`` rescales the field.
    coords : dict of str to ndarray
        The axes, in the order of ``data``'s axes; reordering them breaks it.
    pinned : dict of str to float
        Every label a slice or reduction dropped; derived Fields inherit it.
    aux_coords : dict
        ``name -> (axis, labels)``, narrowed and dropped with their axis.

    Raises
    ------
    ConfigurationError
        ``metadata.restates_field`` (``metadata`` holding a quantity,
        synthesis, derivation or identity attribute), ``field.no_sample_rate``
        (``sample_rate`` missing on a received spectrum or given on another
        kind), ``value.complex`` and ``value.not_finite`` (``coords``),
        ``value.not_finite``, ``value.not_positive`` and ``value.not_a_number``
        (``sample_rate``); without a code, ``coords`` not a dict of 1-D arrays,
        a ``data`` shape other than theirs, a pinned name that is an axis, an
        unknown ``kind`` or ``unit``, a malformed ``aux_coords``, ``band``,
        ``no_mode_bins``, ``speeds``, ``removed_delay`` or
        ``superposed_sources``, a ``reduction_speed`` not positive and finite,
        and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.VectorField : A pressure Field with its particle velocity.
    uacpy.stack_fields : Fields of several sources on one ``source_depth`` axis.
    uacpy.Result : The identity every result carries.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> f = uacpy.Field(data=np.array([[0.1, 0.01, 0.001]], dtype=complex),
    ...                 coords={'depth': [10.0], 'range': [100.0, 200.0, 300.0]})
    >>> f.kind, f.unit, f.shape
    ('pressure', 'Pa', (1, 3))
    >>> np.round(f.dB, 1)
    array([[20., 40., 60.]])
    >>> f.at(range=190.0).pinned
    {'range': 200.0}
    """

    #: The quantity attributes: what the data is, and how to read it. Set
    #: once in ``__init__``, carried by :meth:`id_kwargs`, never metadata.
    _QUANTITY = ('kind', 'unit', 'coherent', 'reference', 'reference_unit')
    #: The medium's named speeds the time-series synthesis places its
    #: records by, and the FFT length the producer's own transform used.
    _SYNTHESIS = ('speeds', 'synthesis_floor')
    #: The metadata spellings of the :attr:`speeds` members and of
    #: :attr:`synthesis_floor`: a ``metadata=`` carrying one is refused.
    _METADATA_SPEEDS = {'c0': 'surface', 'c_max': 'water_max',
                        'tdelay_speed': 'water_min',
                        'waveguide_c_min': 'waveguide_min',
                        'waveguide_c_max': 'waveguide_max'}
    _METADATA_FLOOR = 'n_time_samples'
    #: The derivation record (see the class doc): set once in
    #: ``__init__``, carried by :meth:`replace`, never metadata.
    _DERIVATION = ('band', 'synthesis_window', 'no_mode_bins',
                   'sonar_budget', 'sigma_dB', 'weighting', 'track_events',
                   'reduction_speed', 'removed_delay', 'superposed_sources',
                   'resampled')
    #: The metadata spelling of a derivation attribute whose name
    #: differs from it: a ``metadata=`` carrying it is refused.
    _METADATA_DERIVATION = {'window': 'synthesis_window'}

    def __init__(
        self,
        *,
        data: np.ndarray,
        coords: Dict[str, np.ndarray],
        pinned: Optional[Dict[str, float]] = None,
        aux_coords: Optional[Dict[str, Tuple[str, np.ndarray]]] = None,
        kind: Optional[str] = None,
        unit: Optional[str] = None,
        coherent: Optional[bool] = None,
        reference: Optional[float] = None,
        reference_unit: Optional[str] = None,
        speeds: Optional[SoundSpeeds] = None,
        synthesis_floor: Optional[int] = None,
        band: Optional[Tuple[float, float]] = None,
        synthesis_window: Optional[str] = None,
        no_mode_bins: Optional[Tuple[int, ...]] = None,
        sonar_budget: Optional[Dict[str, Any]] = None,
        sigma_dB: Optional[float] = None,
        weighting: Optional[str] = None,
        track_events: Optional[int] = None,
        reduction_speed: Optional[float] = None,
        removed_delay: Optional[Dict[str, Optional[float]]] = None,
        superposed_sources: Optional[Dict[str, Any]] = None,
        resampled: Optional[str] = None,
        sample_rate: Optional[float] = None,
        **kwargs,
    ):
        # The quantity, the synthesis inputs and the derivation record are
        # this Field's own attributes, decided here once; a metadata entry
        # naming one would be a second decider.
        # A received spectrum's sample rate is its own attribute too.
        meta_keys = set(kwargs.get('metadata') or {})
        carried = sorted(meta_keys & (
            set(self._QUANTITY + self._SYNTHESIS + self._DERIVATION)
            | ({'sample_rate'} if kind == 'received_spectrum' else set())))
        if carried:
            raise ConfigurationError(
                f"Field: metadata carries {carried}, which are attributes "
                f"of the Field, not metadata.",
                remediation="Pass them as keywords: Field(..., "
                            + ", ".join(f"{t}=..." for t in carried) + ").",
                code='metadata.restates_field', parameter='metadata')
        spelled = sorted(meta_keys & (set(self._METADATA_SPEEDS)
                                      | {self._METADATA_FLOOR}))
        if spelled:
            members = [self._METADATA_SPEEDS[t] for t in spelled
                       if t in self._METADATA_SPEEDS]
            raise ConfigurationError(
                f"Field: metadata carries {spelled}, which the time-series "
                f"synthesis reads from the Field's speeds and "
                "synthesis_floor, not from metadata.",
                remediation="Pass them as keywords: Field(..., "
                            + ", ".join(
                                (["speeds=SoundSpeeds("
                                  + ", ".join(f"{m}=..." for m in members)
                                  + ")"] if members else [])
                                + (["synthesis_floor=..."]
                                   if self._METADATA_FLOOR in spelled
                                   else [])) + ").",
                code='metadata.restates_field', parameter='metadata')
        renamed = sorted(meta_keys & set(self._METADATA_DERIVATION))
        if renamed:
            raise ConfigurationError(
                f"Field: metadata carries {renamed}, which the Field holds "
                f"as its own attributes, not as metadata.",
                remediation="Pass them as keywords: Field(..., "
                            + ", ".join(
                                f"{self._METADATA_DERIVATION[t]}=..."
                                for t in renamed) + ").",
                code='metadata.restates_field', parameter='metadata')
        if band is not None:
            band = tuple(float(v) for v in np.ravel(band))
            if len(band) != 2:
                raise ConfigurationError(
                    f"Field: band={band!r} is not a (low, high) "
                    f"pair of frequencies in Hz.")
        if reduction_speed is not None and not (
                np.isfinite(float(reduction_speed))
                and float(reduction_speed) > 0.0):
            raise ConfigurationError(
                f"Field: reduction_speed={reduction_speed!r} is not a "
                f"positive finite speed (m/s).")
        if speeds is not None and not isinstance(speeds, SoundSpeeds):
            raise ConfigurationError(
                f"Field: speeds={speeds!r} is not a SoundSpeeds record.",
                remediation="Pass speeds=SoundSpeeds(surface=..., ...).")
        super().__init__(**kwargs)
        self._speeds = speeds
        self._synthesis_floor = (None if synthesis_floor is None
                                 else _least_sample_count(synthesis_floor))
        self._band = band
        self._synthesis_window = (None if synthesis_window is None
                                  else str(synthesis_window))
        # Copied on ingest, so the caller's dict never aliases it.
        self._sonar_budget = (None if sonar_budget is None
                              else dict(sonar_budget))
        self._sigma_dB = None if sigma_dB is None else float(sigma_dB)
        self._weighting = None if weighting is None else str(weighting)
        self._track_events = (None if track_events is None
                              else int(track_events))
        self._reduction_speed = (None if reduction_speed is None
                                 else float(reduction_speed))
        self._removed_delay = _removed_delay_record(removed_delay)
        self._superposed_sources = _superposed_record(superposed_sources)
        self._resampled = None if resampled is None else str(resampled)
        self._kind = str(kind) if kind else 'pressure'
        # The sample rate of the record a received spectrum was transformed
        # from tells its 0 Hz and Nyquist bins from the others, which its
        # one-sided level weighs once (Quantity.one_sided). A trace's is
        # read from its time axis, and no other kind has one.
        if self._kind == 'received_spectrum':
            if sample_rate is None:
                raise ConfigurationError(
                    "Field: a received spectrum states the sample rate of "
                    "the record it was transformed from (sample_rate=, "
                    "Hz): its level counts the 0 Hz and Nyquist bins once "
                    "and every other bin twice.",
                    remediation="Take it of the pressure trace with "
                                "to_transfer_function(), which states it, "
                                "or pass sample_rate=.",
                    code='field.no_sample_rate', parameter='sample_rate')
            sample_rate = require_positive_finite_scalar(
                sample_rate, 'Field', 'sample_rate', ' Hz')
        elif sample_rate is not None:
            raise ConfigurationError(
                f"Field: sample_rate= is stated by a received spectrum "
                f"only; this field's kind is {self._kind!r}.",
                remediation="Drop sample_rate=; a trace's sample rate is "
                            "read from its time axis (Field.sample_rate).",
                code='field.no_sample_rate', parameter='sample_rate')
        self._sample_rate = sample_rate
        if not isinstance(coords, dict):
            raise ConfigurationError(
                "Field.coords: must be a dict of axis_name → 1-D array."
            )
        normalised: Dict[str, np.ndarray] = {}
        for name, v in coords.items():
            # Ahead of the float64 cast below, which discards an imaginary
            # part — see reject_complex for the two ways it does it. A
            # complex coordinate is the axis, not the data: :attr:`data` is
            # complex on every pressure field, but at() and the slicers read
            # the coords as real distances.
            reject_complex(v, f"Field.coords[{name!r}]")
            # np.array (not asarray) so each Field owns its coord vectors —
            # slices/derived Fields never alias a parent's (or caller's) arrays.
            arr = np.atleast_1d(np.array(v, dtype=float))
            if arr.ndim != 1:
                raise ConfigurationError(
                    f"Field.coords[{name!r}]: must be 1-D; got shape {arr.shape}."
                )
            # A NaN/inf coordinate makes every |axis - label| distance on
            # this axis NaN at that sample, so at()'s argmin can land on it
            # and hand back a sample no label ever named.
            require_finite(arr, f"Field.coords[{name!r}]")
            normalised[name] = arr
        self.coords: Dict[str, np.ndarray] = normalised

        # Copy on ingest so the stored field never aliases the caller's (or a
        # model's scratch) array — external mutation of the source must not
        # silently corrupt the result.
        data = np.array(data)
        expected = tuple(normalised[name].size for name in normalised)
        if data.shape != expected:
            raise ConfigurationError(
                f"Field.data: shape {data.shape} does not match coord sizes "
                f"{expected} (axes: {list(normalised)})"
            )
        self.data = data
        self.pinned: Dict[str, float] = (
            {k: float(v) for k, v in pinned.items()} if pinned else {}
        )
        # A pinned coordinate is an axis collapsed to one value; one that is
        # also a live axis would overwrite that axis's labels on export.
        both = sorted(set(self.pinned) & set(normalised))
        if both:
            raise ConfigurationError(
                f"Field.pinned: {both} also name an axis of this field "
                f"({list(normalised)}); a coordinate is either an axis or "
                f"pinned to one value, not both.")
        self.aux_coords: Dict[str, Tuple[str, np.ndarray]] = (
            self._normalise_aux_coords(aux_coords))
        self._no_mode_bins = self._normalise_no_mode_bins(no_mode_bins)
        # The unit is decided here, once: the one given, else the storage
        # rule applied to the data and axes this Field is built with. Every
        # derived Field is given it (:meth:`replace`), so a slice inherits
        # its parent's unit instead of re-deriving it from what the slice has
        # left — a time trace sliced at one instant has no time axis, and
        # re-derived it read as TL in dB.
        self._unit = str(unit) if unit else self._storage_unit()
        # Coherence is decided here too, once, for a pressure field: the
        # producer's answer when it gave one (a model run stamps its declared
        # ``outputs[mode]`` answer), else the one this Field's axes and
        # identity give now. A slice inherits the answer: a snapshot of a
        # trace has no time axis left and, re-decided, read as a coherent
        # frequency-domain field. Every other kind has no answer.
        if self._kind != 'pressure':
            self._coherent = None
        elif coherent is not None:
            self._coherent = bool(coherent)
        else:
            self._coherent = self._storage_coherence()
        self._reference = None if reference is None else float(reference)
        self._reference_unit = (None if reference_unit is None
                                else str(reference_unit))
        # Validate the quantity pair where it enters, not where it is read: a
        # typo'd kind that survives construction resurfaces as a wrong colour
        # scale or a wrong argmax direction, with nothing pointing back here.
        _quantities.label(self.kind, self.unit)

    def _normalise_no_mode_bins(self, bins):
        """``no_mode_bins`` checked against the ``frequency`` axis: the
        distinct whole-number indices of its samples, sorted (a NetCDF
        attribute reads them back as floats); ``None`` for none."""
        if bins is None:
            return None
        values = np.atleast_1d(np.asarray(bins, dtype=float)).ravel()
        if not values.size:
            return None
        n = (self.coords['frequency'].size if 'frequency' in self.coords
             else None)
        if n is None or not all(float(v).is_integer() and 0 <= v < n
                                for v in values):
            raise ConfigurationError(
                f"Field: no_mode_bins={tuple(values.tolist())} are not "
                f"indices of this field's frequency axis "
                + ("(it has none)." if n is None else f"(0..{n - 1})."),
                remediation="Pass the indices of the frequency bins where "
                            "the normal-mode binary found no mode, on a "
                            "field with a frequency axis.")
        return tuple(sorted({int(v) for v in values}))

    def _no_mode_bins_on(self, coords):
        """:attr:`no_mode_bins` on a field whose axes are ``coords``: the
        bins whose frequency its ``frequency`` axis still holds, at their
        index there; ``None`` when it holds none or has no such axis."""
        axis = coords.get('frequency')
        if axis is None or not self._no_mode_bins:
            return None
        kept = np.asarray(self.coords['frequency'])[list(self._no_mode_bins)]
        found = np.flatnonzero(np.isin(np.asarray(axis, dtype=float), kept))
        return tuple(int(i) for i in found) or None

    def _normalise_aux_coords(self, aux_coords):
        """``aux_coords`` checked against the axes: each entry ``name ->
        (dim, values)`` is a real 1-D label array along the axis ``dim``, one
        value per sample of it, under a name that is neither an axis nor
        pinned. A label may be NaN (not known at that sample, as after
        :meth:`reindex`) but never infinite. Stored as its own float copy."""
        out: Dict[str, Tuple[str, np.ndarray]] = {}
        for name, entry in (aux_coords or {}).items():
            where = f"Field.aux_coords[{name!r}]"
            try:
                dim, values = entry
            except (TypeError, ValueError):
                raise ConfigurationError(
                    f"{where}: must be a (dim, values) pair; got {entry!r}."
                ) from None
            if dim not in self.coords:
                raise ConfigurationError(
                    f"{where}: runs along {dim!r}, which is not an axis of "
                    f"this field ({list(self.coords)}).")
            if name in self.coords or name in self.pinned:
                raise ConfigurationError(
                    f"{where}: {name!r} already names an axis or a pinned "
                    f"coordinate of this field.")
            reject_complex(values, where)
            arr = np.atleast_1d(np.array(values, dtype=float))
            if arr.shape != self.coords[dim].shape:
                raise ConfigurationError(
                    f"{where}: has shape {arr.shape} but the {dim!r} axis has "
                    f"{self.coords[dim].size} samples; it is one label per "
                    f"sample of that axis.")
            if np.any(np.isinf(arr)):
                raise ConfigurationError(
                    f"{where}: holds an infinite label; a label is a finite "
                    f"value, or NaN where it is not known.")
            out[str(name)] = (str(dim), arr)
        return out

    def _aux_coords_on(self, coords, keep=None):
        """The auxiliary coordinates that stay valid on ``coords``: those
        whose axis is still there with the same labels, plus those along an
        axis narrowed by the boolean mask ``keep[dim]`` (sliced with it)."""
        keep = keep or {}
        out = {}
        for name, (dim, values) in self.aux_coords.items():
            if dim in keep:
                out[name] = (dim, values[keep[dim]])
            elif dim in coords and np.array_equal(coords[dim],
                                                  self.coords[dim]):
                out[name] = (dim, values)
        return out

    def replace(self, **changes) -> "Field":
        """A new Field like this one, with ``changes`` applied.

        Everything not named carries over, ``components`` and a received
        spectrum's ``sample_rate`` while ``kind`` is unchanged; ``aux_coords``,
        :attr:`no_mode_bins` and a ``location`` derived from the ``transect``
        follow what they belong to.

        Parameters
        ----------
        **changes
            Any constructor keyword, identity included, ``components`` or
            ``sample_rate``; ``coherent=None`` decides the coherence anew.

        Returns
        -------
        Field
            Built by the constructor, so it passes every check a new Field does.

        Raises
        ------
        ConfigurationError
            A name that is no constructor keyword, and the constructor's refusals.
        """
        fields = {'data': self.data, 'coords': self.coords,
                  'pinned': self.pinned, **self.id_kwargs(),
                  **self._quantity(), 'speeds': self._speeds,
                  'synthesis_floor': self._synthesis_floor,
                  **self._derivation(),
                  'components': None, 'sample_rate': None}
        allowed = set(fields) | {'aux_coords'}
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ConfigurationError(
                f"Field.replace: {unknown} name no field of a Field; the "
                f"names are {sorted(allowed)}.")
        fields.update(changes)
        # A location derived from the transect follows a new transect, as an
        # Environment's does (location_follows_transect).
        if ('transect' in changes and 'location' not in changes
                and location_follows_transect(self.location, self.transect)):
            fields['location'] = None
        # The same quantity keeps the results it was built from, as the same
        # objects; a derivation to another quantity starts without them.
        if 'components' not in changes and fields['kind'] == self.kind:
            fields['components'] = self.components
        if 'sample_rate' not in changes and fields['kind'] == self.kind:
            fields['sample_rate'] = self._sample_rate
        if 'aux_coords' not in changes:
            fields['aux_coords'] = self._aux_coords_on(fields['coords'])
        if 'no_mode_bins' not in changes:
            fields['no_mode_bins'] = self._no_mode_bins_on(fields['coords'])
        return Field(**fields)

    def _quantity(self) -> dict:
        """The quantity (``kind``, ``unit``, ``coherent``, ``reference``,
        ``reference_unit``) as constructor keywords: what :meth:`replace`
        carries to a derived Field, so it inherits the quantity; a derivation
        that changes it states the new one."""
        return dict(kind=self._kind, unit=self._unit, coherent=self._coherent,
                    reference=self._reference,
                    reference_unit=self._reference_unit)

    def _derivation(self) -> dict:
        """The derivation record (every :attr:`_DERIVATION` attribute, the class's
        derivation keywords from ``band`` to ``resampled``) as constructor
        keywords: what :meth:`replace` carries to a derived Field.
        """
        return {tag: getattr(self, f'_{tag}') for tag in self._DERIVATION}

    def _storage_unit(self) -> str:
        """The unit this Field's storage implies, for a Field built with no
        unit tag: pressure is linear Pa when the data is complex or carries
        a ``time`` axis, and a level in dB otherwise; every other kind takes
        its first registered unit — the only one for most, the linear unit
        of a particle velocity or an intensity, whose real data (a real
        part, an active intensity) is no level until :meth:`to_dB` makes
        it one."""
        units = _quantities.quantity(self.kind).units
        if self.kind != 'pressure':
            return next(iter(units))
        return 'Pa' if (self.is_complex or 'time' in self.coords) else 'dB'

    def _storage_coherence(self) -> Optional[bool]:
        """The coherence a pressure Field built with no ``coherent`` tag
        implies: no answer for a time-domain trace (a ``time`` axis, or one
        pinned), else ``True`` when it carries a :attr:`phase_reference` or
        came from a ``COHERENT_TL`` run, and ``False`` otherwise."""
        if 'time' in self.coords or 'time' in self.pinned:
            return None
        return (self.phase_reference is not None
                or self.run_mode == 'coherent_tl')

    # ── shape / dtype ─────────────────────────────────────────────────

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of ``data``, one length per axis."""
        return self.data.shape

    @property
    def axes(self) -> List[str]:
        """The axis names, the keys of ``coords`` in ``data``'s axis order."""
        return list(self.coords)

    @property
    def is_complex(self) -> bool:
        """Whether ``data`` is complex."""
        return bool(np.iscomplexobj(self.data))

    @property
    def kind(self) -> str:
        """The quantity the values are: ``'pressure'``, else the ``kind=`` given.

        Transmission loss is pressure in dB, not a kind; the domain is the ``time``
        or ``frequency`` axis, the storage ``data.dtype``. Whether less dB is
        louder depends on the kind (:meth:`max`).
        """
        return self._kind

    @property
    def unit(self) -> str:
        """The unit of ``data``: ``'Pa'`` or ``'dB'`` for pressure, a registered unit for any other kind.

        The ``unit=`` given, else read off the storage: complex or time-domain
        pressure is ``'Pa'``, real frequency-domain pressure ``'dB'``, another kind
        its first unit. Derived Fields inherit it.
        """
        return self._unit

    @property
    def reference(self) -> Optional[float]:
        """The linear value 0 dB refers to, or None.

        Set on an ambiguity surface (dB re its peak) and on exposure and peak maps
        (``ref**2``): ``reference * 10**(data / 10)`` is the linear quantity.
        Derived Fields inherit it.
        """
        return self._reference

    @property
    def reference_unit(self) -> Optional[str]:
        """The unit of :attr:`reference` (``'1'``, ``''``, ``'Pa²·s'``, ``'Pa²'``), or None without one.
        """
        return self._reference_unit

    @property
    def coherent(self) -> Optional[bool]:
        """Whether this pressure field is a coherent sum over paths, or None.

        The producer's answer, else True for frequency-domain pressure with a
        ``phase_reference`` or from ``COHERENT_TL``. Inherited, but False after
        :meth:`broadband_loss` and an incoherent :meth:`superpose`; None for traces,
        their snapshots and other kinds.
        """
        return self._coherent

    @property
    def speeds(self) -> Optional[SoundSpeeds]:
        """The medium's named speeds (:class:`~uacpy.SoundSpeeds`), or None.

        Those the producer stated, ``waveguide_min`` and ``waveguide_max`` taken
        from ``run_settings`` where it states none; the syntheses place their
        records by them.
        """
        settings = self.run_settings
        waveguide = (None if settings is None
                     else getattr(settings, 'waveguide', None))
        if self._speeds is None:
            return (None if waveguide is None
                    else SoundSpeeds().with_waveguide(waveguide))
        return self._speeds.with_waveguide(waveguide)

    @property
    def synthesis_floor(self) -> Optional[int]:
        """The time-sample count of the producer's own transform, rounded up, or None.

        mpiramS's ``Nsam``, OASP's ``NX``, OASSP's ``NT``: a record of the run; a
        synthesis sizes its record from its own rate and the frequency spacing.
        """
        return self._synthesis_floor

    @property
    def band(self) -> Optional[Tuple[float, float]]:
        """The band ``(low, high)`` in Hz the field stands for, or None.

        The band a reducer collapsed onto one pinned centroid, or the pulse band
        SPARC marched; None once one frequency is kept (:meth:`at`,
        :meth:`extract_tone`) or the band is a frequency axis.
        """
        return self._band

    @property
    def synthesis_window(self) -> Optional[str]:
        """The band window a trace was synthesised through (``'hann'``, ...), or None.

        :meth:`to_transfer_function` of such a trace warns: its spectrum still
        carries the window.
        """
        return self._synthesis_window

    @property
    def no_mode_bins(self) -> Optional[Tuple[int, ...]]:
        """Sorted indices of the frequency bins where a normal-mode binary found no mode, or None.

        Held as NaN; every synthesis takes them as zero, the empty modal sum,
        naming them in one warning. A derived field keeps those its axis still
        holds.
        """
        return self._no_mode_bins

    @property
    def sonar_budget(self) -> Optional[Dict[str, Any]]:
        """The budget a signal-excess map was built with, or None.

        As ``SonarBudget.to_dict()`` writes it, carried onto the maps derived from
        it; ``SonarBudget.from_dict(field.sonar_budget)`` rebuilds it. A copy.
        """
        if self._sonar_budget is None:
            return None
        return {name: (value.copy() if isinstance(value, np.ndarray)
                       else value)
                for name, value in self._sonar_budget.items()}

    @property
    def sigma_dB(self) -> Optional[float]:
        """The fluctuation spread (dB) of a detection-probability map, or None.

        As :func:`~uacpy.sonar.transition_probability_field` computed it.
        """
        return self._sigma_dB

    @property
    def weighting(self) -> Optional[str]:
        """The frequency weighting of an exposure map, or None when unweighted.

        A hearing-group name, or ``'custom'`` for a function or table.
        """
        return self._weighting

    @property
    def track_events(self) -> Optional[int]:
        """How many events :meth:`track_exposure` summed, or None.

        The ``range`` axis is then the receiver's closest approach to the track.
        """
        return self._track_events

    @property
    def reduction_speed(self) -> Optional[float]:
        """The speed ``c`` (m/s) the ``time`` axis is reduced by, or None.

        The axis is ``t - |r|/c``, so a cell at range ``r`` holds the absolute
        times ``time + |r|/c``; None for an absolute time axis, or none.
        """
        return self._reduction_speed

    @property
    def removed_delay(self) -> Optional[Dict[str, Optional[float]]]:
        """The delay :meth:`remove_delay` took out, ``{'delay': τ0, 'sound_speed': c}``, or None.

        Range ``r`` was advanced by ``τ0 + r/c`` (``τ0`` when ``c`` is None); every
        synthesis puts it back first. None on a dB map derived from such ``H(f)``.
        A copy.
        """
        record = self._removed_delay
        return None if record is None else dict(record)

    @property
    def superposed_sources(self) -> Optional[Dict[str, Any]]:
        """What :meth:`superpose` added, ``{'depths', 'weights', 'coherent'}``, or None.

        Depths (m) and the weight of each (complex for a coherent sum, magnitudes
        otherwise); a weighted one-depth run records its own. The plotters caption
        by it. A copy.
        """
        record = self._superposed_sources
        return None if record is None else {
            key: (list(value) if isinstance(value, list) else value)
            for key, value in record.items()}

    @property
    def resampled(self) -> Optional[str]:
        """The method of the latest :meth:`resample_to` that made this grid, or None.

        Carried onto every field cut or derived from it, files included;
        :meth:`particle_velocity` refuses such a field.
        """
        return self._resampled

    @classmethod
    def _derivation_from(cls, metadata, stated):
        """The derivation keywords: each one ``stated`` holds, else the
        one ``metadata`` keeps under its own name (the attrs
        :meth:`to_xarray` writes), which is popped from it either way. A
        budget held as a JSON string (the form :meth:`to_xarray` writes) is
        parsed."""
        out = {}
        for tag in cls._DERIVATION:
            kept = metadata.pop(tag, None)
            value = stated.get(tag)
            out[tag] = kept if value is None else value
        if isinstance(out['sonar_budget'], str):
            out['sonar_budget'] = _from_json(json.loads(out['sonar_budget']))
        if isinstance(out['removed_delay'], str):
            out['removed_delay'] = json.loads(out['removed_delay'])
        if isinstance(out['superposed_sources'], str):
            out['superposed_sources'] = _from_json(
                json.loads(out['superposed_sources']))
        return out

    # ── persistence ───────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Write the field to a plain dict, for caching and a round trip.

        Numpy arrays, scalars and plain dicts (``coords``, ``pinned``,
        ``metadata``), the quantity, synthesis inputs and derivation record at the
        top level; ``aux_coords`` and a received spectrum's ``sample_rate`` if set.

        Returns
        -------
        dict
            Pickles as it is; :meth:`from_dict` rebuilds the Field.
        """
        out = {
            'kind': self.kind,
            'unit': self.unit,
            'coherent': self.coherent,
            'reference': self.reference,
            'reference_unit': self.reference_unit,
            'speeds': (None if self._speeds is None
                       else self._speeds.to_dict()),
            'synthesis_floor': self._synthesis_floor,
            **self._derivation(),
            'data': self.data.copy(),
            'coords': {k: v.copy() for k, v in self.coords.items()},
            'pinned': dict(self.pinned),
            **self._identity_dict(),
        }
        if self.aux_coords:
            out['aux_coords'] = {name: (dim, values.copy()) for name, (dim, values)
                                 in self.aux_coords.items()}
        if self._sample_rate is not None:
            out['sample_rate'] = self._sample_rate
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Field':
        """Rebuild a Field from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of
            ``np.savez(f, **d)``, which unpickles: load only files you wrote.

        Returns
        -------
        Field
            The field as it was written.

        Raises
        ------
        ConfigurationError
            An entry missing, and the constructor's refusals.
        """
        d = cls._unwrap_saved(d, payload=('data',), required=(
            'coords', 'kind', 'unit', 'coherent', 'pinned', 'reference',
            'reference_unit', 'speeds', 'synthesis_floor', 'band',
            'sigma_dB', 'sonar_budget', 'no_mode_bins', 'synthesis_window',
            'reduction_speed', 'removed_delay', 'weighting', 'track_events',
            'superposed_sources', 'resampled'))
        identity = cls._identity_from_dict(d)
        # The quantity the field held, not one re-read from the data.
        quantity = {tag: d.get(tag) for tag in cls._QUANTITY}
        speeds = d.get('speeds')
        speeds = None if speeds is None else SoundSpeeds.from_dict(speeds)
        floor = d.get('synthesis_floor')
        derivation = cls._derivation_from({}, d)
        return cls(
            data=np.asarray(d['data']),
            coords={k: np.asarray(v) for k, v in d['coords'].items()},
            pinned=d.get('pinned') or None,
            aux_coords=d.get('aux_coords') or None,
            speeds=speeds, synthesis_floor=floor,
            sample_rate=d.get('sample_rate'),
            **derivation,
            **quantity,
            **identity,
        )

    #: ``attrs`` keys :meth:`to_xarray` writes for the identity surface;
    #: every other attr is read back into ``metadata``, ``long_name`` too
    #: unless it is the one uacpy writes for the kind and unit
    #: (:meth:`_own_long_name`).
    _XARRAY_IDENTITY_ATTRS = ('kind', 'units', 'unit', 'coherent',
                              'reference', 'reference_unit',
                              *Result._IDENTITY_ATTRS)

    @staticmethod
    def _own_long_name(kind, unit):
        """The CF ``long_name`` uacpy writes for a ``(kind, unit)``
        field (:class:`~uacpy.core.results.quantities.Quantity`'s
        ``long_names``), ``None`` for a pairing that has none."""
        quantity = _quantities.QUANTITIES.get(kind)
        return None if quantity is None else quantity.long_names.get(unit)

    def to_xarray(self):
        """Convert the field to an ``xarray.DataArray``; needs the ``uacpy[xarray]`` extra.

        Dims are the axes; ``pinned`` labels are scalar coordinates, ``aux_coords``
        non-dimension ones. Named by what its numbers are: ``pressure`` in Pa,
        ``transmission_loss`` in dB, ``received_spectrum_level``, ...

        Returns
        -------
        xarray.DataArray
            ``attrs``: ``kind``, ``units``, the quantity tags set; the identity,
            ``run_settings`` as JSON beside ``run_settings_summary``, ``location``,
            ``transect``, ``date`` in ISO, ``data_sources`` as JSON;
            ``speeds_<member>``, ``synthesis_floor``, a spectrum's ``sample_rate``;
            the derivation record by name (``band`` an array, dicts as JSON); each
            ``metadata`` entry as itself, a complex one as ``<key>_real`` /
            ``<key>_imag``, number tuples as arrays, string lists as JSON, listed
            in ``complex_attrs``, ``tuple_attrs``, ``string_list_attrs``.

        Raises
        ------
        ConfigurationError
            xarray not installed.

        Warns
        -----
        FallbackWarning
            A ``metadata`` entry no attribute holds (a dict, a 2-D array), left out.
        """
        xr = require_extra('xarray', 'Field.to_xarray')
        # Each coordinate with its CF units and, by name, the CF axis
        # attributes (a depth axis: positive='down', axis='Z').
        coords = {name: (name, np.asarray(v),
                         coordinate_attrs(name,
                                          _quantities.coordinate_unit(name)))
                  for name, v in self.coords.items()}
        coords.update({name: (dim, np.asarray(values),
                              units_attrs(_quantities.coordinate_unit(name)))
                       for name, (dim, values) in self.aux_coords.items()})
        coords.update({name: ((), float(v),
                              units_attrs(_quantities.coordinate_unit(name)))
                       for name, v in self.pinned.items()})
        attrs = {'kind': self.kind, 'units': self.unit}
        # CF's ``long_name``: what the numbers are, in words beside the
        # variable name; a ``long_name`` of the metadata is the user's and
        # is written instead.
        quantity = _quantities.quantity(self.kind)
        long_name = self._own_long_name(self.kind, self.unit)
        if long_name is not None and 'long_name' not in (self.metadata or {}):
            attrs['long_name'] = long_name
        for tag in ('coherent', 'reference', 'reference_unit'):
            if getattr(self, tag) is not None:
                attrs[tag] = getattr(self, tag)
        attrs.update(self._identity_attrs())
        # The speeds the synthesis readers need, the run settings' waveguide
        # included, which the summary string cannot give back.
        speeds = self.speeds
        if speeds is not None:
            for name, value in speeds.to_dict().items():
                if value is not None:
                    attrs[f'speeds_{name}'] = value
        if self._synthesis_floor is not None:
            attrs['synthesis_floor'] = self._synthesis_floor
        # A received spectrum's own sample rate (its metadata holds none).
        if self._sample_rate is not None:
            attrs['sample_rate'] = self._sample_rate
        # The source identity is written as every result's export writes
        # it (Result._export_attrs), beside the metadata.
        source = self._source_identity()
        # The derivation record is written under its own names too; the
        # budget, a dict no attribute holds, as its JSON.
        derivation = self._derivation()
        if derivation['sonar_budget'] is not None:
            derivation['sonar_budget'] = json.dumps(
                _to_json(derivation['sonar_budget']))
        if derivation['removed_delay'] is not None:
            derivation['removed_delay'] = json.dumps(
                derivation['removed_delay'])
        if derivation['superposed_sources'] is not None:
            derivation['superposed_sources'] = json.dumps(
                _to_json(derivation['superposed_sources']))
        # The file's global attributes are the file's: to_netcdf writes
        # them at the root.
        encode_attrs({**(self.metadata or {}), **source, **derivation},
                     attrs,
                     skip=(*self._XARRAY_IDENTITY_ATTRS, GLOBAL_ATTRS_KEY),
                     who='Field.to_xarray')
        return xr.DataArray(np.asarray(self.data), coords=coords,
                            dims=list(self.coords),
                            name=quantity.export_name(self.unit),
                            attrs=attrs)

    @classmethod
    def from_xarray(cls, array) -> 'Field':
        """Build a Field from an ``xarray.DataArray``, as :meth:`to_xarray` writes it.

        Scalar coordinates become ``pinned``, 1-D non-dimension ones
        ``aux_coords``, unknown attrs ``metadata``; the engine comes back as its
        ``model_source_id`` alone.

        Parameters
        ----------
        array : xarray.DataArray
            An array as :meth:`to_xarray` writes it or ``xarray.open_dataarray``
            reads it back.

        Returns
        -------
        Field
            A pinned, narrowed or reordered ``frequency`` / ``source_depth`` axis
            narrows its identity, and ``source_weights``, to its labels.

        Raises
        ------
        ConfigurationError
            A dimension without a coordinate, and the constructor's refusals.

        Warns
        -----
        FallbackWarning
            Once per process, an array with neither a ``kind`` nor a ``units``
            attribute, read with the constructor's defaults.
        """
        # A file's complex data, stored as real and imaginary parts.
        array = join_complex(array)
        untagged = untagged_array(array)
        missing = [d for d in array.dims if d not in array.coords]
        if missing:
            raise ConfigurationError(
                f"Field.from_xarray: dimension(s) {missing} carry no "
                f"coordinate; a Field axis needs its labels.")
        coords = {d: np.asarray(array.coords[d].values, dtype=float)
                  for d in array.dims}
        pinned = {name: float(c.values) for name, c in array.coords.items()
                  if name not in array.dims and np.ndim(c.values) == 0}
        aux_coords = {name: (c.dims[0], np.asarray(c.values, dtype=float))
                      for name, c in array.coords.items()
                      if name not in array.dims and np.ndim(c.values) == 1}
        attrs = dict(array.attrs)
        identity = cls._identity_from_attrs(attrs,
                                            cls._XARRAY_IDENTITY_ATTRS)
        metadata = dict(identity.pop('metadata') or {})
        # The long_name uacpy writes is passed over; any other is metadata.
        if metadata.get('long_name') == cls._own_long_name(
                attrs.get('kind'), attrs.get('units')):
            metadata.pop('long_name', None)
        source = {tag: identity.pop(tag) for tag in cls._SOURCE_IDENTITY}
        named = {key[len('speeds_'):]: float(metadata.pop(key))
                 for key in list(metadata) if key.startswith('speeds_')}
        speeds = SoundSpeeds(**named) if named else None
        floor = metadata.pop('synthesis_floor', None)
        # A received spectrum's own sample rate; on any other kind (an
        # external array of a recording, say) the attr stays metadata.
        sample_rate = (metadata.pop('sample_rate', None)
                       if attrs.get('kind') == 'received_spectrum' else None)
        derivation = cls._derivation_from(metadata, {})
        # The no-mode bins index the band the attrs list; an array narrowed
        # along it keeps those whose frequency it still holds.
        derivation['no_mode_bins'] = _no_mode_bins_of(
            derivation['no_mode_bins'], identity.get('frequencies'), coords)
        # An array that leaves an axis's identity out of its attrs (the
        # fields of several sources saved side by side along that axis) has
        # it in the axis's labels.
        for axis, key in _AXIS_IDENTITY_ATTR.items():
            if axis in coords and identity.get(key) is None:
                identity[key] = coords[axis]
        # The weights follow the source_depth identity they are listed by.
        identity['source_weights'] = source.pop('source_weights')
        _narrowed_identity(
            identity, [axis for axis, key in _AXIS_IDENTITY_ATTR.items()
                       if (axis in pinned
                           and (identity[key] is None
                                or (np.size(identity[key]) > 1
                                    and np.any(np.asarray(identity[key])
                                               == pinned[axis]))))
                       or (axis in coords
                           and not np.array_equal(
                               np.asarray(identity[key], dtype=float),
                               coords[axis]))],
            coords=coords, pinned=pinned)
        field = cls(
            data=np.asarray(array.values), coords=coords,
            pinned=pinned or None, aux_coords=aux_coords or None,
            # CF's ``units``.
            kind=attrs.get('kind'), unit=attrs.get('units'),
            coherent=(None if attrs.get('coherent') is None
                      else bool(attrs['coherent'])),
            reference=attrs.get('reference'),
            reference_unit=attrs.get('reference_unit'),
            metadata=metadata or None,
            speeds=speeds, synthesis_floor=floor, sample_rate=sample_rate,
            **derivation,
            **identity, **source,
        )
        if untagged and cls not in _SAID_UNTAGGED_ARRAY:
            # A routine reading note: said once per process for each class.
            _SAID_UNTAGGED_ARRAY.add(cls)
            loss = (' (transmission loss)' if field.kind == 'pressure'
                    and field.unit == 'dB' else '')
            warnings.warn(
                f"{cls.__name__}.from_xarray: the array carries neither a "
                f"'kind' nor a 'units' attribute, so it is read with the "
                f"constructor's defaults: {field.kind!r} in "
                f"{field.unit!r}{loss}. Set da.attrs['kind'] and "
                f"da.attrs['units'] (or build Field(data=..., coords=..., "
                f"kind=..., unit=...)) to say what it holds. Said once per "
                f"process.", FallbackWarning,
                skip_file_prefixes=USER_FRAME_SKIP)
        return field

    def __repr__(self) -> str:
        return build('Field', [self.model or None, *self._repr_bits()])

    def _repr_bits(self) -> List[str]:
        """What :meth:`__repr__` says after the model, in its order and its
        words: what the values are, then how they were made (the .shd
        normalisation, the band, the weighting, a track product, the axes,
        the reduced time, the removed delay, the pinned coordinates).
        ``VectorField``'s repr reads both off its parts, so a vector and a
        part say them alike."""
        # What the values are, in the words an export names them by where
        # the kind alone does not say it: a pressure field in dB holds
        # transmission loss (``Quantity.export_names``).
        quantity = _quantities.QUANTITIES.get(self.kind)
        exported = (None if quantity is None
                    else quantity.export_names.get(self.unit))
        held = self.kind if exported is None else exported.replace('_', ' ')
        summed = self.superposed_sources
        if (exported == 'transmission_loss' and summed is not None
                and len(summed['depths']) > 1):
            # Several sources summed keep the one-source reference, so the
            # loss is not the transmission loss of any of them: the name
            # the plot's colourbar gives it.
            held = 'total propagation loss'
        bits = [' '.join(str(v) for v in (held, self.unit) if v)]
        # A .shd read back, not yet brought onto the package convention
        # (which sets a phase reference).
        if (self.backend == SHD_FILE_BACKEND
                and self.phase_reference is None):
            bits.append("values in the engine's own normalisation "
                        "(uacpy.models.kraken.shd_to_pressure for a Kraken "
                        ".shd)")
        # With no frequency axis, the frequencies read as f0 and
        # n_frequencies read them (_frequency_values): a band in the
        # identity (a synthesised time series, say) is stated as the band,
        # not its first sample, and a pinned frequency as that frequency; a
        # map that collapsed a band (an exposure, a band loss) states the
        # band it spans, and its weighting.
        if 'frequency' not in self.coords:
            band = self._frequency_values()
            if self._band is not None:
                lo, hi = self._band
                bits.append(f"band {qty(lo)}–{qty(hi, 'Hz')}")
            elif band is not None and len(band) > 1:
                bits.append(f"band {qty(np.min(band))}–"
                            f"{qty(np.max(band), 'Hz')} ({len(band)} "
                            f"frequencies)")
            elif band is not None:
                bits.append(coordinate_axis('frequency', float(band[0])))
        if self.weighting:
            bits.append(f"{self.weighting}-weighted")
        # A track product's range axis is the closest-approach distance
        # (track_exposure), not the range from one source.
        if self.track_events is not None:
            bits.append(f"track sum of {self.track_events} events"
                        + (", range = closest-approach distance"
                           if 'range' in self.coords else ""))
        elif 'position' in self.coords and self.kind == 'sound_exposure':
            bits.append("track exposure per event, range = closest-approach "
                        "distance")
        bits.append(' × '.join(coordinate_axis(name, values)
                               for name, values in self.coords.items())
                    or 'scalar')
        if self._sample_rate is not None:
            bits.append(f"record at {qty(self._sample_rate, 'Hz')}")
        if self._reduction_speed is not None:
            bits.append(f"time reduced by r/{self._reduction_speed:g} m/s")
        removed = self._removed_delay
        if removed is not None:
            terms = ([f"{removed['delay']:g} s"] if removed['delay']
                     else []) + ([f"r/{removed['sound_speed']:g} m/s"]
                                 if removed['sound_speed'] is not None
                                 else [])
            bits.append(f"delay {' + '.join(terms) or '0 s'} removed")
        if self.pinned:
            bits.append("at " + ", ".join(
                f"{name}="
                + (qty(value, _quantities.coordinate_unit(name))
                   if isinstance(value, (int, float, np.number))
                   else repr(value))
                + (" (band centroid)" if name == 'frequency'
                   and self._band is not None else "")
                for name, value in self.pinned.items()))
        return bits

    # ── value accessors ───────────────────────────────────────────────

    def _require_family(self, who: str, what: str,
                        families: Tuple[str, ...] = ('pressure',), *,
                        velocity_remedy: str = '',
                        spectrum_remedy: str = '',
                        remediation: str = '') -> None:
        """Refuse this Field unless its kind is of one of ``families``
        (:attr:`~uacpy.core.results.quantities.Quantity.family`): ``what``,
        what ``who`` makes or reads, is defined on those alone, and the
        values of any other kind are not what it takes
        (``field.not_pressure``, ``parameter='kind'``). The message says
        what the kind is, and the remediation is its family's
        (:func:`_family_refusal`), ``velocity_remedy`` opening a velocity
        component's with the call's own way out and ``spectrum_remedy``
        replacing a received spectrum's with it; ``remediation``, the
        call's own, replaces it for every kind refused."""
        spec = _quantities.quantity(self.kind)
        if spec.family in families:
            return
        on = ' or '.join(_trace_quantity(family) for family in families)
        held, remedy = _family_refusal(spec, velocity_remedy,
                                       spectrum_remedy)
        raise ConfigurationError(
            f"{who}: {what} is defined on {on}; this Field is "
            f"kind={self.kind!r}, {held}, whose values are not {on}.",
            remediation=remediation or remedy, code='field.not_pressure',
            parameter='kind')

    def _require_dB_form(self, who: str) -> None:
        """Refuse this field where it has no dB form, with an
        :class:`~uacpy.core.exceptions.UnavailableViewError`
        (``field.no_level``) naming ``who``, the call made.

        A field has a dB form when it is already in dB, when its kind
        declares a level (a particle velocity, an intensity, a received
        spectrum), or when its data are complex and its kind is measured in
        dB (a pressure: its transmission loss). Nothing else has one: a
        time trace holds the samples of a signal, a kind with no dB unit (an
        impedance, ρc·v, an angle, a probability) has no level, and real
        data in a linear unit is not a level. :attr:`dB`, :meth:`view`,
        :meth:`to_dB`, :meth:`at_source_level`, the incoherent
        :meth:`superpose` and the sonar budgets all refuse by this one
        rule."""
        if 'time' in self.coords:
            raise UnavailableViewError(
                f"{who}: a time-domain trace holds samples of "
                f"{_trace_quantity(self.kind)}, not a level.",
                remediation="The samples are .data (value='real' in a plot "
                            "or view); .extract_tone(f) recovers a complex "
                            "narrowband field, which has a dB view.",
                code='field.no_level', parameter='coords')
        spec = _quantities.quantity(self.kind)
        if (spec.one_sided and self.unit != 'dB'
                and 'frequency' not in self.coords
                and 'frequency' not in self.pinned):
            raise UnavailableViewError(
                f"{who}: this {_trace_quantity(self.kind)} holds no "
                f"frequency (no frequency axis, none pinned), so its "
                f"one-sided level cannot tell its 0 Hz and Nyquist bins "
                f"from the others.",
                remediation="Keep its frequency axis, as "
                            "to_transfer_function() returns it, or select "
                            "a bin with .at(frequency=...).",
                code='field.no_level', parameter='coords')
        if self.unit == 'dB' or spec.level is not None:
            return
        if 'dB' not in spec.units:
            raise UnavailableViewError(
                f"{who}: a field of kind {self.kind!r} has no level in dB.",
                remediation="Take its modulus, abs(field.data) or "
                            "plot(value='magnitude'), or its values, .data "
                            "or plot(value='real').",
                code='field.no_level', parameter='kind')
        if not self.is_complex:
            # A pressure in dB is read as a loss, so the dB form a caller
            # builds of real pressure depends on what the values are
            # relative to; a level kind's is its level.
            if _quantities.is_loss(self.kind):
                how = ("A pressure relative to the source at 1 m, as a "
                       "model returns it, has a transmission loss: "
                       "field.replace(data=uacpy.acoustics."
                       "transmission_loss_dB(field.data), unit='dB'). An "
                       "absolute pressure in Pa has a level re 1 µPa "
                       "instead (uacpy.acoustics.spl of a record), which "
                       "uacpy holds as kind='level', not as a pressure in "
                       "dB, which reads as a loss.")
            else:
                how = (f"If a dB view of {self.unit!r} is meaningful, take "
                       f"20*np.log10(np.abs(field.data)) yourself and tag "
                       f"the result unit='dB'.")
            raise UnavailableViewError(
                f"{who}: this field is in {self.unit!r}, not dB, so its "
                f"values are not a level.",
                remediation="Its values are .data (value='real' in a plot "
                            "or view). " + how,
                code='field.no_level', parameter='unit')

    @property
    def dB(self) -> np.ndarray:
        """The values in dB, at ``data``'s shape.

        Complex pressure gives its transmission loss ``-20·log10|data|``, a kind
        declaring a level gives that level, real dB data itself (read-only).

        Returns
        -------
        ndarray
            A loss or a level: velocity re 1 nm/s, intensity re 1 pW/m², received
            spectrum re 1 µPa²·s/Hz one-sided. An exact zero is ``+inf`` as a loss,
            ``-inf`` as a level; NaN stays NaN. Real dB data comes back as a view
            aliasing ``data``, in its dtype (float32 of a ``.shd`` result).

        Raises
        ------
        UnavailableViewError
            ``field.no_level``: a time trace, a kind with neither a level nor a dB
            unit, or real data in a linear unit. An ``AttributeError`` and a
            ``ConfigurationError``.

        Warns
        -----
        FallbackWarning
            A field over ``source_depth`` whose Source weights are not all one:
            they are not applied (:meth:`superpose` applies them).
        """
        self._require_dB_form('Field.dB')
        self._warn_if_weights_unapplied('dB')
        if self.unit != 'dB':
            # A velocity, an intensity or a received spectrum: a level re
            # its own reference, whatever the dtype, and never a
            # transmission loss.
            level = self._level()
            if level is not None:
                return level
        if self.is_complex:
            loss = transmission_loss_dB(self.data)
            return loss if _quantities.is_loss(self.kind) else -loss
        view = self.data.view()
        view.flags.writeable = False
        return view

    def _level(self) -> Optional[np.ndarray]:
        """The values as a level re the kind's reference
        (:func:`~uacpy.core.results.quantities.level_dB`), ``None`` for a
        kind with no level: what :attr:`dB` and :meth:`to_dB` give, and so
        :meth:`view` and the plots. A one-sided spectral density
        (:attr:`~uacpy.core.results.quantities.Quantity.one_sided`, the
        received spectrum) is weighed by bin, ``E_f = 2|X|²`` with ``|X|²``
        at 0 Hz and at the Nyquist frequency :attr:`sample_rate`/2, which
        have no negative twin (Pierce, *Acoustics*, §2.8.2), so that
        ``Σ E_f·Δf`` over the record's bins is its ``∫p²dt``."""
        spec = _quantities.quantity(self.kind)
        if spec.level is None:
            return None
        values = self.data
        if spec.one_sided:
            values = np.abs(values) * np.sqrt(self._one_sided_weights())
        # The private conversion: level_dB refuses a one-sided kind, whose
        # bins are weighed here.
        return _quantities._level_dB(self.kind, values)

    def _one_sided_weights(self) -> np.ndarray:
        """The weight of each frequency bin in a one-sided level: 1 at
        0 Hz and at the Nyquist frequency (:attr:`sample_rate`/2, a record
        of an even number of samples), 2 elsewhere; along the
        ``frequency`` axis, shaped to broadcast against :attr:`data`, or
        the one weight of a pinned frequency. The bins are told apart to a
        tolerance relative to the rate, since the rfft's frequencies are
        ``k/(N·dt)`` in floating point."""
        if 'frequency' in self.coords:
            freqs = self.coords['frequency']
            shape = [1] * self.data.ndim
            shape[list(self.coords).index('frequency')] = freqs.size
        else:
            freqs = np.asarray(self.pinned['frequency'], dtype=float)
            shape = []
        tol = 1e-9 * self._sample_rate
        single = ((np.abs(freqs) <= tol)
                  | (np.abs(freqs - 0.5 * self._sample_rate) <= tol))
        return np.where(single, 1.0, 2.0).reshape(shape)

    @property
    def tl(self) -> np.ndarray:
        """Transmission loss in dB: :attr:`dB`, on pressure fields only.

        The same values, under the name that says the field is pressure-derived.

        Raises
        ------
        UnavailableViewError
            ``field.no_transmission_loss``: a kind other than pressure, whose dB
            view is :attr:`dB`; ``field.no_level``: a pressure with no dB form. An
            ``AttributeError`` and a ``ConfigurationError``.

        Warns
        -----
        FallbackWarning
            A field over ``source_depth`` whose Source weights are not all one:
            they are not applied (:meth:`superpose` applies them).
        """
        if self.kind != 'pressure':
            raise UnavailableViewError(
                f"Field.tl: this field's kind is {self.kind!r} "
                f"({_trace_quantity(self.kind)}), not 'pressure', so its "
                f"values hold no transmission loss.",
                remediation="Its own dB view, where it has one, is .dB "
                            "(a level, or a loss of another kind); .tl "
                            "is the one-way propagation loss of a "
                            "pressure field.",
                code='field.no_transmission_loss', parameter='kind')
        self._require_dB_form('Field.tl')
        return self.dB

    @property
    def p(self) -> np.ndarray:
        """Complex pressure (or transfer function) values, a read-only view of ``data``.

        The flag is on the view: a write through the writeable ``data`` shows in
        it.

        Raises
        ------
        AttributeError
            A kind other than pressure, or real data, which has no phase.

        Warns
        -----
        FallbackWarning
            A field over ``source_depth`` whose Source weights are not all one:
            they are not applied (:meth:`superpose` applies them).
        """
        if self.kind != 'pressure':
            raise AttributeError(
                f"Field.p: this field's kind is {self.kind!r}, not "
                f"'pressure', so its values are not a complex pressure; "
                f"its values in {self.unit!r} are .data.")
        if not self.is_complex:
            raise AttributeError(
                f"Field.p: this field's data is real, so it holds no complex "
                f"pressure (no phase); its values in {self.unit!r} are "
                f".data.")
        self._warn_if_weights_unapplied('p')
        # Hand back a read-only view: callers must not mutate the field's
        # internal pressure array in place (``p = field.p; p *= k`` would
        # otherwise silently corrupt the result).
        view = self.data.view()
        view.flags.writeable = False
        return view

    def _warn_if_weights_unapplied(self, view: str) -> None:
        """A field over several source depths holds the unit-amplitude
        field of each; when the ``Source`` carried other weights, the view
        ``view`` shows fields those weights never touched. Say so, naming
        :meth:`superpose`, which is where they apply."""
        if 'source_depth' not in self.coords or self.source_weights is None:
            return
        weights = np.asarray(self.source_weights)
        if np.all(weights == 1.0):
            return
        warnings.warn(
            f"Field.{view}: the field holds the unit-amplitude field of each "
            f"source depth; the Source weights {weights.tolist()} it carries "
            f"are not applied to them. Call field.superpose() for the "
            f"weighted field.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)

    @property
    def magnitude(self) -> np.ndarray:
        """Element-wise amplitude ``|data|``, of complex data.

        Raises
        ------
        AttributeError
            Real data.
        """
        if not self.is_complex:
            raise AttributeError(
                "Field.magnitude: requires complex data."
            )
        return np.abs(self.data)

    @property
    def phase(self) -> np.ndarray:
        """Element-wise phase ``angle(data)`` in radians, of complex data.

        Raises
        ------
        AttributeError
            Real data.
        """
        if not self.is_complex:
            raise AttributeError("Field.phase: requires complex data.")
        return np.angle(self.data)

    # ── coord-axis conveniences ───────────────────────────────────────

    @property
    def depths(self) -> Optional[np.ndarray]:
        """The ``depth`` axis (m) as a read-only view, or None.
        """
        return self._axis_view('depth')

    @property
    def ranges(self) -> Optional[np.ndarray]:
        """The ``range`` axis (m) as a read-only view, or None.
        """
        return self._axis_view('range')

    @property
    def times(self) -> Optional[np.ndarray]:
        """The ``time`` axis (s) as a read-only view, or None.
        """
        return self._axis_view('time')

    def _axis_view(self, name: str) -> Optional[np.ndarray]:
        """Coordinate ``name`` as a read-only view: a write through an
        accessor would otherwise change the field's own axis."""
        values = self.coords.get(name)
        return None if values is None else read_only(values)

    # ── the export protocol ───────────────────────────────────────────

    def _payload(self):
        return {'data': (self.data, tuple(self.coords), self.unit)}

    def _coords(self):
        coords = {name: (values, _quantities.coordinate_unit(name))
                  for name, values in self.coords.items()}
        coords.update({name: (values, _quantities.coordinate_unit(name), dim)
                       for name, (dim, values) in self.aux_coords.items()})
        return coords

    #: What a Field adds to ``to_dataframe``'s refusal (a Field is gridded):
    #: the route to a table of levels.
    _TABLE_HINT = (" For a table of levels (TL in dB), take the dB view "
                   "first and name its column with its unit, which xarray "
                   "otherwise names after the array (transmission_loss): "
                   "field.to_dB().to_xarray().to_dataframe(name='TL_dB').")

    #: The views :meth:`view` computes, by name.
    VIEWS = ('dB', 'level', 'magnitude', 'phase', 'real', 'imag')

    def view(self, value: str) -> np.ndarray:
        """Return one derived view of ``data`` by name: what a plotter's ``value=`` draws.

        Parameters
        ----------
        value : {'dB', 'level', 'magnitude', 'phase', 'real', 'imag'}
            ``'dB'`` is :attr:`dB`, ``'level'`` it counted up (``-dB`` of a
            loss); ``'real'`` of real data is the data.

        Returns
        -------
        ndarray
            The view, read-only.

        Raises
        ------
        ConfigurationError
            ``choice.unknown`` (an unknown ``value``), ``field.not_complex``
            (``'magnitude'``, ``'phase'`` or ``'imag'`` of real data).
        UnavailableViewError
            ``field.no_level``: ``'dB'`` or ``'level'`` of a field :attr:`dB`
            refuses.

        Warns
        -----
        FallbackWarning
            ``'dB'`` or ``'level'`` over ``source_depth`` whose Source weights are
            not all one: they are not applied (:meth:`superpose` applies them).
        """
        self._require_view(value, 'Field.view')
        if value == 'dB':
            return self.dB
        if value == 'level':
            # The dB form itself, turned over where it is a loss: the
            # reference and the factor stay the ones dB reads.
            dB = self.dB
            return read_only(-dB if _quantities.is_loss(self.kind) else dB)
        if value == 'real':
            return read_only(self.data.real if self.is_complex
                             else self.data)
        return read_only({'magnitude': self.magnitude, 'phase': self.phase,
                          'imag': self.data.imag}[value])

    def _require_view(self, value: str, who: str) -> None:
        """Refuse a ``value`` this field has no view of: a name that is no
        view (``choice.unknown``), ``'dB'`` or ``'level'`` of a field with
        no dB form (:meth:`_require_dB_form`), or a complex-only view
        (``'magnitude'``, ``'phase'``, ``'imag'``) of real data
        (``field.not_complex``). :meth:`view` and the plotters' ``value=``
        refuse by this one rule, ``who`` naming the call made."""
        if value not in self.VIEWS:
            raise ConfigurationError(
                f"{who}: value={value!r} is not a view; one of "
                f"{list(self.VIEWS)}.",
                code='choice.unknown', parameter='value')
        if value in ('dB', 'level'):
            # Both are the field's dB form, so both exist where it does.
            self._require_dB_form(who)
        elif value != 'real' and not self.is_complex:
            raise ConfigurationError(
                f"{who}: value={value!r} requires complex data; this field "
                f"is real.",
                remediation="Its values are value='real'; a level in dB is "
                            "value='dB' where the field has one.",
                code='field.not_complex', parameter='value')

    @property
    def n_depths(self) -> int:
        """The number of depths, 0 without a ``depth`` axis."""
        z = self.coords.get('depth')
        return int(z.size) if z is not None else 0

    @property
    def n_ranges(self) -> int:
        """The number of ranges, 0 without a ``range`` axis."""
        r = self.coords.get('range')
        return int(r.size) if r is not None else 0

    @property
    def n_times(self) -> int:
        """The number of time samples, 0 without a ``time`` axis."""
        t = self.coords.get('time')
        return int(t.size) if t is not None else 0

    def _stated_frequency(self) -> Union[np.ndarray, float, None]:
        """The frequency this Field's values are at (Hz): its ``'frequency'``
        axis as a float array, else the frequency :meth:`at` pinned, else the
        one entry of the identity list ``frequencies`` of a field with no
        time, as a float; ``None`` when it states none (no axis, none pinned,
        and ``frequencies`` empty or a band, or the list of a time-domain
        field, a time axis or a pinned time, whose one listed frequency is
        the band it was synthesised from, not a frequency of ``H(f)``). The
        one rule every reader of a Field's frequency follows:
        :meth:`remove_delay`, the velocity derivation, ``beamform_field``,
        :attr:`f0` and the repr."""
        if 'frequency' in self.coords:
            return np.asarray(self.coords['frequency'], dtype=float)
        if 'frequency' in self.pinned:
            return float(self.pinned['frequency'])
        timed = 'time' in self.coords or 'time' in self.pinned
        if (not timed and self.frequencies is not None
                and len(self.frequencies) == 1):
            return float(self.frequencies[0])
        return None

    def _frequency_values(self) -> Optional[np.ndarray]:
        """The frequencies this Field holds: the one it states
        (:meth:`_stated_frequency`) when there is one, else the identity list
        ``frequencies`` (the band a time trace was synthesised from), else
        ``None``."""
        stated = self._stated_frequency()
        if stated is not None and np.size(stated):
            return np.atleast_1d(stated)
        if self.frequencies is not None and len(self.frequencies):
            return self.frequencies
        return None

    @property
    def n_frequencies(self) -> int:
        """The number of frequencies: the ``frequency`` axis's length, 1 for a pinned one, else ``len(frequencies)``.

        A time trace counts the band it was synthesised from; 0 when none is
        present.
        """
        f = self._frequency_values()
        return 0 if f is None else int(np.size(f))

    @property
    def f0(self) -> Optional[float]:
        """The first frequency (Hz), or None: the only one, or the lowest of an ascending band.

        Read off the ``frequency`` axis, else a pinned frequency, else
        ``frequencies`` (on a trace, the band it was synthesised from).
        """
        f = self._frequency_values()
        return None if f is None else float(f[0])

    def _warn_if_frequency_axis_undersamples(self, wanted, where: str,
                                             notices=None) -> None:
        """Warn when the FREQUENCY axis is too coarse to interpolate coherently.

        The frequency axis carries the same rotating carrier as depth and
        range, but its condition is different: a transfer function holds
        ``exp(-2*pi*i*f*r/c)``, so the phase advance between two stored bins is
        ``2*pi*df*r/c`` and the quarter-cycle limit is ``df < c/(4*r)`` at the
        field's FARTHEST range. That is usually the tightest axis on the whole
        field — at 5 km and df = 1 Hz the carrier turns 3.3 whole cycles
        between bins. Measured on ``H(f) = exp(-2*pi*i*f*r/c)/r`` with 1 Hz
        bins, interpolating to a half-bin frequency: -10.96 dB at r = 613 m,
        and 180-degree phase errors at 1877 m, 5000 m and 31.7 km, all silent.
        """
        if 'frequency' not in tuple(wanted):
            return
        freqs = self.coords.get('frequency')
        # After ``.at(range=…)`` the axis is gone and the cell's own range sits
        # in ``pinned`` — the single-cell spectrum interpolates the identical
        # carrier, so the coord spelling and the pinned one both feed the
        # limit. The pinned value is the cell's own range, which is the right
        # one for it: reading the collapsed axis instead would judge every cell
        # by the far end of the field.
        ranges = self.coords.get('range')
        if ranges is None and 'range' in self.pinned:
            ranges = np.asarray([self.pinned['range']], dtype=float)
        if freqs is None or np.size(freqs) < 2 or ranges is None \
                or not np.size(ranges):
            return
        # |diff|: a descending axis stores the same bins and ``eval`` returns
        # the same values, so the spacing it is judged by is the same too.
        df = float(np.max(np.abs(np.diff(np.asarray(freqs, dtype=float)))))
        r_max = float(np.max(np.abs(np.asarray(ranges, dtype=float))))
        if r_max <= 0.0 or df <= 0.0:
            return
        df_limit = DEFAULT_SOUND_SPEED / (4.0 * r_max)
        if df <= df_limit:
            return
        where_r = ("this cell's range" if 'range' not in self.coords
                   else "the field's farthest range")
        said = (
            f"{where}: frequency samples are {df:g} Hz apart, over the "
            f"{df_limit:.3g} Hz quarter-cycle limit c/(4r) at {where_r} "
            f"r = {r_max:g} m (nominal "
            f"c={DEFAULT_SOUND_SPEED:g} m/s), so the carrier turns "
            f"{df * r_max / DEFAULT_SOUND_SPEED:.2f} cycles between stored "
            f"bins. Interpolating across it cuts the carrier: the level and "
            f"the phase are both unreliable. Re-run the model on the target "
            f"frequencies instead, or take .dB first if only the level is "
            f"wanted.")
        if notices is None:
            warnings.warn(said, NumericsWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        else:
            notices.append((NumericsWarning, said))

    def _highest_frequency(self) -> Optional[float]:
        """Highest frequency (Hz) the field carries, or ``None``.

        Resolved from the same sources as :attr:`f0` and in the same
        order. The undersampling guard wants this rather than ``f0`` because
        the quarter-wavelength condition binds at the shortest wavelength
        present, which is the top of the band.
        """
        f = self._frequency_values()
        return None if f is None else float(np.max(np.asarray(f, dtype=float)))

    @property
    def dt(self) -> Optional[float]:
        """The time step (s), ``(t[-1] - t[0]) / (n - 1)``, or None without two time samples.

        The span over the intervals, not the first step, which would carry the
        rounding of a start time far from 0.
        """
        t = self.coords.get('time')
        if t is None or t.size < 2:
            return None
        return float((t[-1] - t[0]) / (t.size - 1))

    @property
    def sample_rate(self) -> Optional[float]:
        """The record's sample rate (Hz): ``1/dt`` of a trace, the stored rate of a received spectrum.

        None on any other field, and on a trace whose :attr:`dt` is None or whose
        time axis does not increase.
        """
        if self._sample_rate is not None:
            return self._sample_rate
        dt = self.dt
        return None if dt is None or dt <= 0.0 else 1.0 / dt

    # ── slicing ────────────────────────────────────────────────────────

    def at(self, **kwargs) -> "Field":
        """Select the nearest sample on each named axis, dropping it into ``pinned``.

        Parameters
        ----------
        **kwargs
            ``axis=label`` per axis, each label one finite real number in the
            axis's units.

        Returns
        -------
        Field
            Without those axes, the samples' labels in ``pinned``; pinning
            ``frequency`` or ``source_depth`` narrows that identity to it.

        Raises
        ------
        ConfigurationError
            An unknown or empty axis, a label that is not one finite real number,
            or one so large it absorbs the axis.

        Warns
        -----
        FallbackWarning
            A label more than half the edge step past the axis: the edge sample is
            returned.
        """
        return self._at(kwargs, who="Field.at")

    def _at(self, kwargs: Dict[str, Any], who: str,
            notices: Optional[list] = None) -> "Field":
        """:meth:`at`, its label refusals and off-axis warning naming
        ``who``, the method the caller called; ``notices`` takes the warning
        instead, as ``(category, message)`` pairs."""
        self._check_axes(kwargs)
        # The label guards (one real finite number, not axis-absorbing) and
        # the nearest rule are the ones every non-blendable carrier shares.
        labels = {name: nearest_index_on_axis(
                      self.coords[name], v, name, who=who,
                      several=_SEVERAL_LABELS.format(name=name))
                  for name, v in kwargs.items()}
        for name, v in kwargs.items():
            self._warn_label_off_axis(name, float(v), who, notices)
        return self._slice(labels)

    def _warn_label_off_axis(self, name: str, label: float, who: str,
                             notices: Optional[list] = None) -> None:
        """Warn when ``label`` lies more than half the edge sample step past
        either end of the ``name`` axis: the nearest sample is then the edge
        one, a different place from the one asked for. A one-sample axis has
        no step to measure against and is left alone."""
        said = off_axis_notice(self.coords[name], label, name, who=who)
        if said is None:
            return
        if notices is None:
            warnings.warn(said, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        else:
            notices.append((FallbackWarning, said))

    def _warn_eval_label_past_axis(self, name: str, label: float, who: str,
                                   notices: Optional[list] = None) -> None:
        """Warn when ``label`` lies past either end of the ``name`` axis,
        where :meth:`eval` holds the edge value constant rather than
        interpolating between samples."""
        axis = np.asarray(self.coords[name], dtype=float)
        low, high = float(np.min(axis)), float(np.max(axis))
        if low <= label <= high:
            return
        edge = low if label < low else high
        said = (
            f"{who}: {name}={label:g} lies outside the {name!r} axis "
            f"[{low:g}, {high:g}]; eval holds the edge value {name}={edge:g} "
            f"constant past the end, so the number returned is that sample's, "
            f"not an estimate at {name}={label:g}.")
        if notices is None:
            warnings.warn(said, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        else:
            notices.append((FallbackWarning, said))

    def isel(self, **kwargs) -> "Field":
        """Select a sample by integer index on each named axis, as :meth:`at` does by label.

        Parameters
        ----------
        **kwargs
            ``axis=index`` per axis, an integer; ``1.7`` is refused, not truncated.

        Returns
        -------
        Field
            As :meth:`at` returns it.

        Raises
        ------
        ConfigurationError
            An unknown or empty axis, or an index that is not an integer.
        IndexError
            An index out of range.
        """
        self._check_axes(kwargs)
        return self._slice({name: _integer_index(i, f"Field.isel: {name}")
                            for name, i in kwargs.items()})

    def window(self, **bounds) -> "Field":
        """Narrow axes to inclusive label ranges, keeping them as axes.

        Parameters
        ----------
        **bounds
            ``axis=(lo, hi)`` per axis, inclusive, in its units; None leaves that
            end open.

        Returns
        -------
        Field
            The kept samples; ``aux_coords``, ``components`` and the identity of a
            ``frequency`` or ``source_depth`` axis narrowed with them.

        Raises
        ------
        ConfigurationError
            An unknown or empty axis, a bound that is not a ``(lo, hi)`` pair, or
            a window that keeps no sample.
        """
        self._check_axes(bounds)
        data = self.data
        coords = dict(self.coords)
        kept = {}
        axis_of = {name: i for i, name in enumerate(self.coords)}
        for name, pair in bounds.items():
            low, high = _window_pair('Field.window', name, pair)
            axis = coords[name]
            keep = np.ones(axis.size, dtype=bool)
            if low is not None:
                keep &= axis >= float(low)
            if high is not None:
                keep &= axis <= float(high)
            if not keep.any():
                raise ConfigurationError(
                    f"Field.window: {name}=({low}, {high}) keeps no sample of "
                    f"an axis spanning {axis.min():g} to {axis.max():g}.",
                    remediation="Widen the window, or check it is in the "
                                "axis's own units (metres, seconds, Hz).")
            data = np.compress(keep, data, axis=axis_of[name])
            coords[name] = axis[keep]
            kept[name] = keep
        # Narrowing an identity-bearing axis narrows the identity it carries.
        id_kwargs = self.id_kwargs()
        narrowed = [name for name in bounds
                    if id_kwargs.get(_AXIS_IDENTITY_ATTR.get(name))
                    is not None]
        return self._as_selection(self.replace(
            data=data, coords=coords, aux_coords=self._aux_coords_on(
                coords, keep=kept),
            **self._components_at(coords, 'source_depth' in bounds),
            **_narrowed_identity(id_kwargs, narrowed, coords=coords,
                                 pinned=self.pinned)))

    def reindex(self, fill_value: float = np.nan, **axes) -> "Field":
        """Widen axes to the labels given, which include every stored one: the inverse of :meth:`window`.

        Stored samples land at their labels, matched within a deck's rounding
        (Kraken's float32 depths sit 2.5e-6 m off); the labels added hold
        ``fill_value``.

        Parameters
        ----------
        fill_value : float, optional
            Value at the added labels, there in ``aux_coords`` too. Default is
            ``np.nan``: no data.
        **axes
            ``axis=labels`` per axis: 1-D, finite, distinct, every stored label
            among them.

        Returns
        -------
        Field
            The wider field; a ``frequency`` or ``source_depth`` axis carries its
            identity along.

        Raises
        ------
        ConfigurationError
            ``value.complex``, ``value.not_finite`` (labels); without a code, an
            unknown or empty axis, labels not 1-D or repeated, a stored label
            missing, one label for two stored samples.
        """
        self._check_axes(axes)
        data = self.data
        coords = dict(self.coords)
        aux = dict(self.aux_coords)
        dtype = np.result_type(data, np.asarray(fill_value))
        for name, labels in axes.items():
            reject_complex(labels, f"Field.reindex: {name}")
            target = np.atleast_1d(np.array(labels, dtype=float))
            if target.ndim != 1:
                raise ConfigurationError(
                    f"Field.reindex: {name} must be a 1-D label array; got "
                    f"shape {target.shape}.")
            require_finite(target, f"Field.reindex: {name}")
            if np.unique(target).size != target.size:
                raise ConfigurationError(
                    f"Field.reindex: {name} repeats a label; each label "
                    f"names one sample.")
            stored = np.asarray(coords[name], dtype=float)
            where = _nearest_labels(target, stored)
            unmatched = (np.abs(target[where] - stored)
                         > axis_match_tolerance(target, stored)
                         if target.size else np.ones(stored.size, dtype=bool))
            missing = stored[unmatched].tolist()
            if missing:
                raise ConfigurationError(
                    f"Field.reindex: {name} lacks the stored label(s) "
                    f"{missing}; reindexing adds labels, never drops a "
                    f"stored sample.",
                    remediation="Use window() or at() to drop samples.")
            if np.unique(where).size != where.size:
                raise ConfigurationError(
                    f"Field.reindex: {name} has one label for two stored "
                    f"samples; each stored sample needs a label of its own.")
            ax = list(coords).index(name)
            shape = list(data.shape)
            shape[ax] = target.size
            wider = np.full(shape, fill_value, dtype=dtype)
            index = [slice(None)] * data.ndim
            index[ax] = where
            wider[tuple(index)] = data
            data = wider
            coords[name] = target
            for aux_name, (dim, values) in self.aux_coords.items():
                if dim == name:
                    filled = np.full(target.size, fill_value, dtype=float)
                    filled[where] = values
                    aux[aux_name] = (dim, filled)
        id_kwargs = self.id_kwargs()
        widened = [name for name in axes
                   if id_kwargs.get(_AXIS_IDENTITY_ATTR.get(name))
                   is not None]
        return self.replace(
            data=data, coords=coords, aux_coords=aux,
            **_narrowed_identity(id_kwargs, widened, coords=coords,
                                 pinned=self.pinned))

    def shift(self, **offsets) -> "Field":
        """Translate axes by constants; the data is untouched.

        Parameters
        ----------
        **offsets
            ``axis=offset`` per axis, finite, in its units: ``shift(time=-peak)``
            puts an emission at 0.

        Returns
        -------
        Field
            The relabelled field, ``aux_coords`` kept.

        Raises
        ------
        ConfigurationError
            An unknown or empty axis, ``frequency`` or ``source_depth`` (identity
            axes; a delay of ``H(f)`` is :meth:`remove_delay`), an offset that is
            not finite.
        """
        self._check_axes(offsets)
        identity = [name for name in offsets
                    if name in _AXIS_IDENTITY_ATTR]
        if identity:
            raise ConfigurationError(
                f"Field.shift: {identity[0]!r} is an identity axis — "
                f"translating it would leave "
                f"{_AXIS_IDENTITY_ATTR[identity[0]]!r} naming values "
                f"the field no longer holds.",
                remediation="Shift time, range or depth. To move a delay in "
                            "a transfer function, use remove_delay().")
        coords = dict(self.coords)
        for name, offset in offsets.items():
            delta = float(offset)
            if not np.isfinite(delta):
                raise ConfigurationError(
                    f"Field.shift: {name}={offset!r} is not finite.",
                    remediation="A non-finite offset would put the whole axis "
                                "at NaN, losing the coordinate entirely.")
            coords[name] = coords[name] + delta
        # A shift relabels the axis, not its samples, so every auxiliary
        # coordinate along it still belongs to the same sample.
        return self.replace(coords=coords, aux_coords=self.aux_coords)

    def remove_delay(self, delay: Optional[float] = None, *,
                     sound_speed: Optional[float] = None) -> "Field":
        """Advance a transfer function, ``H(f)·exp(+2πi·f·τ)``: the frequency-domain :meth:`shift`.

        ``|H|`` is unchanged. With ``sound_speed`` each range is advanced by its
        own ``r/c``. Array form: :func:`~uacpy.acoustic_signal.remove_delay`.

        Parameters
        ----------
        delay : float, optional
            The delay to remove (s), signed; exclusive with ``sound_speed``.
            Default is None.
        sound_speed : float, optional
            Speed (m/s) making the delay ``r/c`` from the field's range; exclusive
            with ``delay``. Default is None.

        Returns
        -------
        Field
            Same axes and identity; :attr:`removed_delay` adds the delay to an
            earlier one, and every synthesis puts it back first.

        Raises
        ------
        ConfigurationError
            Neither or both arguments, real data, no frequency (axis, pinned or
            the one listed: a time-domain field wants :meth:`shift`), no range for
            ``sound_speed``, a delay not finite or a speed not positive and finite.
        """
        if (delay is None) == (sound_speed is None):
            raise ConfigurationError(
                "Field.remove_delay: give exactly one of delay= or "
                "sound_speed=.",
                remediation="delay= removes a delay you already know; "
                            "sound_speed= takes it from this field's range as "
                            "r/c.")
        if not self.is_complex:
            raise ConfigurationError(
                "Field.remove_delay: the data is real, so it carries no "
                "phase to move.",
                remediation="Apply it to the complex pressure or transfer "
                            "function, before to_dB() throws the phase away.")

        hertz, axis, ranges = self._delay_grid()
        if hertz is None:
            raise ConfigurationError(
                f"Field.remove_delay: no frequency axis; this field is over "
                f"{list(self.coords)}.",
                remediation="A delay lives in the phase of H(f). For a "
                            "time-domain field, move its axis instead: "
                            "shift(time=-delay).")

        if delay is not None:
            tau = float(delay)
            if not np.isfinite(tau):
                raise ConfigurationError(
                    f"Field.remove_delay: delay={delay!r} is not finite.",
                    remediation="Pass the delay to remove in seconds, usually "
                                "the geometric travel time r/c.")
        else:
            speed = float(sound_speed)
            if not np.isfinite(speed) or speed <= 0:
                raise ConfigurationError(
                    f"Field.remove_delay: sound_speed={sound_speed!r} is not a "
                    f"positive, finite speed.",
                    remediation="Pass the reference speed in m/s, e.g. the "
                                "water column's own c.")
            if ranges is None:
                raise ConfigurationError(
                    f"Field.remove_delay: no range to take r/c from; this "
                    f"field is over {list(self.coords)}.",
                    remediation="Pass the delay directly with delay=.")
            tau = ranges / speed

        # The delay is recorded with what an earlier call removed: τ0 + r/c,
        # the slownesses of two speeds adding.
        record = dict(self._removed_delay
                      or {'delay': 0.0, 'sound_speed': None})
        if delay is not None:
            record['delay'] += tau
        else:
            slowness = 1.0 / speed + (0.0 if record['sound_speed'] is None
                                      else 1.0 / record['sound_speed'])
            record['sound_speed'] = 1.0 / slowness
        if record == {'delay': 0.0, 'sound_speed': None}:
            record = None
        # The phase factor is acoustic_signal.remove_delay's; this method
        # reads the delay from its arguments or its own range.
        from uacpy.acoustic_signal.channel import remove_delay
        return self.replace(data=remove_delay(self.data, hertz, tau,
                                              axis=axis),
                            removed_delay=record)

    def eval(self, **kwargs) -> "Field":
        """Interpolate at a label on each named axis, dropping it into ``pinned``.

        ``pinned`` records the label asked for, clamped into range, not a stored
        sample. Real dB is interpolated in dB, in energy next to a no-energy cell.
        Array form: :func:`~uacpy.acoustics.resample_along_axis`.

        Parameters
        ----------
        **kwargs
            ``axis=value`` per axis, one finite real number each, and ``method=``:
            ``'linear'`` (default), ``'nearest'`` or ``'cubic'``.

        Returns
        -------
        Field
            Without those axes; past an axis end the edge value is held.

        Raises
        ------
        ConfigurationError
            An unknown or empty axis, a value not one finite real number, an
            unknown ``method``, ``'cubic'`` over a no-energy cell of a dB field.

        Warns
        -----
        FallbackWarning
            A value past the axis end, where the edge value is held.
        NumericsWarning
            A coherent field coarser than a quarter wavelength on an interpolated
            axis, or than ``c/(4r)`` along frequency, or with no frequency to
            check by; not under ``'nearest'``.
        """
        return self._eval(kwargs, who="Field.eval")

    def _eval(self, kwargs: Dict[str, Any], who: str,
              notices: Optional[list] = None) -> "Field":
        """:meth:`eval`, its refusals and warnings naming ``who``, the
        method the caller called; ``notices`` takes the warnings instead, as
        ``(category, message)`` pairs."""
        kwargs = dict(kwargs)
        method = kwargs.pop('method', 'linear')
        self._check_axes(kwargs)
        # Every label is checked (one real finite number, the rule Field.at
        # shares) before the warnings below speak of it.
        labels = {name: finite_scalar_label(
                      value, name, who=who,
                      several=_SEVERAL_LABELS.format(name=name),
                      coords=self.coords[name])
                  for name, value in kwargs.items()}
        if method != 'nearest':      # 'nearest' fabricates nothing
            self._warn_if_undersampled(who, axes=set(labels),
                                       notices=notices)
        for name, value in labels.items():
            self._warn_eval_label_past_axis(name, value, who, notices)
        data = self.data
        coords = dict(self.coords)
        pinned = dict(self.pinned)
        order = list(self.coords)
        dB = self.unit == 'dB' and not self.is_complex
        for name, value in labels.items():
            ax = order.index(name)
            data, vq = collapse_axis(data, coords[name], value, method,
                                     axis=ax, name=name, who=who, dB=dB)
            pinned[name] = vq
            del coords[name]
            order.remove(name)
        return self._as_selection(self.replace(
            data=data, coords=coords, pinned=pinned,
            **_one_frequency_holds_no_band(labels),
            **self._components_at(pinned, 'source_depth' in kwargs),
            **_narrowed_identity(self.id_kwargs(), kwargs, coords=coords,
                                 pinned=pinned)))

    def max(self) -> "Field":
        """Select the loudest sample: every axis goes to ``pinned``.

        Loudest is the largest ``|data|`` of linear data (a one-sided spectrum
        weighed per bin), the least of a loss in dB (transmission loss, OASS
        reverberation), the largest of another dB level. NaN cells are skipped.

        Returns
        -------
        Field
            0-D ``data`` holding the value, the cell's labels in ``pinned``.

        Raises
        ------
        ConfigurationError
            Empty data, or no sample that is not NaN.

        Warns
        -----
        FallbackWarning
            A loss in dB over ``source_depth`` whose Source weights are not all
            one: they are not applied (:meth:`superpose` applies them).
        """
        # OASES's reverberation is a loss: CVMAGS -> VALG10 -> VSMUL(-5E0) in
        # REVINT (oassun26.f:853-858, option 'r'), stored unchanged and tagged
        # oass_quantity='reverberation_loss_dB'. Read as a level, max would
        # return the quietest cell of a reverberation grid.
        if self.data.size == 0:
            raise ConfigurationError(
                f"Field.max: data is empty — coords {list(self.coords)} "
                f"give shape {self.data.shape}. An axis was sliced to "
                f"nothing; widen the .at/.isel/.window selection that produced this "
                f"Field.")
        if self.is_complex or self.unit != 'dB':
            strength = self._linear_strength()   # loudest |p|
        elif _quantities.is_loss(self.kind):
            strength = -np.asarray(self.dB, dtype=float)  # least loss = loudest
        else:
            strength = np.asarray(self.data, dtype=float)  # a level: more is more
        # Among the cells with data: a silent cell (no energy, a strength of
        # -inf) is one, and on an all-silent field the loudest is the first.
        present = np.flatnonzero(~np.isnan(strength))
        if present.size == 0:
            raise ConfigurationError(
                "Field.max: no finite samples (all NaN no-data cells)")
        flat = int(present[np.argmax(strength.ravel()[present])])
        idx = np.unravel_index(flat, self.data.shape)
        idx_map = {name: int(i) for name, i in zip(self.coords, idx)}
        return self._slice(idx_map)

    def _linear_strength(self) -> np.ndarray:
        """How loud each sample of linear or complex data is, the ranking
        :meth:`max` and :meth:`loudest_along` share: ``|data|``, times the
        square root of the bin weight of a one-sided spectral density along
        its frequency axis (:meth:`_one_sided_weights`), so the ranking is
        the dB view's. A pinned frequency weighs every sample alike."""
        strength = np.abs(np.asarray(self.data)).astype(float)
        if (_quantities.quantity(self.kind).one_sided
                and 'frequency' in self.coords):
            strength = strength * np.sqrt(self._one_sided_weights())
        return strength

    def loudest_along(self, axis: str) -> "Field":
        """Reduce ``axis`` to its loudest value at every other point, ranked as :meth:`max` ranks.

        The sample itself is kept, sign and phase too. A point with no data along
        ``axis`` stays NaN; one whose samples are all silent is silent.

        Parameters
        ----------
        axis : str
            The axis to reduce.

        Returns
        -------
        Field
            Same quantity, identity and record, without ``axis`` and its
            ``aux_coords``, and without ``source_weights`` over ``source_depth``;
            which sample won is not recorded.

        Raises
        ------
        ConfigurationError
            An axis the field lacks, or one with no samples.
        """
        who = "Field.loudest_along"
        if axis not in self.coords:
            raise ConfigurationError(
                f"{who}: {axis!r} is not an axis of this field; its axes are "
                f"{self.axes}.")
        position = self.axes.index(axis)
        data = np.asarray(self.data)
        if data.shape[position] == 0:
            raise ConfigurationError(
                f"{who}: the {axis!r} axis has no samples to choose from.")
        if self.is_complex or self.unit != 'dB':
            strength = self._linear_strength()
        elif _quantities.is_loss(self.kind):
            strength = -data.astype(float)        # least loss = loudest
        else:
            strength = data.astype(float)         # a level: more is more
        no_data = np.isnan(strength)
        ranked = np.where(no_data, -np.inf, strength)
        winner = np.argmax(ranked, axis=position)
        # Where the loudest strength is -inf, every sample with data is
        # silent and ties with the no-data placeholder: the first sample
        # with data wins, so a silent point is not read as no data.
        silent = np.isneginf(np.take_along_axis(
            ranked, np.expand_dims(winner, position), axis=position
        ).squeeze(position))
        winner = np.where(silent, np.argmax(~no_data, axis=position), winner)
        values = np.take_along_axis(
            data, np.expand_dims(winner, position), axis=position
        ).squeeze(position)
        empty = np.all(no_data, axis=position)
        if np.any(empty):
            values = np.array(values, dtype=np.result_type(values, float))
            values[empty] = np.nan
        coords = {name: v for name, v in self.coords.items() if name != axis}
        # Over source depths the result is no weighted sum: the weights,
        # which superpose() applies, do not carry.
        dropped = ({'source_weights': None} if axis == 'source_depth'
                   else {})
        return self.replace(data=values, coords=coords, **dropped)

    def _check_axes(self, kwargs: Dict[str, Any]) -> None:
        for name in kwargs:
            if name not in self.coords:
                raise ConfigurationError(
                    f"Field: unknown axis {name!r}; available: "
                    f"{list(self.coords)}."
                )
            if self.coords[name].size == 0:
                raise ConfigurationError(
                    f"Field: axis {name!r} has no samples (size 0) to select "
                    f"from; widen the selection that sliced it to nothing.")

    def _components_at(self, labels, selects: bool) -> Dict[str, Any]:
        """``{'components': …}`` narrowed to the source depths ``labels``
        holds (the kept axis, or the pinned value), when the selection
        ``selects`` on ``source_depth``; ``{}`` otherwise, so :meth:`replace`
        carries the components as they are."""
        if not selects or not self.components:
            return {}
        from uacpy.core.results._superposition import (
            components_at_source_depths)
        return {'components': components_at_source_depths(
            self.components, labels['source_depth'],
            keeps_axis=np.ndim(labels['source_depth']) > 0) or None}

    def _as_selection(self, out: "Field") -> "Field":
        """``out``, a selection of this field's cells, with this field's
        coherence answer. Selecting cells does not change how they were
        summed; a declared ``None`` (no answer) would otherwise be decided
        anew from the selection's storage, and a complex plane would read
        as coherent."""
        if out.kind == self.kind == 'pressure' and self._coherent is None:
            out._coherent = None
        return out

    def _slice(self, idx_map: Dict[str, int]) -> "Field":
        slicers: List[Any] = []
        new_coords: Dict[str, np.ndarray] = {}
        new_pinned: Dict[str, float] = dict(self.pinned)
        for ax_pos, name in enumerate(self.coords):
            if name in idx_map:
                i = idx_map[name]
                size = self.coords[name].size
                if -size <= i < 0:
                    i += size
                if not (0 <= i < size):
                    raise IndexError(
                        f"Field: index {idx_map[name]} out of range for axis "
                        f"{name!r} (size {size})"
                    )
                slicers.append(i)
                new_pinned[name] = float(self.coords[name][i])
            else:
                slicers.append(slice(None))
                new_coords[name] = self.coords[name]
        new_data = self.data[tuple(slicers)]
        # Pinning an identity-bearing axis narrows the identity to the
        # pinned value, so f0 / n_frequencies / repr reflect the slice.
        return self._as_selection(self.replace(
            data=new_data, coords=new_coords, pinned=new_pinned,
            **_one_frequency_holds_no_band(idx_map),
            **self._components_at(new_pinned, 'source_depth' in idx_map),
            **_narrowed_identity(self.id_kwargs(), idx_map,
                                 coords=new_coords, pinned=new_pinned)))

    def at_source_level(self, source_level_dB: Optional[float] = None) -> "Field":
        """Convert the loss to an absolute received level, ``SL - TL``.

        Complex pressure gives ``SL + 20·log10|p|``, a real dB loss (Kraken's
        ``INCOHERENT_TL``, OAST's, an incoherent :meth:`superpose`) ``SL`` minus
        it. Array form: :func:`~uacpy.acoustics.received_level_dB`.

        Parameters
        ----------
        source_level_dB : float, optional
            Source level, dB re 1 µPa² m²; a superposed field takes it per unit
            source. Default is None: the field's own ``source_level_dB``.

        Returns
        -------
        Field
            ``kind='level'`` in dB: ``-inf`` where no energy arrived, NaN kept.

        Raises
        ------
        ConfigurationError
            ``field.not_a_loss`` (a level, a residual, a received spectrum),
            ``field.no_source_level`` (none given nor carried); without a code, a
            level that is not finite.
        UnavailableViewError
            ``field.no_level``: a time trace, or real data in a linear unit.

        Warns
        -----
        FallbackWarning
            A field over ``source_depth`` whose Source weights are not all one:
            they are not applied (:meth:`superpose` applies them).
        """
        if not _quantities.is_loss(self.kind):
            why = {'level': "it is already a level",
                   'received_spectrum': "a received spectrum already "
                                        "carries the source, which a source "
                                        "level would count a second time"
                   }.get(self.kind, f"its values, "
                                    f"{_trace_quantity(self.kind)}, are not "
                                    f"a propagation loss")
            raise ConfigurationError(
                f"Field.at_source_level: this field's kind is "
                f"{self.kind!r}, which is not a transmission loss, so a "
                f"source level has nothing to subtract from: {why}.",
                remediation="Apply the level to the loss the run returned, "
                            "once.",
                code='field.not_a_loss', parameter='kind')
        self._require_dB_form('Field.at_source_level')
        if source_level_dB is None:
            source_level_dB = self.source_level_dB
        if source_level_dB is None:
            raise ConfigurationError(
                "Field.at_source_level: no source level to apply. Give one "
                "here, or set Source(source_level_dB=...) on the run so "
                "every result it produces carries it.",
                code='field.no_source_level', parameter='source_level_dB')
        sl = float(source_level_dB)
        if not np.isfinite(sl):
            raise ConfigurationError(
                f"Field.at_source_level: source_level_dB must be finite; "
                f"got {source_level_dB!r}.")
        loss = np.asarray(self.dB, dtype=float)
        # SL - TL is received_level_dB's. A level map holds no phase, so
        # no removed-delay record (as to_dB).
        return self.replace(data=_received_level_dB(sl, loss), kind='level',
                            unit='dB', source_level_dB=sl, removed_delay=None)

    def superpose(self, weights=None, *, coherent: bool = True) -> "Field":
        """Sum the sources on the ``source_depth`` axis, driven together, into one field.

        The engines are linear in the source amplitude, so a weighted array's
        field is the weighted sum of the unit-source fields.

        Parameters
        ----------
        weights : array_like, optional
            One coefficient per source depth: complex on complex pressure, real on
            traces. Default is None: the carried ``source_weights``, else ones.
        coherent : bool, optional
            True adds pressure, ``Σ wᵢ·pᵢ``; False adds intensity,
            ``√Σ|wᵢ·pᵢ|²``, with ``|w|`` only, as real dB (the sum of
            :func:`~uacpy.acoustics.sum_levels_dB`). Default is True.

        Returns
        -------
        Field
            Without the ``source_depth`` axis; ``source_weights`` cleared,
            :attr:`superposed_sources` set; an incoherent sum has no
            ``phase_reference``.

        Raises
        ------
        ConfigurationError
            ``field.no_intensity_sum``: an incoherent sum of a kind that is no
            power behind a loss or level (a difference, a probability, a signal
            excess, a peak, an ambiguity, an impulse response, a received
            spectrum); coherently, ``weights.no_phase`` (real
            frequency-domain data), ``weights.complex_on_real`` (a complex
            weight on time traces), ``weights.no_phase_reference`` (a complex
            weight on data with no phase reference). Without a code: no
            ``source_depth`` axis, weights of the wrong length or not finite;
            incoherently, time traces and their snapshots.
        UnavailableViewError
            ``field.no_level``: an incoherent sum of real data in a linear unit.

        Warns
        -----
        FallbackWarning
            Complex weights in an incoherent sum: their phases are dropped.
        """
        from uacpy.core.results._superposition import superpose_field
        return superpose_field(self, weights, coherent=coherent,
                               who='Field.superpose')

    def to_dB(self) -> "Field":
        """Convert to dB: a pressure's transmission loss, or the level of a kind declaring one.

        Velocity re 1 nm/s, intensity re 1 pW/m², received spectrum re
        1 µPa²·s/Hz; the kind is kept. A field already in dB is returned as is.

        Returns
        -------
        Field
            The :attr:`dB` values, ``unit='dB'``, no ``phase_reference`` and no
            :attr:`removed_delay`; :attr:`coherent` inherited.

        Raises
        ------
        UnavailableViewError
            ``field.no_level``, as :attr:`dB` refuses it: a time trace, a kind
            with neither a level nor a dB unit, real data in a linear unit. A
            ``ConfigurationError``.
        """
        self._require_dB_form('Field.to_dB')
        if self.unit == 'dB':
            return self
        if _quantities.quantity(self.kind).level is not None:
            # A dB map holds no phase, so no delay record of one either.
            return self.replace(data=self._level(),
                                unit='dB', phase_reference=None,
                                removed_delay=None)
        # A dB map holds no phase, so no delay record of one: the
        # syntheses that put a removed delay back take complex data.
        return self.replace(data=transmission_loss_dB(self.data), unit='dB',
                            phase_reference=None, removed_delay=None)

    # ── (depth, range) operations ─────────────────────────────────────

    def mask_below_seafloor(self, bathymetry) -> "Field":
        """Set every sample below the seafloor to NaN, in a copy.

        Needs ``depth`` and ``range`` axes; any other axis takes its receiver
        cell's mask. Array form: :func:`~uacpy.acoustics.mask_below_seafloor`.

        Parameters
        ----------
        bathymetry : Bathymetry, Environment or array_like
            The seafloor: a carrier, an environment's, or ``(N, 2)``
            ``(range, depth)`` rows.

        Returns
        -------
        Field
            The masked field.

        Raises
        ------
        ConfigurationError
            ``axis.not_increasing`` (ranges of the seafloor); without a code, no
            ``depth`` or ``range`` axis, an array not shaped ``(N, 2)``, the other
            refusals of :class:`~uacpy.Bathymetry`.
        """
        order = list(self.coords)
        if 'depth' not in order or 'range' not in order:
            raise ConfigurationError(
                "Field.mask_below_seafloor: requires 'depth' and 'range' "
                f"axes; got {order}."
            )
        if isinstance(bathymetry, Environment):
            bathymetry = bathymetry.bathymetry
        if not isinstance(bathymetry, Bathymetry):
            arr = np.asarray(bathymetry, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ConfigurationError(
                    f"Field.mask_below_seafloor: bathymetry must be shape "
                    f"(N, 2) or an Environment; got array shape {arr.shape}."
                )
            # A linear interpolation takes its range axis on trust: a range
            # column that does not increase interpolates against a broken
            # axis and masks the wrong cells with no error (a two-point
            # profile handed in reversed masked 28 cells where the sorted
            # one masks 24).
            # Bathymetry is where that axis is checked, so the raw array is
            # routed through it rather than checked a second time here.
            bathymetry = Bathymetry.coerce(arr)
        # The plain function reads depth on axis 0 and range on axis 1.
        cell = [order.index('depth'), order.index('range')]
        masked = mask_below_seafloor(
            np.moveaxis(np.asarray(self.data), cell, [0, 1]),
            self.coords['depth'], self.coords['range'], bathymetry)
        return self.replace(data=np.moveaxis(masked, [0, 1], cell))

    def particle_velocity(self, env: Environment, *,
                          receiver: Optional["Receiver"] = None
                          ) -> "VectorField":
        """Derive the particle velocity of this complex pressure field by Euler's equation on its grid.

        ``v = (i/(ωρ))·∇p`` for ``exp(+iωt)``, each bin at its own ω, by finite
        differences that never span two media; ``v_r`` is positive away from the
        source, ``v_z`` positive down.

        Parameters
        ----------
        env : Environment
            The environment the engine ran on, ``model.projected_environment``
            where the run collapsed it with a ``FallbackWarning``.
        receiver : Receiver, optional
            Positions to return, each on the axes to a millionth of their span;
            the derivative uses the whole grid. Default is None: every cell.

        Returns
        -------
        VectorField
            ``frame='cylindrical'``, parts ``'pressure'``, ``'radial'``
            (``velocity_radial``) and ``'vertical'`` (``velocity_vertical``),
            complex, m/s, each with the field's identity, speeds and record. A
            cell in no medium (under a vacuum, rigid or table basement; above the
            surface) is NaN.

        Raises
        ------
        ConfigurationError
            ``velocity.time_domain`` (a trace), ``velocity.received_spectrum``,
            ``velocity.no_phase`` (not complex pressure),
            ``velocity.resampled_field`` (:attr:`resampled` set),
            ``velocity.paired_grid`` (no depth axis), ``velocity.axis_too_short``
            (under two samples), ``axis.not_increasing``,
            ``velocity.no_frequency``, ``velocity.frequency_not_positive``,
            ``velocity.not_an_environment``, ``velocity.not_a_receiver``,
            ``velocity.elastic_medium`` (an output cell in a medium with shear),
            ``velocity.receiver_off_grid``, ``velocity.environment_mismatch``
            (media the run record does not hold), ``velocity.frequency_mismatch``
            (a frequency the run did not solve).

        Warns
        -----
        NumericsWarning
            The spacing's own error past 0.5 dB, a two-point difference, a
            pressure cell with no velocity on an axis, and each limit the run
            record names (an engine mesh, mpiramS ranges, a Collins RAM range
            grid, Bellhop's travel times and ``v_z``).

        Notes
        -----
        Run on ``sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)``,
        ``h`` about λ/50 at the top frequency and the slowest speed, and derive
        with ``receiver=sensors``.
        """
        from uacpy.core.results._velocity_derivation import derive
        return derive(self, env, receiver=receiver,
                      who='Field.particle_velocity')

    def _warn_if_undersampled(self, where: str, axes=None,
                              notices: Optional[list] = None) -> None:
        """Warn when either axis is too coarse to interpolate coherently.

        Sample spacing against a quarter wavelength, on **both** axes: the
        depth and range biases compound (+2.6 and +1.4 dB alone, +4.9 dB
        together), and `resample_to` always interpolates both. The vertical
        wavenumber never exceeds the total wavenumber, so the same bound is
        conservative on depth — it can warn where depth alone would have been
        adequate, but it cannot stay silent on a grid that is not.

        The wrapped phase step is deliberately **not** used as a fallback:
        it misses 47.8 % of undersampled grids and is blind by construction
        wherever the spacing nears a whole wavelength (``wrap(2*pi*n) = 0``),
        so "sample every wavelength" — maximally aliased — reads as perfect.
        A field with no frequency is reported as unverifiable instead, since
        a silence that reads as a pass is worse than an admission.
        """
        if not self.is_complex:
            return
        # ``source_depth`` is the same physical coordinate as ``depth`` and
        # obeys the same quarter-wavelength condition, so the guard reads it
        # too; scoped to ('depth', 'range') by NAME it would skip the check
        # entirely. Measured on two source depths 5 m apart at 200 Hz
        # (quarter wavelength 1.875 m): unchecked, eval(source_depth=...)
        # returns -6.02 dB with the phase inverted, while the identical
        # numbers with the axis named 'depth' warn.
        wanted = ('depth', 'range', 'source_depth') if axes is None \
            else tuple(axes)
        axes = [(name, np.asarray(self.coords[name], dtype=float))
                for name in ('depth', 'range', 'source_depth')
                if name in wanted and self.coords.get(name) is not None
                and self.coords[name].size > 1]
        self._warn_if_frequency_axis_undersamples(wanted, where, notices)
        if not axes:
            return
        # The criterion has to be applied at the SHORTEST wavelength the field
        # carries, i.e. its highest frequency: a grid that resolves the bottom
        # of a band aliases the top of it. Taken at the first frequency, the
        # guard would be most permissive exactly where the field is most
        # aliased — measured on a 2 m depth grid carrying 100-1000 Hz, the
        # first-frequency test passes while the 1000 Hz slab comes back
        # 19.62 dB low with its phase inverted, and the identical grid
        # presented as narrowband at 1000 Hz warns.
        f_hi = self._highest_frequency()
        if not f_hi:
            said = (
                f"{where}: this Field carries no frequency, so the "
                f"quarter-wavelength condition that decides whether a coherent "
                f"field may be interpolated cannot be checked. The result may "
                f"carry an unreported level bias; take .dB first if only the "
                f"level is wanted.")
            if notices is None:
                warnings.warn(said, NumericsWarning,
                              skip_file_prefixes=USER_FRAME_SKIP)
            else:
                notices.append((NumericsWarning, said))
            return
        quarter = quarter_wavelength(f_hi)
        # |diff|: a descending axis is the same physical grid stored the other
        # way round, and ``eval`` walks it in reverse for the same values, so
        # the spacing it is judged by must not depend on the orientation.
        coarse = coarse_axes(axes, quarter)
        if not coarse:
            return
        detail = ' and '.join(f"{name} samples are {d:g} m apart"
                              for name, d in coarse)
        said = (
            f"{where}: {detail}, over the {quarter:.3g} m quarter wavelength at "
            f"{float(f_hi):g} Hz (nominal c={DEFAULT_SOUND_SPEED:g} m/s), so "
            f"interpolating this coherent field cuts across the carrier. It can "
            f"bias the level upward by several dB (measured +2.6 in range, +1.4 "
            f"in depth, +4.9 with both) and it corrupts the phase — the two peak "
            f"at different spacings, so a small level error does not imply a "
            f"usable phase. Re-run the model on the target grid instead, or take "
            f".dB first if only the level is wanted.")
        if notices is None:
            warnings.warn(said, NumericsWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        else:
            notices.append((NumericsWarning, said))

    def _warn_if_phase_view_aliases(self, where: str) -> None:
        """Warn when a phase-sensitive VIEW of this field is spatially aliased.

        A wrapped phase resolves the carrier only while it turns less than
        half a cycle between neighbouring samples, so the bound here is the
        **half** wavelength, not the quarter wavelength of
        :meth:`_warn_if_undersampled`. The two numbers must not be shared
        because the two guards answer different questions: that one asks
        whether uacpy may interpolate *between* stored samples, where a
        quarter wavelength is what keeps the interpolant off the
        opposite-phase lobe; this one asks whether the stored samples
        themselves resolve the carrier, and that is Nyquist. Between the two
        bounds a phase map is coarse but honest, and warning there would cry
        wolf on grids that draw correctly.

        Nothing is interpolated and no level is biased -- the heatmap draws
        flat cells (``shading='nearest'``) and a line cut joins stored
        samples. What goes wrong is that the picture is a faithful drawing of
        an aliased signal, and an aliased phase reads as smooth large-scale
        structure rather than as noise, so it does not look wrong. Measured on
        the 100 m Pekeris guide at 200 Hz (lambda 7.5 m) over 1000-1300 m: at
        dr = 15 m the panel shows broad diagonal bands that are entirely an
        artefact of the grid, while dr = 0.94 m over the same window shows the
        one-wrap-per-wavelength fringes the field actually has. The two agree
        exactly at the ranges they share (max |dphase| = 0), so the field is
        right and only the view is wrong -- which is why this warns instead of
        raising, and why ``value='dB'`` of the same coarse field is left
        alone: |p| varies on the interference scale, not on the carrier.

        Only the spatial axes are judged. The frequency axis carries the same
        carrier, but against range rather than wavelength, and
        :meth:`plot_transfer_function` draws a phase panel along it on
        purpose; :meth:`_warn_if_frequency_axis_undersamples` is that axis's
        guard and this one must not fire on it.

        A kind whose phase carries no carrier
        (:attr:`~uacpy.core.results.quantities.Quantity.carrier_phase` is
        ``False``: the specific impedance ``p/v``, a ratio in which the
        carrier cancels) has nothing to alias and passes.
        """
        if (not self.is_complex
                or not _quantities.quantity(self.kind).carrier_phase):
            return
        axes = [(name, np.asarray(self.coords[name], dtype=float))
                for name in ('depth', 'range', 'source_depth')
                if self.coords.get(name) is not None
                and self.coords[name].size > 1]
        if not axes:
            return
        f_hi = self._highest_frequency()
        if not f_hi:
            warnings.warn(
                f"{where}: this Field carries no frequency, so whether its "
                f"spatial grid resolves the carrier cannot be checked. A "
                f"phase view of an undersampled grid draws structure that is "
                f"not in the field; plot value='dB' if only the level is "
                f"wanted.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
            return
        # |diff|: a descending axis is the same physical grid stored the other
        # way round, and it is drawn from the same samples.
        half = DEFAULT_SOUND_SPEED / (2.0 * float(f_hi))
        # ``>=``, not ``>``: at exactly half a wavelength the carrier advances
        # exactly pi between samples, and +pi and -pi are the same wrapped
        # value, so the direction of rotation is already unrecoverable.
        # Nyquist is the first aliased spacing, not the last good one.
        coarse = coarse_axes(axes, half, inclusive=True)
        if not coarse:
            return
        detail = ' and '.join(f"{name} samples are {d:g} m apart"
                              for name, d in coarse)
        turns = max(d for _, d in coarse) / (2.0 * half)
        warnings.warn(
            f"{where}: {detail}, at or over the {half:.3g} m half "
            f"wavelength at {float(f_hi):g} Hz (nominal "
            f"c={DEFAULT_SOUND_SPEED:g} m/s), so "
            f"the carrier turns up to {turns:.2f} cycles between neighbouring "
            f"samples and this view is aliased. The large-scale pattern it "
            f"draws belongs to the grid, not to the field. Re-run on a grid "
            f"finer than the half wavelength, or plot value='dB' if only the "
            f"level is wanted.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    #: The sampling question each :meth:`check_sampling` view asks.
    _SAMPLING_VIEWS = {'interpolate': '_warn_if_undersampled',
                       'phase': '_warn_if_phase_view_aliases'}

    def check_sampling(self, view: str = 'interpolate') -> None:
        """Warn when the grid is too coarse for ``view``.

        ``'interpolate'`` checks what :meth:`eval` and :meth:`resample_to` need,
        ``'phase'`` what a phase, real or imaginary map needs (the plotters).

        Parameters
        ----------
        view : {'interpolate', 'phase'}, optional
            The question asked. Default is ``'interpolate'``.

        Raises
        ------
        ConfigurationError
            An unknown ``view``.

        Warns
        -----
        NumericsWarning
            ``'interpolate'``: a spatial axis coarser than a quarter wavelength at
            the highest frequency, or a frequency step over ``c/(4r)``.
            ``'phase'``: a spatial axis at or over half a wavelength. A complex
            field with no frequency cannot be checked; a real field, or a ratio's
            phase, passes.
        """
        self._check_sampling(view, f"Field.check_sampling(view={view!r})")

    def _check_sampling(self, view: str, who: str) -> None:
        """:meth:`check_sampling`, its warning naming ``who``, the call the
        user made (a plotter passes its own)."""
        try:
            check = self._SAMPLING_VIEWS[view]
        except (KeyError, TypeError):
            raise ConfigurationError(
                f"Field.check_sampling: view={view!r} is not one of "
                f"{sorted(self._SAMPLING_VIEWS)}.") from None
        getattr(self, check)(who)

    def resample_to(
        self,
        *,
        depths: np.ndarray,
        ranges: np.ndarray,
        method: str = 'linear',
    ) -> "Field":
        """Interpolate onto a new ``(depth, range)`` grid, other axes carried through.

        Complex data by component; NaN out of bounds or next to NaN; a dB field in
        energy next to a no-energy cell. Array form:
        :func:`~uacpy.acoustics.resample_depth_range`.

        Parameters
        ----------
        depths : ndarray
            The new depth axis (m).
        ranges : ndarray
            The new range axis (m).
        method : {'linear', 'nearest', 'cubic'}, optional
            Interpolation scheme, as on :meth:`eval`. Default is ``'linear'``.

        Returns
        -------
        Field
            On the new grid, ``method`` recorded in :attr:`resampled`.

        Raises
        ------
        ConfigurationError
            No ``depth`` or ``range`` axis, an unknown ``method``, ``'cubic'``
            with under 4 samples an axis or over a no-energy cell of a dB field.

        Warns
        -----
        NumericsWarning
            A coherent field coarser than a quarter wavelength at its highest
            frequency; not under ``'nearest'``.
        """
        who = "Field.resample_to"
        missing = [name for name in ('depth', 'range')
                   if name not in self.coords]
        if missing:
            raise ConfigurationError(
                f"{who}: needs a 'depth' and a 'range' axis to resample; this "
                f"field has no {' and no '.join(map(repr, missing))} (axes "
                f"{list(self.coords)}).")
        if method not in INTERP_METHODS:
            raise ConfigurationError(
                f"{who}: method={method!r}; choose from "
                f"{list(INTERP_METHODS)}, the methods Field.eval takes.")
        if method != 'nearest':      # 'nearest' fabricates nothing
            self._warn_if_undersampled(who, axes=('depth', 'range'))
        new_depths = np.atleast_1d(np.asarray(depths, dtype=float))
        new_ranges = np.atleast_1d(np.asarray(ranges, dtype=float))
        new_data = _resample_depth_range(
            self.data, self.coords['depth'], self.coords['range'],
            new_depths, new_ranges, method=method,
            axis=(self.axes.index('depth'), self.axes.index('range')),
            dB=self.unit == 'dB' and not self.is_complex, who=who)
        coords = {name: (new_depths if name == 'depth' else
                         new_ranges if name == 'range' else values)
                  for name, values in self.coords.items()}
        return self.replace(data=new_data, coords=coords,
                            aux_coords=self._aux_coords_on(coords),
                            resampled=method)

    # ── broadband-only (requires 'frequency' coord) ───────────────────

    def to_time_trace(
        self,
        *,
        sample_rate: float,
        depth: Optional[float] = None,
        range: Optional[float] = None,
        source_waveform: Optional[np.ndarray] = None,
        window: Optional[str] = 'boxcar',
        t_start: Union[float, str, None] = None,
    ) -> "Field":
        """Return what one receiver gets: one cell's impulse response, or the signal received there.

        The cell is :meth:`at` of ``depth`` and ``range``; the trace is its
        :meth:`impulse_response`, or with ``source_waveform`` its
        :meth:`synthesize_time_series`.

        Parameters
        ----------
        sample_rate : float
            Rate (Hz) of the trace and of ``source_waveform``.
        depth : float, optional
            Receiver depth (m), the nearest sample; needed on an axis of several
            depths. Default is None.
        range : float, optional
            Receiver range (m), the nearest sample; needed on an axis of several
            ranges. Default is None.
        source_waveform : ndarray, optional
            The 1-D transmitted signal, at ``sample_rate``. Default is None: the
            impulse response.
        window : str, optional
            Band window across ``H(f)``; None takes ``'boxcar'``, ``H`` itself.
            Default is ``'boxcar'``.
        t_start : float or {'reduced'}, optional
            Time (s) of the first sample, or ``'reduced'`` for ``t - |r|/c``.
            Default is None: absolute time, placed from the cell's distance.

        Returns
        -------
        Field
            Over ``time``, the cell in ``pinned``: ``kind='impulse_response'`` in
            1/s, or the received pressure; one trace per source on a
            ``source_depth`` axis.

        Raises
        ------
        ConfigurationError
            ``field.not_a_transfer_function`` (a received spectrum),
            ``field.not_pressure`` (no waveform, a kind with no impulse response);
            without a code, several depths or ranges and no label, a label on an
            axis the field lacks; the refusals of the two methods.

        Warns
        -----
        FallbackWarning
            A label off the axis; and the warnings of the two methods.
        """
        return self._time_trace(sample_rate, depth=depth, range=range,
                                source_waveform=source_waveform,
                                window=window, t_start=t_start,
                                who="Field.to_time_trace")

    def _time_trace(self, sample_rate, *, depth, range, source_waveform,
                    window, t_start, who: str) -> "Field":
        """:meth:`to_time_trace`, its refusals and notices naming ``who``,
        the method the caller called (``BeamformedField.to_time_trace``
        hands a beam here): a received spectrum first, which is no transfer
        function (``field.not_a_transfer_function``, worded for the trace
        asked for), then a kind with no impulse response, then the cell
        and its trace."""
        self._refuse_received_spectrum(who,
                                       waveform=source_waveform is not None)
        if source_waveform is None:
            self._require_family(
                who, "the impulse response it returns with no "
                "source_waveform",
                velocity_remedy="Pass source_waveform= for the signal this "
                                "cell receives, which keeps the kind.")
        cell = self._time_trace_cell(depth, range, who)
        if source_waveform is None:
            return cell._impulse_response(sample_rate, t_start=t_start,
                                          window=window, who=who)
        return cell._synthesized(source_waveform, sample_rate,
                                 t_start=t_start, window=window,
                                 placement_checks=True, who=who)

    def _refuse_received_spectrum(self, who: str, *, waveform: bool) -> None:
        """Refuse a received spectrum where a transfer function is taken
        (``field.not_a_transfer_function``, ``parameter='kind'``), ahead
        of the family check: it has no impulse response, and a
        ``waveform`` synthesised through it would apply its source a second
        time."""
        if self.kind == 'received_spectrum':
            # Deferred: _field_synthesis builds Fields, so it imports this
            # module at load time.
            from uacpy.core.results._field_synthesis import (
                _refuse_time_domain_native)
            _refuse_time_domain_native(self, who, waveform=waveform)

    def _time_trace_cell(self, depth: Optional[float],
                         range: Optional[float], who: str) -> "Field":
        """The cell :meth:`to_time_trace` traces: ``self.at(depth=…,
        range=…)`` (the nearest stored sample, an off-axis label warned),
        an axis of one value taken without a label, its refusals and notice
        naming ``who``, the method the caller called."""
        labels, missing = {}, []
        for name, label in (('depth', depth), ('range', range)):
            axis = self.coords.get(name)
            if axis is None:
                if label is not None:
                    where = (f"its {name} is pinned at "
                             f"{self.pinned[name]:g} m"
                             if name in self.pinned else
                             f"its axes are {self.axes}")
                    raise ConfigurationError(
                        f"{who}: {name}={label!r} selects on a {name!r} axis "
                        f"this field does not have ({where}). Drop {name}=.")
            elif label is not None:
                labels[name] = label
            elif axis.size == 1:
                labels[name] = float(axis[0])
            else:
                missing.append(name)
        if missing:
            held = " and ".join(f"{self.coords[name].size} {name}s"
                                for name in missing)
            raise ConfigurationError(
                f"{who}: this field holds {held}, so the receiver is not "
                f"implied; pass "
                + " and ".join(f"{name}=" for name in missing)
                + " (the nearest stored sample is taken, as by Field.at). "
                  "For every cell at once, call impulse_response("
                  "sample_rate=fs) or synthesize_time_series(...) on the "
                  "grid.")
        return self._at(labels, who) if labels else self

    #: The axes, in order, the IFFT synthesis runs on.
    _SYNTHESIS_AXES = ('depth', 'range', 'frequency')

    def _on_synthesis_axes(self, who: str, *, source_depths: bool = False):
        """This Field on the ``(depth, range, frequency)`` axes the synthesis
        runs on, behind a leading ``source_depth`` axis when
        ``source_depths`` allows one: ``(grid, collapse, placeholder)``.

        A cell already sliced out of a grid (``H.at(depth=…, range=…)``, or
        :meth:`to_transfer_function` of one trace) has lost its ``depth`` and
        ``range`` axes to :attr:`pinned`; each is re-inflated as a
        one-sample axis at its pinned value, and named in ``collapse`` so the
        caller can slice it back off. Other one-sample axes are sliced away
        first. A ``depth`` that is neither an axis nor pinned is a
        one-sample placeholder at 0 m — the synthesis reads no depth — and is
        named in ``placeholder`` so the caller can drop it from the result's
        :attr:`pinned` rather than report a depth nobody gave. A missing
        ``range`` is refused, since the record's start is estimated from
        it. Real (dB) data is refused, and a delay :meth:`remove_delay`
        recorded is put back (:meth:`_with_removed_delay_restored`)."""
        f = self
        for axis in list(f.coords):
            if (axis not in self._SYNTHESIS_AXES
                    and f.coords[axis].size == 1):
                f = f.isel(**{axis: 0})
        lead = (('source_depth',) if source_depths
                and 'source_depth' in f.coords else ())
        order = lead + self._SYNTHESIS_AXES
        present = [a for a in order if a in f.coords]
        if 'frequency' not in f.coords:
            raise ConfigurationError(
                f"{who}: needs the transfer function H(f) over a band (a "
                f"'frequency' axis); this field has none (axes "
                f"{list(self.coords)}), and one frequency holds no impulse "
                f"response to synthesise.",
                remediation="Run the model with run_mode=RunMode.BROADBAND "
                            "on a Source listing a band of frequencies "
                            "(docs/guide/results.md, section 'Turn a band "
                            "into a received signal'), and call this on "
                            "that field.")
        if not f.is_complex:
            # Real data on a frequency axis is a level (Field._storage_unit
            # reads it as dB): transforming it would read decibels as
            # pressure.
            raise ConfigurationError(
                f"{who}: needs complex H(f). A dB or TL field has no phase, "
                f"so it has no impulse response or received signal to "
                f"synthesise; call this on the complex pressure field the "
                f"model returned, before .to_dB().")
        if list(f.coords) != present:
            # Axes in another order (a Field built by hand, or read from an
            # array in its own order) only need reordering; any other axis
            # needs slicing.
            remedy = (f"Reorder them: Field.from_xarray(field.to_xarray()"
                      f".transpose({', '.join(map(repr, present))}))."
                      if set(f.coords) == set(present) else
                      "Slice every other axis to one sample first, e.g. "
                      ".at(...).")
            raise ConfigurationError(
                f"{who}: needs a 'frequency' axis, with any "
                + ("'source_depth', " if source_depths else "")
                + f"'depth' and 'range' axes before it in that order; got "
                f"{list(self.coords)}. {remedy}")
        if list(f.coords) == list(order):
            return f._with_removed_delay_restored(), (), ()
        if 'range' not in f.coords and 'range' not in f.pinned:
            raise ConfigurationError(
                f"{who}: this field has no range axis and no pinned range, "
                f"and the synthesis needs one to place its record. Slice a "
                f"grid with .at(range=…), or build the field over a 'range' "
                f"axis.")
        coords, data, collapse, placeholder = {}, np.asarray(f.data), [], []
        for name in lead:
            coords[name] = f.coords[name]
        for position, name in enumerate(self._SYNTHESIS_AXES[:2],
                                        start=len(lead)):
            if name in f.coords:
                coords[name] = f.coords[name]
                continue
            value = f.pinned.get(name)
            if value is None:
                value = 0.0
                placeholder.append(name)
            coords[name] = np.array([value], dtype=float)
            data = np.expand_dims(data, axis=position)
            collapse.append(name)
        coords['frequency'] = f.coords['frequency']
        pinned = {k: v for k, v in f.pinned.items() if k not in collapse}
        grid = f.replace(data=data, coords=coords, pinned=pinned)
        return (grid._with_removed_delay_restored(), tuple(collapse),
                tuple(placeholder))

    def _with_removed_delay_restored(self) -> "Field":
        """This ``H(f)`` with the delay :attr:`removed_delay` records put
        back, ``H(f)·exp(−2πi·f·τ)`` with ``τ = τ0 + r/c`` per range, and no
        record left: the ``H`` that :meth:`remove_delay` advanced, whose
        records the synthesis places on the true time. The frequency and
        the range are each an axis, in any position, or pinned, and the
        frequency may be the one a narrowband field lists
        (:meth:`_delay_grid`, which :meth:`remove_delay` reads them with). A
        field with no record is returned as it is.

        Raises
        ------
        ConfigurationError
            ``code='removed_delay.no_range'`` for a record with an ``r/c``
            term on a field with no range,
            ``code='removed_delay.no_frequency'`` on one that states no
            frequency (:meth:`_stated_frequency`):
            a record given to :class:`Field` by hand, which
            :meth:`remove_delay` never writes.
        """
        record = self._removed_delay
        if record is None:
            return self
        hertz, axis, ranges = self._delay_grid()
        delay = record['delay']
        if record['sound_speed'] is not None:
            if ranges is None:
                raise ConfigurationError(
                    f"Field: removed_delay={record!r} took r/c out per "
                    f"range, but this field has no range, on an axis or "
                    f"pinned, to put it back at (axes {list(self.coords)}).",
                    remediation="Keep the range the delay was removed on, "
                                "or record the delay as delay= alone.",
                    code='removed_delay.no_range', parameter='removed_delay')
            delay = delay + ranges / record['sound_speed']
        if hertz is None:
            raise ConfigurationError(
                f"Field: removed_delay={record!r} lives in the phase of "
                f"H(f), but this field states no frequency: none on an "
                f"axis, pinned or as the one entry of the frequencies of a "
                f"field with no time (axes {list(self.coords)}).",
                remediation="Keep the frequency axis, or pin it with "
                            "at(frequency=...).",
                code='removed_delay.no_frequency', parameter='removed_delay')
        from uacpy.acoustic_signal.channel import remove_delay
        return self.replace(
            data=remove_delay(self.data, hertz, -delay, axis=axis),
            removed_delay=None)

    def _delay_grid(self):
        """``(hertz, axis, ranges)``: where the phase of a delay is read on
        this field, by :meth:`remove_delay` and
        :meth:`_with_removed_delay_restored`. ``hertz`` is the frequency the
        field states (:meth:`_stated_frequency`) and ``axis`` the index of
        its axis, or ``-1`` for one frequency, as
        :func:`~uacpy.acoustic_signal.remove_delay` takes them; ``ranges``
        is the range coordinate (m) shaped to broadcast along its axis, or
        the pinned range. Either is ``None`` on a field that has neither.
        """
        axes = list(self.coords)
        # One frequency (pinned by at(frequency=…), or the one a narrowband
        # field lists) is a constant phase, still well defined.
        hertz = self._stated_frequency()
        axis = (axes.index('frequency') if 'frequency' in self.coords
                else -1)
        if 'range' in self.coords:
            shape = [1] * self.data.ndim
            shape[axes.index('range')] = self.coords['range'].size
            ranges = np.asarray(self.coords['range'],
                                dtype=float).reshape(shape)
        elif 'range' in self.pinned:
            ranges = float(self.pinned['range'])
        else:
            ranges = None
        return hertz, axis, ranges

    def truncate_response(self, duration: float, *,
                          origin: Union[str, float] = 'peak',
                          window: Optional[str] = 'boxcar') -> "Field":
        """Cut each cell's impulse response to ``duration``: the ``H(f)`` a pulse that long sees.

        Each cell goes to its impulse response over the band, is windowed and comes
        back; :attr:`no_mode_bins` enter as zero and stay NaN. Array form:
        :func:`~uacpy.acoustic_signal.truncate_response`.

        Parameters
        ----------
        duration : float
            Pulse length (s); ``2 * duration`` must fit inside the ``1/df`` record.
        origin : {'peak'} or float, optional
            Window centre: each cell's own ``argmax |h|``, or a time (s) from the
            record's start shared by every cell. Default is ``'peak'``.
        window : {'boxcar', 'hann'} or None, optional
            A rectangular gate (None takes it too), or a Hann taper, wider, its
            skirt 32 dB down. Default is ``'boxcar'``.

        Returns
        -------
        Field
            Same axes and identity; only ``data`` changes.

        Raises
        ------
        ConfigurationError
            ``frequencies.not_equispaced``; without a code, no ``frequency`` axis
            or under two frequencies, real data, an unknown ``window``, a
            ``duration`` not finite or out of range, an ``origin`` off the record.

        Warns
        -----
        NumericsWarning
            More than 2 % of the response's energy in the half of the record
            furthest from the window: a later arrival has folded onto it.
        ValidityWarning
            :attr:`no_mode_bins` taken as zero, the empty modal sum.
        """
        who = "Field.truncate_response"
        if 'frequency' not in self.coords:
            raise ConfigurationError(
                f"{who}: needs a frequency axis — an impulse response is "
                f"what a transfer function has, and a time-domain field is "
                f"already one (use .window(time=...)). Axes: "
                f"{list(self.coords)}.")
        if not self.is_complex:
            raise ConfigurationError(
                f"{who}: needs complex H(f). A dB or TL field has no phase, "
                f"so it has no impulse response to cut.")
        freqs = np.asarray(self.coords['frequency'], dtype=float)
        axis = list(self.coords).index('frequency')
        # The whole cut — the two transforms, the circular window, the
        # origin handling and the fold warning — is truncate_response's.
        # What this method adds is the coord check above and the re-wrap.
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import _truncate_response
        out = _truncate_response(
            self._no_mode_bins_as_zero(who), frequencies=freqs,
            duration=duration, origin=origin, window=window, axis=axis,
            who=who)
        # The gated H is a field again: a no-mode bin that held no data
        # (NaN) in the H it came from holds none in it either — a bin no
        # mode reached is no data, NaN.
        if self._no_mode_bins:
            index = [slice(None)] * out.ndim
            index[axis] = list(self._no_mode_bins)
            index = tuple(index)
            out[index] = np.where(np.isnan(self.data[index]), np.nan,
                                  out[index])
        return self.replace(data=out)

    def _no_mode_bins_as_zero(self, who: str) -> np.ndarray:
        """``data`` with every :attr:`no_mode_bins` bin taken as zero, the
        empty modal sum, by
        :func:`~uacpy.acoustic_signal._synthesis.zero_no_mode_bins` (which
        names them in one warning) — what every synthesis from ``H(f)``
        reads; ``data`` itself when there are none."""
        if not self._no_mode_bins:
            return self.data
        axis = list(self.coords).index('frequency')
        freqs = np.asarray(self.coords['frequency'], dtype=float)
        moved = np.moveaxis(self.data, axis, -1)
        spectra = zero_no_mode_bins(moved.reshape(-1, freqs.size),
                                    self._no_mode_bins, who=who,
                                    frequencies=freqs)
        return np.moveaxis(spectra.reshape(moved.shape), -1, axis)

    def broadband_loss(self, source_spectrum=None, *, source_waveform=None,
                       sample_rate=None, weighting=None) -> "Field":
        """Average the propagation loss over the band: the level a signal of finite bandwidth reaches.

        ``10·log10(Σ w / Σ w·|H|²)``, ``w = |S(f)|²``: broadband propagation loss.
        Array form: :func:`~uacpy.acoustic_signal.broadband_loss`.

        Parameters
        ----------
        source_spectrum : array_like, optional
            The source spectrum on the ``frequency`` axis, real or complex; only
            ``|S|²`` counts. Default is None: uniform, a white source.
        source_waveform : array_like, optional
            A waveform in place of ``source_spectrum``, its spectrum taken on the
            axis as the synthesis takes it. Default is None.
        sample_rate : float, optional
            Rate (Hz) of ``source_waveform``, required with it. Default is None.
        weighting : str, callable or (array_like, array_like), optional
            A group of :data:`~uacpy.noise.HEARING_GROUPS`, ``W(f) -> dB`` or a
            ``(frequencies, W_dB)`` table: ``w·10**(W/10)``. Default is None.

        Returns
        -------
        Field
            ``kind='pressure'`` in dB without the ``frequency`` axis: :attr:`band`
            the ``(first, last)`` averaged, ``pinned['frequency']`` the source
            spectrum's centroid, :attr:`weighting` set, not :attr:`coherent`, no
            ``phase_reference``. ``+inf`` where no path arrived, NaN kept.

        Raises
        ------
        ConfigurationError
            ``field.not_pressure`` (a received spectrum among them);
            ``value.not_a_number``, ``value.not_finite``, ``value.not_positive``
            (``sample_rate``); without a code, no ``frequency`` axis, real data, a
            ``source_spectrum`` of the wrong length, not finite or of no energy,
            both spectrum and waveform, a waveform without ``sample_rate``, a
            ``weighting`` weightless on the band.

        Warns
        -----
        ValidityWarning
            :attr:`no_mode_bins` taken as zero; a weighting table leaving most of
            the energy outside its span.

        Notes
        -----
        Pass ``source_waveform``, not an ``rfft`` interpolated onto the axis: the
        waveform keeps ``SEL = ESL - loss`` exact.
        """
        who = "Field.broadband_loss"
        self._require_family(
            who, "a broadband propagation loss",
            spectrum_remedy="Take it of the transfer function H(f) the run "
                            "returned, the source given as source_spectrum= "
                            "or source_waveform=; the transform of an "
                            "impulse response, impulse_response(...)."
                            "to_transfer_function(), is H.")
        if 'frequency' not in self.coords:
            raise ConfigurationError(
                f"{who}: needs a frequency axis to average over; a "
                f"single-frequency field is already the continuous-wave "
                f"answer. Axes: {list(self.coords)}. Run the model with "
                f"run_mode=RunMode.BROADBAND on a Source listing a "
                f"frequency grid (every engine declaring RunMode.BROADBAND "
                f"offers it); "
                f"COHERENT_TL takes one frequency by construction.")
        if not self.is_complex:
            raise ConfigurationError(
                f"{who}: needs complex H(f). A dB or TL field has lost the "
                f"phase, so averaging it is an incoherent sum and not "
                f"Eq. 11.46 — see the note on RunMode.INCOHERENT_TL.")
        freqs = np.asarray(self.coords['frequency'], dtype=float)
        axis = list(self.coords).index('frequency')
        source_spectrum = waveform_spectrum_on(
            freqs, source_waveform, sample_rate, source_spectrum, who)
        # |S|^2 as given, unflattened: the shape, size, finiteness and
        # energy refusals are broadband_loss's, which names the
        # argument source_spectrum.
        weights = (None if source_spectrum is None else
                   np.abs(np.asarray(source_spectrum)).astype(float) ** 2)
        # The pinned frequency is the source spectrum's centroid, the rule
        # of every band-collapsing reducer (_waveform_centroid): a frequency
        # weighting changes what is averaged, not which signal it is.
        spectrum_weights = (np.ones(freqs.size, dtype=float) if weights is None
                            else weights)
        if weighting is not None:
            weights = self._weighted_band(freqs, weights, weighting, who)
        # The weighted average and its dB step are
        # broadband_loss's, including the accumulate-per-map
        # memory behaviour; what this method adds is turning a waveform
        # into w(f), the weighted centroid pin and the band metadata below.
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import _broadband_loss
        from uacpy.acoustic_signal.spectral import spectral_centroid
        loss = _broadband_loss(self._no_mode_bins_as_zero(who),
                                          weights, axis=axis, who=who,
                                          weights_name='source_spectrum')
        coords = {name: v for name, v in self.coords.items()
                  if name != 'frequency'}
        # The spectrum-weighted centroid, not the axis midpoint: a 500 Hz
        # burst weighted onto a 25 Hz-4 kHz axis is a map of 500 Hz, and
        # labelling it 2 kHz is the same defect Field.window's identity
        # narrowing exists to prevent — a legal frequency, and the wrong
        # one. Uniform weights still give the band centre.
        result = self._collapse_band(
            loss, coords, spectral_centroid(freqs, spectrum_weights),
            'pressure')
        if weighting is None:
            return result
        return result.replace(weighting=_weighting_label(weighting))

    def _weighted_band(self, freqs, weights, weighting, who: str):
        """The band weights ``weights`` (``None``: uniform) times the power
        gain ``10**(W/10)`` of ``weighting`` on ``freqs``; refused when the
        weighting carries no weight on the band, and a table that leaves
        most of the received energy outside its span is warned about
        (:func:`~uacpy.core._weighting_inputs.warn_table_leaves_energy_out`)."""
        base = (np.ones(freqs.size) if weights is None
                else np.asarray(weights, dtype=float))
        gain = 10.0 ** (frequency_weighting(freqs, weighting) / 10.0)
        weighted = base * gain
        if not np.any(weighted > 0.0):
            raise ConfigurationError(
                f"{who}: the weighting carries no weight on this band "
                f"({freqs[0]:g}-{freqs[-1]:g} Hz), so the weighted band "
                f"holds no energy to average.",
                remediation="Check the weighting's frequencies are in Hz, "
                            "or widen the band to where it counts.")
        power = _live_cell_power(self)
        # With no live cell the band's own shape stands in for the spectrum.
        received = base * (power if power is not None
                           else np.ones(freqs.size))
        warn_table_leaves_energy_out(weighting, freqs, received, who)
        return weighted

    def synthesize_time_series(
        self,
        *,
        source_waveform: np.ndarray,
        sample_rate: float,
        t_start: Union[float, str, None] = None,
        window: Optional[str] = 'boxcar',
    ) -> "Field":
        """Pass ``source_waveform`` through every cell's ``H(f)``: the received signals.

        Takes a broadband ``(depth, range, frequency)`` grid, or a slice of one;
        the record is ``1/Δf`` long and circular; one ``BROADBAND`` run serves
        several signals. Array form:
        :func:`~uacpy.acoustic_signal.synthesize_time_series`.

        Parameters
        ----------
        source_waveform : ndarray
            The 1-D signal, the source pressure (Pa) at 1 m.
        sample_rate : float
            Rate (Hz) of the waveform and of the result: ``sample_rate/Δf``
            samples a record, rounded up.
        t_start : float or {'reduced'}, optional
            Start (s) of one shared record, or ``'reduced'``: a record per range
            from ``|r|/c`` less a lead. Default is None: one shared record opening
            before the earliest arrival the geometry allows.
        window : str, optional
            Band window across ``H(f)`` (``'hann'``, ``'hamming'``, ``'blackman'``,
            ``'tukey'``), a filter; None takes ``'boxcar'``. Default is
            ``'boxcar'``.

        Returns
        -------
        Field
            The slice's axes with ``time`` in place of ``frequency``; reduced time
            ``t - |r|/c`` with :attr:`reduction_speed` on ``'reduced'``.

        Raises
        ------
        ConfigurationError
            ``field.not_a_transfer_function`` (a received spectrum, a windowed
            trace's spectrum), ``frequencies.not_equispaced``,
            ``removed_delay.no_range`` and ``removed_delay.no_frequency`` (a
            :attr:`removed_delay` the field cannot put back),
            ``value.not_a_number``, ``value.not_finite``, ``value.not_positive``
            (``sample_rate``); without a code, no ``frequency`` axis, real data,
            axes out of order, no range, a record shorter than the waveform, a
            waveform that is not a finite 1-D signal.

        Warns
        -----
        NumericsWarning
            A fold (an arrival past the record, a range span longer than it),
            energy at an auto-placed record's edge, a band cutting into the
            waveform's spectrum.
        FallbackWarning
            No speed stamped: the record is placed on 1500 m/s.
        ValidityWarning
            :attr:`no_mode_bins` taken as zero, the empty modal sum.

        Notes
        -----
        Keep ``window='boxcar'`` for a level; ``'hann'`` shows ``h(t)`` without
        the band-edge ringing.
        """
        return self._synthesized(source_waveform, sample_rate,
                                 t_start=t_start, window=window,
                                 placement_checks=True,
                                 who="Field.synthesize_time_series")

    def _synthesized(self, source_waveform, sample_rate, *, t_start,
                     window, placement_checks: bool, who: str,
                     exposure: bool = False, weighting=None,
                     fold_report: Optional[dict] = None,
                     notices: Optional[list] = None) -> "Field":
        """:meth:`synthesize_time_series`, with the checks on where the
        shared window sits switched by ``placement_checks``, its refusals
        and notices naming ``who``, the method the caller called, and the
        band-edge notice worded for an exposure when ``exposure``, its share
        of the energy judged under the exposure's ``weighting``.
        ``fold_report`` collects the shared record's fold findings (the late
        arrival, the range span, energy at an auto-placed record's edge)
        instead of warning them, for a caller that says them with what it
        measures on the trace (a model's TIME_SERIES run). ``notices``, a
        list, takes every warning of the synthesis instead, as a
        ``(category, message)`` pair, for a caller that says them itself (a
        :class:`VectorField`, which says once what its parts found)."""
        grid, collapse, placeholder = self._on_synthesis_axes(
            who, source_depths=True)
        source_waveform = require_source_waveform(source_waveform, who)
        # Deferred: _field_synthesis builds Fields, so it imports this
        # module at load time.
        from uacpy.core.results._field_synthesis import _synthesize_time_series
        traces = _synthesize_time_series(
            grid,
            source_waveform=source_waveform,
            sample_rate=sample_rate,
            t_start=t_start, window=window,
            placement_checks=placement_checks, who=who, exposure=exposure,
            weighting=weighting, fold_report=fold_report, notices=notices,
        )
        if collapse:
            traces = traces.isel(**{name: 0 for name in collapse})
            for name in placeholder:
                traces.pinned.pop(name, None)
        return traces

    def impulse_response(self, *, sample_rate: float,
                         t_start: Union[float, str, None] = 'reduced',
                         window: Optional[str] = 'boxcar') -> "Field":
        """Return the impulse response ``h(t)`` of every cell, at ``sample_rate`` exactly.

        ``h = Σ H(f)·exp(2πift)·Δf`` (1/s) over one ``1/Δf`` record; what
        :meth:`apply` plays a signal through. Array form:
        :func:`~uacpy.acoustic_signal.impulse_response_from_transfer_function`,
        times ``sample_rate``.

        Parameters
        ----------
        sample_rate : float
            Rate (Hz) of ``h``, and of every signal :meth:`apply` takes.
        t_start : {'reduced'} or float or None, optional
            ``'reduced'``: a record per range from ``|r|/c`` less a lead; a
            number: one shared record from there (s); None: one placed as by
            :meth:`synthesize_time_series`. Default is ``'reduced'``.
        window : str, optional
            Band window across ``H(f)``; None takes ``'boxcar'``, ``H`` itself.
            Default is ``'boxcar'``.

        Returns
        -------
        Field
            ``kind='impulse_response'`` in 1/s, ``time`` in place of
            ``frequency``; on ``'reduced'``, ``t - |r|/c``, ``c`` the fastest
            stamped speed, kept as :attr:`reduction_speed`.

        Raises
        ------
        ConfigurationError
            ``field.not_a_transfer_function``, ``field.not_pressure`` (a kind with
            no impulse response), ``frequencies.not_equispaced``,
            ``removed_delay.no_range``, ``removed_delay.no_frequency``,
            ``value.not_a_number``, ``value.not_finite``, ``value.not_positive``
            (``sample_rate``); without a code, no ``frequency`` axis, real data, a
            record over 2**26 samples, another ``t_start``.

        Warns
        -----
        NumericsWarning
            The arrival at the slowest stated water speed after its record; a
            shared record shorter than the travel time across the range span.
        FallbackWarning
            No speed stamped: reduced by 1500 m/s.
        ValidityWarning
            :attr:`no_mode_bins` taken as zero, the empty modal sum.
        """
        who = "Field.impulse_response"
        self._refuse_received_spectrum(who, waveform=False)
        # h(t) is a pressure ratio in 1/s: of a velocity it would lose the
        # velocity's kind and unit.
        self._require_family(who, "an impulse response")
        return self._impulse_response(sample_rate, t_start=t_start,
                                      window=window, who=who)

    def _impulse_response(self, sample_rate, *, t_start, window,
                          who: str) -> "Field":
        """:meth:`impulse_response`, its refusals and notices naming
        ``who``, the method the caller called."""
        grid, collapse, placeholder = self._on_synthesis_axes(
            who, source_depths=True)
        # Deferred: _field_synthesis builds Fields, so it imports this
        # module at load time.
        from uacpy.core.results._field_synthesis import _impulse_response
        response = _impulse_response(grid, sample_rate=sample_rate,
                                     t_start=t_start, window=window, who=who)
        if collapse:
            response = response.isel(**{name: 0 for name in collapse})
            for name in placeholder:
                response.pinned.pop(name, None)
        return response

    def apply(self, *, source_waveform: np.ndarray,
              sample_rate: float) -> "Field":
        """Play ``source_waveform`` through this impulse response, by linear convolution.

        Each cell's taps ``h·dt``, by FFT overlap-add: the whole ``N + M - 1``
        samples, so nothing folds. Array form:
        :func:`~uacpy.acoustic_signal.apply_impulse_response`.

        Parameters
        ----------
        source_waveform : ndarray
            The 1-D signal, first sample at emission, the source pressure (Pa) at
            1 m.
        sample_rate : float
            Rate (Hz) of the waveform: the response's own, a mismatch refused.

        Returns
        -------
        Field
            ``kind='pressure'`` in Pa on the response's axes; one range on absolute
            time from :attr:`stream_start`, several reduced ranges on the reduced
            axis.

        Raises
        ------
        ConfigurationError
            A field that is no impulse response on a ``time`` axis, or has no
            sample rate, another ``sample_rate``, a waveform that is not a real
            finite 1-D signal.
        """
        who = "Field.apply"
        own = self._check_played_through(sample_rate, who)
        waveform = require_source_waveform(source_waveform, who)
        axis = self.axes.index('time')
        times = np.asarray(self.coords['time'], dtype=float)
        start = float(times[0])
        reduction = self.reduction_speed
        offsets = _reduced_time_offsets(self, who)
        if offsets is not None and offsets.size == 1:
            start += float(offsets.item())
            reduction = None
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import apply_impulse_response
        t, received = apply_impulse_response(
            np.asarray(self.data) / own, source_waveform=waveform,
            sample_rate=own, t_start=start, axis=axis)
        coords = {name: (t if name == 'time' else values)
                  for name, values in self.coords.items()}
        return self.replace(data=received, coords=coords, kind='pressure',
                            unit='Pa', coherent=None,
                            reduction_speed=reduction)

    def apply_blocks(self, blocks, *, sample_rate: float,
                     block_size: Optional[int] = None):
        """Stream a signal in blocks through this one-cell impulse response.

        The streaming :meth:`apply`, in ``O(block + M)`` memory: the blocks
        yielded, joined, are what :meth:`apply` returns, the first sample at
        :attr:`stream_start`, each next one ``1/sample_rate`` later.

        Parameters
        ----------
        blocks : iterable of array_like
            The signal as 1-D blocks of any length, in order (Pa at 1 m).
        sample_rate : float
            Rate (Hz) of the blocks: the response's own, a mismatch refused.
        block_size : int, optional
            Input samples per transform. Default is None: the rule of
            :func:`~uacpy.acoustic_signal.apply_impulse_response_blocks`.

        Returns
        -------
        iterator of ndarray
            The output blocks (Pa), the channel's ring after the last input.

        Raises
        ------
        ConfigurationError
            A field that is no impulse response on a ``time`` axis, one of several
            cells, another ``sample_rate``; while streaming, the refusals of
            :func:`~uacpy.acoustic_signal.apply_impulse_response_blocks`.
        """
        who = "Field.apply_blocks"
        own = self._check_played_through(sample_rate, who)
        cells = [name for name, values in self.coords.items()
                 if name != 'time' and values.size > 1]
        if cells:
            raise ConfigurationError(
                f"{who}: streams one cell's response; this one holds several "
                f"along {cells}.",
                remediation="Select the receiver first: "
                            "ir.at(depth=…, range=…).apply_blocks(...).")
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import (
            apply_impulse_response_blocks)
        return apply_impulse_response_blocks(
            np.ravel(self.data) / own, blocks, block_size=block_size)

    @property
    def stream_start(self) -> Optional[float]:
        """The time (s) of the first sample :meth:`apply` and :meth:`apply_blocks` output.

        The response's first time, plus ``|r|/c`` on a reduced axis; None for a
        field that is not the impulse response of one cell.
        """
        if (self.kind != 'impulse_response' or 'time' not in self.coords
                or any(values.size > 1 for name, values
                       in self.coords.items() if name != 'time')):
            return None
        start = float(self.coords['time'][0])
        offsets = _reduced_time_offsets(self, "Field.stream_start")
        if offsets is not None:
            start += float(np.ravel(offsets)[0])
        return start

    def _check_played_through(self, sample_rate, who: str) -> float:
        """This response's own rate, after refusing a Field that is not an
        impulse response on a ``time`` axis and a ``sample_rate`` other than
        it: the checks a signal played through it (:meth:`apply`,
        :meth:`apply_blocks`) passes first."""
        if self.kind != 'impulse_response' or 'time' not in self.coords:
            raise ConfigurationError(
                f"{who}: needs an impulse response on a time axis "
                f"(kind='impulse_response'); got kind={self.kind!r} on axes "
                f"{self.axes}.",
                remediation="Build one with Field.impulse_response("
                            "sample_rate=fs) from a BROADBAND H(f), or "
                            "Arrivals.impulse_response(sample_rate=fs).")
        own = self.sample_rate
        if own is None:
            raise ConfigurationError(
                f"{who}: this response's time axis holds "
                f"{self.coords['time'].size} sample(s) and no increasing "
                f"step, so it has no sample rate to play a signal at.",
                remediation="Build the response over a record of two or "
                            "more samples (Field.impulse_response).")
        rate = float(sample_rate)
        # Equal rates are equal steps: the package's one tolerance for that.
        if not (np.isfinite(rate)
                and abs(rate - own) <= UNIFORM_STEP_RTOL * own):
            raise ConfigurationError(
                f"{who}: this response is sampled at {own:.12g} Hz and the "
                f"waveform at {sample_rate!r} Hz; a convolution needs both "
                f"at one rate.",
                remediation=f"Build the response at the waveform's rate "
                            f"(impulse_response(sample_rate={rate:.12g})), or "
                            f"resample the waveform to {own:.12g} Hz.")
        return own

    def sound_exposure_level(
        self,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        ref: float = REFERENCE_PRESSURE_WATER,
        window: Optional[str] = 'boxcar',
        t_start: Optional[float] = None,
        weighting=None,
    ) -> "Field":
        """Compute the sound exposure level of one transmission, cell by cell.

        ``10·log10(Σ p(t)²·dt / ref²)`` over each cell's whole record: a trace as
        it stands, an ``H(f)`` synthesised first. No source level: it rides on the
        waveform's amplitude. Array form: :func:`~uacpy.acoustics.sound_exposure_level`.

        Parameters
        ----------
        source_waveform : ndarray, optional
            The 1-D waveform, source pressure (Pa) at 1 m: required on ``H(f)``,
            refused on a trace. Default is None.
        sample_rate : float, optional
            Rate (Hz) of the waveform; refused on a trace. Default is None.
        ref : float, optional
            Reference pressure (Pa), kept squared in :attr:`reference`. Default is
            1e-6: dB re 1 µPa²·s.
        window : str or None, optional
            Band window of the synthesis; only ``'boxcar'``, no taper, on a trace.
            Default is ``'boxcar'``.
        t_start : float, optional
            Record start, as on :meth:`synthesize_time_series`; refused on a
            trace. Default is None.
        weighting : str, callable or (array_like, array_like), optional
            A group of :data:`~uacpy.noise.HEARING_GROUPS`, ``W(f) -> dB`` or a
            ``(frequencies, W_dB)`` table, as ``10**(W/20)`` on ``H``. Default is
            None.

        Returns
        -------
        Field
            ``kind='sound_exposure'`` in dB, a level: ``-inf`` where no energy
            arrived, NaN kept; :attr:`band`, :attr:`weighting` (``'custom'`` for a
            function or table), the source's centroid pinned, no
            ``source_level_dB``.

        Raises
        ------
        ConfigurationError
            ``field.not_pressure``, and the refusals of
            :meth:`synthesize_time_series`; without a code, real data, a ``ref``
            not positive, a waveform on a trace or none on ``H(f)``, a synthesis
            setting on a trace, a trace of one sample.

        Warns
        -----
        NumericsWarning
            The band holds more than 0.1 dB less than the waveform's (weighted)
            energy. Nothing warns when the channel outlasts the record.
        ValidityWarning
            An in-air hearing group on a level re 1 µPa; a weighting table leaving
            most of the energy outside its span; :attr:`no_mode_bins` taken as
            zero.
        """
        who = "Field.sound_exposure_level"
        self._require_family(
            who, "a sound exposure level",
            spectrum_remedy="Take it of the received pressure trace the "
                            "spectrum was transformed from; a recording "
                            "has no run and no H(f) to take it of.")
        if 'time' in self.axes:
            if self.sample_rate is None:
                # An exposure integrates over the time step; a peak needs
                # none, so only this one refuses a stepless record.
                raise ConfigurationError(
                    f"{who}: this Field's time axis holds "
                    f"{self.coords['time'].size} sample(s) and no increasing "
                    f"step, so its record has no time step to integrate "
                    f"over.",
                    remediation="Integrate a record of two or more samples; "
                                "for the level of one instant, use "
                                "peak_sound_pressure_level().")
            return self._trace_level(
                lambda pressure, axis: _sound_exposure_level(
                    pressure, self.sample_rate, ref, axis=axis,
                    weighting=weighting),
                'sound_exposure', who, ref, source_waveform, weighting,
                synthesis=dict(sample_rate=sample_rate, window=window,
                               t_start=t_start))
        if not self.is_complex:
            raise ConfigurationError(
                f"{who}: needs complex H(f). A dB or TL field has no phase, "
                f"so it has no impulse response to integrate — synthesising "
                f"one inverse-transforms the decibels AS pressure and "
                f"overstates the level by tens of dB, silently. Start from "
                f"the BROADBAND field; for an absolute level, scale the "
                f"waveform to the source level rather than calling "
                f"at_source_level() first (see above).")
        # The integral and its dB step are acoustics.sound_exposure_level's,
        # a silent cell's -inf included; what this method
        # adds is the synthesis and the band metadata.
        channel = self
        if weighting is not None:
            gain = 10.0 ** (frequency_weighting(
                np.asarray(self.coords['frequency'], dtype=float),
                weighting) / 20.0)
            shape = [1] * self.data.ndim
            shape[self.axes.index('frequency')] = gain.size
            channel = self.replace(data=self.data * gain.reshape(shape))
        result = channel._transient_level(
            lambda pressure, rate: _sound_exposure_level(pressure, rate,
                                                         ref),
            'sound_exposure', who, ref, source_waveform, sample_rate,
            window=window, t_start=t_start, weighting=weighting)
        if weighting is None:
            return result
        warn_in_air_group_in_water(weighting, ref, who)
        band = np.asarray(self.coords['frequency'], dtype=float)
        warn_table_leaves_energy_out(
            weighting, band, _received_energy_per_bin(
                self, band, source_waveform, sample_rate), who)
        return result.replace(weighting=_weighting_label(weighting))

    def accumulate_shots(self, shots, *, lats, lons,
                         source_depths=None) -> "Field":
        """Accumulate the SEL of shots along a track on a map, from these fans.

        The energy sum over the shots, each seen through the fans of the two
        waypoints around it: the track may turn, the shots be unevenly spaced.

        Parameters
        ----------
        shots : array_like
            ``(lat, lon)`` of each shot, decimal degrees, shape ``(n, 2)``.
        lats, lons : array_like
            The axes of the map, decimal degrees.
        source_depths : float or array_like, optional
            Depth (m) of the source, one or one per shot, within the fans'.
            Default is None: the fans' own, when they hold one.

        Returns
        -------
        Field
            ``kind='sound_exposure'`` on ``(depth, latitude_deg,
            longitude_deg)``, ``-inf`` where no shot delivers energy, NaN where
            no fan reaches or a run gave no level; :attr:`track_events` the
            shot count.

        Raises
        ------
        ConfigurationError
            ``fans.wrong_axes`` (not the whole map of
            :func:`uacpy.exposure_fans`), ``fans.wrong_kind`` (fans of a
            continuous source), ``points.wrong_shape`` (``shots``),
            ``map.wrong_shape``, ``map.out_of_range`` (``lats``, ``lons``),
            ``value.missing``, ``source_depths.wrong_count``,
            ``source_depths.out_of_range`` (``source_depths``),
            ``value.not_finite``, ``value.not_a_number``; without a code, a
            shot that is no coordinate.

        Warns
        -----
        NumericsWarning
            No place of the map holds a level.

        See Also
        --------
        uacpy.exposure_fans : Runs the fans.
        accumulate_passage : A continuous source.
        track_exposure : A straight track in one environment.
        uacpy.plot.plot_exposure_map : What the map's ``plot`` calls.

        Notes
        -----
        A shot farther from a place than the fans reach, or in a direction they
        leave out (a gap of 180° or more), adds nothing there. A place nearer to
        a shot than the first range takes the level there. The last level before
        a coast holds over the range step the coast lies in. A shot off the track
        takes the fans of the nearest point on it.
        """
        who = "Field.accumulate_shots"
        self._require_fans(who, 'sound_exposure')
        places = as_coordinates(shots, f'{who}: shots', 'shots')
        depths = self._depths_within_the_fans(who, source_depths, len(places),
                                              'shot')
        return self._summed_on_a_map(who, places, depths,
                                     np.ones(len(places)), lats, lons,
                                     track_events=len(places))

    def accumulate_passage(self, track, times, *, lats, lons,
                           source_depths=None) -> "Field":
        """Accumulate the exposure of a continuous source's passage on a map, from these fans.

        The received level integrated over the time the source takes along its
        track: it may turn, change speed or stay.

        Parameters
        ----------
        track : array_like
            ``(lat, lon)`` places the source passes, in order, decimal degrees,
            shape ``(n, 2)``, at least two. One place twice is a stay.
        times : array_like
            Time at each place, s from any origin, increasing.
        lats, lons : array_like
            The axes of the map, decimal degrees.
        source_depths : float or array_like, optional
            Depth (m) of the source, one or one per place, within the fans'.
            Default is None: the fans' own, when they hold one.

        Returns
        -------
        Field
            ``kind='sound_exposure'`` on ``(depth, latitude_deg,
            longitude_deg)``, ``-inf`` and NaN as :meth:`accumulate_shots`
            leaves them.

        Raises
        ------
        ConfigurationError
            ``fans.wrong_kind`` (fans of a ``source_waveform``),
            ``points.too_few`` (``track``), ``times.wrong_count``,
            ``axis.not_increasing`` (``times``), and those of
            :meth:`accumulate_shots`.

        Warns
        -----
        NumericsWarning
            No place of the map holds a level.

        See Also
        --------
        uacpy.exposure_fans : Runs the fans, with ``source_psd_dB=``.
        accumulate_shots : The pulses of a source.
        uacpy.plot.plot_exposure_map : What the map's ``plot`` calls.

        Notes
        -----
        Speed and depth change evenly between two places; a place off the track
        of the fans takes those of the nearest point on it. The integral takes
        steps no longer than the first range of the fans, nearer than which the
        level holds.
        """
        who = "Field.accumulate_passage"
        self._require_fans(who, 'level')
        places = as_coordinates(track, f'{who}: track', 'track')
        if len(places) < 2:
            raise ConfigurationError(
                f"{who}: track holds one place; it needs at least two.",
                remediation="Give the place of a source that stays twice, at "
                            "the start and at the end of its stay.",
                code='points.too_few', parameter='track')
        clock = require_real_array(times, f'{who}: times', parameter='times')
        require_finite(clock, f'{who}: times', parameter='times')
        if clock.shape != (len(places),):
            raise ConfigurationError(
                f"{who}: times is one time per place of the track; got shape "
                f"{clock.shape} for {len(places)} places.",
                code='times.wrong_count', parameter='times')
        if np.any(np.diff(clock) <= 0.0):
            raise ConfigurationError(
                f"{who}: times must increase along the track.",
                code='axis.not_increasing', parameter='times')
        depths = self._depths_within_the_fans(who, source_depths, len(places),
                                              'place')
        steps, at_depths, seconds = passage_steps(
            places, clock, depths, self.ranges[0], self.coords['source_depth'])
        return self._summed_on_a_map(
            who, steps, at_depths, seconds, lats, lons, kind='sound_exposure',
            **_received_level_quantity('sound_exposure',
                                       REFERENCE_PRESSURE_WATER))

    def _require_fans(self, who: str, kind: str) -> None:
        """Refuse a field that is no whole map of :func:`uacpy.exposure_fans`,
        or whose fans hold the other ``kind``: one shot's exposure
        (``'sound_exposure'``) or a continuous source's level (``'level'``)."""
        if (self.kind not in ('sound_exposure', 'level')
                or tuple(self.axes) != FAN_AXES
                or not {'latitude_deg', 'longitude_deg'}
                <= set(self.aux_coords)):
            raise ConfigurationError(
                f"{who}: needs the whole map uacpy.exposure_fans returns, on "
                f"{FAN_AXES}; got kind={self.kind!r} on axes {self.axes}.",
                remediation="Accumulate first, then select a depth of the map.",
                code='fans.wrong_axes')
        if self.kind != kind:
            holds, method = (
                ('the level of a continuous source', 'accumulate_passage')
                if self.kind == 'level' else
                ("one shot's exposure", 'accumulate_shots'))
            raise ConfigurationError(
                f"{who}: these fans hold {holds}.",
                remediation=f"Call Field.{method}.", code='fans.wrong_kind')

    def _depths_within_the_fans(self, who: str, source_depths, count: int,
                                each: str) -> np.ndarray:
        """``source_depths`` as ``count`` depths (m), one per ``each``, inside
        the source depths the fans hold; their own depth for ``None``."""
        held = self.coords['source_depth']
        if source_depths is None and held.size > 1:
            raise ConfigurationError(
                f"{who}: the fans hold {held.size} source depths; pass "
                f"source_depths=, one or one per {each}.",
                code='value.missing', parameter='source_depths')
        depths = np.atleast_1d(require_real_array(
            held if source_depths is None else source_depths,
            f'{who}: source_depths', parameter='source_depths'))
        if depths.shape not in ((1,), (count,)):
            raise ConfigurationError(
                f"{who}: source_depths is one depth or one per {each}; got "
                f"{depths.size} for {count} {each}s.",
                code='source_depths.wrong_count', parameter='source_depths')
        outside = depths[~((depths >= held[0]) & (depths <= held[-1]))]
        if outside.size:
            raise ConfigurationError(
                f"{who}: a source depth of {outside[0]:g} m is outside the "
                f"{held[0]:g} to {held[-1]:g} m the fans hold.",
                remediation="Give exposure_fans a Source over every depth "
                            "of the track.",
                code='source_depths.out_of_range', parameter='source_depths')
        return np.broadcast_to(depths, count)

    def _summed_on_a_map(self, who: str, places, depths, weights, lats, lons,
                         **changes) -> "Field":
        """The energy of the fans, ``weights`` times each of the ``places``
        ``(n, 2)`` at ``depths``, on the map ``lats`` by ``lons``, with the
        :meth:`replace` ``changes`` of the result."""
        axes = {}
        for name, values, limit in (('lats', lats, 90.0),
                                    ('lons', lons, 360.0)):
            axis = np.atleast_1d(require_real_array(
                values, f'{who}: {name}', parameter=name))
            require_finite(axis, f'{who}: {name}', parameter=name)
            if axis.ndim != 1 or not axis.size:
                raise ConfigurationError(
                    f"{who}: {name} is one axis of the map, 1-D; got shape "
                    f"{axis.shape}.", code='map.wrong_shape', parameter=name)
            if np.abs(axis).max() > limit:
                raise ConfigurationError(
                    f"{who}: {name} lies within ±{limit:g} degrees; got "
                    f"{axis[np.argmax(np.abs(axis))]:g}.",
                    code='map.out_of_range', parameter=name)
            axes[name] = axis
        total = accumulate_energy(
            10.0 ** (self.data / 10.0),
            waypoints=np.column_stack([self.aux_coords['latitude_deg'][1],
                                       self.aux_coords['longitude_deg'][1]]),
            source_depths=self.coords['source_depth'],
            bearings=self.coords['bearing_deg'], ranges=self.ranges,
            shots=places, shot_depths=depths, weights=weights,
            lats=axes['lats'], lons=axes['lons'])
        if np.all(np.isnan(total)):
            missing = (' or needs a level where the fans hold NaN'
                       if np.isnan(self.data).any() else '')
            warnings.warn(
                f"{who}: no place of the map holds a level: every one is out "
                f"of the {self.ranges[-1]:g} m and the bearings the fans "
                f"reach (are lats and lons swapped?){missing}.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        with np.errstate(divide='ignore'):
            levels = 10.0 * np.log10(total)
        return self.replace(
            data=levels, coords={'depth': self.depths,
                                 'latitude_deg': axes['lats'],
                                 'longitude_deg': axes['lons']}, **changes)

    def track_exposure(self, positions, *, closest_approach,
                       along=None, event_duration=None,
                       per_event: bool = False) -> "Field":
        """Accumulate the SEL of a source on a straight track, from this single-event map.

        An event at along-track ``x_i`` reaches a receiver at closest approach
        ``d`` from ``√(d² + x_i²)``; the map is summed in energy there
        (:func:`~uacpy.acoustics.track_exposure`), the track kept in this
        environment.

        Parameters
        ----------
        positions : array_like
            Along-track position of each event (m) from closest approach:
            ``np.arange(-L, L, v * Δt)`` for pulses every ``Δt`` at speed ``v``.
        closest_approach : array_like
            Receiver distances from the track (m).
        along : array_like, optional
            Receiver along-track coordinates (m) in the frame of ``positions``, a
            plan view. Default is None: every receiver abeam of the origin.
        event_duration : float, optional
            Seconds each event lasts: required on a level map (each event's SEL is
            the level plus ``10·log10(Δt)``), refused on an SEL map. Default is
            None.
        per_event : bool, optional
            Return each event's SEL on a ``position`` axis after ``range`` instead
            of their sum. Default is False.

        Returns
        -------
        Field
            ``kind='sound_exposure'`` on ``(depth, range)``, ``range`` the
            closest-approach distance; ``(depth, along, range)`` with ``along``;
            :attr:`track_events` the event count (unset per event).

        Raises
        ------
        ConfigurationError
            A map that is neither SEL (:meth:`sound_exposure_level`) nor received
            level (``kind='level'``) over ``range``, or is already a track
            product; ``event_duration`` missing on a level map or given on an SEL
            map; an event beyond the map's range span.
        """
        who = "Field.track_exposure"
        if (self.kind not in ('sound_exposure', 'level')
                or 'range' not in self.axes):
            raise ConfigurationError(
                f"{who}: needs a single-event SEL map "
                f"(Field.sound_exposure_level) or a received-level map "
                f"(Field.at_source_level), each with a range axis; got "
                f"kind={self.kind!r} on axes {self.axes}.",
                remediation="Make the SEL map from a BROADBAND H(f) with "
                            "sound_exposure_level, or the level map with "
                            "broadband_loss(...).at_source_level(SL) and "
                            "pass event_duration=.")
        # Both outputs of this method are track products: the sum records
        # its event count, the per-event map carries the events on a
        # 'position' axis (and the plan view an 'along' axis).
        if (self.track_events is not None or 'position' in self.coords
                or 'along' in self.coords):
            raise ConfigurationError(
                f"{who}: this map is already a track "
                f"{'sum' if self.track_events is not None else 'product'} "
                f"(its range axis is the closest-approach distance); "
                f"accumulate the single-event map instead.")
        if self.kind == 'level' and event_duration is None:
            raise ConfigurationError(
                f"{who}: a received-level map gives each event's SEL only "
                f"with the time the source holds that level per event.",
                remediation="Pass event_duration= (s), the interval of one "
                            "event, with positions spaced speed * "
                            "event_duration apart.")
        if self.kind == 'sound_exposure' and event_duration is not None:
            raise ConfigurationError(
                f"{who}: an SEL map is already one event's energy, so "
                f"event_duration={event_duration!r} has nothing to apply "
                f"to.",
                remediation="Drop event_duration=, or pass the received-level "
                            "map of a continuous source.")
        distances = np.atleast_1d(np.asarray(closest_approach, dtype=float))
        events = np.atleast_1d(np.asarray(positions, dtype=float))
        receivers = (None if along is None
                     else np.atleast_1d(np.asarray(along, dtype=float)))
        values = _track_exposure(self.data, self.ranges, events,
                                 closest_approach=distances, along=receivers,
                                 axis=self.axes.index('range'),
                                 event_duration=event_duration,
                                 per_event=per_event)
        coords = {}
        for name, value in self.coords.items():
            if name == 'range' and receivers is not None:
                coords['along'] = receivers
            coords[name] = distances if name == 'range' else value
            if name == 'range' and per_event:
                coords['position'] = events
        exposure = ({} if self.kind == 'sound_exposure' else dict(
            kind='sound_exposure', unit='dB',
            **_received_level_quantity('sound_exposure',
                                       REFERENCE_PRESSURE_WATER)))
        return self.replace(
            data=values, coords=coords,
            track_events=None if per_event else int(events.size),
            **exposure)

    def peak_sound_pressure_level(
        self,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        ref: float = REFERENCE_PRESSURE_WATER,
        window: Optional[str] = 'boxcar',
        t_start: Optional[float] = None,
    ) -> "Field":
        """Compute the peak sound pressure level of one transmission, cell by cell.

        ``20·log10(max|p(t)| / ref)`` of each cell's trace, the other half of the
        impulsive dual metric with :meth:`sound_exposure_level`; the level rides on
        the waveform. Array form: :func:`~uacpy.acoustics.peak_level`.

        Parameters
        ----------
        source_waveform : ndarray, optional
            The 1-D waveform, source pressure (Pa) at 1 m: required on ``H(f)``,
            none on a trace. Default is None.
        sample_rate : float, optional
            Rate (Hz) of the waveform; refused on a trace. Default is None.
        ref : float, optional
            Reference pressure (Pa), kept squared in :attr:`reference`. Default is
            1e-6: dB re 1 µPa².
        window : str or None, optional
            Band window of the synthesis; only ``'boxcar'`` on a trace. Default is
            ``'boxcar'``.
        t_start : float, optional
            Record start, as on :meth:`synthesize_time_series`; refused on a
            trace. Default is None.

        Returns
        -------
        Field
            ``kind='peak_pressure'`` in dB, a level distinct from ``'level'``:
            ``-inf`` where no energy arrived; :attr:`band` kept, no
            ``source_level_dB``.

        Raises
        ------
        ConfigurationError
            ``field.not_pressure``, and the refusals of
            :meth:`synthesize_time_series`; without a code, real data, a ``ref``
            not positive, a waveform on a trace or none on ``H(f)``, a synthesis
            setting on a trace.
        """
        who = "Field.peak_sound_pressure_level"
        self._require_family(
            who, "a peak sound pressure level",
            spectrum_remedy="Take it of the received pressure trace the "
                            "spectrum was transformed from; a recording "
                            "has no run and no H(f) to take it of.")
        if 'time' in self.axes:
            return self._trace_level(
                lambda pressure, axis: _peak_level(pressure, ref, axis=axis),
                'peak_pressure', who, ref, source_waveform, None,
                synthesis=dict(sample_rate=sample_rate, window=window,
                               t_start=t_start))
        if not self.is_complex:
            raise ConfigurationError(
                f"{who}: needs complex H(f). A dB or TL field has no phase, "
                f"so it has no waveform to take a peak of — synthesising "
                f"one inverse-transforms the decibels AS pressure. Start "
                f"from the BROADBAND field and scale the waveform to the "
                f"source level rather than calling at_source_level().")
        # The level is acoustics.peak_level's, a silent cell's -inf
        # included.
        return self._transient_level(
            lambda pressure, rate: _peak_level(pressure, ref, axis=-1),
            'peak_pressure', who, ref, source_waveform, sample_rate,
            window=window, t_start=t_start)

    def _trace_level(self, level, kind: str, who: str, reference: float,
                     source_waveform, weighting, *,
                     synthesis: Dict[str, Any]) -> "Field":
        """The per-cell level ``level(pressure, axis)`` of the pressure
        traces this time-domain Field holds, as a map of ``kind`` without the
        time axis, relative to the pressure ``reference`` (Pa). The shared
        body of :meth:`sound_exposure_level` and
        :meth:`peak_sound_pressure_level` on traces, which refuses the
        synthesis settings ``synthesis`` (``sample_rate``, ``window``,
        ``t_start`` by name) a trace has no use for; ``window='boxcar'``,
        no taper, is the trace as it stands and passes."""
        _require_reference_pressure(reference, who)
        if source_waveform is not None:
            raise ConfigurationError(
                f"{who}: this Field already holds the received pressure "
                f"p(t) on its time axis, so it takes no source waveform.",
                remediation="Call it with no waveform; pass a waveform to "
                            "the BROADBAND H(f) Field instead.")
        # 'boxcar' is no taper, which is what a trace integrated as it
        # stands has; any other band window is a synthesis filter.
        given = sorted(name for name, value in synthesis.items()
                       if value is not None
                       and not (name == 'window' and value == 'boxcar'))
        if given:
            raise ConfigurationError(
                f"{who}: {', '.join(f'{name}=' for name in given)} "
                f"synthesise a waveform through an H(f) Field; this Field "
                f"already holds p(t), integrated over its whole record at "
                f"its own rate, so they would change nothing.",
                remediation="Drop them; to integrate part of the record, "
                            "cut it first: field.window(time=(t0, t1)).")
        if self.is_complex or self.kind != 'pressure':
            raise ConfigurationError(
                f"{who}: needs real pressure traces (kind='pressure'); got "
                f"kind={self.kind!r}, complex={self.is_complex}.")
        values = _level_of_finite_cells(level, np.asarray(self.data),
                                        self.axes.index('time'))
        coords = {name: v for name, v in self.coords.items()
                  if name != 'time'}
        # The map has no time axis, so no reduced time; it collapses the
        # band the trace was synthesised on, stated as the H(f) route
        # states it (_collapse_band) when the trace records none itself.
        identity = self.frequencies
        band = ({} if self._band is not None or identity is None
                or len(identity) < 2 else
                {'band': (float(np.min(identity)), float(np.max(identity)))})
        return self.replace(
            data=values, coords=coords, kind=kind, unit='dB',
            phase_reference=None, reduction_speed=None,
            weighting=(None if weighting is None
                       else _weighting_label(weighting)),
            **band, **_received_level_quantity(kind, reference))

    def _transient_level(self, level, kind: str, who: str, reference: float,
                         source_waveform, sample_rate, *, window,
                         t_start, weighting=None) -> "Field":
        """The per-cell level ``level(pressure, output_rate)`` of the
        waveform received through this field (:meth:`synthesize_time_series`),
        as the band-collapsed map of ``kind`` (:meth:`_collapse_band`),
        pinned at the waveform's spectral centroid on this band. The shared
        body of :meth:`sound_exposure_level` and
        :meth:`peak_sound_pressure_level`. ``weighting`` is the frequency
        weighting this field already carries (an exposure's), against which
        the band's share of the waveform's energy is judged."""
        _require_reference_pressure(reference, who)
        if source_waveform is None or sample_rate is None:
            raise ConfigurationError(
                f"{who}: a transfer function H(f) needs the transmitted "
                f"waveform and its sample rate to deliver an exposure.",
                remediation="Pass source_waveform= and sample_rate=; only a "
                            "time-domain Field, which holds p(t), takes "
                            "neither.")
        # Each cell is integrated over its whole periodic record, so where
        # the shared window starts cannot change it: the placement warnings
        # would describe a problem this result does not have.
        traces = self._synthesized(source_waveform, sample_rate,
                                   window=window, t_start=t_start,
                                   placement_checks=False, who=who,
                                   exposure=(kind == 'sound_exposure'),
                                   weighting=weighting)
        # The synthesised trace is a real pressure history; taking .real of a
        # complex-typed one drops a numerically-zero imaginary part rather
        # than an analytic signal's quadrature, which would double the energy.
        pressure = np.asarray(traces.data)
        pressure = pressure.real if np.iscomplexobj(pressure) else pressure
        values = _level_of_finite_cells(
            lambda cells, axis: level(cells, 1.0 / traces.dt), pressure)
        coords = {name: v for name, v in traces.coords.items()
                  if name != 'time'}
        # The centroid is the waveform's, weighted by its own spectrum on
        # this axis, so the map reprises the signal's centre.
        band = np.asarray(self.coords['frequency'], dtype=float)
        return self._collapse_band(
            values, coords, _waveform_centroid(band, source_waveform,
                                               sample_rate), kind,
            **_received_level_quantity(kind, reference))

    def _collapse_band(self, values, coords, centre: float,
                       kind: str, **changes) -> "Field":
        """The dB map a band-collapsing reducer returns: ``values`` of
        ``kind`` on ``coords``, the frequency axis pinned at ``centre`` and
        the identity narrowed to it (:func:`_narrowed_identity`), with
        ``changes`` applied as :meth:`replace` applies them.

        The band collapsed is kept in :attr:`band`: the identity
        narrows to one centroid, so without it a 50 Hz average and a 2 kHz
        one over the same centre are indistinguishable afterwards — and a
        plotter captioning the map has only the single frequency, which the
        map is not.

        The map is real dB with no phase, so it has no
        :attr:`phase_reference`; and a loss averaged over the band is not
        coherent (:attr:`coherent` ``False``): the band average is the
        quantity that removes the continuous-wave interference fringes
        (Ainslie, *Principles of Sonar Performance Modelling*, sect. 11.3.3,
        Eq. 11.46)."""
        band = np.asarray(self.coords['frequency'], dtype=float)
        pinned = dict(self.pinned)
        pinned['frequency'] = centre
        return self.replace(
            data=values, coords=coords, pinned=pinned,
            band=(float(band[0]), float(band[-1])),
            kind=kind, unit='dB',
            coherent=False if kind == 'pressure' else None,
            phase_reference=None, removed_delay=None,
            **_narrowed_identity({}, ['frequency'], coords=coords,
                                 pinned=pinned),
            **changes)

    def to_transfer_function(self, *, band=None) -> "Field":
        """Transform a time-domain Field to ``H(f)``: the inverse of the syntheses at ``window='boxcar'``.

        ``rfft(h)·dt·exp(-2πi·f·t_start)`` at the identity frequencies when they
        are spaced the record's resolution, else the bins inside their band; a
        reduced axis goes back to absolute time. Array form:
        :func:`~uacpy.acoustic_signal.transfer_function_from_impulse_response`.

        Parameters
        ----------
        band : (float, float), optional
            ``(low, high)`` in Hz to keep. Default is None: the identity's band,
            else every positive bin.

        Returns
        -------
        Field
            Complex, ``frequency`` in place of ``time``. Of an impulse response,
            ``H`` (``kind='pressure'``, Pa per unit source); of a pressure trace,
            the received spectrum (``kind='received_spectrum'``, Pa·s) with its
            :attr:`sample_rate`. ``phase_reference`` and
            :attr:`synthesis_window` kept, no :attr:`reduction_speed`.

        Raises
        ------
        ConfigurationError
            ``field.not_pressure`` (another kind); without a code, no ``time``
            axis, under two samples, a non-uniform axis, a ``band`` keeping no
            bin, a reduced axis with no range.

        Warns
        -----
        NumericsWarning
            A trace synthesised through a band window (``H·w`` returned), or at a
            ``sample_rate`` not a whole multiple of the grid's ``Δf`` (bins leak).
        """
        who = "Field.to_transfer_function"
        # The transform is H in Pa of an impulse response or the received
        # spectrum in Pa·s of a pressure trace; any other trace's spectrum
        # is neither.
        self._require_family(
            who, "the spectrum it returns", ('pressure', 'impulse_response'),
            velocity_remedy="This trace's spectrum is the H(f) Field it was "
                            "synthesised from.",
            spectrum_remedy="A received spectrum is already the transform "
                            "of its trace; to_transfer_function takes a "
                            "time trace, a pressure or an impulse "
                            "response.")
        if 'time' not in self.coords:
            raise ConfigurationError(
                f"{who}: needs a time axis to transform; this Field has "
                f"{list(self.coords)}. A frequency-domain field is already "
                f"a transfer function.")
        times = np.asarray(self.coords['time'], dtype=float)
        if times.size < 2:
            raise ConfigurationError(
                f"{who}: needs at least two time samples; got {times.size}.")
        steps = np.diff(times)
        dt = float(np.mean(steps))
        if not steps_are_uniform(steps, dt):
            raise ConfigurationError(
                f"{who}: the time axis is not uniformly spaced, so an FFT "
                f"of it would place every bin wrongly. Resample first.")
        band_window = self._synthesis_window
        if band_window is not None:
            warnings.warn(
                f"{who}: this trace was synthesised through a "
                f"{band_window!r} band window, so the spectrum returned is "
                f"H(f)·w(f), the window still on it, not H(f). Synthesise "
                f"with window='boxcar' (the default) for a trace this "
                f"inverts exactly.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        # The identity grid is the band the trace was synthesised on when it
        # is spaced the record's resolution 1/(N dt): H is then returned at
        # exactly those frequencies, an exact inverse even when the grid is
        # offset from the record's rfft bins. Any other identity only
        # bounds the band of rfft bins returned.
        identity = self.frequencies
        grid = None
        if identity is not None and len(identity) > 1:
            identity = np.sort(np.asarray(identity, dtype=float).ravel())
            if (identity[0] >= 0.0 and identity[-1] <= 0.5 / dt
                    and steps_are_uniform(np.diff(identity),
                                          1.0 / (times.size * dt))):
                grid = identity
                if band is not None:
                    tol = 1e-9 / (times.size * dt)
                    grid = grid[(grid >= float(band[0]) - tol)
                                & (grid <= float(band[1]) + tol)]
                    if grid.size == 0:
                        raise ConfigurationError(
                            f"{who}: band=({float(band[0]):g}, "
                            f"{float(band[1]):g}) Hz keeps no frequency of "
                            f"the trace's {identity[0]:g}-{identity[-1]:g} "
                            f"Hz band.")
            else:
                spacing = float(np.ptp(identity)) / (identity.size - 1)
                # A record of exactly record_samples(fs, Δf) samples is one
                # this package synthesised on that grid; its lines fall
                # between the rfft bins taken below.
                if (steps_are_uniform(np.diff(identity), spacing)
                        and not steps_are_uniform(np.diff(identity),
                                                  1.0 / (times.size * dt))
                        and record_samples(1.0 / dt, spacing) == times.size):
                    warnings.warn(
                        f"{who}: this trace was synthesised on "
                        f"{identity[0]:g}-{identity[-1]:g} Hz at "
                        f"{spacing:g} Hz spacing, but sample_rate/Δf = "
                        f"{1.0 / (dt * spacing):.6g} is not a whole number, "
                        f"so its {times.size} samples resolve "
                        f"{1.0 / (times.size * dt):.6g} Hz: the spectrum "
                        f"returned is the record's rfft bins inside that "
                        f"band, where the grid's lines leak, not H at the "
                        f"grid's frequencies. Synthesise at a sample_rate "
                        f"that is a whole multiple of {spacing:g} Hz for a "
                        f"trace this inverts exactly.",
                        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
                if band is None:
                    band = (float(identity[0]), float(identity[-1]))
        # What a Field adds to the transform is the identity-derived grid
        # above and the metadata below.
        freqs, spectrum = self._trace_spectrum(
            who, band=None if grid is not None else band, frequencies=grid)
        coords = {name: v for name, v in self.coords.items() if name != 'time'}
        coords['frequency'] = freqs
        # H(f) is another quantity than the trace: its coherence is decided
        # anew, as a frequency-domain pressure field's.
        # Its frequency axis states the band, so no band record carries
        # over (a SPARC trace's marched band, say). An impulse response's
        # transform is H, per unit source as a model's; a pressure trace's
        # is the received spectrum, source spectrum × H, Pa per hertz.
        kind, unit = (('pressure', 'Pa') if self.kind == 'impulse_response'
                      else ('received_spectrum', 'Pa·s'))
        # The received spectrum states the rate its time axis gives; a
        # 'sample_rate' metadata entry of the trace (a recording's, read
        # from a file) would be a second value under that name.
        metadata = self.metadata
        if kind == 'received_spectrum' and metadata:
            metadata = {key: value for key, value in metadata.items()
                        if key != 'sample_rate'} or None
        return self.replace(
            metadata=metadata,
            data=np.moveaxis(spectrum, -1, list(coords).index('frequency')),
            coords=coords, kind=kind, unit=unit, coherent=None,
            sample_rate=(self.sample_rate if kind == 'received_spectrum'
                         else None),
            reduction_speed=None, band=None,
            **_narrowed_identity({}, ['frequency'], coords=coords,
                                 pinned=self.pinned))

    def _trace_spectrum(self, who: str, *, band=None, frequencies=None
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """``(frequencies, spectrum)`` of this trace along ``time``, the
        spectrum with ``frequency`` as its last axis, as a density on the
        absolute clock::

            rfft(h) * dt * exp(-2 pi i f t_start)

        ``H(f)`` of an impulse response, the received spectrum (Pa·s) of a
        pressure trace. It is the one transform of a trace in this package:
        :meth:`to_transfer_function` returns it, and
        :meth:`VectorField.specific_impedance` takes every part of its
        traces through it. ``band`` and ``frequencies`` are those of
        :func:`~uacpy.acoustic_signal.transfer_function_from_impulse_response`;
        neither returns every ``rfft`` bin from 0 Hz. The caller has checked
        the ``time`` axis: two samples or more, uniformly spaced."""
        times = np.asarray(self.coords['time'], dtype=float)
        dt = float(np.mean(np.diff(times)))
        axis = list(self.coords).index('time')
        # The transform, the t_start rotation and the band cut are
        # transfer_function_from_impulse_response's. A pressure history is
        # real, and that function drops an analytic signal's quadrature
        # rather than double the positive-frequency content.
        from uacpy.acoustic_signal.channel import (
            _transfer_function_from_impulse_response,
        )
        freqs, spectrum = _transfer_function_from_impulse_response(
            self.data, 1.0 / dt, t_start=float(times[0]), band=band,
            frequencies=frequencies, axis=axis, who=who)
        # That function is unscaled, matching the plain irfft of its own
        # counterpart; a Field's H is a spectral density, the convention
        # of impulse_response's taps × fs, so dt carries it across.
        spectrum = np.moveaxis(spectrum * dt, axis, -1)
        # On a reduced axis each range's record starts |r|/c later in
        # absolute time than its label: its H carries exp(-2 pi i f |r|/c).
        offsets = _reduced_time_offsets(self, who)
        if offsets is not None:
            spectrum = spectrum * np.exp(-2j * np.pi * offsets[..., None]
                                         * freqs)
        return freqs, spectrum

    #: The view of a field none of the views :meth:`_plotter_name` picks by
    #: kind applies to: :func:`uacpy.plot.plot_field`'s drawing, its
    #: refusals naming the call the user made.
    _plotter = '_plot_field_as'

    def _plotter_name(self) -> str:
        """The plotter that draws this field, by what it holds (first match):

        - one panel per source depth (``_plot_source_depth_panels``) for a
          field over ``source_depth`` that also has a ``depth`` axis (a
          ``depth``-by-``range`` panel each) or more than two axes of several
          values; a ``(source_depth, range)`` cut is one picture;
        - the plan view of a track (``plot_track_exposure``) for a field
          along a track;
        - the map (``plot_exposure_map``) for a sound exposure over latitude
          and longitude;
        - the sonar map of a ``(depth, range)`` field of kind
          ``'signal_excess'`` (``plot_signal_excess``, with its SE = 0 dB
          detection boundary) or ``'probability_of_detection'``
          (``plot_detection_probability``, its ``P_D`` contours labelled by
          value and its title), which ``plot_field`` draws neither of, so
          ``se.plot()`` and ``plot_signal_excess(se)`` are one picture;
        - the difference map (``plot_field_difference``: a diverging map
          symmetric about zero, ±max|difference| unless ``vmax=`` sets it)
          for a field of kind ``'difference'``, what
          :func:`uacpy.metrics.tl_difference` returns;
        - the ambiguity surface (``plot_matched_field``: 20 dB window re its
          peak, the peak marked) for an ambiguity field over ``depth`` and
          one horizontal axis (:meth:`_is_matched_field_plane`);
        - :attr:`_plotter` otherwise.
        """
        coords = self.coords
        if ('source_depth' in coords
                and ('depth' in coords
                     or sum(v.size > 1 for v in coords.values()) > 2)):
            return '_plot_source_depth_panels'
        if 'along' in coords and 'position' not in coords:
            return 'plot_track_exposure'
        if (self.kind == 'sound_exposure'
                and [name for name in coords if name != 'depth']
                == ['latitude_deg', 'longitude_deg']):
            return 'plot_exposure_map'
        if list(coords) == ['depth', 'range']:
            if self.kind == 'signal_excess':
                return 'plot_signal_excess'
            if self.kind == 'probability_of_detection':
                return 'plot_detection_probability'
        if self.kind == 'difference':
            return 'plot_field_difference'
        if self._is_matched_field_plane():
            return 'plot_matched_field'
        return self._plotter

    def _is_matched_field_plane(self) -> bool:
        """Whether this field is an ambiguity surface
        :func:`uacpy.plot.plot_matched_field` draws: kind ``'ambiguity'``
        whose axes holding more than one value are ``depth`` and one
        horizontal axis (``range``, or OASN's ``x``). A surface over any
        other axes (a frequency, a ``y``) is drawn by ``plot_field``."""
        if self.kind != 'ambiguity':
            return False
        spread = sorted(name for name, values in self.coords.items()
                        if values.size > 1)
        return spread in (['depth', 'range'], ['depth', 'x'])

    @property
    def _draws_env(self) -> bool:
        """Whether this field's view draws an environment: every view but
        the two seen from above, of a track and of a map."""
        return self._plotter_name() not in ('plot_track_exposure',
                                            'plot_exposure_map')

    def _env_refusal(self, who: str) -> str:
        """The refusal of ``env=`` on a view from above: there is no depth
        section for an environment to be drawn on."""
        if self._plotter_name() == 'plot_exposure_map':
            return (f"{who}: env= has no effect on an exposure map. Drop "
                    "env=; bathymetry= draws the seafloor.")
        return (f"{who}: env= has no effect on a track plan view. "
                "Drop env=.")

    def plot_transfer_function(
        self, *, ax=None, title=None, label=None, figsize=(8, 6), **kwargs,
    ):
        """Plot one cell's ``H(f)``: modulus in dB over phase (rad), on a shared log frequency axis.

        Call it on one ``(depth, range)`` cell; singleton axes are squeezed. Draws
        through :func:`uacpy.plot.plot_transfer_function`, as
        :func:`uacpy.plot.plot_frf` draws a measured FRF.

        Parameters
        ----------
        ax : (Axes, Axes), optional
            The ``(ax_mag, ax_phase)`` pair, anything unpacking to two Axes.
            Default is None: a new figure.
        title : str, optional
            Title of the modulus panel. Default is None: the default caption.
        label : str, optional
            Legend label of both lines; a label adds a legend. Default is None.
        figsize : tuple, optional
            Size (inches) of a new figure. Default is (8, 6).
        **kwargs
            Keywords of ``plot``, for both panels.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : ndarray of Axes
            The ``(ax_mag, ax_phase)`` pair.

        Raises
        ------
        ConfigurationError
            A field that is not one complex ``H(f)`` cell.
        """
        return plotter('plot_transfer_function')(
            self, ax=ax, title=title, label=label, figsize=figsize, **kwargs)

    def plot_impulse_response(
        self, *, ax=None, title=None, figsize=(8, 4), **kwargs,
    ):
        """Plot one cell's impulse response ``h(t)`` (1/s).

        Call it on a trace (:meth:`to_time_trace` without a waveform, or one cell
        of :meth:`impulse_response`); singleton axes are squeezed. Draws through
        :func:`uacpy.plot.plot_impulse_response`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw into. Default is None: a new figure.
        title : str, optional
            Axes title. Default is None: the default caption.
        figsize : tuple, optional
            Size (inches) of a new figure. Default is (8, 4).
        **kwargs
            Keywords of the trace's ``plot``.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            The axes.

        Raises
        ------
        ConfigurationError
            A field that is not one cell's impulse response on a ``time`` axis,
            such as a transfer function.
        """
        return plotter('plot_impulse_response')(
            self, ax=ax, title=title, figsize=figsize, **kwargs)

    # ── time-domain only (requires 'time' coord) ──────────────────────

    def extract_tone(
        self,
        frequency: float,
        *,
        window: str = 'hann',
    ) -> "Field":
        """Extract the steady complex pressure at one frequency from a time-domain Field.

        The phasor ``A`` of ``p(t) = Re{A·exp(+2πift)}``, fitted at ``frequency``
        itself, not the nearest bin, on absolute time. Array form:
        :func:`~uacpy.acoustic_signal.tone_phasor`.

        Parameters
        ----------
        frequency : float
            The tone's frequency (Hz).
        window : str, optional
            Taper over the record. Default is ``'hann'``.

        Returns
        -------
        Field
            Complex, without ``time``, ``frequency`` pinned and listed: a
            ``(depth, range)`` map of a grid, a 0-d phasor of one trace.

        Raises
        ------
        ConfigurationError
            No ``time`` axis, or an impulse response, a transient:
            ``trace.to_transfer_function().at(frequency=f)`` is its ``H(f)``.

        Warns
        -----
        NumericsWarning
            At exactly 0 Hz or Nyquist, where only the in-phase part is returned.
        """
        if 'time' not in self.coords:
            raise ConfigurationError(
                "Field.extract_tone: needs a 'time' axis; got "
                f"{list(self.coords)}."
            )
        if self.kind == 'impulse_response':
            # The estimator recovers a tone that fills the record. An impulse
            # response is a transient: 2·Σh·e^{-2πift}/Σw is 2·Δf·H(f) under
            # a rectangular window and a record-dependent fraction of it under
            # any other, so its answer would not be H.
            raise ConfigurationError(
                "Field.extract_tone: this trace is a band-limited impulse "
                "response, a transient, and the tone estimator measures a "
                "tone that fills the record — on a transient it returns "
                "2·Δf·H(f) (window='boxcar') or a record-dependent "
                "fraction of it, not H(f).",
                remediation="Take H at that frequency from the transform: "
                            "trace.to_transfer_function().at(frequency=f).")
        time_axis = list(self.coords).index('time')
        # The estimator is tone_phasor's; what this method adds is the
        # coord check above and the Field re-wrap below.
        # Evaluate the transform AT the requested frequency rather than
        # sampling the nearest rfft bin, exactly as `waveform_spectrum_at`
        # does and for the same reason: `2*X[k]/sum(win)` recovers the phasor
        # only when the tone sits on a bin, and off-bin `X[k]` is a leakage
        # sample of the window transform — neither the phasor at `frequency`
        # nor the one at `freqs[k]`. A model-produced trace picks its own `nt`
        # and `fs`, so the source frequency is essentially never on a bin:
        # half a bin off, the nearest bin reads 0.84890 for a unit tone
        # (-1.423 dB) with its phase 89.98 deg out. On a bin the sum below
        # reproduces the rfft bin it replaces to ~1.5e-15 — the two differ
        # only in summation order.
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.spectrum_at import _tone_phasor
        amp = _tone_phasor(
            self.data, np.asarray(self.coords['time'], dtype=float),
            frequency, window=window, axis=time_axis,
            who='Field.extract_tone')
        # On a reduced axis each range's samples sit |r|/c later in absolute
        # time than their labels: the phasor on the absolute clock is the
        # one on the labels rotated by exp(-2 pi i f |r|/c).
        offsets = _reduced_time_offsets(self, 'Field.extract_tone')
        if offsets is not None:
            amp = amp * np.exp(-2j * np.pi * float(frequency) * offsets)
        # The recovered tone is the identity of the returned Field, not the
        # time-domain parent's frequency list.
        coords = {k: v for k, v in self.coords.items() if k != 'time'}
        pinned = {**self.pinned, 'frequency': float(frequency)}
        return self.replace(
            data=amp, coords=coords, pinned=pinned, reduction_speed=None,
            **_one_frequency_holds_no_band(pinned),
            **_narrowed_identity({}, ['frequency'], coords=coords,
                                 pinned=pinned))


def _superposed_record(record) -> Optional[Dict[str, Any]]:
    """``record`` (a :attr:`Field.superposed_sources` mapping) as the
    plain dict the Field holds — ``depths`` (m) and ``weights`` as lists,
    ``coherent`` when stated — or ``None``. Refuses a record without one
    weight per depth."""
    if record is None:
        return None
    if (not isinstance(record, dict) or 'depths' not in record
            or 'weights' not in record):
        raise ConfigurationError(
            f"Field: superposed_sources={record!r} is not a record of the "
            f"sources a sum added.",
            remediation="Pass {'depths': [...], 'weights': [...], "
                        "'coherent': bool}, as Field.superpose writes it.")
    depths = [float(z) for z in np.ravel(record['depths'])]
    weights = np.ravel(record['weights']).tolist()
    if len(depths) != len(weights):
        raise ConfigurationError(
            f"Field: superposed_sources holds {len(depths)} depth(s) and "
            f"{len(weights)} weight(s); a sum records one weight per "
            f"source depth.")
    out = {'depths': depths, 'weights': weights}
    if record.get('coherent') is not None:
        out['coherent'] = bool(record['coherent'])
    return out


def _removed_delay_record(record) -> Optional[Dict[str, Optional[float]]]:
    """``record`` (a :attr:`Field.removed_delay` mapping) as the plain dict
    the Field holds — ``delay`` a finite delay (s), ``sound_speed`` a
    positive finite speed (m/s) or ``None`` — or ``None``."""
    if record is None:
        return None
    if not isinstance(record, dict) or set(record) != {'delay',
                                                       'sound_speed'}:
        raise ConfigurationError(
            f"Field: removed_delay={record!r} is not a record of a removed "
            f"delay.",
            remediation="Pass {'delay': float, 'sound_speed': float or "
                        "None}, as Field.remove_delay writes it.")
    delay = float(record['delay'])
    speed = (None if record['sound_speed'] is None
             else float(record['sound_speed']))
    if not np.isfinite(delay) or (speed is not None and not (
            np.isfinite(speed) and speed > 0.0)):
        raise ConfigurationError(
            f"Field: removed_delay={record!r} needs a finite 'delay' and a "
            f"'sound_speed' that is None or a positive finite speed (m/s).")
    return {'delay': delay, 'sound_speed': speed}


def _one_frequency_holds_no_band(selected) -> Dict[str, Any]:
    """The :meth:`Field.replace` change of a field that keeps one frequency
    of those ``selected`` names (a sample off its axis, a tone extracted at
    it): ``band`` cleared, since the pinned frequency is that frequency
    and not the centroid of a band, which is what :attr:`Field.band`
    captions it as."""
    return {'band': None} if 'frequency' in selected else {}


def _reduced_time_offsets(field: "Field", who: str) -> Optional[np.ndarray]:
    """``|r|/reduction_speed`` (s) of every cell of ``field``, shaped to
    broadcast over its axes with ``time`` taken out — where each range's
    reduced time 0 lies on the absolute clock (Jensen et al., *Computational
    Ocean Acoustics*, sect. 8.2.1.3, eq. 8.15) — or ``None`` on an absolute
    time axis. A reduced Field with no range, on an axis or pinned, has no
    absolute clock, and is refused."""
    speed = field.reduction_speed
    if speed is None:
        return None
    axes = [name for name in field.coords if name != 'time']
    if 'range' in field.coords:
        offsets = np.abs(np.asarray(field.coords['range'], dtype=float)) / speed
        shape = [1] * len(axes)
        shape[axes.index('range')] = offsets.size
        return offsets.reshape(shape)
    if 'range' in field.pinned:
        return np.asarray(abs(float(field.pinned['range'])) / speed)
    raise ConfigurationError(
        f"{who}: this Field's time axis is the reduced time t − |r|/"
        f"{speed:g} m/s, but it holds no range, on an axis or pinned, to "
        f"put it back on the absolute clock.",
        remediation="Keep the range with the reduced Field (select with "
                    ".at(range=…) rather than dropping the axis), or "
                    "synthesise on an absolute axis (t_start=None or a "
                    "number).")


def _narrowed_identity(id_kwargs: Dict[str, Any], axes, *,
                       coords: Dict[str, np.ndarray],
                       pinned: Dict[str, float]) -> Dict[str, Any]:
    """``id_kwargs`` with the identity of each changed ``axes`` entry that
    carries one (``frequency`` -> ``frequencies``, ``source_depth`` ->
    ``source_depths``) set to what the field now holds: the axis's labels
    when it is still in ``coords``, else ``[pinned value]``.

    The identity lists are what the field HOLDS, not what the run that
    produced it swept: left alone, a field windowed to 1400-1600 Hz answers
    ``f0 = 1000``, and a map pinned at a 500 Hz centroid reprs as the band's
    first sample — legal values, and the wrong ones, with nothing to flag
    them.

    The ``source_weights`` of a multi-depth run follow the ``source_depth``
    axis (:func:`_weights_held`), so :meth:`Field.superpose` reads one
    weight per depth the field holds."""
    for axis in axes:
        key = _AXIS_IDENTITY_ATTR.get(axis)
        if key is None:
            continue
        if axis in coords:
            held = np.asarray(coords[axis], dtype=float)
        else:
            held = np.array([pinned[axis]], dtype=float)
        if (axis == 'source_depth'
                and id_kwargs.get('source_weights') is not None):
            id_kwargs['source_weights'] = _weights_held(
                id_kwargs['source_weights'], id_kwargs.get(key), held,
                keeps_axis=axis in coords)
        id_kwargs[key] = held
    return id_kwargs


def _weights_held(weights, depths, held, *, keeps_axis: bool):
    """The ``weights`` (one per source depth of ``depths``) of the source
    depths ``held`` that a selection keeps: the weight of each held depth
    when the selection keeps the ``source_depth`` axis and every held depth
    is one of ``depths``; ``None`` when it pins the axis (one plane is one
    source's field, which carries no weight stamp — a one-depth run applies
    its weight in the run) or holds a depth no weight was given for (an
    :meth:`Field.eval` between source depths). Weights that do not match
    ``depths`` one for one are returned as they are, for
    :meth:`Field.superpose` to refuse."""
    weights = np.asarray(weights)
    if not keeps_axis:
        return None
    if depths is None:
        return weights
    depths = np.atleast_1d(np.asarray(depths, dtype=float))
    if depths.size != weights.size:
        return weights
    index = _nearest_labels(depths, held)
    if (index.size == 0 or np.any(index < 0)
            or np.any(np.abs(depths[index] - held)
                      > axis_match_tolerance(depths, held))):
        return None
    return weights[index].copy()


def _nearest_labels(target: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index into ``target`` of the label nearest each of ``values`` (``-1``
    for every value when ``target`` is empty), by a sorted search rather
    than a ``values × target`` distance table."""
    if target.size == 0:
        return np.full(values.size, -1, dtype=int)
    order = np.argsort(target, kind='stable')
    ordered = target[order]
    above = np.clip(np.searchsorted(ordered, values), 0, ordered.size - 1)
    below = np.clip(above - 1, 0, ordered.size - 1)
    pick = np.where(np.abs(ordered[below] - values)
                    <= np.abs(ordered[above] - values), below, above)
    return order[pick].astype(int)


def _waveform_centroid(band: np.ndarray, source_waveform,
                       sample_rate: float) -> float:
    """The :func:`~uacpy.acoustic_signal.spectral_centroid` of ``band``
    under the waveform's own energy spectrum ``|S(f)|²`` evaluated on it."""
    # Deferred: acoustic_signal pulls scipy, and uacpy's public surface is
    # imported without it (test_lazy_imports).
    from uacpy.acoustic_signal.spectral import spectral_centroid
    from uacpy.acoustic_signal.spectrum_at import waveform_spectrum_at
    weights = np.abs(waveform_spectrum_at(source_waveform, sample_rate,
                                          band)) ** 2
    return spectral_centroid(band, weights)


def _received_energy_per_bin(field, band, source_waveform,
                             sample_rate: float) -> np.ndarray:
    """The energy the waveform delivers through ``field``'s H(f) in each
    bin of ``band``, ``|S(f)|²`` times ``|H(f)|²`` averaged over the cells
    (no-data cells left out)."""
    # Deferred: acoustic_signal pulls scipy, and uacpy's public surface is
    # imported without it (test_lazy_imports).
    from uacpy.acoustic_signal.spectrum_at import waveform_spectrum_at
    source = np.abs(waveform_spectrum_at(source_waveform, sample_rate,
                                         band)) ** 2
    power = _live_cell_power(field)
    if power is None:
        return np.zeros(band.size)
    return source * power


def _live_cell_power(field):
    """``|H(f)|²`` averaged over the cells of ``field`` finite at every
    frequency, one value per bin of its frequency axis; ``None`` when no
    cell is."""
    power = np.moveaxis(np.abs(np.asarray(field.data)) ** 2,
                        field.axes.index('frequency'), -1)
    power = power.reshape(-1, power.shape[-1])
    live = np.all(np.isfinite(power), axis=-1)
    if not np.any(live):
        return None
    return np.mean(power[live], axis=0)


def _level_of_finite_cells(level, pressure, axis: int = -1):
    """``level(cells, -1)`` of the cells of ``pressure`` (time along
    ``axis``) whose traces are finite throughout, ``NaN`` at the rest: a
    cell no model output reached is no data on the map, where the plain
    level functions refuse a record holding NaN or inf. A cell whose trace
    is exactly zero throughout reads ``-inf``, the level the level
    functions give a silent record for every ``ref``."""
    traces = np.moveaxis(np.asarray(pressure), axis, -1)
    finite = np.all(np.isfinite(traces), axis=-1)
    values = np.full(finite.shape, np.nan)
    if np.any(finite):
        values[finite] = level(traces[finite], -1)
    return values[()] if values.ndim == 0 else values


def _require_reference_pressure(reference, who: str) -> None:
    """Refuse a reference pressure that is not a positive finite number."""
    if not np.isfinite(reference) or reference <= 0.0:
        raise ConfigurationError(
            f"{who}: reference must be a positive pressure in Pa; got "
            f"{reference!r}.")


def _received_level_quantity(kind: str, reference: float) -> Dict[str, Any]:
    """The :meth:`Field.replace` changes of a level read off a received
    pressure (``sound_exposure``, ``peak_pressure``): the squared
    ``reference`` its dB values are relative to (Pa²·s for an exposure, Pa²
    for a peak), and no :attr:`Field.source_level_dB` — the level rides on
    the pressure's own amplitude, so the run's source level is not in it."""
    return {'reference': float(reference) ** 2,
            'reference_unit': 'Pa²·s' if kind == 'sound_exposure' else 'Pa²',
            'source_level_dB': None}


def _no_mode_bins_of(bins, listed, coords):
    """The no-mode ``bins`` (indices into the band ``listed``, Hz, the
    attrs' ``frequencies``) on the axes ``coords``: those whose frequency
    the ``frequency`` axis holds, at their index there; ``None`` when none
    is left, when there is no such axis, or when the attrs list no band and
    the axis is shorter than the bins reach (an array narrowed from a band
    it does not name). Indices outside ``listed`` are returned as they are,
    for the constructor to refuse."""
    if bins is None or 'frequency' not in coords:
        return None
    idx = [int(round(float(i))) for i in np.atleast_1d(bins)]
    axis = np.asarray(coords['frequency'], dtype=float)
    if listed is None:
        return (tuple(idx) if idx and min(idx) >= 0 and max(idx) < axis.size
                else None)
    listed = np.atleast_1d(np.asarray(listed, dtype=float))
    if not idx or max(idx) >= listed.size or min(idx) < 0:
        return bins
    found = np.flatnonzero(np.isin(axis, listed[idx]))
    return tuple(int(i) for i in found) or None


#: The axes that also stand in a result's identity, each with the identity
#: attribute that lists its values.
_AXIS_IDENTITY_ATTR = {
    'source_depth': 'source_depths',
    'frequency':    'frequencies',
}
