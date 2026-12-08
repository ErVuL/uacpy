"""Top-level ocean :class:`Environment` carrier.

The seafloor/boundary classes and the sound-speed-profile carrier live in
:mod:`uacpy.core.bottom` and :mod:`uacpy.core.ssp`; they are re-exported here,
so ``from uacpy.core.environment import BoundaryProperties`` (etc.) is a valid
import path for every carrier an :class:`Environment` holds.
"""

import copy as _copy
import datetime
import json
from dataclasses import KW_ONLY
from typing import (TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple,
                    Union)

import numpy as np

import warnings

from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ValidityWarning)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._plotting import plotter
from uacpy.core._validate import (
    DENSITY_UNITS_SUSPECT, checked_location, checked_transect,
    location_follows_transect,
    real_scalar_or_none, sanitize_title)
from uacpy.core._provenance import (
    coerce_data_sources, dedupe_provenance, dedupe_records)
from uacpy.core._carrier import (
    DeepCopyMixin, _under_construction, carrier, refuse_unknown_attribute)
from uacpy.core._export import CarrierExport, _to_json
from uacpy.core._repr import build, extent, qty
from uacpy.core.boundary import SedimentLayer, BoundaryProperties
from uacpy.core.bottom import SeabedColumn, Bottom
from uacpy.core.ssp import SoundSpeedProfile
from uacpy.core.bathymetry import Bathymetry
from uacpy.core.altimetry import Altimetry
from uacpy.core.surface import Surface
from uacpy.core.absorption import (
    Absorption, AbsorptionCoefficient, FrancoisGarrison, _absorption_law,
)
from uacpy.core.constants import (
    DEFAULT_WATER_DENSITY, REFERENCE_SALINITY,
    REFERENCE_TEMPERATURE,
)
from uacpy.core.geo import parse_date


def _check_absorption(value):
    """The absorption an environment stores for ``value``: an
    :class:`Absorption` law as it is, a measured
    :class:`AbsorptionCoefficient` (``model=None``) as the checked copy the
    table rules give (:func:`~uacpy.core.absorption._absorption_law`),
    ``None`` as it is. A table a law computed is refused: the law is the one
    object, and the environment takes it."""
    if isinstance(value, AbsorptionCoefficient):
        if value.model is not None:
            raise ConfigurationError(
                f"Environment: absorption is the table a {value.model!r} law "
                f"computed (law.table(f)); a law is one object, and the "
                f"environment takes the law, not its samples.",
                remediation="Pass the law itself: Environment(absorption="
                            "<law>), e.g. Thorp() or FrancoisGarrison(...). "
                            "A measured alpha(f, z) is an "
                            "AbsorptionCoefficient with model=None.")
        return _absorption_law(value).measured
    if value is not None and not isinstance(value, Absorption):
        raise ConfigurationError(
            f"Environment: absorption must be an Absorption law "
            f"(Thorp / FrancoisGarrison / Biological / ConstantAbsorption) "
            f"or a measured AbsorptionCoefficient (model=None); got "
            f"{type(value).__name__}."
        )
    return value


def _warn_if_table_misses_water(absorption, depth: float) -> None:
    """Say so when a measured table's rows do not reach the whole water
    column ``0..depth``: the rows beyond them are held, not extrapolated."""
    if not isinstance(absorption, AbsorptionCoefficient):
        return
    gaps = _absorption_law(absorption)._water_past_rows(0.0, float(depth))
    if gaps:
        warnings.warn(
            f"Environment: the measured absorption table does not reach "
            f"the whole water column: {'; '.join(gaps)}, "
            f"held there rather than extrapolated.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


#: How far (°C, psu) a water's temperature or salinity stands from the
#: reference water before an absorption on the reference water is called
#: clearly wrong for it. uacpy guidance; measured at the reference water
#: (10 °C, 35 psu, 0 m), 2 °C moves the Francois-Garrison absorption at
#: 10 kHz by -5.6 % and 1 psu by +2.7 %.
_REFERENCE_WATER_GAP_C = 2.0
_REFERENCE_WATER_GAP_PSU = 1.0


def _warn_if_reference_water_replaces(old, new) -> None:
    """Say so when a :class:`FrancoisGarrison` on the reference water's
    temperature and salinity replaces the environment's own water — the
    Francois-Garrison law it held, a measured profile or row — and the two
    clearly differ. Silent when the environment held no water to compare:
    the only T/S an environment carries is a Francois-Garrison law's, so the
    check cannot see the water behind a plain sound-speed profile (fetched
    or not), nor a reference law given to the constructor."""
    if not (isinstance(new, FrancoisGarrison) and not new.is_profile
            and isinstance(old, FrancoisGarrison)):
        return
    if not (new.temperature == REFERENCE_TEMPERATURE
            and new.salinity == REFERENCE_SALINITY):
        return
    t_gap = float(np.max(np.abs(np.asarray(old._values('temperature'),
                                           dtype=float)
                                - REFERENCE_TEMPERATURE)))
    s_gap = float(np.max(np.abs(np.asarray(old._values('salinity'),
                                           dtype=float)
                                - REFERENCE_SALINITY)))
    if t_gap <= _REFERENCE_WATER_GAP_C and s_gap <= _REFERENCE_WATER_GAP_PSU:
        return
    own = ', '.join(old._repr_bits())
    warnings.warn(
        f"Environment: absorption {new!r} is the reference water "
        f"({REFERENCE_TEMPERATURE:g} °C, {REFERENCE_SALINITY:g} psu), "
        f"and it replaces this environment's own water ({own}), up to "
        f"{t_gap:.3g} °C and {s_gap:.3g} psu away. Francois-Garrison follows "
        f"the temperature and salinity, so the run absorbs as in water this "
        f"environment does not hold. Keep the law it had, or build one from "
        f"the column: Environment(absorption=FrancoisGarrison."
        f"from_temperature_salinity(z, T, S)).",
        ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _coerce_water_density(value) -> float:
    """The water density as a float in g/cm³ (``None`` is the package
    default): any positive, finite value; one above
    ``DENSITY_UNITS_SUSPECT`` reads as kg/m³ and is refused, as every
    other density input of the package refuses it."""
    if value is None:
        value = DEFAULT_WATER_DENSITY
    rho_w = real_scalar_or_none(value)
    if rho_w is None:
        raise ConfigurationError(
            f"Environment: water_density must be a number in g/cm³; "
            f"got {value!r}.")
    if not (np.isfinite(rho_w) and rho_w > 0.0):
        raise ConfigurationError(
            f"Environment: water_density must be positive and finite, in "
            f"g/cm³ (sea water is about 1.027); got {rho_w!r}.")
    if rho_w > DENSITY_UNITS_SUSPECT:
        raise ConfigurationError(
            f"Environment: water_density is in g/cm³ (sea water is about "
            f"1.027); {rho_w:g} reads as kg/m³.",
            remediation=f"Pass water_density={rho_w / 1000.0:g}.")
    return rho_w


def _owned(coerced, given):
    """``coerced``, deep-copied when it is the caller's ``given`` object
    itself: an environment shares no carrier with its caller, so a later
    edit of the caller's object leaves the environment as it was built."""
    return _copy.deepcopy(coerced) if coerced is given else coerced


#: m/s per m: the depth term of Mackenzie's (1981) sound-speed equation
#: (:func:`~uacpy.core.acoustics.seawater.sound_speed_mackenzie`), how fast
#: water below a cast speeds up from pressure alone.
_PRESSURE_SPEED_GRADIENT = 1.630e-2

#: m/s. A threshold choice: a profile held constant below its deepest sample
#: is announced when the pressure term alone would raise the speed by more
#: than this over the held span (306.7 m). Water shallower than that, and
#: the few metres a cast routinely stops above the bed, stay silent; the
#: deep-water holds that drop tens of m/s are announced.
_SSP_HOLD_WARN_SPEED = 5.0


def _spanning(ssp, depth):
    """``ssp`` extended down to ``depth`` when it ends above it. Extend only,
    never truncate: the profile has to span the water column, but one that
    already reaches past the seabed is kept whole (each writer calls
    ``extend_to`` again with its own deep-end depth).

    The extension holds the deepest speed constant. A ``FallbackWarning``
    names the hold when the pressure term alone would raise the speed by
    more than :data:`_SSP_HOLD_WARN_SPEED` over it (an isovelocity profile
    is constant by definition and stays silent)."""
    last = float(ssp.depths[-1])
    if not depth > last:
        return ssp
    gap = float(depth) - last
    missed = _PRESSURE_SPEED_GRADIENT * gap
    if ssp.kind != 'isovelocity' and missed > _SSP_HOLD_WARN_SPEED:
        warnings.warn(
            f"Environment: the sound-speed profile ends at {last:g} m above "
            f"a {float(depth):g} m seafloor, so its deepest speed is held "
            f"constant over the bottom {gap:g} m. Below a cast the water "
            f"speeds up by about {_PRESSURE_SPEED_GRADIENT:g} m/s per m from "
            f"pressure alone (Mackenzie 1981), so the held water is about "
            f"{missed:.0f} m/s slow at the seafloor. Extend the profile "
            f"along its deep gradient (uacpy.data.extend_ssp_below_data, "
            f"which holds once the cast reaches the deep isothermal layer) "
            f"or build it from T/S down to the seafloor "
            f"(SoundSpeedProfile.from_temperature_salinity).",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return ssp.extend_to(depth)


def _coerce_metadata(value) -> Dict[str, Any]:
    """The environment's own copy of the user's ``metadata`` (``None`` is
    empty). A key naming a setting of the environment is refused: it would
    be a second value of that setting, which nothing reads. Run on
    construction, on assignment, and on saving, which also catches a key
    added in place (``env.metadata['date'] = ...``)."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigurationError(
            f"Environment: metadata must be a dict, got "
            f"{type(value).__name__}.",
            remediation="Pass metadata={'global_attrs': {'title': ...}} or "
                        "any entries of your own.")
    # data_sources is read-only: extra_data_sources is the setting it reads.
    keyword = {name: name for name in Environment.__dataclass_fields__
               if name != 'metadata'}
    keyword['data_sources'] = 'extra_data_sources'
    carried = sorted(set(value) & set(keyword))
    if carried:
        raise ConfigurationError(
            f"Environment: metadata carries {carried}, which are settings "
            f"of the environment, not metadata.",
            remediation="Set each as the environment's own setting ("
                        + ", ".join(f"{keyword[name]}=..." for name in carried)
                        + ", a constructor keyword or an assignment) and "
                        "leave it out of metadata.",
            code='metadata.restates_field', parameter='metadata')
    return _copy.deepcopy(dict(value))


def _record_holds(value) -> bool:
    """Whether a JSON record holds the encoded ``value`` as it is: JSON
    takes it, and it holds no numpy date or duration scalar, which
    :func:`~uacpy.core._export._to_json` writes as its bare number (an
    array keeps its dtype)."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return False
    if isinstance(value, dict):
        return all(_record_holds(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_record_holds(v) for v in value)
    try:
        json.dumps(_to_json(value))
    except (TypeError, ValueError):
        return False
    return True


#: Each field an assignment checks alone: the value as the constructor
#: stores it. ``bathymetry``, ``ssp``, ``transect`` and ``location`` move
#: with another field and are handled in :meth:`Environment._assignment`.
_FIELD_COERCION = {
    'absorption': lambda v: _owned(_check_absorption(v), v),
    'water_density': _coerce_water_density,
    'name': sanitize_title,
    'date': lambda v: (None if v is None
                       else parse_date(v, label="Environment: date")),
    'extra_data_sources': lambda v: coerce_data_sources(
        v, "Environment extra_data_sources"),
    'metadata': _coerce_metadata,
    'altimetry': lambda v: _owned(Altimetry.coerce(v), v),
    'surface': lambda v: _owned(Surface.coerce(v), v),
    'bottom': lambda v: _owned(Bottom.coerce(v), v),
}


#: The unset value of a field whose default ``__post_init__`` resolves (the
#: isovelocity profile, the default seabed and surface, the package water
#: density). Typed ``Any`` so each field annotation states what the attribute
#: holds once the environment is built.
_RESOLVED_DEFAULT: Any = None


# eq=False: an environment compares by identity (a field-wise __eq__ over
# carriers holding ndarrays raises); repr=False keeps the one-line summary.
# The constructor keeps the input types the Parameters section documents; the
# field annotations state what each attribute holds once built.
@carrier(eq=False, repr=False, init_annotations=dict(
    bathymetry=Union[float, List[Tuple[float, float]], np.ndarray,
                     Bathymetry],
    ssp=Optional[Union[
        float, int,
        List[Tuple[float, float]],
        np.ndarray,
        SoundSpeedProfile,
    ]],
    altimetry=Optional[Union[
        Altimetry, List[Tuple[float, float]], np.ndarray,
    ]],
    bottom=Optional[Union[
        Bottom, SeabedColumn, BoundaryProperties, float, str,
    ]],
    surface=Optional[Union[
        Surface, BoundaryProperties,
        List[Tuple[float, BoundaryProperties]],
    ]],
    date=Optional[Union[str, datetime.date, np.datetime64]],
    water_density=Optional[float],
    metadata=Optional[Mapping[str, Any]],
))
class Environment(DeepCopyMixin, CarrierExport):
    """Ocean environment: the water column and its boundaries, every engine's input.

    It holds its own copy of each carrier given. An assignment such as
    ``env.bathymetry = 500`` is checked and completed as the same constructor
    argument is; an attribute that is no setting is refused.

    Parameters
    ----------
    bathymetry : float, array_like or Bathymetry
        Seafloor: one depth in m (flat), ``[(range, depth), ...]`` in m, or a
        :class:`Bathymetry`; its deepest point is :attr:`depth`.
    ssp : float, array_like or SoundSpeedProfile, optional
        Sound speed: one speed in m/s, ``[(depth, speed), ...]`` pairs or a
        :class:`SoundSpeedProfile`; extended down to the deepest seafloor, its
        last speed held. Default is None: isovelocity at 1500 m/s.
    altimetry : Altimetry or array_like, optional
        Sea-surface height, ``[(range, height), ...]`` in m, positive up, or an
        :class:`Altimetry`. Default is None: a flat surface.
    bottom : Bottom, SeabedColumn, BoundaryProperties, float or str, optional
        Seabed: a half-space sound speed in m/s, a material preset name (elastic,
        as ``BoundaryProperties.from_preset`` builds it) or a seabed carrier.
        Default is None: a fluid half-space, 1600 m/s, 1.5 g/cm³, 0.5 dB/λ.
    surface : Surface, BoundaryProperties or list, optional
        Top boundary: one boundary, ``[(range, boundary), ...]`` nodes, or a
        :class:`Surface`. Default is None: vacuum (pressure release).
    absorption : Absorption or AbsorptionCoefficient, optional
        Volume absorption: a law, or a measured table (``model=None``) kept as
        a checked copy; a table a law computed is refused. Default is None.
    name : str, optional
        Identifier; control characters and single quotes are removed. Default is
        ``'unnamed'``.
    location : tuple of float, optional
        Site ``(lat, lon)``, WGS84 degrees, ``|lon| <= 360``, stored as given.
        Default is None: the transect's great-circle midpoint, if one is set.
    transect : tuple of tuple of float, optional
        Great-circle path ``((lat, lon), (lat, lon))``, start then end, WGS84
        degrees, stored as given. Default is None.
    date : str, datetime.date, datetime.datetime or numpy.datetime64, optional
        The time represented, stored as its UTC calendar date. Default is None.
    water_density : float, optional
        Sea-water density, g/cm³, positive; seabed densities stay absolute.
        Default is None: ``DEFAULT_WATER_DENSITY``, 1.027.
    extra_data_sources : tuple of DataProvenance, optional
        Provenance records that belong to no carrier. Default is ``()``.
    metadata : dict, optional
        Your own entries, copied; ``metadata['global_attrs']`` is the NetCDF
        file's global attributes. Default is None: empty.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.not_positive``, ``value.negative``, ``axis.not_increasing``,
        ``axis.step_too_small`` (the carriers' numbers); ``table.two_columns``
        (``bathymetry``, ``ssp`` or ``altimetry`` as two columns);
        ``transect.not_a_pair``, ``transect.antipodal_endpoints``;
        ``metadata.restates_field`` (a key naming a setting, such as
        ``'date'``). Without a code: an argument of another form, a z-up
        profile, an unknown preset, a ``water_density`` above 20 (kg/m³), a
        coordinate out of range, a date that does not parse.

    Warns
    -----
    FallbackWarning
        A profile (not isovelocity) held constant more than 306.7 m below its
        last sample; a measured absorption table short of the water column.
    ValidityWarning
        A speed under 10 m/s (km/s typed); the seabed's own checks; an
        assigned reference-water Francois-Garrison law replacing a law on water
        more than 2 °C or 1 psu away.

    See Also
    --------
    SoundSpeedProfile : The sound-speed carrier.
    uacpy.Bottom : The seabed carrier.
    uacpy.data.fetch_environment : An environment built from ocean databases.

    Examples
    --------
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0,
    ...     ssp=[(0.0, 1520.0), (100.0, 1500.0)],
    ...     bottom='sand')
    >>> print(env.depth, env.is_range_dependent, env.surface.acoustic_type)
    100.0 False vacuum
    """

    bathymetry: Bathymetry
    ssp: SoundSpeedProfile = _RESOLVED_DEFAULT
    altimetry: Optional[Altimetry] = None
    bottom: Bottom = _RESOLVED_DEFAULT
    surface: Surface = _RESOLVED_DEFAULT
    absorption: Optional[Union[Absorption, AbsorptionCoefficient]] = None
    _: KW_ONLY
    name: str = 'unnamed'
    location: Optional[Tuple[float, float]] = None
    transect: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    date: Optional[datetime.date] = None
    water_density: float = _RESOLVED_DEFAULT
    extra_data_sources: tuple = ()
    metadata: Dict[str, Any] = _RESOLVED_DEFAULT

    if TYPE_CHECKING:
        # The attributes hold what ``__post_init__`` builds (the field
        # annotations above); the constructor takes the wide input unions
        # the Parameters section documents. Never executed; the runtime
        # ``__init__`` is ``@carrier``'s, with the same parameters.
        def __init__(
            self,
            bathymetry: Union[float, List[Tuple[float, float]], np.ndarray,
                              Bathymetry],
            ssp: Optional[Union[
                float, int, List[Tuple[float, float]], np.ndarray,
                SoundSpeedProfile,
            ]] = None,
            altimetry: Optional[Union[
                Altimetry, List[Tuple[float, float]], np.ndarray,
            ]] = None,
            bottom: Optional[Union[
                Bottom, SeabedColumn, BoundaryProperties, float, str,
            ]] = None,
            surface: Optional[Union[
                Surface, BoundaryProperties,
                List[Tuple[float, BoundaryProperties]],
            ]] = None,
            absorption: Optional[Union[
                Absorption, AbsorptionCoefficient]] = None,
            *,
            name: str = 'unnamed',
            location: Optional[Tuple[float, float]] = None,
            transect: Optional[Tuple[Tuple[float, float],
                                     Tuple[float, float]]] = None,
            date: Optional[Union[str, datetime.date, np.datetime64]] = None,
            water_density: Optional[float] = None,
            extra_data_sources: tuple = (),
            metadata: Optional[Mapping[str, Any]] = None,
        ) -> None: ...

    def __post_init__(self):
        coerce = _FIELD_COERCION
        self.absorption = coerce['absorption'](self.absorption)
        self.water_density = coerce['water_density'](self.water_density)
        self.name = coerce['name'](self.name)

        # Optional geolocation (WGS84 decimal degrees) and the time the env
        # represents. ``transect`` is the ((lat, lon) start, (lat, lon) end)
        # great-circle path for a range-dependent env; ``location`` is the
        # representative site point — an explicit value if given, else the
        # transect midpoint. Stamped by ``uacpy.data.fetch_environment``;
        # ``None`` for a hand-built env. All survive ``env.copy()`` (deepcopy).
        self.transect = checked_transect(self.transect, 'Environment')
        self.location = checked_location(self.location, self.transect,
                                         'Environment')
        self.date = coerce['date'](self.date)
        self.extra_data_sources = coerce['extra_data_sources'](
            self.extra_data_sources)
        self.metadata = coerce['metadata'](self.metadata)

        # Bathymetry is a first-class carrier (seafloor depth vs range),
        # mirroring env.ssp; it validates in its own __post_init__.
        self.bathymetry = _owned(Bathymetry.coerce(self.bathymetry),
                                 self.bathymetry)
        max_bathy_depth = self.bathymetry.depth
        _warn_if_table_misses_water(self.absorption, max_bathy_depth)
        self.ssp = _owned(
            SoundSpeedProfile.coerce(self.ssp, depth_max=max_bathy_depth),
            self.ssp)

        # Altimetry is a first-class carrier (surface height vs range), the
        # top-surface analogue of env.bathymetry; ``None`` = flat z = 0.
        self.altimetry = coerce['altimetry'](self.altimetry)
        self.ssp = _spanning(self.ssp, max_bathy_depth)

        # Surface is a first-class carrier (top boundary vs range), the
        # top-properties analogue of env.bottom; a single BoundaryProperties
        # is coerced to a uniform one-node Surface.
        self.surface = coerce['surface'](self.surface)
        self.bottom = coerce['bottom'](self.bottom)

    # ── saving ─────────────────────────────────────────────────────────

    #: The carrier fields :meth:`to_netcdf` writes as one group each.
    _GROUPS = ('bathymetry', 'ssp', 'altimetry', 'bottom', 'surface',
               'absorption')

    def to_netcdf(self, path, *, global_attrs=None, **kwargs) -> None:
        """Save this environment to one NetCDF file, one group per carrier.

        :meth:`from_netcdf` reads it back. It needs xarray and the netCDF4 or
        h5netcdf engine; ``np.savez(path, **env.to_dict())`` is the other format.

        Parameters
        ----------
        path : str or Path
            Output file.
        global_attrs : dict, optional
            Global attributes, over ``metadata['global_attrs']``: text, numbers, or
            lists of numbers or of text. Default is None.
        **kwargs
            Keywords of xarray's ``Dataset.to_netcdf``.

        Raises
        ------
        ConfigurationError
            ``metadata.restates_field``: a setting added to ``metadata`` in place.
            Without a code: xarray missing; ``global_attrs`` not a dict, a name
            empty, ``uacpy_``-prefixed or an ACDD attribute uacpy writes, a value
            NetCDF cannot hold (a bool, a nested dict).

        Warns
        -----
        FallbackWarning
            A ``metadata`` entry the JSON record cannot hold (an object of your
            own, a numpy date or duration scalar), left out of the file.
        """
        from uacpy.core._export import (
            GLOBAL_ATTRS_KEY, acdd_attrs, checked_global_attrs, require_extra,
            write_netcdf_groups)
        who = 'Environment.to_netcdf'
        xarray = require_extra('xarray', who)
        user_attrs = {
            **checked_global_attrs(self.metadata.get(GLOBAL_ATTRS_KEY),
                                   f"{who} (metadata[{GLOBAL_ATTRS_KEY!r}])"),
            **checked_global_attrs(global_attrs, who)}
        rest = self._record()
        for name in self._GROUPS:
            rest.pop(name)
        # The user's global attributes are the root's attributes, which
        # from_netcdf reads back; the record keeps the other entries.
        rest['metadata'].pop(GLOBAL_ATTRS_KEY, None)
        groups = [name for name in self._GROUPS
                  if getattr(self, name) is not None]
        rest['__groups__'] = groups
        root = xarray.Dataset(
            attrs={self._FIELDS_ATTR: json.dumps(_to_json(rest))})
        write_netcdf_groups(
            [(None, root),
             *((name, getattr(self, name).to_xarray()) for name in groups)],
            path, global_attrs=acdd_attrs(self.location, self.transect,
                                          self.date),
            user_attrs=user_attrs, who=who, **kwargs)

    def _constructor_fields(self) -> Dict[str, Any]:
        # A setting added to metadata in place is refused as an assignment
        # is, before anything is saved that from_dict would refuse.
        fields = super()._constructor_fields()
        fields['metadata'] = _coerce_metadata(fields['metadata'])
        return fields

    def _record(self) -> Dict[str, Any]:
        """:meth:`to_dict` as the JSON ``uacpy_fields`` record holds it
        (:meth:`to_netcdf`, :meth:`to_xarray`): a ``metadata`` entry it
        cannot hold as it is (:func:`_record_holds`) is left out with a
        ``FallbackWarning`` naming it; ``np.savez(path, **env.to_dict())``
        keeps it."""
        record = self.to_dict()
        dropped = sorted(key for key, value in record['metadata'].items()
                         if not _record_holds(value))
        if dropped:
            for key in dropped:
                del record['metadata'][key]
            warnings.warn(
                f"Environment: metadata {dropped} cannot be held in the "
                f"JSON record of a NetCDF file or an xarray Dataset and is "
                f"left out of it; np.savez(path, **env.to_dict()) keeps it.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return record

    @classmethod
    def from_netcdf(cls, path, **kwargs) -> 'Environment':
        """The environment :meth:`to_netcdf` wrote, rebuilt through the constructor.

        The file's other global attributes (its own and any a catalogue added, not
        the ACDD ones uacpy writes) come back in ``metadata['global_attrs']``.

        Parameters
        ----------
        path : str or Path
            A file :meth:`to_netcdf` wrote.
        **kwargs
            Keywords of ``xarray.open_dataset``.

        Returns
        -------
        Environment
            The rebuilt environment.

        Raises
        ------
        ConfigurationError
            Without a code: the file holds something else (a result, another
            carrier), named with the call that reads it; xarray missing.
        """
        from uacpy.core._export import (GLOBAL_ATTRS_KEY, CarrierExport,
                                        _from_json, netcdf_holding,
                                        require_extra, _resolve_class,
                                        take_global_attrs)
        xarray = require_extra('xarray', 'Environment.from_netcdf')
        with xarray.open_dataset(path, **kwargs) as root:
            saved = root.attrs.get(cls._FIELDS_ATTR)
            fields = None if saved is None else _from_json(json.loads(saved))
            if not (isinstance(fields, dict) and '__groups__' in fields):
                what, reader = netcdf_holding(root)
                raise ConfigurationError(
                    f"Environment.from_netcdf: {str(path)!r} holds {what}, "
                    f"not an Environment.",
                    remediation=f"Read it with {reader}.")
            # The root holds no record but uacpy_fields: every attribute
            # other than uacpy's own is the user's or a catalogue's.
            file_attrs = take_global_attrs(dict(root.attrs),
                                           record_at_root=False)
        if file_attrs:
            fields['metadata'] = {**fields.get('metadata', {}),
                                  GLOBAL_ATTRS_KEY: file_attrs}
        for name in fields.pop('__groups__'):
            with xarray.open_dataset(path, group=name, **kwargs) as group:
                group = group.load()
            saved = json.loads(group.attrs[cls._FIELDS_ATTR])
            klass = _resolve_class(saved['__class__'], CarrierExport)
            fields[name] = klass.from_xarray(group)
        return cls.from_dict(fields)

    def __setattr__(self, name, value):
        # A store while the constructor runs is construction. After it, a
        # field store is an assignment: checked and completed as the
        # constructor checks and completes that argument, with the fields it
        # moves with, all computed before any is stored, so a refused value
        # leaves the environment as it was. Only the assigned value is
        # copied; the other carriers are the environment's own already. A
        # name that is not a setting is refused: nothing would read it.
        if id(self) not in _under_construction():
            if name in self.__dataclass_fields__:
                for field, new in self._assignment(name, value).items():
                    object.__setattr__(self, field, new)
                return
            refuse_unknown_attribute(self, name)
        object.__setattr__(self, name, value)

    def _assignment(self, name, value) -> dict:
        """The fields assigning ``value`` to ``name`` stores: the value as the
        constructor stores it, plus the fields it moves with — the profile
        extended to span a deeper seafloor, and a ``location`` derived from
        the transect (its great-circle midpoint, or unset) derived again from
        a reassigned one; an explicit location stays."""
        if name == 'bathymetry':
            bathymetry = _owned(Bathymetry.coerce(value), value)
            _warn_if_table_misses_water(self.absorption, bathymetry.depth)
            return {'bathymetry': bathymetry,
                    'ssp': _spanning(self.ssp, bathymetry.depth)}
        if name == 'ssp':
            depth = self.bathymetry.depth
            ssp = _owned(SoundSpeedProfile.coerce(value, depth_max=depth),
                         value)
            return {'ssp': _spanning(ssp, depth)}
        if name == 'transect':
            transect = checked_transect(value, 'Environment')
            fields = {'transect': transect}
            if location_follows_transect(self.location, self.transect):
                fields['location'] = checked_location(None, transect,
                                                      'Environment')
            return fields
        if name == 'location':
            return {'location': checked_location(value, self.transect,
                                                 'Environment')}
        if name == 'absorption':
            absorption = _FIELD_COERCION[name](value)
            _warn_if_table_misses_water(absorption, self.bathymetry.depth)
            _warn_if_reference_water_replaces(self.absorption, absorption)
            return {name: absorption}
        return {name: _FIELD_COERCION[name](value)}

    @property
    def data_sources(self) -> tuple:
        """Provenance of this environment, read from its carriers on each access.

        The records of bathymetry, ssp, bottom, surface and absorption, then
        ``extra_data_sources``, then the altimetry's, exact repeats removed; a
        transect keeps one record per column, each with its ``range``.
        """
        return dedupe_records(
            dedupe_provenance((self.bathymetry, self.ssp, self.bottom,
                               self.surface, self.absorption))
            + self.extra_data_sources
            + dedupe_provenance((self.altimetry,)))

    #: The plotter :func:`uacpy.plot.plot_carrier` draws this environment with.
    _plotter = 'plot_environment'

    def plot(self, ax=None, **kwargs):
        """Draw the water column and the seafloor cross-section.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw into. Default is None: a new figure.
        **kwargs
            Keywords of :func:`~uacpy.plot.plot_environment`, such as ``source=``
            and ``receiver=`` markers.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure drawn in.
        ax : matplotlib.axes.Axes
            The axes drawn on.
        """
        return plotter('plot_carrier')(self, ax=ax, **kwargs)

    @property
    def depth(self) -> float:
        """Deepest seafloor depth, m, from the bathymetry.
        """
        return self.bathymetry.depth

    @property
    def range_max(self) -> float:
        """Farthest range, m, any carrier holds; 0.0 when none has a range axis.

        Over the bathymetry, ssp, bottom, surface and altimetry, a one-node axis
        included; on a fetched transect, its great-circle length.
        """
        # Any carrier with a ranged axis contributes, including a single-node
        # one (ranges=[r] is a coordinate at range r even though
        # ``is_range_dependent`` — a >1-node test — is False for it).
        extent = self.bathymetry.range_max
        if self.ssp.ranges is not None:
            extent = max(extent, float(self.ssp.ranges[-1]))
        if self.bottom.ranges is not None:
            extent = max(extent, float(self.bottom.ranges[-1]))
        extent = max(extent, self.surface.range_max)
        if self.altimetry is not None:
            extent = max(extent, self.altimetry.range_max)
        return extent

    @property
    def is_range_dependent(self) -> bool:
        """Whether the seafloor varies with range or a carrier has several nodes.

        The bathymetry counts when its depths differ; the ssp, bottom and surface
        when they hold more than one range node, equal or not. The altimetry does
        not count.
        """
        return (
            self.bathymetry.varies_with_range
            or self.ssp.is_range_dependent
            or self.bottom.is_range_dependent
            or self.surface.is_range_dependent
        )

    def without_shear(self) -> 'Environment':
        """A copy of this environment with every shear speed and attenuation 0.

        Every seabed layer and half-space and every surface node loses its shear
        (an elastic ice cover becomes a fluid); this environment is not changed.

        Returns
        -------
        Environment
            The fluid copy, compressional speeds, densities and attenuations kept.
        """
        env = self.copy()
        media = [*(layer for column in env.bottom.columns
                   for layer in column.layers),
                 *(column.halfspace for column in env.bottom.columns),
                 *env.surface.nodes]
        for medium in media:
            # A medium without shear is left as it is: a parameter-free
            # boundary (rigid, vacuum) refuses a shear_speed it is given,
            # zero included.
            if medium.shear_speed or medium.shear_attenuation:
                medium.shear_speed = 0.0
                medium.shear_attenuation = 0.0
        return env

    def __repr__(self) -> str:
        surface = self.surface
        bits = [None if self.name == 'unnamed' else repr(self.name),
                f"depth={extent(self.bathymetry.depths, 'm')}",
                'range-dependent' if self.is_range_dependent else None,
                f"c={extent(self.ssp.sound_speed, 'm/s')}",
                f"seabed {self.bottom._short()}"]
        if surface.is_range_dependent:
            bits.append(f"surface {len(surface.nodes)} nodes")
        elif surface.nodes[0].acoustic_type != 'vacuum':
            bits.append(f"surface {surface.nodes[0]._short()}")
        if self.altimetry is not None:
            bits.append(f"altimetry={extent(self.altimetry.heights, 'm')}")
        law = _absorption_law(self.absorption)
        bits.append('no absorption' if law is None
                    else f"absorption={law._short()}")
        bits.append(f"ρw={qty(self.water_density, 'g/cm³')}")
        if self.transect is not None:
            (la0, lo0), (la1, lo1) = self.transect
            bits.append(f"transect ({la0:.3f}, {lo0:.3f})→({la1:.3f}, {lo1:.3f})")
        elif self.location is not None:
            bits.append(f"at ({self.location[0]:.3f}, {self.location[1]:.3f})")
        if self.date is not None:
            bits.append(f"date={self.date.isoformat()}")
        return build('Environment', bits)


__all__ = [
    'Environment',
    'SedimentLayer', 'BoundaryProperties', 'SeabedColumn', 'Bottom',
    'SoundSpeedProfile', 'Bathymetry', 'Altimetry', 'Surface',
]
