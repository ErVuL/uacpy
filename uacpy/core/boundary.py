"""Boundary-node carriers: the types a boundary can be (:class:`BoundaryType`),
one boundary's properties (:class:`BoundaryProperties`), one sediment layer
(:class:`SedimentLayer`), the rules a write delegated to a boundary node
obeys, and the reductions that fold many nodes into one.

The seabed (:mod:`uacpy.core.bottom`) and the sea surface
(:mod:`uacpy.core.surface`) both hold their nodes as ``BoundaryProperties``,
so both read this module. Re-exported from :mod:`uacpy.core.environment` for
stable import paths.
"""

import warnings
import copy as _copy
from dataclasses import KW_ONLY
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np

from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ValidityWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.sediment import DEFAULT_GRAIN_SIZE_MODEL
from uacpy.core._validate import (
    DENSITY_UNITS_SUSPECT, MAX_SHEAR_TO_SOUND_SPEED,
    warn_attenuation_past_at_ceiling,
    require_positive, require_non_negative, require_finite,
    require_real_scalar, warn_attenuation_beyond_seabeds,
    warn_speed_typed_in_km_per_s,
)
from uacpy.core._provenance import coerce_data_sources
from uacpy.core._repr import build, qty
from uacpy.core._carrier import (
    DeepCopyMixin, RevalidateOnAssignMixin, carrier,
)
from uacpy.core._export import CarrierExport

__all__ = [
    'BoundaryType', 'SedimentLayer', 'BoundaryProperties',
]


class BoundaryType(Enum):
    """The kinds of acoustic boundary.

    ``VACUUM`` (pressure release), ``RIGID``, ``HALF_SPACE`` (fluid or elastic),
    ``FILE`` and ``PRECALC`` (a reflection table). A grain size is converted to a
    half-space at construction.

    Parameters
    ----------
    *values : str
        A member's value, in lower case, such as ``'rigid'``.

    See Also
    --------
    BoundaryProperties : A boundary's type and properties.

    Examples
    --------
    >>> import uacpy
    >>> uacpy.BoundaryType.from_string('Half-Space')
    <BoundaryType.HALF_SPACE: 'half-space'>
    """
    VACUUM = 'vacuum'           # pressure-release (free surface)
    RIGID = 'rigid'
    HALF_SPACE = 'half-space'   # acousto-elastic half-space
    FILE = 'file'               # reflection coefficients from file
    PRECALC = 'precalc'         # pre-calculated reflection data
    # NB: there is no grain-size type — a grain size is converted to an explicit
    # half-space at construction (BoundaryProperties.from_grain_size).

    @classmethod
    def from_string(cls, value: str) -> 'BoundaryType':
        """The member a value names, in any letter case.

        Parameters
        ----------
        value : str or BoundaryType
            A member's value (``'vacuum'``, ``'rigid'``, ``'half-space'``,
            ``'file'``, ``'precalc'``) or a member; no other spelling.

        Returns
        -------
        BoundaryType
            The member.

        Raises
        ------
        ConfigurationError
            Not a string or a member; any other spelling, such as ``'halfspace'``.
        """
        if isinstance(value, BoundaryType):
            return value
        if not isinstance(value, str):
            raise ConfigurationError(
                f"invalid boundary type: expected a string or BoundaryType; "
                f"got {type(value).__name__}: {value!r}.",
                remediation=f"Use one of {[bt.value for bt in cls]}.")
        try:
            return cls(value.lower())
        except ValueError:
            raise ConfigurationError(
                f"invalid boundary type: {value!r}.",
                remediation=f"Use one of {[bt.value for bt in cls]}.")

    @property
    def is_geoacoustic(self) -> bool:
        """Whether a boundary of this type carries seabed geoacoustics.

        Only a half-space does; on the others the speeds, density and attenuation
        of a :class:`~uacpy.BoundaryProperties` are placeholders.
        """
        return self is BoundaryType.HALF_SPACE

    @property
    def is_parameter_free(self) -> bool:
        """Whether this type takes no parameter: ``'vacuum'`` and ``'rigid'``.

        Only the interface ``roughness`` means anything on it.
        """
        return self in (BoundaryType.VACUUM, BoundaryType.RIGID)


def _validate_acoustic_type(value, label: str) -> None:
    """Reject unrecognized ``acoustic_type`` strings up front, so a typo
    like ``'halfspace'`` (vs. ``'half-space'``) fails at construction
    instead of producing a wrong Acoustics-Toolbox bottom-type code
    deep inside a writer.
    """
    try:
        BoundaryType.from_string(value)
    # ConfigurationError alone: ``BoundaryType.from_string`` type-checks its
    # argument before touching it, so a non-string raises no AttributeError off
    # ``.lower()``, and the one internal KeyError from its enum-name lookup is
    # caught and re-raised there as a ConfigurationError too. A broader clause
    # here would swallow an unrelated failure inside the enum and report it as
    # a bad ``acoustic_type``.
    except ConfigurationError as exc:
        valid = sorted({bt.value for bt in BoundaryType})
        raise ConfigurationError(
            f"{label}: acoustic_type={value!r} is not recognized. "
            f"Valid values (any letter case): {valid}."
        ) from exc


# Half-space fields a ``SeabedColumn`` / ``Bottom`` / ``Surface`` write
# follows through to the stored boundaries: one set for the three carriers,
# which all hold their nodes in ``BoundaryProperties``, so their field lists
# cannot differ.
_HALFSPACE_DELEGATED = frozenset({
    'acoustic_type', 'density', 'sound_speed', 'attenuation', 'roughness',
    'shear_speed', 'shear_attenuation', 'grain_size_phi', 'reflection_file',
})


def _delegate_write(owner: str, nodes, name, value, *, layered=False,
                    noun='columns', hint='.columns[i].halfspace'):
    """Store a write of a delegated boundary field on every node.

    ``owner`` names the carrier for the messages, ``nodes`` are its
    ``BoundaryProperties``, ``layered`` says whether sediment layers sit above
    them, and ``noun``/``hint`` are the per-node spelling the warning offers (a
    ``Surface`` passes ``'nodes'`` / ``'.nodes[i]'``). Every node is
    rebuilt through the ``BoundaryProperties`` constructor with the new value
    before any node changes, so the write gets the constructor's rules, and a
    value one node refuses leaves every node as it was. On more than one node
    the write flattens any range dependence, so it warns — attributed to the
    assigning line by the frame walk, since the write reaches here through
    ``__setattr__``.
    """
    # A layered seabed carries the same field on every layer, so a flat write
    # cannot say which depth the caller means.
    if layered:
        raise ConfigurationError(
            f"{owner}.{name} = {value!r}: this seabed has sediment layers, so "
            f"a flat write cannot say whether you mean a layer or the "
            f"half-space below them. Assign to the layer "
            f"(``.layers[j].{name}``) or to the half-space "
            f"(``.halfspace.{name}``) you mean.")
    try:
        rebuilt = [type(node)(**node._fields_for_assignment(name, value))
                   for node in nodes]
    except ConfigurationError as exc:
        if type(exc) is not ConfigurationError:
            raise
        # The node's refusal, named as the write the caller made.
        raise ConfigurationError(f"{owner}.{name} = {value!r}: {exc.message}",
                                 remediation=exc.remediation) from exc
    value = getattr(rebuilt[0], name)
    if len(nodes) > 1:
        warnings.warn(
            f"{owner}.{name} = {value!r} sets all {len(nodes)} range {noun} "
            f"to the same value, flattening any range dependence. Assign to "
            f"{hint}.{name} to write a single {noun[:-1]}.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    for node, new in zip(nodes, rebuilt):
        for field in node.__dataclass_fields__:
            object.__setattr__(node, field, new.__dict__[field])


def _check_geoacoustic_plausibility(owner: str, density: float,
                                   sound_speed: float, shear_speed: float):
    """Refuse a density typed in kg/m³; warn on a value the constructor
    accepts but no seabed has.

    A density over :data:`~uacpy.core._validate.DENSITY_UNITS_SUSPECT`
    is a kg/m³ number in a g/cm³ slot and is refused, as
    :func:`~uacpy.core.acoustics.reflection_coeff` and the water density of
    :class:`~uacpy.core.environment.Environment` refuse it. Two plausibility
    bounds warn and never raise: a compressional speed typed in km/s
    (:func:`~uacpy.core._validate.warn_speed_typed_in_km_per_s`), and a shear
    speed at or above the stability bound ``(√3/2)·c_p`` (elastic
    stability, ``-1 < ν < ½``, keeps ``c_s < (√3/2)·c_p``, and a
    non-negative Poisson's ratio ``c_s < c_p/√2``, from
    ``c_s/c_p = √((1-2ν)/(2(1-ν)))``; Garrett, *Understanding Acoustics*,
    §4.2.3 and Eq. 15.64), where
    :func:`~uacpy.core.acoustics.scholte_wave_speed` has no root; one above
    ``c_p`` itself asks whether the two speeds were swapped.

    Reached from both carriers' ``__post_init__`` below the user's constructor
    call or assignment. Both are built by ``@carrier``'s ``__init__``, so every
    frame between here and the caller is an ordinary package frame that
    :data:`USER_FRAME_SKIP` steps over, from a direct ``SedimentLayer(…)``, from
    ``layer.density = …`` and from the in-package factories
    (``Bottom.from_halfspaces``, the CRUST1 and GRAW readers,
    ``SeabedColumn.collapse_layers``) alike."""
    if density > DENSITY_UNITS_SUSPECT:
        raise ConfigurationError(
            f"{owner}: density={density:g} reads as kg/m³; the argument is "
            f"g/cm³.",
            remediation=f"Pass density={density / 1000.0:g}.")
    warn_speed_typed_in_km_per_s(sound_speed, f"{owner} sound_speed")
    if shear_speed > sound_speed:
        warnings.warn(
            f"{owner}: shear_speed={shear_speed:g} m/s exceeds "
            f"sound_speed={sound_speed:g} m/s. No real solid has a shear "
            f"speed above its compressional speed (for a non-negative "
            f"Poisson's ratio c_s < c_p/sqrt(2) = "
            f"{sound_speed / np.sqrt(2.0):g} m/s); check whether the two "
            f"were swapped.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    elif shear_speed >= MAX_SHEAR_TO_SOUND_SPEED * sound_speed > 0.0:
        warnings.warn(
            f"{owner}: shear_speed={shear_speed:g} m/s is at or above "
            f"(sqrt(3)/2)·sound_speed = "
            f"{MAX_SHEAR_TO_SOUND_SPEED * sound_speed:g} m/s, the largest "
            f"shear speed an isotropic solid has (elastic stability, "
            f"-1 < Poisson's ratio < 1/2; Garrett, Understanding Acoustics, "
            f"§4.2.3); scholte_wave_speed has no root for it.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


#: The columns of a seabed or surface table: what each row states.
_PROPERTY_COLUMNS = ('sound_speed', 'density', 'attenuation', 'shear_speed',
                     'shear_attenuation', 'roughness')

#: The unit of each acoustic column, and of the depth columns a layered
#: table adds, for ``to_dataframe``'s ``attrs['units']``.
_PROPERTY_UNITS = {'sound_speed': 'm/s', 'density': 'g/cm³',
                   'attenuation': 'dB/λ', 'shear_speed': 'm/s',
                   'shear_attenuation': 'dB/λ', 'roughness': 'm',
                   'top': 'm', 'bottom': 'm', 'range': 'm'}


def _property_row(node) -> dict:
    """One table row's acoustic columns from a layer or a boundary. A
    vacuum or rigid boundary carries no acoustic parameter but its
    roughness, so its others are NaN rather than the placeholders it
    stores."""
    kind = getattr(node, 'acoustic_type', None)
    free = (kind is not None
            and BoundaryType.from_string(kind).is_parameter_free)
    return {name: (np.nan if getattr(node, name, None) is None
                   or (free and name != 'roughness')
                   else float(getattr(node, name)))
            for name in _PROPERTY_COLUMNS}


def _columns(rows) -> dict:
    """Rows of equal keys as one array per column."""
    keys = list(rows[0]) if rows else []
    return {key: np.array([row[key] for row in rows]) for key in keys}


def _material_bits(node) -> List[str]:
    """The acoustic properties of a layer or a half-space in repr words:
    cp, ρ, α, then shear and roughness when present."""
    bits = [f"cp={qty(node.sound_speed, 'm/s')}",
            f"ρ={qty(node.density, 'g/cm³')}",
            f"α={qty(node.attenuation, 'dB/λ')}"]
    if node.shear_speed > 0:
        bits.append(f"cs={qty(node.shear_speed, 'm/s')}")
        if node.shear_attenuation > 0:
            bits.append(f"αs={qty(node.shear_attenuation, 'dB/λ')}")
    if node.roughness > 0:
        bits.append(f"σ={qty(node.roughness, 'm')}")
    return bits


@carrier
class SedimentLayer(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """One sediment layer of a layered seabed.

    Every argument after ``thickness`` is keyword-only. An assignment rebuilds
    the layer through the constructor, so it is refused as the constructor
    refuses.

    Parameters
    ----------
    thickness : float
        Layer thickness, m, above 0.
    sound_speed : float
        Compressional speed, m/s, above 0.
    density : float
        Density, g/cm³, above 0.
    attenuation : float, optional
        Compressional attenuation, dB/λ, at least 0. Default is 0.5.
    shear_speed : float, optional
        Shear speed, m/s; 0 for a fluid layer. Default is 0.0.
    shear_attenuation : float, optional
        Shear attenuation, dB/λ. Default is 0.0.
    roughness : float, optional
        RMS roughness of the interface at the layer's top, m: the first
        layer's is the seafloor's. Default is 0.0.
    name : str, optional
        Label in its repr and in the ``name`` column of the bottom's table; no
        deck reads it. Default is None.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``; ``value.not_positive``
        (``thickness``, ``sound_speed``, ``density``), ``value.negative`` (the
        others); without a code, a density above 20 g/cm³ (kg/m³ typed).

    Warns
    -----
    ValidityWarning
        A sound speed under 10 m/s (km/s typed); a shear speed at or above
        (√3/2) of the compressional speed; an attenuation above 10 dB/λ or
        past the Acoustics-Toolbox ceiling.

    See Also
    --------
    SeabedColumn : Layers over a half-space.
    BoundaryProperties : The half-space below the layers.

    Examples
    --------
    >>> import uacpy
    >>> silt = uacpy.SedimentLayer(5.0, sound_speed=1575.0, density=1.7)
    >>> print(silt.thickness, silt.attenuation, silt.shear_speed)
    5.0 0.5 0.0
    """
    thickness: float
    _: KW_ONLY
    sound_speed: float
    density: float
    attenuation: float = 0.5
    shear_speed: float = 0.0
    shear_attenuation: float = 0.0
    roughness: float = 0.0
    name: Optional[str] = None

    def __post_init__(self):
        # Each field stored as the float it reads as, by the package's one
        # rule for a scalar (as BoundaryProperties does): a bool, a complex
        # value or text is refused rather than stored as 1, its real part or
        # what it spells.
        for attr in ('thickness', 'sound_speed', 'density', 'attenuation',
                     'shear_speed', 'shear_attenuation', 'roughness'):
            setattr(self, attr, require_real_scalar(
                getattr(self, attr), f"SedimentLayer {attr}"))
        require_positive(self.thickness, "SedimentLayer thickness", hint="m")
        require_positive(self.sound_speed, "SedimentLayer sound_speed", hint="m/s")
        require_positive(self.density, "SedimentLayer density", hint="g/cm^3")
        for attr in ('attenuation', 'shear_speed', 'shear_attenuation',
                     'roughness'):
            require_non_negative(getattr(self, attr), f"SedimentLayer {attr}")
        warn_attenuation_past_at_ceiling(
            self.attenuation, "SedimentLayer attenuation")
        warn_attenuation_past_at_ceiling(
            self.shear_attenuation, "SedimentLayer shear_attenuation")
        warn_attenuation_beyond_seabeds(
            self.attenuation, "SedimentLayer attenuation")
        warn_attenuation_beyond_seabeds(
            self.shear_attenuation, "SedimentLayer shear_attenuation")
        _check_geoacoustic_plausibility(
            "SedimentLayer", self.density, self.sound_speed, self.shear_speed)

    def __repr__(self) -> str:
        return build('SedimentLayer', [
            repr(self.name) if self.name else None,
            f"thickness={qty(self.thickness, 'm')}",
            *_material_bits(self)])

    @classmethod
    def from_preset(cls, name: str, *, thickness: float, elastic: bool = True,
                    **overrides) -> "SedimentLayer":
        """A layer from a preset of :data:`uacpy.MATERIALS`, with its thickness.

        It keeps the preset's shear unless ``elastic=False``; ``overrides`` are
        applied last.

        Parameters
        ----------
        name : str
            A preset name, in any letter case.
        thickness : float
            Layer thickness, m.
        elastic : bool, optional
            Keep the preset's shear speed and attenuation. Default is True.
        **overrides
            Constructor arguments replacing the preset's values.

        Returns
        -------
        SedimentLayer
            The layer, named after the preset.

        Raises
        ------
        ConfigurationError
            An unknown preset; a ``thickness`` or override the constructor refuses.
        """
        from uacpy.core.materials import get_material
        m = get_material(name)
        kwargs = dict(
            thickness=thickness,
            sound_speed=m['sound_speed'],
            density=m['density'],
            attenuation=m['attenuation'],
            shear_speed=m['shear_speed'] if elastic else 0.0,
            shear_attenuation=m['shear_attenuation'] if elastic else 0.0,
            roughness=m['roughness'],
            name=name,
        )
        kwargs.update(overrides)
        return cls(**kwargs)


#: Constructor sentinel for ``acoustic_type``: ``None`` means "infer it",
#: which ``__post_init__`` resolves to 'file', 'half-space' or 'vacuum' from
#: the supplied parameters. Typed ``Any`` so the field can declare the ``str``
#: every attribute read sees, without the sentinel widening that declaration
#: back to Optional.
_TYPE_NOT_GIVEN: Any = None


# The constructor takes ``None`` for ``acoustic_type`` ("infer it"); the
# attribute always holds the resolved type.
@carrier(init_annotations=dict(acoustic_type=Optional[str]))
class BoundaryProperties(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """One boundary's acoustic properties: a seabed half-space or the sea surface.

    The type follows the arguments passed. An assignment rebuilds the boundary
    through the constructor, so it is refused as the constructor refuses.

    Parameters
    ----------
    acoustic_type : {'vacuum', 'rigid', 'half-space', 'file', 'precalc'}, optional
        Boundary type, in any letter case. Default is None: ``'file'`` with a
        ``reflection_file``, ``'half-space'`` when a speed, density or
        attenuation is passed, else ``'vacuum'``.
    density : float, optional
        Density, g/cm³, above 0. Default is None: 1.5 g/cm³.
    sound_speed : float, optional
        Compressional speed, m/s, above 0 on a half-space. Default is None:
        1600 m/s.
    attenuation : float, optional
        Compressional attenuation, dB/λ, at least 0. Default is None: 0.5.
    roughness : float, optional
        RMS interface roughness, m, on a boundary of any type. Default is
        None: 0 m.
    shear_speed : float, optional
        Shear speed, m/s; 0 for a fluid. Default is None: 0 m/s.
    shear_attenuation : float, optional
        Shear attenuation, dB/λ. Default is None: 0.
    grain_size_phi : float, optional
        Mean grain size, Wentworth ϕ, as :meth:`from_grain_size` records it;
        refused alone. Default is None.
    reflection_file : str, optional
        Reflection table staged beside the deck: ``.brc`` (bottom) or ``.trc``
        (top) for ``'file'``, ``.irc`` (bottom) for ``'precalc'``. Default is
        None.
    name : str, optional
        Label in reprs and tables; no deck reads it. Default is None.
    data_sources : tuple of DataProvenance, optional
        Where the values came from. Default is ``()``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``; ``value.not_positive``
        (``density``, ``sound_speed`` on a half-space), ``value.negative`` (the
        others). Without a code: a density above 20 g/cm³ (kg/m³ typed), an
        unknown ``acoustic_type``, a number or table beside ``'vacuum'`` or
        ``'rigid'``, a ``grain_size_phi`` alone, a ``data_sources`` entry that
        is no ``DataProvenance``.

    Warns
    -----
    ValidityWarning
        On a half-space: a sound speed under 10 m/s (km/s typed); a shear
        speed above the compressional one, or at or above (√3/2) of it. An
        attenuation above 10 dB/λ or past the Acoustics-Toolbox ceiling.

    See Also
    --------
    SedimentLayer : A layer above the half-space.
    SeabedColumn : Layers over a half-space.
    BoundaryType : The boundary types.

    Notes
    -----
    No propagation engine reads ``grain_size_phi``;
    :meth:`uacpy.sonar.BottomParameters.from_bottom` does.

    Examples
    --------
    >>> import uacpy
    >>> sand = uacpy.BoundaryProperties(sound_speed=1650.0, density=1.9,
    ...                                 attenuation=0.8)
    >>> print(sand.acoustic_type, sand.shear_speed)
    half-space 0.0
    >>> uacpy.BoundaryProperties().acoustic_type
    'vacuum'
    """

    acoustic_type: str = _TYPE_NOT_GIVEN
    _: KW_ONLY
    density: Optional[float] = None
    sound_speed: Optional[float] = None
    attenuation: Optional[float] = None
    roughness: Optional[float] = None
    shear_speed: Optional[float] = None
    shear_attenuation: Optional[float] = None
    grain_size_phi: Optional[float] = None
    reflection_file: Optional[str] = None
    name: Optional[str] = None
    data_sources: tuple = ()

    if TYPE_CHECKING:
        # The two roles of a dataclass field annotation, separated for
        # ``acoustic_type``: the attribute holds the resolved boundary type
        # ``__post_init__`` always assigns, while the constructor keeps
        # taking ``None`` to mean "infer it" — declaring both through the
        # field annotation alone gives ``Optional[str]`` to every attribute
        # read, including ``Bottom.acoustic_type``, whose ``-> str`` is then
        # read as a wrong annotation rather than as the total function it
        # is. Never executed; the runtime ``__init__`` is ``@carrier``'s,
        # with the same parameters.
        def __init__(
            self,
            acoustic_type: Optional[str] = None,
            density: Optional[float] = None,
            sound_speed: Optional[float] = None,
            attenuation: Optional[float] = None,
            roughness: Optional[float] = None,
            shear_speed: Optional[float] = None,
            shear_attenuation: Optional[float] = None,
            grain_size_phi: Optional[float] = None,
            reflection_file: Optional[str] = None,
            name: Optional[str] = None,
            data_sources: tuple = (),
        ) -> None: ...

    # Resolved values for acoustic parameters left unset. The dataclass
    # defaults are ``None`` sentinels so "explicitly passed" is detectable:
    # BoundaryProperties(sound_speed=1600) means a 1600 m/s half-space even
    # though 1600 is also the resolved default — value-vs-default comparison
    # cannot tell the two apart. After ``__post_init__`` every attribute
    # carries a concrete float. The values are a generic fluid half-space
    # matching no preset: the seabed of Jensen's 1984 downslope wedge
    # (Etter, *Underwater Acoustic Modeling and Simulation* §5.3.3.2:
    # "1600 m s-1 ... 0.5 dB per wavelength. The density ratio between the
    # bottom and the water is 1.5"), with that ratio stored as an absolute
    # 1.5 g/cm³ (ratio 1.46 against the 1.027 g/cm³ default water).
    _ACOUSTIC_DEFAULTS = {
        'density': 1.5,
        'sound_speed': 1600.0,
        'attenuation': 0.5,
        'roughness': 0.0,
        'shear_speed': 0.0,
        'shear_attenuation': 0.0,
    }

    def _constructor_fields(self) -> dict:
        """The constructor arguments that rebuild this boundary: a vacuum or
        rigid boundary passes the half-space parameters it ignores as unset,
        since their resolved defaults passed back would read as the conflict
        the constructor refuses."""
        fields = super()._constructor_fields()
        if BoundaryType.from_string(self.acoustic_type).is_parameter_free:
            for key in self._ACOUSTIC_DEFAULTS:
                if key != 'roughness':
                    fields[key] = None
        return fields

    def _fields_for_assignment(self, name, value) -> dict:
        """The constructor arguments an assignment stands for. A vacuum or
        rigid boundary holds the resolved defaults of the half-space
        parameters it ignores; passed back explicitly they would read as
        the conflict the constructor refuses, so they are passed as unset
        — except the one being assigned, which the constructor then refuses
        as it refuses it at construction. An ``acoustic_type`` assignment
        to a parameter-free type leaves them unset the same way."""
        fields = super()._fields_for_assignment(name, value)
        try:
            kind = BoundaryType.from_string(fields['acoustic_type'])
        except ConfigurationError:
            # An unrecognised type: the constructor refuses it by name.
            return fields
        if kind.is_parameter_free:
            for key in self._ACOUSTIC_DEFAULTS:
                if key != name and key != 'roughness':
                    fields[key] = None
        return fields

    def __post_init__(self):
        self.data_sources = coerce_data_sources(
            self.data_sources, "BoundaryProperties")
        if self.grain_size_phi is not None:
            # Signed (gravel is negative), so no sign rule; a finite number
            # all the same — NaN/inf/str stored here reads back as data.
            self.grain_size_phi = require_real_scalar(
                self.grain_size_phi, "BoundaryProperties grain_size_phi")
            require_finite(self.grain_size_phi,
                           "BoundaryProperties grain_size_phi", hint="ϕ units")

        explicit = {
            name for name in self._ACOUSTIC_DEFAULTS
            if getattr(self, name) is not None
        }
        for name, default in self._ACOUSTIC_DEFAULTS.items():
            if getattr(self, name) is None:
                setattr(self, name, default)
            else:
                setattr(self, name, require_real_scalar(
                    getattr(self, name), f"BoundaryProperties {name}"))

        require_positive(self.density, "BoundaryProperties density", hint="g/cm^3")
        # roughness is an RMS magnitude and the OASES writers put it in a
        # column whose sign is an encoding: RG < 0 makes INENVI re-read the
        # record as nine tokens (oases/src/oaseun31.f:72-93), so a negative
        # value shifts every later READ in the deck.
        for name in ('sound_speed', 'attenuation', 'shear_speed',
                     'shear_attenuation', 'roughness'):
            require_non_negative(getattr(self, name), f"BoundaryProperties {name}")
        warn_attenuation_past_at_ceiling(
            self.attenuation, "BoundaryProperties attenuation")
        warn_attenuation_past_at_ceiling(
            self.shear_attenuation, "BoundaryProperties shear_attenuation")
        warn_attenuation_beyond_seabeds(
            self.attenuation, "BoundaryProperties attenuation")
        warn_attenuation_beyond_seabeds(
            self.shear_attenuation, "BoundaryProperties shear_attenuation")

        # Explicitly passed acoustic params drive both the auto-inference
        # (when acoustic_type is None) and the explicit-conflict guard below.
        # ``roughness`` is excluded: it is an interface property every boundary
        # type carries (SSP%sigma), not a half-space acoustic parameter.
        half_space_offenders = [
            f"{name}={getattr(self, name):g}"
            for name in ('sound_speed', 'density', 'attenuation',
                         'shear_speed', 'shear_attenuation')
            if name in explicit
        ]

        if self.acoustic_type is None:
            # Grain size is a construction-time input, not a bottom *type*: a
            # bare ``grain_size_phi`` carries no geoacoustics until converted, so
            # inferring a bottom from it would silently use the default cp/ρ/α.
            # Direct the caller to the explicit factory instead.
            if (self.grain_size_phi is not None and not half_space_offenders
                    and self.reflection_file is None):
                raise ConfigurationError(
                    "BoundaryProperties: grain_size_phi alone does not define a "
                    "bottom (no geoacoustics until converted). Use "
                    "BoundaryProperties.from_grain_size(phi) (or "
                    "Bottom.from_grain_size) to build a half-space from a grain "
                    "size."
                )
            # Auto-infer from the supplied parameters. 'rigid' stays opt-in
            # (a parameter-free physical model).
            if self.reflection_file is not None:
                self.acoustic_type = 'file'
            elif half_space_offenders:
                self.acoustic_type = 'half-space'
            else:
                self.acoustic_type = 'vacuum'

        _validate_acoustic_type(self.acoustic_type, "BoundaryProperties")
        self.acoustic_type = BoundaryType.from_string(self.acoustic_type).value

        # ``misc/ReadEnvironmentMod.f90:292`` aborts a half-space whose
        # compressional speed *or* density vanishes. The density half of that
        # guard is the require_positive above; this is the other half. Checked
        # after the type is resolved because vacuum/rigid/file boundaries carry
        # placeholder speeds they never use, and reachable only here: an
        # explicitly-passed sound_speed forces 'half-space' or trips the
        # conflict guard below, and the unset default is non-zero.
        if self.acoustic_type == 'half-space':
            require_positive(self.sound_speed,
                             "BoundaryProperties sound_speed on a half-space",
                             hint="m/s")

        # Explicit-conflict guard: vacuum/rigid ignore half-space params,
        # so explicitly setting one alongside non-default cp/ρ/α/cs is a
        # mistake the auto-infer path would never make.
        if BoundaryType.from_string(self.acoustic_type).is_parameter_free:
            offenders = list(half_space_offenders)
            if self.reflection_file is not None:
                offenders.append(f"reflection_file={self.reflection_file!r}")
            if self.grain_size_phi is not None:
                offenders.append(f"grain_size_phi={self.grain_size_phi:g}")
            if offenders:
                raise ConfigurationError(
                    f"BoundaryProperties(acoustic_type={self.acoustic_type!r}) "
                    f"ignores half-space acoustic parameters, but you set "
                    f"{', '.join(offenders)}. Drop ``acoustic_type=`` to let "
                    f"uacpy infer 'half-space', or remove the conflicting "
                    f"parameters."
                )

        # Plausibility, after every rule that raises: a value no seabed has
        # but every deck accepts. Only a half-space carries the numbers it
        # is about; the parameter-free and file types hold the defaults.
        if self.acoustic_type == 'half-space':
            _check_geoacoustic_plausibility(
                "BoundaryProperties", self.density, self.sound_speed,
                self.shear_speed)

    def _repr_bits(self) -> List[str]:
        """The boundary in repr words, which a :class:`SeabedColumn`,
        :class:`Bottom` or :class:`Surface` repr holding it reuses."""
        head = (f"{self.name!r} " if self.name else '') + self.acoustic_type
        if BoundaryType.from_string(self.acoustic_type).is_parameter_free:
            return [head] + ([f"σ={qty(self.roughness, 'm')}"]
                             if self.roughness > 0 else [])
        if self.acoustic_type in ('file', 'precalc'):
            return [f"{head} {self.reflection_file!r}"]
        return [head, *_material_bits(self)]

    def _short(self) -> str:
        """The boundary in a few words, with no comma: ``"'sand' half-space
        cp=1650 m/s"``, ``'rigid'``."""
        bits = [repr(self.name)] if self.name else []
        bits.append(self.acoustic_type)
        if self.acoustic_type in ('file', 'precalc'):
            bits.append(repr(self.reflection_file))
        elif BoundaryType.from_string(self.acoustic_type).is_geoacoustic:
            bits.append(f"cp={qty(self.sound_speed, 'm/s')}")
        return ' '.join(bits)

    def __repr__(self) -> str:
        return build('BoundaryProperties', self._repr_bits())

    @classmethod
    def from_grain_size(
        cls, grain_size_phi: float, *, model: str = DEFAULT_GRAIN_SIZE_MODEL,
        hamilton_fit: Optional[str] = None,
        roughness: float = 0.0,
        water_sound_speed: Optional[float] = None,
        water_density: Optional[float] = None,
    ) -> "BoundaryProperties":
        """A half-space from a mean grain size on the Wentworth ϕ scale.

        The speed, density and attenuation come from
        :func:`uacpy.data.grain_size_to_geoacoustics`; ``grain_size_phi`` is kept.

        Parameters
        ----------
        grain_size_phi : float
            Mean grain size, Wentworth ϕ, finite.
        model : {'hamilton', 'apl-uw'}, optional
            Conversion model. Default is ``'hamilton'``.
        hamilton_fit : {'continental-terrace', 'abyssal-hill', 'abyssal-plain'}, optional
            Hamilton & Bachman's fit that ``'hamilton'`` evaluates; nothing infers
            it from the site. Default is None: ``'continental-terrace'``.
        roughness : float, optional
            RMS interface roughness, m. Default is 0.0.
        water_sound_speed : float, optional
            In-situ water sound speed the speed ratio scales by, m/s. Default is
            None: 1500 m/s.
        water_density : float, optional
            In-situ water density the density ratio scales by, g/cm³. Default is
            None: 1.027 g/cm³.

        Returns
        -------
        BoundaryProperties
            A ``'half-space'`` boundary.

        Raises
        ------
        ConfigurationError
            ``choice.unknown`` (``model``, ``hamilton_fit``), ``value.not_finite``
            (``grain_size_phi``), ``value.negative`` (``roughness``, a negative
            water speed); without a code, an abyssal fit with ``'apl-uw'``, a
            water density that gives a seabed above 20 g/cm³.

        Warns
        -----
        FallbackWarning
            A ϕ outside a source's range: the quantity is held at its edge.
        """
        from uacpy.core.sediment import (DEFAULT_GRAIN_SIZE_ENVIRONMENT,
                                         _canonical_grain_size_selection,
                                         grain_size_to_geoacoustics)
        if hamilton_fit is None:
            hamilton_fit = DEFAULT_GRAIN_SIZE_ENVIRONMENT
        model, hamilton_fit = _canonical_grain_size_selection(
            model, hamilton_fit, who='BoundaryProperties.from_grain_size')
        g = grain_size_to_geoacoustics(
            grain_size_phi, model=model, hamilton_fit=hamilton_fit,
            water_sound_speed=water_sound_speed, water_density=water_density)
        return cls(
            acoustic_type='half-space',
            grain_size_phi=float(grain_size_phi),
            sound_speed=g['sound_speed'],
            density=g['density'],
            attenuation=g['attenuation'],
            roughness=roughness,
        )

    @classmethod
    def from_preset(cls, name: str, *, elastic: bool = True, **overrides) -> "BoundaryProperties":
        """A half-space from a preset of :data:`uacpy.MATERIALS`.

        It keeps the preset's shear unless ``elastic=False``; ``overrides`` are
        applied last.

        Parameters
        ----------
        name : str
            A preset name of :func:`uacpy.list_materials`, in any letter case.
        elastic : bool, optional
            Keep the preset's shear speed and attenuation. Default is True.
        **overrides
            Constructor arguments replacing the preset's values.

        Returns
        -------
        BoundaryProperties
            A ``'half-space'`` named after the preset, with its ``grain_size_phi``
            when it has one.

        Raises
        ------
        ConfigurationError
            An unknown preset; an override the constructor refuses.
        """
        from uacpy.core.materials import get_material
        m = get_material(name)
        kwargs = dict(
            acoustic_type='half-space',
            sound_speed=m['sound_speed'],
            density=m['density'],
            attenuation=m['attenuation'],
            shear_speed=m['shear_speed'] if elastic else 0.0,
            shear_attenuation=m['shear_attenuation'] if elastic else 0.0,
            roughness=m['roughness'],
            name=name,
        )
        if m['grain_size_phi'] is not None:
            kwargs['grain_size_phi'] = m['grain_size_phi']
        kwargs.update(overrides)
        return cls(**kwargs)


# Numeric acoustic fields a SedimentLayer shares with BoundaryProperties.
# ``roughness`` is absent: it is an interface property, not a bulk one.
_LAYER_ACOUSTIC_FIELDS = ('density', 'sound_speed', 'attenuation',
                          'shear_speed', 'shear_attenuation')


def _boundary_from_values(template: BoundaryProperties, values: dict, *,
                          name: Optional[str] = None,
                          grain_size_phi: Optional[float] = None
                          ) -> BoundaryProperties:
    """Build a :class:`BoundaryProperties` from reduced numeric ``values``.

    ``values`` supplies the numeric acoustic fields (the keys of
    ``BoundaryProperties._ACOUSTIC_DEFAULTS``); ``acoustic_type``,
    ``reflection_file`` and ``data_sources`` come from ``template``. The
    identity — ``name`` and ``grain_size_phi`` — is the caller's: a reduction
    names only the material its numbers come from, so it is never the
    template's by default. ``'vacuum'`` / ``'rigid'`` carry no acoustic
    parameters — passing them alongside is a construction-time error — so
    only the interfacial ``roughness`` survives for those types.

    The single home for "reduced numbers → one boundary", shared by
    :func:`_reduce_boundaries` and :meth:`SeabedColumn.collapse_layers`.
    """
    if BoundaryType.from_string(template.acoustic_type).is_parameter_free:
        return BoundaryProperties(
            acoustic_type=template.acoustic_type,
            roughness=values['roughness'],
            name=name, data_sources=template.data_sources)
    return BoundaryProperties(
        acoustic_type=template.acoustic_type,
        grain_size_phi=grain_size_phi,
        reflection_file=template.reflection_file,
        name=name, data_sources=template.data_sources,
        **values)


def _shared_identity(props: List[BoundaryProperties]) -> dict:
    """``name`` and ``grain_size_phi`` of a reduction over ``props``: each
    the nodes' common value when every node carries the same one, else
    ``None`` — a blend of different materials is none of them."""
    identity = {}
    for field in ('name', 'grain_size_phi'):
        values = {getattr(p, field) for p in props}
        identity[field] = values.pop() if len(values) == 1 else None
    return identity


def _reduce_boundaries(props: List[BoundaryProperties], reducer
                       ) -> BoundaryProperties:
    """Reduce a list of :class:`BoundaryProperties` to a single one.

    ``reducer(values) -> float`` folds the per-node values of each numeric
    acoustic field (the keys of ``BoundaryProperties._ACOUSTIC_DEFAULTS``):
    ``np.mean`` / ``np.median`` for a collapse, ``np.interp`` for a
    range-interpolated blend. ``acoustic_type``, ``reflection_file`` and
    ``data_sources`` come from the first node (see
    :func:`_boundary_from_values`); ``name`` and ``grain_size_phi`` are kept
    only when every node carries the same one (:func:`_shared_identity`).

    The single home for "many boundaries → one", shared by
    :meth:`Bottom.halfspace_at`, :meth:`Bottom.collapse_range` and
    :meth:`uacpy.core.surface.Surface.collapse_range`.
    """
    values = {name: float(reducer([getattr(p, name) for p in props]))
              for name in BoundaryProperties._ACOUSTIC_DEFAULTS}
    return _boundary_from_values(props[0], values, **_shared_identity(props))


def _reduce_uniform_nodes(nodes: List[BoundaryProperties], method: str,
                          who: str, noun: str) -> BoundaryProperties:
    """``'mean'`` / ``'median'`` a range axis of boundary nodes down to one
    :class:`BoundaryProperties` — the reduction :meth:`Bottom.collapse_range`
    (``noun='columns'``) and :meth:`uacpy.core.surface.Surface.collapse_range`
    (``noun='nodes'``) share; ``who`` names the caller in the messages.

    Averaging is only meaningful within one boundary type: reducing a vacuum
    node with a sand half-space would fold construction-time placeholders
    into the numbers and stamp one node's type on the result. A uniform
    ``'file'``/``'precalc'`` axis carries no real numbers to reduce — each
    node is its reflection-coefficient table. Nodes sharing one table
    collapse to that shared spec (roughness, the one genuine number they
    carry, is still reduced, and the name is kept only when every node
    carries the same one); distinct tables cannot be averaged into
    anything.
    """
    types = {n.acoustic_type for n in nodes}
    if len(types) > 1:
        raise ConfigurationError(
            f"{who}({method!r}) needs a single boundary type to average; "
            f"got {sorted(types)}. Boundary types cannot be blended — use "
            f"'r0' or 'rmax'.")
    # A mapping, not ``np.mean if method == 'mean' else np.median``: a
    # method outside the two is a KeyError, never a silent median.
    reduce = {'mean': np.mean, 'median': np.median}[method]
    (the_type,) = types
    if the_type in ('file', 'precalc'):
        specs = {n.reflection_file for n in nodes}
        if len(specs) > 1:
            raise ConfigurationError(
                f"{who}({method!r}) cannot average '{the_type}' {noun} with "
                f"different reflection files ({sorted(specs, key=str)}). "
                f"Reflection-coefficient tables cannot be blended — use "
                f"'r0' or 'rmax'.")
        shared = _copy.deepcopy(nodes[0])
        shared.roughness = float(reduce([n.roughness for n in nodes]))
        for field, value in _shared_identity(nodes).items():
            setattr(shared, field, value)
        return shared
    return _reduce_boundaries(nodes, reduce)
