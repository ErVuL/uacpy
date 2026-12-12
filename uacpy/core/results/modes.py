"""Normal-mode result type."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from typing import Optional, Tuple, Union

from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._export import ExportRecord, read_only
from uacpy.core._provenance import coerce_data_sources, dedupe_records
from uacpy.core._plotting import plotter
from uacpy.core._records import FrozenRecord
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics.modal import (
    _mode_shapes_at, _modal_attenuation, medium_density_at, modal_excitation,
    modal_field, _modal_grazing_angles_deg, modal_phase_speeds,
)
from uacpy.core.boundary import BoundaryProperties

from uacpy.core.results._base import (PhaseReference, Result, _count,
                                      coordinate_axis)
from uacpy.core.results.field import Field
from uacpy.core.results.quantities import coordinate_unit
from uacpy.core._repr import count
from uacpy.core.constants import DEFAULT_WATER_DENSITY


@dataclass(frozen=True, eq=False)
class MediaTable(FrozenRecord):
    """The densities a mode set was normalised in: the water column's and each medium's below.

    A ``.mod`` file records the density at the top of every medium it
    tabulates, the water first, and the half-space under them.

    Parameters
    ----------
    water_density : float
        Density of the water column (g/cm³).
    tops : tuple of float, optional
        Top depth (m) of every tabulated medium, the water first. Default is
        None.
    densities : tuple of float, optional
        Density (g/cm³) of every medium, in the order of ``tops``. Default is
        None.
    bottom_depth : float, optional
        Depth (m) of the last medium's base, where the half-space starts.
        Default is None.
    halfspace_density : float, optional
        Density of the bottom half-space (g/cm³). Default is None.
    halfspace_sound_speed : float, optional
        Speed (m/s) of a fluid bottom half-space, the bound of a trapped mode's
        phase speed. Default is None: the seabed has no single one.
    halfspace_attenuation : float, optional
        The seabed's own attenuation (dB/λ) in it, the deck's volume law taken
        out. Default is None.

    Raises
    ------
    ConfigurationError
        ``tops`` and ``densities`` not both given, one per medium; a
        ``halfspace_sound_speed`` not positive, a ``halfspace_attenuation``
        negative or not finite.

    See Also
    --------
    uacpy.Modes : The mode set that records it.
    uacpy.acoustics.medium_density_at : The lookup on plain arrays.

    Examples
    --------
    >>> import uacpy
    >>> table = uacpy.MediaTable(water_density=1.0, tops=(0.0, 100.0),
    ...                          densities=(1.0, 1.8), bottom_depth=120.0,
    ...                          halfspace_density=2.0)
    >>> table.density_at(50.0), table.density_at(110.0), table.density_at(150.0)
    (1.0, 1.8, 2.0)
    """

    water_density: float
    tops: Optional[Tuple[float, ...]] = None
    densities: Optional[Tuple[float, ...]] = None
    bottom_depth: Optional[float] = None
    halfspace_density: Optional[float] = None
    halfspace_sound_speed: Optional[float] = None
    halfspace_attenuation: Optional[float] = None

    _REPR_UNITS = {'water_density': 'g/cm³', 'tops': 'm', 'densities': 'g/cm³',
                   'bottom_depth': 'm', 'halfspace_density': 'g/cm³',
                   'halfspace_sound_speed': 'm/s',
                   'halfspace_attenuation': 'dB/λ'}

    def __post_init__(self):
        object.__setattr__(self, 'water_density', float(self.water_density))
        for name in ('tops', 'densities'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name,
                                   tuple(float(v) for v in value))
        if (self.tops is None) != (self.densities is None) or (
                self.tops is not None
                and len(self.tops) != len(self.densities)):
            raise ConfigurationError(
                f"MediaTable: tops {self.tops} and densities "
                f"{self.densities} must both be given, one density per "
                f"medium top.")
        for name in ('bottom_depth', 'halfspace_density',
                     'halfspace_sound_speed', 'halfspace_attenuation'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))
        speed = self.halfspace_sound_speed
        if speed is not None and not (np.isfinite(speed) and speed > 0.0):
            raise ConfigurationError(
                f"MediaTable: halfspace_sound_speed must be a positive speed "
                f"(m/s); got {speed!r}.",
                remediation="Pass the fluid half-space's compressional speed, "
                            "or None when the seabed has none.")
        loss = self.halfspace_attenuation
        if loss is not None and not (np.isfinite(loss) and loss >= 0.0):
            raise ConfigurationError(
                f"MediaTable: halfspace_attenuation must be a non-negative "
                f"attenuation (dB/wavelength); got {loss!r}.",
                remediation="Pass the fluid half-space's compressional "
                            "attenuation, or None when it is not known.")

    @classmethod
    def from_dict(cls, d) -> 'MediaTable':
        """Rebuild the table that ``to_dict`` wrote.

        Parameters
        ----------
        d : mapping
            The table's fields by name.

        Returns
        -------
        MediaTable
            The table.
        """
        return cls(**d)

    def density_at(self, depth: float) -> float:
        """Return the density ``ρ(z)`` (g/cm³) of the medium holding ``depth``.

        ``water_density`` to the seafloor, each deeper medium's below its top,
        ``halfspace_density`` below the last base; a table with no media answers
        the water's everywhere.

        Parameters
        ----------
        depth : float
            Depth (m) below the surface.

        Returns
        -------
        float
            The density (g/cm³).
        """
        if not self.tops or len(self.tops) < 2:
            return self.water_density
        return medium_density_at(
            depth, self.tops, (self.water_density,) + self.densities[1:],
            np.inf if self.bottom_depth is None else self.bottom_depth,
            (self.densities[-1] if self.halfspace_density is None
             else self.halfspace_density))


#: The half-spaces a mode set's :attr:`Modes.halfspace_tails` may describe,
#: and the terms each carries.
_HALFSPACE_SIDES = ('top', 'bottom')
_HALFSPACE_TERMS = ('k2', 'gamma', 'phi')


def _checked_halfspace_tails(tails, k_shape):
    """``tails`` as :attr:`Modes.halfspace_tails` holds it (fresh arrays),
    refused when a side or a term is unknown or missing, or when a
    per-mode term is not one value per mode."""
    if tails is None:
        return None
    unknown = sorted(set(tails) - set(_HALFSPACE_SIDES))
    if unknown:
        raise ConfigurationError(
            f"Modes.halfspace_tails: {unknown} are not half-spaces; the keys "
            f"are {list(_HALFSPACE_SIDES)}.")
    checked = {}
    for side, tail in tails.items():
        if set(tail) != set(_HALFSPACE_TERMS):
            raise ConfigurationError(
                f"Modes.halfspace_tails[{side!r}] holds {sorted(tail)}; it "
                f"must hold exactly {list(_HALFSPACE_TERMS)}.")
        gamma = np.array(tail['gamma'], dtype=complex)
        phi = np.array(tail['phi'])
        if gamma.shape != k_shape or phi.shape != k_shape:
            raise ConfigurationError(
                f"Modes.halfspace_tails[{side!r}]: 'gamma' {gamma.shape} and "
                f"'phi' {phi.shape} must each be one value per mode, "
                f"{k_shape}.")
        checked[side] = {'k2': complex(tail['k2']), 'gamma': gamma,
                         'phi': phi}
    return checked


def _copied_tails(tails):
    """A copy of :attr:`Modes.halfspace_tails` for :meth:`Modes.to_dict`."""
    if tails is None:
        return None
    return {side: {'k2': tail['k2'], 'gamma': tail['gamma'].copy(),
                   'phi': tail['phi'].copy()}
            for side, tail in tails.items()}


class Modes(Result):
    """Normal modes of a waveguide: horizontal wavenumbers and depth shapes.

    What ``Kraken.compute_modes`` and :func:`uacpy.analytic.pekeris_modes`
    return. Decay is ``Im k < 0`` from every producer, the ``e^{+iωt}``,
    ``e^{-ikr}`` convention Kraken writes; the modal sums decay a mode by
    ``|Im k|``.

    Parameters
    ----------
    k : array_like
        Horizontal wavenumbers (rad/m), complex, shape ``(n_modes,)``; a
        nonzero ``Im k`` attenuates (``krakenc``, :meth:`with_attenuation`).
    phi : array_like
        Mode shapes on ``depths``, shape ``(n_depths, n_modes)``.
    depths : array_like
        Depths (m) the shapes are tabulated at, KRAKEN's ``zTab``: the sorted
        union of the run's source and receiver depths.
    group_speeds : array_like, optional
        Group speed (m/s) of each mode as the solver reported it, NaN where it
        skipped one. Default is None: none reported.
    media : MediaTable, optional
        The densities the modes were normalised in. Default is None: none
        recorded (a ``.moa``, a hand-built set).
    halfspace_tails : dict, optional
        Each mode's continuation into an acoustic half-space: ``'top'`` /
        ``'bottom'`` dicts of ``'k2'``, ``'gamma'``, ``'phi'``, as
        :func:`uacpy.io.read_modes` sets them. Default is None.
    **kwargs
        The identity keywords of :class:`~uacpy.Result` (``frequencies``,
        ``model``, ...).

    Raises
    ------
    ConfigurationError
        ``metadata.restates_field`` (``water_density``, ``media_depths``,
        ``media_densities``, ``media_bottom_depth`` or ``halfspace_density`` in
        ``metadata``); without a code, a ``media`` that is not a MediaTable,
        ``phi`` or ``group_speeds`` of another shape, malformed
        ``halfspace_tails``, and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Kraken : The mode solver.
    uacpy.analytic.pekeris_modes : The modes of a Pekeris guide, closed form.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> modes.n_modes, modes.first_n(2).n_modes, modes.phase_speeds.round().tolist()[:2]
    (6, 2, [1504.0, 1515.0])
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_mode_shapes'

    #: The metadata spellings of the :class:`MediaTable` members: a
    #: ``metadata=`` carrying one is refused.
    _METADATA_MEDIA = {'water_density': 'water_density',
                       'media_depths': 'tops',
                       'media_densities': 'densities',
                       'media_bottom_depth': 'bottom_depth',
                       'halfspace_density': 'halfspace_density'}

    def __init__(
        self,
        *,
        k: np.ndarray,
        phi: np.ndarray,
        depths: np.ndarray,
        group_speeds: Optional[np.ndarray] = None,
        media: Optional[MediaTable] = None,
        halfspace_tails: Optional[dict] = None,
        **kwargs,
    ):
        carried = sorted(set(kwargs.get('metadata') or {})
                         & set(self._METADATA_MEDIA))
        if carried:
            raise ConfigurationError(
                f"Modes: metadata carries {carried}, which are members of "
                f"the mode set's media table, not metadata.",
                remediation="Pass media=MediaTable("
                            + ", ".join(f"{self._METADATA_MEDIA[t]}=..."
                                        for t in carried) + ").",
                code='metadata.restates_field', parameter='metadata')
        if media is not None and not isinstance(media, MediaTable):
            raise ConfigurationError(
                f"Modes: media={media!r} is not a MediaTable.",
                remediation="Pass media=MediaTable(water_density=..., ...).")
        super().__init__(**kwargs)
        self.media = media
        # Copy on ingest so a caller mutating their source array can't silently
        # corrupt this result (mode arrays are small; the copy is cheap).
        self.k = np.array(k)
        self.phi = np.array(phi)
        self.depths = np.atleast_1d(np.array(depths, dtype=float))
        if self.phi.shape != (len(self.depths), len(self.k)):
            raise ConfigurationError(
                f"Modes.phi: shape {self.phi.shape} must equal "
                f"(len(depths), len(k)) = ({len(self.depths)}, {len(self.k)})"
            )
        if group_speeds is None:
            self.group_speeds = None
        else:
            gv = np.atleast_1d(np.array(group_speeds, dtype=float))
            if gv.shape != self.k.shape:
                raise ConfigurationError(
                    f"Modes.group_speeds: shape {gv.shape} must equal "
                    f"k's {self.k.shape} — one group speed per mode, NaN "
                    f"where the binary did not report one."
                )
            self.group_speeds = gv
        self.halfspace_tails = _checked_halfspace_tails(halfspace_tails,
                                                        self.k.shape)

    @property
    def n_modes(self) -> int:
        """The number of modes, always ``len(k)``.

        Derived, so it never desyncs from ``k`` and ``phi``; :meth:`first_n` keeps
        fewer.
        """
        return len(self.k)

    @property
    def trapped(self) -> Optional[np.ndarray]:
        """A mask, True where a mode's phase speed is below the fluid seabed's, or None.

        True is the discrete spectrum (``Re k_r > ω/c_b``,
        ``media.halfspace_sound_speed``), False a mode radiating into the seabed;
        None without that speed (an elastic, vacuum, rigid or tabulated seabed, a
        ``.moa``, a hand-built set) or without a frequency.
        """
        c_bottom = (None if self.media is None
                    else self.media.halfspace_sound_speed)
        if c_bottom is None or self.f0 is None:
            return None
        return read_only(self.phase_speeds < c_bottom)

    def _repr_bits(self) -> list:
        # The count splits into trapped and not when some mode is not
        # trapped (:attr:`trapped`), '8 modes (7 trapped, 1 above the
        # 1800 m/s seabed)'. kraken.exe's real arithmetic solves a fluid
        # seabed as rigid above its speed (Kraken/BCImpedanceMod.f90:83-88),
        # so its roots there are a rigid seabed's, which the note says.
        modes = count(self.n_modes, 'mode')
        trapped = self.trapped
        notes = []
        if trapped is not None and not np.all(trapped):
            above = int(np.sum(~trapped))
            notes.append(f"{self.n_modes - above} trapped, {above} above "
                         f"the {self.media.halfspace_sound_speed:g} m/s "
                         f"seabed" + (", solved there as rigid by kraken.exe"
                                      if self.backend == 'kraken' else ""))
        # A shape that is zero at every tabulated depth. Kraken writes one
        # where inverse iteration failed and keeps the root
        # (kraken.f90:665-668, krakenc.f90:708-711: "zero out the errant
        # eigenvector"); the root and .trapped stay the engine's.
        zero = (int(np.sum(np.all(np.asarray(self.phi) == 0, axis=0)))
                if np.size(self.phi) else 0)
        if zero:
            if not notes and trapped is not None:
                notes.append(f"{int(np.sum(trapped))} trapped")
            reason = (": inverse iteration failed" if self.model == 'Kraken'
                      else "")
            notes.append(f"{zero} with zero shapes{reason}")
        if notes:
            modes += f" ({'; '.join(notes)})"
        return [modes, coordinate_axis('depth', self.depths)]

    def to_dict(self) -> dict:
        """Return these modes as plain arrays and the identity, as ``Field.to_dict`` writes it.

        ``k``, ``phi``, ``depths``, ``group_speeds``, ``media`` (as a plain dict)
        and ``halfspace_tails``, None where unset. ``np.savez(f, **d)`` stores
        it; ``np.load(f, allow_pickle=True)`` unpickles, so load only files you
        wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            Rebuilt by :meth:`from_dict`.
        """
        return {
            'k': self.k.copy(),
            'phi': self.phi.copy(),
            'depths': self.depths.copy(),
            'group_speeds': (None if self.group_speeds is None
                             else self.group_speeds.copy()),
            'media': None if self.media is None else self.media.to_dict(),
            'halfspace_tails': _copied_tails(self.halfspace_tails),
            **self._identity_dict(),
        }

    #: ``attrs`` the xarray export writes for :attr:`media`, by member.
    _MEDIA_ATTRS = {member: f'media_{member}'
                    for member in ('water_density', 'tops', 'densities',
                                   'bottom_depth', 'halfspace_density',
                                   'halfspace_sound_speed',
                                   'halfspace_attenuation')}

    def _payload(self):
        payload = {'k': (self.k, ('mode',), 'rad/m'),
                   'phi': (self.phi, ('depth', 'mode'), '')}
        if self.group_speeds is not None:
            payload['group_speeds'] = (self.group_speeds, ('mode',),
                                       'm/s')
        for side, tail in (self.halfspace_tails or {}).items():
            payload[f'{side}_halfspace_gamma'] = (tail['gamma'], ('mode',),
                                                  '1/m')
            payload[f'{side}_halfspace_phi'] = (tail['phi'], ('mode',), '')
        return payload

    def _coords(self):
        return {'depth': (self.depths, coordinate_unit('depth')),
                'mode': (np.arange(1, self.n_modes + 1), '')}

    def _export_attrs(self):
        attrs = super()._export_attrs()
        if self.media is not None:
            for member, key in self._MEDIA_ATTRS.items():
                value = getattr(self.media, member)
                if value is not None:
                    attrs[key] = (np.asarray(value, dtype=float)
                                  if isinstance(value, tuple) else value)
        if self.halfspace_tails is not None:
            # NetCDF attributes hold no complex number, so k2 goes as its
            # two parts; the sides present are listed so an empty dict (no
            # acoustic half-space) reads back as one.
            attrs['halfspace_tails'] = ' '.join(sorted(self.halfspace_tails))
            for side, tail in self.halfspace_tails.items():
                k2 = complex(tail['k2'])
                attrs[f'{side}_halfspace_k2_real'] = k2.real
                attrs[f'{side}_halfspace_k2_imag'] = k2.imag
        return attrs

    @classmethod
    def _from_export(cls, arrays, attrs):
        stated = {member: attrs[key]
                  for member, key in cls._MEDIA_ATTRS.items() if key in attrs}
        media = (MediaTable(**{member: (tuple(np.atleast_1d(value))
                                        if member in ('tops', 'densities')
                                        else value)
                               for member, value in stated.items()})
                 if stated else None)
        tails = None
        tail_attrs = ()
        if 'halfspace_tails' in attrs:
            sides = str(attrs['halfspace_tails']).split()
            tail_attrs = ('halfspace_tails',) + tuple(
                f'{side}_halfspace_k2_{part}'
                for side in sides for part in ('real', 'imag'))
            tails = {side: {
                'k2': complex(attrs[f'{side}_halfspace_k2_real'],
                              attrs[f'{side}_halfspace_k2_imag']),
                'gamma': arrays[f'{side}_halfspace_gamma'],
                'phi': arrays[f'{side}_halfspace_phi']} for side in sides}
        return cls(k=arrays['k'], phi=arrays['phi'], depths=arrays['depth'],
                   group_speeds=arrays.get('group_speeds'), media=media,
                   halfspace_tails=tails,
                   **cls._identity_from_attrs(
                       attrs, tuple(cls._MEDIA_ATTRS.values()) + tail_attrs))

    def _table(self):
        """One row per mode: ``mode`` (1-based), ``k_real`` and ``k_imag``
        (rad/m), ``phase_speed`` (m/s; NaN without a frequency),
        ``group_speed`` (m/s; NaN where the solver reported none, as the
        default ``kraken`` backend never does — :meth:`group_speeds_between`
        gives it from a second solve) and
        ``attenuation_dB_per_km``, the modal decay ``20·log10(e)·|Im(k)|``
        per km: the decay rate :func:`~uacpy.core.acoustics.modal_field`
        applies, which takes ``|Im(k)|`` whichever sign convention the
        solver wrote."""
        k = np.asarray(self.k)
        phase_speed = (np.full(self.n_modes, np.nan) if self.f0 is None
                       else self.phase_speeds)
        group_speed = (np.full(self.n_modes, np.nan)
                       if self.group_speeds is None
                       else np.asarray(self.group_speeds, dtype=float))
        return {
            'mode': np.arange(1, self.n_modes + 1),
            'k_real': np.real(k).astype(float),
            'k_imag': np.imag(k).astype(float),
            'phase_speed': np.asarray(phase_speed, dtype=float),
            'group_speed': group_speed,
            'attenuation_dB_per_km': 20.0 * np.log10(np.e)
            * np.abs(np.imag(k)).astype(float) * 1000.0,
        }

    def _table_units(self):
        return {'mode': '', 'k_real': 'rad/m', 'k_imag': 'rad/m',
                'phase_speed': 'm/s', 'group_speed': 'm/s',
                'attenuation_dB_per_km': 'dB/km'}

    @classmethod
    def from_dict(cls, d: dict) -> "Modes":
        """Rebuild a Modes from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of its
            ``np.savez`` file, which unpickles: load only files you wrote.

        Returns
        -------
        Modes
            As it was written.
        """
        d = cls._unwrap_saved(d, payload=('k', 'phi', 'depths'),
                              required=('group_speeds', 'media',
                                        'halfspace_tails'))
        identity = cls._identity_from_dict(d)
        media = d.get('media')
        if media is not None:
            media = MediaTable.from_dict(media)
        return cls(k=d['k'], phi=d['phi'], depths=d['depths'],
                   group_speeds=d.get('group_speeds'), media=media,
                   halfspace_tails=d.get('halfspace_tails'),
                   **identity)

    def first_n(self, n: int) -> "Modes":
        """Return a Modes holding only the first ``n`` modes.

        ``k[:n]`` and ``phi[:, :n]``, the depths and identity kept; an ``n`` past
        :attr:`n_modes` keeps them all.

        Parameters
        ----------
        n : int
            The modes to keep, at least 1.

        Returns
        -------
        Modes
            The first ``n`` modes.

        Raises
        ------
        ConfigurationError
            An ``n`` that is not an integer, or below 1.
        """
        n = _count(n, 'Modes.first_n')
        if n >= len(self.k):
            return self
        new_k = self.k[:n]
        new_phi = self.phi[:, :n]
        return Modes(
            k=new_k,
            phi=new_phi,
            depths=self.depths,
            group_speeds=(None if self.group_speeds is None
                          else self.group_speeds[:n]),
            media=self.media,
            halfspace_tails=(None if self.halfspace_tails is None else {
                side: dict(tail, gamma=tail['gamma'][:n],
                           phi=tail['phi'][:n])
                for side, tail in self.halfspace_tails.items()}),
            **self.id_kwargs(),
        )

    @property
    def phase_speeds(self) -> np.ndarray:
        """The phase speed ``ω / Re(k)`` of each mode (m/s).

        Raises
        ------
        ConfigurationError
            A set without a frequency (``f0`` None): give ``frequencies=`` to what
            built it.
        """
        if self.f0 is None:
            raise ConfigurationError(
                "Modes.phase_speeds requires frequencies; got None."
            )
        return modal_phase_speeds(self.k, self.f0)

    def group_speeds_between(self, other: "Modes") -> np.ndarray:
        """Return the group speed ``dω/dk`` of each mode by a finite difference with ``other``.

        Second-order accurate at the midpoint frequency, not at either end; the
        step has an accuracy optimum, not the smallest one.

        Parameters
        ----------
        other : Modes
            The modes at a nearby, distinct frequency.

        Returns
        -------
        ndarray
            Group speed (m/s) of the first ``min(self.n_modes, other.n_modes)``
            modes, in the dtype of ``k`` (float32 from a ``.mod`` file).

        Raises
        ------
        ConfigurationError
            A set without a frequency, or both at one frequency.
        """
        f0_self, f0_other = self.f0, other.f0
        if f0_self is None or f0_other is None:
            raise ConfigurationError(
                "Modes.group_speeds_between: both Modes instances must "
                "have a frequency."
            )
        if f0_self == f0_other:
            raise ConfigurationError(
                "Modes.group_speeds_between: requires Modes at two distinct "
                "frequencies."
            )
        n = min(self.n_modes, other.n_modes)
        if n == 0:
            return np.array([])
        # The difference quotient, its storage-resolution notice and its
        # monotonicity refusal are modal_group_speeds's; what this method
        # adds is pairing two Modes and truncating to the shared set.
        #
        # That function REFUSES a k_r that does not rise strictly with
        # frequency, where the quotient would give nan for a flat step and a
        # NEGATIVE speed for a falling one. k_r rises because v_g is an
        # energy-transport speed, so a falling step is bad input and not a
        # cell with no answer; a negative group velocity handed back without
        # comment is the worse of the two.
        lo, hi = ((self, other) if f0_self < f0_other else (other, self))
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.dispersion import modal_group_speeds
        return modal_group_speeds(
            np.array([min(f0_self, f0_other), max(f0_self, f0_other)]),
            k_horizontal=np.stack([np.asarray(lo.k)[:n], np.asarray(hi.k)[:n]]))[0]

    def shapes_at(self, depths, *, outside: str = 'raise') -> np.ndarray:
        """Return the mode shapes interpolated onto ``depths``, ``(n_depths, n_modes)``.

        Never extrapolated; on plain arrays, :func:`uacpy.acoustics.mode_shapes_at`.

        Parameters
        ----------
        depths : float or array_like
            Depths (m).
        outside : {'raise', 'nan'}, optional
            What a depth outside the tabulation gets. Default is ``'raise'``.

        Returns
        -------
        ndarray
            The shapes, NaN outside the tabulation under ``'nan'``.

        Raises
        ------
        ConfigurationError
            A depth outside the tabulation under ``'raise'``; another ``outside``.
        """
        return _mode_shapes_at(self.phi, self.depths, depths,
                               outside=outside, who='Modes.shapes_at')

    def excitation(self, source, *, sound_speed=None) -> np.ndarray:
        """Return the complex excitation of each mode by a Source, ``Σₙ wₙ·φₘ(zₙ)``.

        Exact in the channel, unlike the free-field ``Source.array_factor``; a
        beam pattern multiplies each mode by ``S(θₘ)``,
        ``θₘ = arccos(c / vₚ,ₘ)``.

        Parameters
        ----------
        source : Source
            Its ``depths`` and complex ``weights``; one depth gives its shapes times
            its weight.
        sound_speed : float, optional
            Reference speed (m/s) of the mode angles: the speed at the source, or
            1500.0 as Kraken's ``field.exe``. Default is None: needed with a pattern.

        Returns
        -------
        ndarray
            Complex, shape ``(n_modes,)``, in the shapes' own normalisation.

        Raises
        ------
        ConfigurationError
            A source with a ``beam_pattern`` and no ``sound_speed``; the refusals of
            :meth:`shapes_at` and :meth:`grazing_angles_deg`.

        Warns
        -----
        ValidityWarning
            Modes slower than ``sound_speed``, with no real angle: NaN.
        """
        at_source = _mode_shapes_at(self.phi, self.depths, source.depths,
                                    outside='raise', who='Modes.excitation')
        if getattr(source, 'beam_pattern', None) is None:
            return modal_excitation(at_source, source.weights)
        if sound_speed is None:
            raise ConfigurationError(
                "Modes.excitation: this Source carries a beam_pattern, "
                "which shades the modal excitation at each mode's grazing "
                "angle — so the answer depends on the speed those angles "
                "are measured against. Pass sound_speed= (the speed at the "
                "source depth for the physical angle; 1500.0 for the "
                "angles Kraken's field.exe shades at), or drop the pattern."
            )
        # Kraken's field program shades each mode's coefficient the same way,
        # at its angle against a fixed 1500 m/s (KrakenField/field.f90:203,
        # applied at KrakenField/field.f90:211), with a slower mode at 0°.
        angles = self.grazing_angles_deg(sound_speed)
        undefined = ~np.isfinite(angles)
        if np.any(undefined):
            warnings.warn(
                f"Modes.excitation: {int(np.sum(undefined))} of "
                f"{angles.size} modes have a phase speed below the "
                f"{float(sound_speed):g} m/s reference, so they are "
                f"evanescent there and have no real grazing angle. Their "
                f"excitation is returned as NaN: this method weights a mode "
                f"by the beam pattern at its real grazing angle only. "
                f"(Kraken's field.exe shades every mode slower than its "
                f"1500 m/s reference at S(0°) instead.)",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
        weighted = modal_excitation(
            at_source, source.weights,
            directivity=source.element_directivity(
                np.where(undefined, 0.0, angles)))
        return np.where(undefined, np.nan, weighted)

    def grazing_angles_deg(self, sound_speed: float) -> np.ndarray:
        """Return each mode's grazing angle (deg) against ``sound_speed``.

        ``arccos(c / v_m)``; a mode slower than ``c`` is evanescent there and NaN,
        not clipped onto broadside. On plain arrays,
        :func:`uacpy.acoustics.modal_grazing_angles_deg`.

        Parameters
        ----------
        sound_speed : float
            The speed (m/s) the angles are measured against, positive.

        Returns
        -------
        ndarray
            Angles (deg), shape ``(n_modes,)``.

        Raises
        ------
        ConfigurationError
            A set without a frequency, a ``sound_speed`` not positive.
        """
        if self.f0 is None:
            raise ConfigurationError(
                "Modes.grazing_angles_deg: needs the mode set's frequency; "
                "this Modes has none."
            )
        return _modal_grazing_angles_deg(self.k, self.f0, sound_speed,
                                         who='Modes.grazing_angles_deg')

    @classmethod
    def dispersion(cls, modes_by_frequency) -> "ModeDispersion":
        """Return the phase and group speed of every mode against frequency, from sets at several frequencies.

        Phase speeds are each set's :attr:`phase_speeds`; group speeds a set's own
        ``group_speeds`` where the solver gave them, else
        :meth:`group_speeds_between` of neighbours, placed at their midpoint.

        Parameters
        ----------
        modes_by_frequency : sequence of Modes
            At least two sets at distinct frequencies (``f0``), in any order.

        Returns
        -------
        ModeDispersion
            ``.plot()`` draws the dispersion diagram.

        Raises
        ------
        ConfigurationError
            Fewer than two sets, an item that is not a Modes, a set without a
            frequency, two at one frequency.
        """
        who = 'Modes.dispersion'
        sets = list(modes_by_frequency)
        if len(sets) < 2:
            raise ConfigurationError(
                f"{who}: needs Modes at two or more frequencies — got "
                f"{len(sets)}. Dispersion is a statement about how the modal "
                f"speeds vary with frequency, so one solve cannot show it.")
        for m in sets:
            if not isinstance(m, Modes):
                raise ConfigurationError(
                    f"{who}: expected a sequence of Modes, found "
                    f"{type(m).__name__}.")
            if m.f0 is None:
                raise ConfigurationError(
                    f"{who}: every Modes needs a frequency (f0); one carries "
                    f"none, so it cannot be placed on the frequency axis.")
        sets.sort(key=lambda m: float(m.f0))
        freqs = np.array([float(m.f0) for m in sets])
        if np.any(np.diff(freqs) <= 0):
            raise ConfigurationError(
                f"{who}: frequencies must be distinct, got {freqs}.")
        n_modes = max(m.n_modes for m in sets)
        phase = np.full((freqs.size, n_modes), np.nan)
        points = {}
        for j, m in enumerate(sets):
            phase[j, :m.n_modes] = m.phase_speeds
            reported = getattr(m, 'group_speeds', None)
            between = (m.group_speeds_between(sets[j + 1])
                       if j + 1 < len(sets) else np.array([]))
            for i in range(m.n_modes):
                if reported is not None and np.isfinite(reported[i]):
                    points[(freqs[j], i)] = float(reported[i])
                elif i < between.size:
                    points[(0.5 * (freqs[j] + freqs[j + 1]), i)] = float(
                        between[i])
        group_freqs = np.array(sorted({f for f, _ in points}))
        group = np.full((group_freqs.size, n_modes), np.nan)
        for (f, i), v in points.items():
            group[np.searchsorted(group_freqs, f), i] = v
        first = sets[0]
        return ModeDispersion(frequencies=freqs, phase_speeds=phase,
                              group_frequencies=group_freqs,
                              group_speeds=group, model=first.model,
                              backend=first.backend,
                              model_source_id=first.model_source_id,
                              data_sources=dedupe_records(
                                  record for m in sets
                                  for record in m.data_sources))

    def excitation_pattern(self, source, *, sound_speed=None,
                           env=None) -> "ExcitationPattern":
        """Return what a source array drives, per mode and in free field, on one grazing-angle axis.

        :meth:`excitation` at :meth:`grazing_angles_deg`, beside
        ``max(|P(+θ)|, |P(−θ)|)``, ``P`` the array beam pattern
        (``Source.array_beam_pattern``), or the array factor for omnidirectional
        elements.

        Parameters
        ----------
        source : Source
            The array: its ``depths`` and complex ``weights``.
        sound_speed : float, optional
            Reference speed (m/s) of the grazing angles. Default is None: read
            from ``env`` at the first source depth.
        env : Environment, optional
            Supplies ``sound_speed`` when it is not given. Default is None.

        Returns
        -------
        ExcitationPattern
            ``.plot()`` draws both, each in dB re its own maximum.

        Raises
        ------
        ConfigurationError
            Neither ``sound_speed`` nor ``env``.

        Warns
        -----
        ValidityWarning
            Modes slower than the reference, counted: their angle is NaN.
        """
        who = 'Modes.excitation_pattern'
        if sound_speed is None:
            if env is None:
                raise ConfigurationError(
                    f"{who}: the angle axis is a grazing angle, "
                    f"arccos(c/v_m), so it needs the speed those angles are "
                    f"measured against. Pass sound_speed= (the speed at the "
                    f"source depth), or env= to read it off the profile.",
                    remediation="sound_speed=env.ssp.sound_speed_at("
                                "source.depths[0])")
            z_s = float(np.atleast_1d(source.depths)[0])
            sound_speed = float(np.atleast_1d(env.ssp.sound_speed_at(z_s))[0])
        excitation = np.abs(self.excitation(source, sound_speed=sound_speed))
        angles = self.grazing_angles_deg(sound_speed)
        dropped = int(np.sum(~np.isfinite(angles)))
        # Silent when the source carries a pattern: excitation() has already
        # warned about these same modes against this same reference speed.
        if dropped and getattr(source, 'beam_pattern', None) is None:
            warnings.warn(
                f"{who}: {dropped} of {angles.size} modes have a phase speed "
                f"below the {float(sound_speed):g} m/s reference, so they "
                f"have no real grazing angle there; their angle is NaN. Pass "
                f"sound_speed= (or env=) for the speed at the source depth.",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
        finite = angles[np.isfinite(angles)]
        span = np.linspace(0.0, max(90.0, float(finite.max())
                                    if finite.size else 90.0), 721)
        directional = getattr(source, 'beam_pattern', None) is not None
        pattern = (source.array_beam_pattern if directional
                   else source.array_factor)
        folded = np.maximum(np.abs(pattern(span, sound_speed=sound_speed)),
                            np.abs(pattern(-span, sound_speed=sound_speed)))
        depths = np.atleast_1d(source.depths)
        return ExcitationPattern(
            grazing_angles_deg=angles, excitation=excitation,
            pattern_angles_deg=span, pattern=folded, directional=directional,
            sound_speed=float(sound_speed), n_sources=int(depths.size),
            aperture=float(np.ptp(depths)), model=self.model,
            backend=self.backend,
            model_source_id=self.model_source_id,
            data_sources=self.data_sources)

    def with_attenuation(
        self,
        alpha_dB_per_m: Union[float, np.ndarray],
        *,
        sound_speed_z: Optional[Union[float, np.ndarray]] = None,
        density_z: Optional[Union[float, np.ndarray]] = None,
        bottom=None,
        seafloor_depth: Optional[float] = None,
    ) -> "Modes":
        """Return these modes with the first-order volume-attenuation perturbation as ``Im k``.

        ``Im k = -α_m`` replaces any prior value; the normalisation runs into the
        seabed when a half-space is known, from ``bottom`` or the media table.

        Parameters
        ----------
        alpha_dB_per_m : float or ndarray
            Volume attenuation (dB/m) on ``depths``; a scalar for every depth.
        sound_speed_z : float or ndarray
            ``c(z)`` (m/s) on ``depths``, the profile the modes were computed on, a
            scalar for isovelocity; required, as every ``α_m`` scales as ``1/c``.
        density_z : float or ndarray, optional
            ``ρ(z)`` (g/cm³) on ``depths``. Default is None: ``media.water_density``,
            else ``DEFAULT_WATER_DENSITY``.
        bottom : BoundaryProperties or Bottom, optional
            The half-space under the water (``env.bottom`` when range-independent
            and unlayered), adding the tail and seabed-loss terms. Default is None:
            the media table's.
        seafloor_depth : float, optional
            Seafloor depth (m) ``depths[-1]`` is checked against (0.1 %) with
            ``bottom``. Default is None: unchecked, with a warning.

        Returns
        -------
        Modes
            A new set with the perturbed ``k`` and no ``halfspace_tails``.

        Raises
        ------
        ConfigurationError
            ``sound_speed_z`` missing; a set without a positive finite frequency;
            an argument not one per depth; a ``bottom`` that is no half-space (a
            layered or range-dependent Bottom, a reflection-table seabed); a
            ``seafloor_depth`` not positive and finite or past the tabulation.

        Warns
        -----
        NumericsWarning
            A depth-varying ``α/c`` on a depth axis coarse for the shortest
            vertical wavelength; shapes non-zero at the deepest depth with no
            half-space known (the water term alone, an upper bound).
        FallbackWarning
            ``bottom`` without ``seafloor_depth``: the depth its term was read at.
        ValidityWarning
            Leaky modes, which get no tail term (naming ``k_b``); modes with
            ``Re k <= 0`` or a non-positive normalisation, NaN.

        Notes
        -----
        ``alpha_dB_per_m`` need not be what the solver applied: build it from the
        run's law,
        ``absorption.table(modes.f0, modes.depths, units='dB/m').data[:, 0]``.
        """
        # The whole perturbation — the integrals, the seabed tail, the
        # trapped/leaky split and its three warnings — is
        # acoustics.modal_attenuation's. What this method adds is reading
        # its own k/phi/depths/f0 and re-wrapping the result as a Modes.
        if density_z is None:
            density_z = (DEFAULT_WATER_DENSITY if self.media is None
                         else self.media.water_density)
        # Without bottom=, the fluid half-space the media table records
        # (speed, density, attenuation) gives both the normalisation tail
        # and the seabed-loss term when it lies directly under the water
        # column and the tabulation reaches it.
        media = self.media
        if (bottom is None and media is not None
                and media.halfspace_sound_speed is not None
                and media.halfspace_density is not None
                and media.halfspace_attenuation is not None
                and media.bottom_depth is not None
                and (media.tops is None or len(media.tops) == 1)
                and np.isclose(self.depths[-1], media.bottom_depth,
                               rtol=1e-3)):
            bottom = BoundaryProperties(
                acoustic_type='half-space',
                sound_speed=media.halfspace_sound_speed,
                density=media.halfspace_density,
                attenuation=media.halfspace_attenuation)
            if seafloor_depth is None:
                seafloor_depth = media.bottom_depth
        alpha_m = _modal_attenuation(
            self.k, self.phi, self.depths, alpha_dB_per_m,
            frequency=self.f0, sound_speed_z=sound_speed_z,
            density_z=density_z, bottom=bottom,
            seafloor_depth=seafloor_depth,
            who="Modes.with_attenuation")
        kr = np.real(self.k)
        new_k = kr - 1j * alpha_m
        # halfspace_tails is not carried: its gamma was formed from the k
        # this perturbation replaces.
        return Modes(
            k=new_k, phi=self.phi, depths=self.depths,
            # The solver's group speed survives: this perturbation moves the
            # IMAGINARY part of k, and first_n keeps it too, so the attribute
            # is there whichever method made the set.
            group_speeds=self.group_speeds,
            media=self.media,
            **self.id_kwargs(),
        )

    def modal_pressure_field(
        self,
        *,
        source_depth: float,
        receiver_depths: np.ndarray,
        ranges: np.ndarray,
        source_density: Optional[float] = None,
        form: str = 'asymptotic',
    ) -> "Field":
        """Return the coherent complex pressure of the modal sum.

        The asymptotic far-field sum the engines use, or the exact Hankel sum;
        an ``Im k`` from :meth:`with_attenuation` is honoured, and ``√k`` is the
        complex root.

        Parameters
        ----------
        source_depth : float
            Source depth (m), inside the tabulation.
        receiver_depths : array_like
            Receiver depths (m); NaN outside the tabulation.
        ranges : array_like
            Ranges (m).
        source_density : float, optional
            ``ρ(z_s)`` (g/cm³) the modes were normalised in; 1.0 reproduces
            ``field.exe``. Default is None: the media table's, else the water's.
        form : {'asymptotic', 'hankel'}, optional
            The far-field sum, or the exact one, which holds near the source.
            Default is ``'asymptotic'``.

        Returns
        -------
        Field
            Complex pressure on ``(depth, range)``, ``'travelling_wave'``, as
            Kraken's ``COHERENT_TL`` of the same modes.

        Raises
        ------
        ConfigurationError
            An empty mode set, a ``source_depth`` outside the tabulation, another
            ``form``.

        Warns
        -----
        ValidityWarning
            Receiver depths outside the tabulation, returned as NaN.
        """
        if self.n_modes == 0:
            raise ConfigurationError(
                "Modes.modal_pressure_field: the mode set is empty (0 trapped "
                "modes). Below the waveguide's modal cutoff there is no "
                "propagating field to sum — raise the frequency, deepen the "
                "waveguide, or use a full-field model (Scooter/RAM).")
        z_s = float(source_depth)
        z_r = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
        r = np.atleast_1d(np.asarray(ranges, dtype=float))

        # ``kraken.f90:573,598`` tabulates the modes on ``zTab`` — the merged
        # source/receiver depth vector the deck asked for — so ``self.depths``
        # is exactly where phi is known. Outside it there is no mode shape to
        # interpolate: ``np.interp`` would hold the end value flat, which is
        # neither the shape nor the evanescent tail the half-space carries, and
        # would report a plausible number for a depth this mode set never
        # covered. (AT is no better off the end — ``misc/calculateweights.f90:43-49``
        # stops its bracket search at ``L < Nx-1`` and extrapolates linearly —
        # and neither code carries the half-space wavenumber needed for the
        # true ``exp(-gamma_m (z-D))`` tail.) Follow uacpy's depth policy: a
        # receiver below the resolvable domain is accepted as no-data, a
        # source there is fatal because it defines the field.
        who = 'Modes.modal_pressure_field'
        # The source defines the excitation, so outside the tabulation it is
        # fatal; a receiver there is a no-data cell.
        phi_zs = _mode_shapes_at(self.phi, self.depths, z_s, outside='raise',
                                 who=f"{who} (source_depth={z_s:g} m)")[0]
        phi_zr = _mode_shapes_at(self.phi, self.depths, z_r,
                                 outside='nan', who=who)
        outside = np.isnan(phi_zr).all(axis=1)
        if np.any(outside):
            z_lo, z_hi = float(self.depths[0]), float(self.depths[-1])
            warnings.warn(
                f"Modes.modal_pressure_field: {int(outside.sum())} of "
                f"{z_r.size} receiver depths fall outside the tabulated mode "
                f"depths [{z_lo:g}, {z_hi:g}] m and are returned as NaN; the "
                f"mode shapes are not defined there.",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
            # Zeroed for the sum and masked to NaN after it.
            phi_zr = np.where(outside[:, None], 0.0, phi_zr)
        # The sum itself — the Im(k) sign forcing, the complex sqrt, the
        # mode-axis contraction and the prefactor — is modal_field's. What
        # this method adds is the depth interpolation above, the
        # out-of-tabulation masking below and the Field re-wrap.
        if source_density is None:
            source_density = (DEFAULT_WATER_DENSITY if self.media is None
                              else self.media.density_at(z_s))
        P = modal_field(self.k, phi_zs, phi_zr, r,
                        source_density=source_density, form=form)
        P[outside, :] = np.nan
        id_kwargs = self.id_kwargs()
        id_kwargs['backend'] = 'modal_sum'
        id_kwargs['source_depths'] = np.array([z_s])
        # The sum is written in AT's e^{i(ωt − k r)} convention (above), the
        # travelling-wave form Kraken's own COHERENT_TL field is stamped
        # with, so the two carry one phase reference.
        id_kwargs['phase_reference'] = PhaseReference.TRAVELLING_WAVE
        return Field(
            data=P,
            coords={'depth': z_r, 'range': r},
            **id_kwargs,
        )


@dataclass(frozen=True, eq=False)
class ModeDispersion(ExportRecord):
    """Phase and group speed of every mode against frequency, what :meth:`uacpy.Modes.dispersion` returns.

    Parameters
    ----------
    frequencies : ndarray
        The sets' frequencies (Hz), increasing, shape ``(n_f,)``.
    phase_speeds : ndarray
        Phase speed (m/s) of mode ``m`` in column ``m - 1``, shape
        ``(n_f, n_modes)``; NaN below the mode's cutoff.
    group_frequencies : ndarray
        Where the group speeds sit (Hz), shape ``(n_g,)``: a set's frequency,
        or a pair's midpoint.
    group_speeds : ndarray
        Group speed (m/s), shape ``(n_g, n_modes)``; NaN where none is known.
    model : str, optional
        The engine the modes came from, for the figure's credit. Default is
        ``''``.
    backend : str, optional
        Its backend, for the credit. Default is None.
    model_source_id : str, optional
        Its engine id, for the credit. Default is None.
    data_sources : tuple of DataProvenance, optional
        Every set's data records, each once, which the figure credits. Default
        is ().

    See Also
    --------
    uacpy.Modes.dispersion : What builds it.
    uacpy.plot.plot_dispersion : The diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> dispersion = uacpy.Modes.dispersion(
    ...     [pekeris_modes(env, f) for f in (100.0, 120.0)])
    >>> dispersion.phase_speeds.shape, dispersion.group_frequencies.tolist()
    ((2, 8), [110.0])
    """

    frequencies: np.ndarray
    phase_speeds: np.ndarray
    group_frequencies: np.ndarray
    group_speeds: np.ndarray
    model: str = ''
    backend: Optional[str] = None
    model_source_id: Optional[str] = None
    data_sources: tuple = ()

    _ARRAY_FIELDS = ('frequencies', 'phase_speeds', 'group_frequencies',
                     'group_speeds')
    _REPR_UNITS = {'phase_speeds': 'm/s', 'group_frequencies': 'Hz',
                   'group_speeds': 'm/s'}
    _XARRAY_FIELDS = {'frequency': 'frequencies',
                      'group_frequency': 'group_frequencies',
                      'phase_speed': 'phase_speeds',
                      'group_speed': 'group_speeds'}

    def __post_init__(self):
        object.__setattr__(self, 'data_sources', coerce_data_sources(
            self.data_sources, 'ModeDispersion data_sources'))
        super().__post_init__()

    def _payload(self):
        return {'phase_speed': (self.phase_speeds, ('frequency', 'mode'),
                                'm/s'),
                'group_speed': (self.group_speeds, ('group_frequency',
                                                    'mode'), 'm/s')}

    def _coords(self):
        return {'frequency': (self.frequencies, 'Hz'),
                'group_frequency': (self.group_frequencies, 'Hz'),
                'mode': (np.arange(1, self.phase_speeds.shape[1] + 1), '')}

    @property
    def n_modes(self) -> int:
        """The number of modes, the columns of ``phase_speeds``."""
        return int(self.phase_speeds.shape[1])

    def plot(self, **kwargs):
        """Draw the dispersion diagram with :func:`uacpy.plot.plot_dispersion`.

        Parameters
        ----------
        **kwargs
            Passed to it.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_dispersion')(self, **kwargs)


@dataclass(frozen=True, eq=False)
class ExcitationPattern(ExportRecord):
    """A source array's modal excitation and folded free-field pattern, what :meth:`uacpy.Modes.excitation_pattern` returns.

    Parameters
    ----------
    grazing_angles_deg : ndarray
        Each mode's grazing angle (deg), shape ``(n_modes,)``; NaN for a mode
        evanescent at the reference speed.
    excitation : ndarray
        ``|Σₙ wₙ·φₘ(zₙ)|`` per mode, in the shapes' normalisation.
    pattern_angles_deg : ndarray
        Grazing angles (deg) of the free-field pattern, from 0.
    pattern : ndarray
        ``max(|P(+θ)|, |P(−θ)|)``: the array beam pattern when
        ``directional``, the array factor otherwise.
    directional : bool
        Whether the elements carry a beam pattern.
    sound_speed : float
        The reference speed (m/s) of the angles.
    n_sources : int
        The elements in the array.
    aperture : float
        The array's vertical extent (m).
    model : str, optional
        The engine the modes came from, for the figure's credit. Default is
        ``''``.
    backend : str, optional
        Its backend, for the credit. Default is None.
    model_source_id : str, optional
        Its engine id, for the credit. Default is None.
    data_sources : tuple of DataProvenance, optional
        The modes' data records, which the figure credits. Default is ().

    See Also
    --------
    uacpy.Modes.excitation_pattern : What builds it.
    uacpy.plot.plot_mode_excitation : The figure.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0, depths=np.linspace(0.0, 100.0, 201))
    >>> array = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0)
    >>> pattern = modes.excitation_pattern(array, sound_speed=1500.0)
    >>> pattern.n_sources, pattern.aperture, pattern.excitation.shape
    (2, 20.0, (6,))
    """

    grazing_angles_deg: np.ndarray
    excitation: np.ndarray
    pattern_angles_deg: np.ndarray
    pattern: np.ndarray
    directional: bool
    sound_speed: float
    n_sources: int
    aperture: float
    model: str = ''
    backend: Optional[str] = None
    model_source_id: Optional[str] = None
    data_sources: tuple = ()

    _ARRAY_FIELDS = ('grazing_angles_deg', 'excitation', 'pattern_angles_deg',
                     'pattern')
    _REPR_UNITS = {'grazing_angles_deg': 'deg', 'pattern_angles_deg': 'deg',
                   'sound_speed': 'm/s', 'aperture': 'm'}
    _XARRAY_FIELDS = {'grazing_angle_deg': 'grazing_angles_deg',
                      'excitation': 'excitation',
                      'pattern_angle_deg': 'pattern_angles_deg',
                      'pattern': 'pattern'}

    def __post_init__(self):
        object.__setattr__(self, 'data_sources', coerce_data_sources(
            self.data_sources, 'ExcitationPattern data_sources'))
        super().__post_init__()

    def _payload(self):
        return {'grazing_angle_deg': (self.grazing_angles_deg, ('mode',), 'deg'),
                'excitation': (self.excitation, ('mode',), ''),
                'pattern': (self.pattern, ('pattern_angle_deg',), '')}

    def _coords(self):
        return {'mode': (np.arange(1, self.excitation.size + 1), ''),
                'pattern_angle_deg': (self.pattern_angles_deg, 'deg')}

    def plot(self, **kwargs):
        """Draw the excitation and the pattern with :func:`uacpy.plot.plot_mode_excitation`.

        Parameters
        ----------
        **kwargs
            Passed to it.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_mode_excitation')(self, **kwargs)
