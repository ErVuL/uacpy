"""Reflection-coefficient result type, and the plane-wave bottom loss of a
seabed (:func:`bottom_loss_curve`) built as one."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
from typing import Optional, Sequence

from uacpy.core.acoustics.boundaries import critical_angle_deg, reflection_coeff
from uacpy.core.acoustics.levels import transmission_loss_dB
from uacpy.core._grid import resample_along_axis
from uacpy.core.bottom import Bottom
from uacpy.core.constants import (DEFAULT_SOUND_SPEED,
                                  DEFAULT_WATER_DENSITY)
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP

from uacpy.core.results._base import (PhaseReference, Result, _integer_index,
                                      coordinate_axis)
from uacpy.core.results.quantities import coordinate_unit


class ReflectionCoefficient(Result):
    """Angle-dependent reflection coefficient ``R(θ)`` or ``R(θ, f)``, as Bounce and OASR produce it.

    A bottom or top table: ``magnitude`` and ``phase`` 1-D, or 2-D over
    frequency, on one 1-D angle axis, the phase in the travelling-wave
    convention.

    Parameters
    ----------
    angles_deg : array_like
        Grazing angles (deg), 1-D, finite.
    magnitude : array_like
        ``|R|``, shape ``(n_angles,)`` or ``(n_angles, n_frequencies)``, real,
        non-negative; not bounded by 1 on a transmission table.
    phase : array_like
        Phase (rad), the shape of ``magnitude``, real and unwrapped; positive
        below the critical angle of a lossy fluid half-space.
    reflection_type : str, optional
        What the magnitude column is, OASR's name (``'P-P'``,
        ``'transmission'``). Default is None: a reflection coefficient.
    critical_angle_deg : float, optional
        The boundary's compressional critical grazing angle (deg), NaN for one
        slower than the water. Default is None: not known.
    **kwargs
        The identity keywords of :class:`~uacpy.Result`: ``frequencies`` (Hz)
        required for a 2-D table; ``phase_reference`` ``'travelling_wave'``.

    Raises
    ------
    ConfigurationError
        ``metadata.restates_field`` (``reflection_type`` or
        ``critical_angle_deg`` in ``metadata``); without a code, a complex
        magnitude or phase, a non-finite angle, a negative magnitude, lengths
        or shapes that disagree, a 2-D table without ``frequencies`` or with
        another count, an array neither 1-D nor 2-D; and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.acoustics.bottom_loss_curve : The table of a seabed, computed.
    uacpy.io.read_reflection_coefficient : A table read from a file.

    Examples
    --------
    >>> import uacpy
    >>> table = uacpy.ReflectionCoefficient(angles_deg=[10.0, 20.0, 30.0],
    ...                                     magnitude=[0.5, 0.1, 0.01],
    ...                                     phase=[0.0, 0.0, 0.0])
    >>> table.dB.round(2).tolist(), table.at(angle_deg=19.0).angles_deg.tolist()
    ([6.02, 20.0, 40.0], [20.0])
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_reflection_coefficient'

    def __init__(
        self,
        *,
        angles_deg: np.ndarray,
        magnitude: np.ndarray,
        phase: np.ndarray,
        reflection_type: Optional[str] = None,
        critical_angle_deg: Optional[float] = None,
        **kwargs,
    ):
        # What the column is belongs to the table; a metadata entry
        # naming it would be a second decider.
        carried = sorted({'reflection_type', 'critical_angle_deg'}
                         & set(kwargs.get('metadata') or {}))
        if carried:
            raise ConfigurationError(
                f"ReflectionCoefficient: metadata carries {carried}, which "
                f"are attributes of the table, not metadata.",
                remediation="Pass them as keywords: ReflectionCoefficient("
                            "..., " + ", ".join(f"{k}=..." for k in carried)
                            + ").",
                code='metadata.restates_field', parameter='metadata')
        kwargs.setdefault('phase_reference', PhaseReference.TRAVELLING_WAVE)
        super().__init__(**kwargs)
        self._reflection_type = (None if reflection_type is None
                                 else str(reflection_type))
        self._critical_angle = (None if critical_angle_deg is None
                                else float(critical_angle_deg))
        # A complex ``magnitude`` — the form reflection_coeff returns and
        # ``coefficient`` hands back — cast to float keeps its REAL part (not
        # |R|) and drops the phase with only numpy's ComplexWarning, naming
        # neither this class nor the remedy.
        for name, value in (('magnitude', magnitude), ('phase', phase)):
            if np.iscomplexobj(value):
                raise ConfigurationError(
                    f"ReflectionCoefficient: {name} is complex; magnitude is "
                    f"|R| and phase its phase (radians), both real.",
                    remediation="For a complex coefficient use "
                                "ReflectionCoefficient.from_complex(angles_deg, "
                                "coefficient, frequencies=...).")
        # Copy on ingest (small arrays) so caller-side mutation can't corrupt
        # this result.
        self.angles_deg = np.atleast_1d(np.array(angles_deg, dtype=float))
        self.magnitude = np.array(magnitude, dtype=float)
        self.phase = np.array(phase, dtype=float)
        if not np.all(np.isfinite(self.angles_deg)):
            raise ConfigurationError(
                "ReflectionCoefficient: angles_deg holds a non-finite angle; every "
                "row of the table needs the grazing angle it is tabulated at.")
        if np.any(self.magnitude < 0.0):
            raise ConfigurationError(
                "ReflectionCoefficient: magnitude holds a negative value; "
                "a sign belongs in phase (a phase of pi).",
                remediation="For a signed or complex coefficient use "
                            "ReflectionCoefficient.from_complex(angles_deg, "
                            "coefficient, frequencies=...).")
        if self.magnitude.ndim == 1:
            self.magnitude = self.magnitude.reshape(-1)
            self.phase = self.phase.reshape(-1)
            if not (len(self.angles_deg) == len(self.magnitude) == len(self.phase)):
                raise ConfigurationError(
                    f"ReflectionCoefficient: angles_deg/magnitude/phase length mismatch "
                    f"({len(self.angles_deg)}, {len(self.magnitude)}, {len(self.phase)})"
                )
        elif self.magnitude.ndim == 2:
            if self.magnitude.shape != self.phase.shape:
                raise ConfigurationError(
                    f"ReflectionCoefficient: magnitude.shape "
                    f"{self.magnitude.shape} != phase.shape {self.phase.shape}."
                )
            if self.magnitude.shape[0] != len(self.angles_deg):
                raise ConfigurationError(
                    f"ReflectionCoefficient.magnitude: axis 0 "
                    f"({self.magnitude.shape[0]}) must equal len(angles_deg) "
                    f"({len(self.angles_deg)})"
                )
            if self.frequencies is None:
                raise ConfigurationError(
                    "ReflectionCoefficient: a 2-D magnitude requires frequencies=."
                )
            if self.magnitude.shape[1] != len(self.frequencies):
                raise ConfigurationError(
                    f"ReflectionCoefficient.magnitude: axis 1 ({self.magnitude.shape[1]}) "
                    f"must equal len(frequencies) ({len(self.frequencies)})"
                )
        else:
            raise ConfigurationError(
                f"ReflectionCoefficient.magnitude: must be 1-D or 2-D; "
                f"got shape {self.magnitude.shape}."
            )

    @classmethod
    def from_complex(cls, angles_deg, coefficient, frequencies=None, *,
                     critical_angle_deg: Optional[float] = None
                     ) -> "ReflectionCoefficient":
        """Build a table from the complex coefficient ``|R| e^{iφ}``.

        ``magnitude`` is its modulus and ``phase`` its angle unwrapped along
        ``angles_deg`` (per column), the form :meth:`eval` interpolates;
        :attr:`coefficient` gives it back.

        Parameters
        ----------
        angles_deg : array_like
            Grazing angles (deg), shape ``(n_angles,)``.
        coefficient : array_like
            The complex coefficient, ``(n_angles,)`` or ``(n_angles, n_frequencies)``,
            travelling-wave: conjugate an ``exp(-iωt)`` one first.
        frequencies : array_like, optional
            Frequencies (Hz), required for a 2-D table. Default is None.
        critical_angle_deg : float, optional
            The boundary's critical grazing angle (deg), when known. Default is
            None.

        Returns
        -------
        ReflectionCoefficient
            The table.

        Raises
        ------
        ConfigurationError
            The constructor's refusals.
        """
        coefficient = np.asarray(coefficient)
        return cls(angles_deg=angles_deg, magnitude=np.abs(coefficient),
                   phase=np.unwrap(np.angle(coefficient), axis=0),
                   frequencies=frequencies, critical_angle_deg=critical_angle_deg)

    @classmethod
    def stack(cls, tables: Sequence["ReflectionCoefficient"], *,
              angles_deg=None) -> "ReflectionCoefficient":
        """Join narrowband tables, one per frequency, into one broadband table ``R(θ, f)``.

        Columns are sorted by frequency; the result keeps the first table's
        identity, the ``reflection_type`` they share, and the
        ``critical_angle_deg`` all carry, else none.

        Parameters
        ----------
        tables : sequence of ReflectionCoefficient
            Two or more narrowband tables at distinct frequencies (several Bounce
            or OASR runs).
        angles_deg : array_like, optional
            Grazing angles (deg) to read each table at, magnitude and unwrapped
            phase linearly. Default is None: the tables' shared axis.

        Returns
        -------
        ReflectionCoefficient
            The broadband table; ``.plot()`` draws ``|R|(θ, f)``.

        Raises
        ------
        ConfigurationError
            Fewer than two tables, a table that is not narrowband or has no single
            frequency, tables on other angles without ``angles_deg``, an angle
            outside a table, two ``reflection_type``, a frequency twice.
        """
        tables = list(tables)
        who = 'ReflectionCoefficient.stack'
        if len(tables) < 2:
            raise ConfigurationError(
                f"{who}: needs two or more narrowband tables; got "
                f"{len(tables)}.")
        for i, t in enumerate(tables):
            if not isinstance(t, ReflectionCoefficient) or t.is_broadband:
                raise ConfigurationError(
                    f"{who}: table {i} is not a narrowband "
                    f"ReflectionCoefficient.",
                    remediation="Pick one frequency of a broadband table "
                                "first: rc.at(frequency=f).")
            if t.frequencies is None or np.size(t.frequencies) != 1:
                raise ConfigurationError(
                    f"{who}: table {i} holds no single frequency "
                    f"(frequencies={t.frequencies}); a column of R(θ, f) "
                    f"needs its frequency.")
            if angles_deg is None and not (
                    t.angles_deg.shape == tables[0].angles_deg.shape
                    and np.array_equal(t.angles_deg, tables[0].angles_deg)):
                raise ConfigurationError(
                    f"{who}: table {i} is on other grazing angles than "
                    f"table 0; the columns of R(θ, f) share one angle axis.",
                    remediation="Pass angles_deg= to read every table on one "
                                "grid, or run every frequency on one.")
            if angles_deg is not None:
                grid = np.asarray(angles_deg, dtype=float)
                if (grid.min() < t.angles_deg.min()
                        or grid.max() > t.angles_deg.max()):
                    raise ConfigurationError(
                        f"{who}: angles_deg= spans {grid.min():g}-"
                        f"{grid.max():g}°, beyond table {i}'s "
                        f"{t.angles_deg.min():g}-{t.angles_deg.max():g}°; a table "
                        f"is read inside its own angles only.")
            if t.reflection_type != tables[0].reflection_type:
                raise ConfigurationError(
                    f"{who}: table {i} is a {t.reflection_type!r} table and "
                    f"table 0 a {tables[0].reflection_type!r} one; one "
                    f"quantity per table.")
        freqs = np.array([float(np.atleast_1d(t.frequencies)[0])
                          for t in tables])
        if np.unique(freqs).size != freqs.size:
            raise ConfigurationError(
                f"{who}: two tables share a frequency ({freqs.tolist()} "
                f"Hz); one column per frequency.")
        order = np.argsort(freqs)
        critical = {t.critical_angle_deg for t in tables}
        first = tables[0]
        if angles_deg is None:
            grid = first.angles_deg
            columns = [(tables[i].magnitude, tables[i].phase) for i in order]
        else:
            grid = np.asarray(angles_deg, dtype=float)
            columns = [(resample_along_axis(tables[i].magnitude,
                                            tables[i].angles_deg, grid),
                        resample_along_axis(tables[i].phase,
                                            tables[i].angles_deg, grid))
                       for i in order]
        return cls(angles_deg=grid,
                   magnitude=np.column_stack([m for m, _ in columns]),
                   phase=np.column_stack([p for _, p in columns]),
                   reflection_type=first.reflection_type,
                   critical_angle_deg=(critical.pop() if len(critical) == 1
                                       else None),
                   **dict(first.id_kwargs(), frequencies=freqs[order]))

    @property
    def reflection_type(self) -> Optional[str]:
        """What the magnitude column is, OASR's ``reflection_type`` (``'P-P'``, ``'transmission'``), or None.

        None is a reflection coefficient (Bounce, a table built by hand); a
        ``'transmission'`` table is not bounded by 1.
        """
        return self._reflection_type

    @property
    def critical_angle_deg(self) -> Optional[float]:
        """The boundary's compressional critical grazing angle (deg), ``arccos(c_water / c_boundary)``, or None.

        NaN for a boundary slower than the water, None when not known;
        ``plot(mark_critical=True)`` marks it on the loss view.
        """
        return self._critical_angle

    @property
    def n_angles(self) -> int:
        """The number of grazing angles."""
        return len(self.angles_deg)

    @property
    def is_broadband(self) -> bool:
        """Whether the table has a frequency axis: ``magnitude`` is 2-D."""
        return self.magnitude.ndim == 2

    @property
    def coefficient(self) -> np.ndarray:
        """The complex coefficient ``|R| exp(iφ)``, of the shape of ``magnitude``.

        Travelling-wave, so it compares with :func:`uacpy.acoustics.reflection_coeff`
        and sums coherently with an engine's field.
        """
        return self.magnitude * np.exp(1j * self.phase)

    @property
    def dB(self) -> np.ndarray:
        """The reflection loss ``-20 log10 |R|`` (dB), of the shape of ``magnitude``.

        ``+inf`` where ``|R| = 0``, as :func:`uacpy.acoustics.transmission_loss_dB`
        gives it; negative where a transmission table exceeds 1.
        """
        return transmission_loss_dB(self.magnitude)

    def _repr_bits(self) -> list:
        return [coordinate_axis('angle_deg', self.angles_deg), self.reflection_type]

    def to_dict(self) -> dict:
        """Return this table as plain arrays and the identity, as ``Field.to_dict`` writes it.

        ``angles_deg`` (deg), ``magnitude``, ``phase`` (rad) and
        :attr:`reflection_type`. ``np.savez(f, **d)`` stores it; ``np.load(f, allow_pickle=True)``
        unpickles, so load only files you wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            Rebuilt by :meth:`from_dict`.
        """
        return {
            'angles_deg': self.angles_deg.copy(),
            'magnitude': self.magnitude.copy(),
            'phase': self.phase.copy(),
            'reflection_type': self._reflection_type,
            'critical_angle_deg': self._critical_angle,
            **self._identity_dict(),
        }

    def _axes(self):
        return (('angle_deg', 'frequency') if self.magnitude.ndim == 2
                else ('angle_deg',))

    def _payload(self):
        return {'magnitude': (self.magnitude, self._axes(), ''),
                'phase': (self.phase, self._axes(), 'rad')}

    def _coords(self):
        coords = {'angle_deg': (self.angles_deg, coordinate_unit('angle_deg'))}
        if self.magnitude.ndim == 2:
            coords['frequency'] = (self.frequencies,
                                   coordinate_unit('frequency'))
        return coords

    def _table(self):
        """Long form: one row per angle (per angle and frequency for a
        broadband table), columns ``angle_deg``, ``frequency`` (Hz, a
        broadband table only), ``magnitude`` and ``phase`` (rad)."""
        if self.magnitude.ndim == 1:
            return {'angle_deg': self.angles_deg.copy(),
                    'magnitude': self.magnitude.copy(),
                    'phase': self.phase.copy()}
        n_f = len(self.frequencies)
        return {'angle_deg': np.repeat(self.angles_deg, n_f),
                'frequency': np.tile(np.asarray(self.frequencies), len(self.angles_deg)),
                'magnitude': self.magnitude.ravel().copy(),
                'phase': self.phase.ravel().copy()}

    def _export_attrs(self):
        attrs = super()._export_attrs()
        if self._reflection_type is not None:
            attrs['reflection_type'] = self._reflection_type
        if self._critical_angle is not None:
            attrs['critical_angle_deg'] = self._critical_angle
        return attrs

    @classmethod
    def _from_export(cls, arrays, attrs):
        return cls(angles_deg=arrays['angle_deg'], magnitude=arrays['magnitude'],
                   phase=arrays['phase'],
                   reflection_type=attrs.get('reflection_type'),
                   critical_angle_deg=attrs.get('critical_angle_deg'),
                   **cls._identity_from_attrs(
                       attrs, ('reflection_type', 'critical_angle_deg')))

    @classmethod
    def from_dict(cls, d: dict) -> "ReflectionCoefficient":
        """Rebuild a ReflectionCoefficient from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of its
            ``np.savez`` file, which unpickles: load only files you wrote.

        Returns
        -------
        ReflectionCoefficient
            As it was written.
        """
        d = cls._unwrap_saved(d, payload=('angles_deg', 'magnitude', 'phase'),
                              required=('reflection_type', 'critical_angle_deg'))
        identity = cls._identity_from_dict(d)
        return cls(angles_deg=d['angles_deg'], magnitude=d['magnitude'], phase=d['phase'],
                   reflection_type=d['reflection_type'],
                   critical_angle_deg=d['critical_angle_deg'], **identity)

    def at(self, **kwargs) -> "ReflectionCoefficient":
        """Select the nearest sample on ``angle_deg`` and/or ``frequency``.

        One frequency drops the frequency axis; one angle keeps ``angles_deg`` as a
        length-1 axis, the table being anchored on its angles, unlike ``Field.at``.

        Parameters
        ----------
        **kwargs
            ``angle_deg=`` (deg) and/or ``frequency=`` (Hz, a broadband table
            only), one finite real number each.

        Returns
        -------
        ReflectionCoefficient
            The slice, its ``angles_deg`` the angle used.

        Raises
        ------
        ConfigurationError
            An unknown axis, ``frequency=`` on a narrowband table, a label that is not one finite real number.

        Warns
        -----
        FallbackWarning
            An ``angle_deg`` outside the table: the end value is held.
        """
        angle, frequency = self._resolve_axes(kwargs, 'at')
        return self._select(angle, frequency, method='nearest',
                            who='ReflectionCoefficient.at')

    def isel(self, **kwargs) -> "ReflectionCoefficient":
        """Select a sample by integer index on each named axis, as :meth:`at` does by label.

        Parameters
        ----------
        **kwargs
            ``angle_deg=`` and/or ``frequency=``, integer indices.

        Returns
        -------
        ReflectionCoefficient
            As :meth:`at` returns it.

        Raises
        ------
        ConfigurationError
            An unknown axis, ``frequency=`` on a narrowband table, an index that
            is not an integer.
        """
        angle, frequency = self._resolve_axes(kwargs, 'isel')
        return self._index_select(angle, frequency)

    def eval(self, **kwargs) -> "ReflectionCoefficient":
        """Interpolate a slice on ``angle_deg`` and/or ``frequency``, as :meth:`at` selects one.

        The ends are held. The phase is interpolated as a plain column, so it must
        already be unwrapped.

        Parameters
        ----------
        **kwargs
            ``angle_deg=`` and ``frequency=`` as :meth:`at` takes them, and
            ``method=``: ``'linear'`` (the default), ``'nearest'`` or ``'cubic'``.

        Returns
        -------
        ReflectionCoefficient
            The slice, its ``angles_deg`` the angle used.

        Raises
        ------
        ConfigurationError
            An unknown axis, ``frequency=`` on a narrowband table, a label that is not one finite real number.

        Warns
        -----
        FallbackWarning
            An ``angle_deg`` outside the table: the end value is held.
        """
        method = kwargs.pop('method', 'linear')
        angle, frequency = self._resolve_axes(kwargs, 'eval')
        return self._select(angle, frequency, method=method,
                            who='ReflectionCoefficient.eval')

    def _resolve_axes(self, kwargs, who):
        valid = {'angle_deg', 'frequency'}
        unknown = sorted(set(kwargs) - valid)
        if unknown:
            raise ConfigurationError(
                f"ReflectionCoefficient.{who}: unknown axis {unknown}; "
                f"available: ['angle_deg', 'frequency']."
            )
        angle = kwargs.get('angle_deg')
        frequency = kwargs.get('frequency')
        if frequency is not None and not self.is_broadband:
            raise ConfigurationError(
                f"ReflectionCoefficient.{who}: frequency= requires a broadband "
                f"(2-D) reflection coefficient."
            )
        # Holding the end value matches every other carrier's eval, but it is
        # not what a solver reading the same table does: RefCoef.f90 sets
        # R = 0 and phi = 0 both below the table (``:139-140``) and above it
        # (``:146-147``), killing the ray.
        # Warn rather than return 0 — a lone carrier with a different
        # extrapolation rule would be a worse trap, and 0 is AT's kill
        # convention, not a claim about R at that angle.
        # ``isel``'s angle_deg is a positional index, not degrees, so the
        # comparison below is meaningless there. A label is checked (one
        # real finite number, the rule every selection shares) before the
        # warning speaks of it.
        if who == 'isel':
            return angle, frequency
        from uacpy.core._grid import finite_scalar_label
        if frequency is not None:
            finite_scalar_label(frequency, 'frequency',
                                who=f"ReflectionCoefficient.{who}",
                                coords=self.frequencies)
        if angle is not None:
            a = finite_scalar_label(angle, 'angle_deg',
                                    who=f"ReflectionCoefficient.{who}",
                                    coords=self.angles_deg)
        if angle is not None and np.size(self.angles_deg):
            lo, hi = float(np.min(self.angles_deg)), float(np.max(self.angles_deg))
            if a < lo or a > hi:
                warnings.warn(
                    f"ReflectionCoefficient.{who}: angle_deg={angle} is outside the "
                    f"tabulated range {lo:g}-{hi:g} deg; the end value is held "
                    f"(the returned .angles_deg records the angle actually used). "
                    f"Acoustics-Toolbox does not hold — "
                    f"misc/RefCoef.f90:139-140,146-147 sets R = 0 and phi = 0 "
                    f"outside the table, so a ray at this angle is killed by "
                    f"the solver rather than given the end value.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
                )
        return angle, frequency

    def _build(self, theta, R, phi, freqs) -> "ReflectionCoefficient":
        return ReflectionCoefficient(
            angles_deg=theta, magnitude=R, phase=phi,
            reflection_type=self._reflection_type,
            critical_angle_deg=self._critical_angle,
            **dict(self.id_kwargs(), frequencies=freqs),
        )

    def _select(self, angle, frequency, *, method,
                who) -> "ReflectionCoefficient":
        from uacpy.core._grid import collapse_axis
        R, phi, theta = self.magnitude, self.phase, self.angles_deg
        freqs = self.frequencies
        if angle is not None:
            R, av = collapse_axis(R, self.angles_deg, angle, method, axis=0,
                                  name='angle_deg', who=who)
            # The phase is a plain column, interpolated as the Acoustics
            # Toolbox does (misc/RefCoef.f90:167), which assumes it unwrapped
            # (misc/RefCoef.f90:119); nothing unwraps it here either.
            phi, _ = collapse_axis(phi, self.angles_deg, angle, method, axis=0,
                                   name='angle_deg', who=who)
            R, phi, theta = R[None, ...], phi[None, ...], np.array([av])
        if frequency is not None:
            R, fv = collapse_axis(R, self.frequencies, frequency, method,
                                  axis=1, name='frequency', who=who)
            phi, _ = collapse_axis(phi, self.frequencies, frequency, method,
                                   axis=1, name='frequency', who=who)
            freqs = float(fv)
        return self._build(theta, R, phi, freqs)

    def _index_select(self, angle, frequency) -> "ReflectionCoefficient":
        R, phi, theta = self.magnitude, self.phase, self.angles_deg
        freqs = self.frequencies
        if angle is not None:
            ai = _integer_index(angle, "ReflectionCoefficient.isel: angle_deg")
            theta = self.angles_deg[[ai]]                 # raises IndexError if OOB
            R = R[[ai], ...] if R.ndim == 2 else R[[ai]]
            phi = phi[[ai], ...] if phi.ndim == 2 else phi[[ai]]
        if frequency is not None:
            fi = _integer_index(frequency,
                                "ReflectionCoefficient.isel: frequency")
            R, phi = R[:, fi], phi[:, fi]
            freqs = float(self.frequencies[fi])
        return self._build(theta, R, phi, freqs)


def bottom_loss_curve(
    material,
    *,
    grazing_deg: Optional[np.ndarray] = None,
    water_sound_speed: float = DEFAULT_SOUND_SPEED,
    water_density: float = DEFAULT_WATER_DENSITY,
) -> ReflectionCoefficient:
    """A seabed's plane-wave reflection coefficient over grazing angle.

    Fluid, or elastic when the seabed carries a shear speed (as BOUNCE and OASR
    compute it); ``rc.dB`` is the bottom loss ``-20 log10|R|``.

    Parameters
    ----------
    material : str, dict, BoundaryProperties, SedimentLayer or Bottom
        A preset name (elastic, as ``BoundaryProperties.from_preset`` builds
        it), a dict or carrier with ``sound_speed`` m/s, ``density`` g/cm³ and
        ``attenuation`` dB/λ, or an unlayered range-independent ``Bottom``.
    grazing_deg : array_like, optional
        Grazing angles, degrees, 0 along the interface, 90 normal. Default is
        None: 0 to 90 in 0.5° steps.
    water_sound_speed : float, optional
        Water sound speed, m/s, positive. Default is 1500.0.
    water_density : float, optional
        Water density, g/cm³, positive; 1.0 reproduces a textbook benchmark
        (on ``'sand'`` at most 0.28 dB, at normal incidence). Default is 1.027.

    Returns
    -------
    ReflectionCoefficient
        ``angles_deg``, ``magnitude``, ``phase`` in rad and
        ``critical_angle_deg`` (NaN under a slower seabed, a rigid or a vacuum
        one); no frequency. A ``'rigid'`` boundary gives R = +1, ``'vacuum'``
        R = -1.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown preset, a dict or carrier missing a
        property, another type, a ``'file'`` or ``'precalc'`` seabed, a layered
        or range-dependent ``Bottom``, a grazing angle outside 0-90° or not
        finite, a water speed or density not positive.

    See Also
    --------
    uacpy.acoustics.reflection_coeff : The coefficient at given angles.
    uacpy.Bounce : The same table, computed by BOUNCE for a layered seabed.

    Examples
    --------
    >>> from uacpy.acoustics import bottom_loss_curve
    >>> rc = bottom_loss_curve('sand', grazing_deg=[10.0, 45.0, 80.0])
    >>> rc.angles_deg.tolist()
    [10.0, 45.0, 80.0]
    """
    who = 'bottom_loss_curve'
    if grazing_deg is None:
        grazing_deg = np.linspace(0.0, 90.0, 181)
    grazing_deg = np.asarray(grazing_deg, dtype=float)
    if isinstance(material, Bottom):
        # A Bottom has one half-space only when unlayered and
        # range-independent; dropping the layers or choosing a range would
        # draw a reflection the seabed does not have.
        if material.is_layered:
            raise ConfigurationError(
                f"{who}: a layered Bottom has no single plane-wave "
                f"half-space reflection; dropping the layers would give a "
                f"reflection the seabed does not have.",
                remediation="Compute the layered seabed's reflection with "
                            "Bounce().run(env, source, receiver) or "
                            "OASR(...).run(..., run_mode=RunMode.REFLECTION).")
        if material.is_range_dependent:
            raise ConfigurationError(
                f"{who}: a range-dependent Bottom has one half-space per "
                f"range and no single reflection.",
                remediation="Pick the half-space under one range: "
                            "bottom_loss_curve(bottom.halfspace_at(range=r)).")
        material = material.halfspace_at(range=0.0)
    if isinstance(material, str):
        # A name is the seabed BoundaryProperties.from_preset builds from it
        # (elastic by default: the preset's shear kept), read as a carrier.
        from uacpy.core.boundary import BoundaryProperties
        material = BoundaryProperties.from_preset(material)
    if isinstance(material, Mapping):
        m = dict(material)
    elif all(hasattr(material, k)
             for k in ('sound_speed', 'density', 'attenuation')):
        acoustic_type = str(getattr(material, 'acoustic_type',
                                    'half-space')).lower()
        if acoustic_type in ('file', 'precalc'):
            raise ConfigurationError(
                f"{who}: a {acoustic_type!r} seabed carries its "
                f"loss in a reflection-coefficient table; its sound_speed, "
                f"density and attenuation are placeholders, not a half-space.",
                remediation="Read the table itself (uacpy.io."
                            "read_reflection_coefficient), or pass a "
                            "half-space carrier or a preset name.")
        if acoustic_type in ('rigid', 'vacuum'):
            # A rigid (R = +1) and a pressure-release (R = -1) boundary
            # reflect totally at every angle.
            sign = 1.0 if acoustic_type == 'rigid' else -1.0
            return ReflectionCoefficient.from_complex(
                grazing_deg,
                np.full(grazing_deg.shape, sign, dtype=complex),
                critical_angle_deg=float('nan'))
        m = {k: getattr(material, k)
             for k in ('sound_speed', 'density', 'attenuation')}
        m['shear_speed'] = getattr(material, 'shear_speed', 0.0)
        m['shear_attenuation'] = getattr(material, 'shear_attenuation', 0.0)
    else:
        raise ConfigurationError(
            f"{who}: material must be a preset name, a dict or a "
            f"seabed carrier (BoundaryProperties / SedimentLayer) with "
            f"sound_speed, density and attenuation; got "
            f"{type(material).__name__}.")
    missing = {'sound_speed', 'density', 'attenuation'} - set(m)
    if missing:
        raise ConfigurationError(
            f"{who}: the seabed properties are missing {sorted(missing)}; "
            f"got {sorted(m)}. Plane-wave bottom loss needs sound_speed, "
            f"density and attenuation together — none has a default.",
            remediation="Name a preset instead for its tabulated values.")
    R = reflection_coeff(
        grazing_deg,
        sound_speed=float(m['sound_speed']),
        density=float(m['density']),
        attenuation=float(m['attenuation']),
        shear_speed=float(m.get('shear_speed') or 0.0),
        shear_attenuation=float(m.get('shear_attenuation') or 0.0),
        water_sound_speed=float(water_sound_speed),
        water_density=float(water_density),
    )
    return ReflectionCoefficient.from_complex(
        grazing_deg, R,
        critical_angle_deg=critical_angle_deg(float(m['sound_speed']),
                                          float(water_sound_speed)))
