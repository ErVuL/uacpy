"""Array-product result types — the spatial :class:`Covariance` and the
matched-field :class:`Replicas` — and :func:`ambiguity_field`, the one
builder of the ambiguity Field a matched-field processor returns."""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional

from uacpy.core._beamforming import MVDR_DIAGONAL_LOADING
from uacpy.core.acoustics.levels import power_to_dB
from uacpy.core.exceptions import ConfigurationError

from uacpy.core.results._base import Result, coordinate_axis
from uacpy.core.results.quantities import coordinate_unit
from uacpy.core._repr import count


def _copy_or_none(array):
    """A copy of ``array``, or ``None`` for ``None``."""
    return None if array is None else np.array(array)


def _check_frequency_axis(result, n_slices: int, who: str) -> None:
    """Refuse a ``frequencies`` axis whose length is not the array's
    frequency-axis length: ``n_frequencies`` reads the array, and a
    frequency label per slice is what ``frequencies`` claims to be."""
    if result.frequencies is not None and len(result.frequencies) != n_slices:
        raise ConfigurationError(
            f"{who}: frequencies holds {len(result.frequencies)} value(s) but "
            f"the array's frequency axis (axis 0) holds {n_slices}; give one "
            f"frequency per slice, or leave frequencies unset.")


def _check_receiver_positions(positions, n_receivers: int, who: str):
    """``positions`` as an owned ``(n_receivers, 3)`` float array of
    ``(x, y, z)`` metres, or ``None``; any other shape is refused."""
    if positions is None:
        return None
    rp = np.array(positions, dtype=float)
    if rp.ndim != 2 or rp.shape[1] != 3 or rp.shape[0] != n_receivers:
        raise ConfigurationError(
            f"{who}.receiver_positions: must have shape "
            f"(n_receivers={n_receivers}, 3); got {rp.shape}."
        )
    return rp


def _receiver_coords(positions) -> dict:
    """The ``receiver_x`` / ``receiver_y`` / ``receiver_z`` auxiliary
    coordinates (m) along ``receiver`` of an ``(n, 3)`` position table, or
    none."""
    if positions is None:
        return {}
    return {f'receiver_{axis}': (positions[:, i], 'm', 'receiver')
            for i, axis in enumerate('xyz')}


def _positions_from(arrays):
    """The ``(n, 3)`` position table :func:`_receiver_coords` wrote, or
    ``None``."""
    if 'receiver_x' not in arrays:
        return None
    return np.stack([arrays[f'receiver_{axis}'] for axis in 'xyz'], axis=1)


def _frequency_coord(result) -> dict:
    """The ``frequency`` coordinate of a result that labels its slices, or
    none."""
    if result.frequencies is None:
        return {}
    return {'frequency': (result.frequencies, coordinate_unit('frequency'))}


def ambiguity_field(surface, candidates, *, reference_unit: str,
                    frequencies=None, model: str = ''):
    """A matched-field ambiguity surface as a Field, in dB re its own maximum.

    ``kind='ambiguity'``: ``.plot()`` draws it, ``.max()`` returns the estimate
    with its coordinates. Zero power is ``-inf`` dB, never floored: a floor is
    a display choice, ``plot_matched_field``'s ``dynamic_range_dB``.

    Parameters
    ----------
    surface : ndarray
        Linear processor output (:func:`~uacpy.acoustic_signal.bartlett`,
        :func:`~uacpy.acoustic_signal.mvdr`), NaN where MVDR failed.
    candidates : mapping
        One named coordinate per surface axis, in order (``'frequency'``,
        ``'depth'``, ``'range'``, ``'x'``, ``'y'``).
    reference_unit : str
        Unit of the linear peak kept as ``field.reference``: the covariance's,
        or ``'1'`` for a normalised surface.
    frequencies : array_like, optional
        Frequencies stamped on the Field, Hz. Default is None.
    model : str, optional
        Model name stamped on the Field. Default is ``''``.

    Returns
    -------
    Field
        ``10 log10(surface / peak)``; ``field.reference * 10**(field.data /
        10)`` is the linear surface again.

    Raises
    ------
    ConfigurationError
        Without a code: a surface not shaped as the candidate grid, or with no
        finite positive peak.

    See Also
    --------
    uacpy.plot.plot_matched_field : Draws a depth-range surface.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.core.results import ambiguity_field
    >>> amb = ambiguity_field(np.array([[1.0, 4.0], [2.0, 0.5]]),
    ...                       {'depth': [10.0, 20.0], 'range': [100.0, 200.0]},
    ...                       reference_unit='1')
    >>> amb.kind, amb.data.round(2).tolist()
    ('ambiguity', [[-6.02, 0.0], [-3.01, -9.03]])
    """
    # Imported here: this module is loaded with the results package, which
    # must not load field.py's dependencies before a Field is built.
    from uacpy.core.results.field import Field
    power = np.asarray(surface, dtype=float)
    coords = {str(name): np.atleast_1d(np.asarray(values, dtype=float))
              for name, values in dict(candidates).items()}
    grid = tuple(values.size for values in coords.values())
    if power.shape != grid:
        raise ConfigurationError(
            f"ambiguity_field: surface has shape {power.shape}, but the "
            f"candidate grid {list(coords)} is {grid}; the surface is indexed "
            f"by the candidates in order.")
    finite = power[np.isfinite(power)]
    peak = float(finite.max()) if finite.size else float('nan')
    if not (peak > 0.0):
        raise ConfigurationError(
            "ambiguity_field: the surface has no finite positive peak, so a "
            "level relative to it is undefined.")
    level = power_to_dB(power / peak, ref=1.0)
    return Field(data=level, coords=coords, model=model,
                 frequencies=frequencies, kind='ambiguity', unit='dB',
                 reference=peak, reference_unit=str(reference_unit))


class Covariance(Result):
    """Spatial covariance matrix ``C(f, i, j)`` of an array, as OASN writes it.

    Hydrophone x hydrophone correlation per frequency (OASN option ``N``, a
    ``.xsm`` file); its eigenvectors, ``np.linalg.eigh(cov.covariance[i])``,
    are the signal-subspace replicas of matched-field processing.

    Parameters
    ----------
    covariance : array_like
        Complex matrices, shape ``(n_frequencies, n_receivers, n_receivers)``;
        copied.
    receiver_positions : array_like, optional
        ``(x, y, z)`` of each receiver (m), shape ``(n_receivers, 3)``. Default
        is None.
    unit : str, optional
        The unit of ``covariance``, ``'Pa²/Hz'`` from OASN, ``''`` for none
        stated. Default is ``''``.
    **kwargs
        The identity keywords of :class:`~uacpy.Result` (``model``,
        ``frequencies``, ``source_depths``, ``metadata``, ...).

    Raises
    ------
    ConfigurationError
        Without a code: a ``covariance`` not ``(n_f, n, n)``, a ``frequencies``
        count other than ``n_f``, ``receiver_positions`` of another shape;
        and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Replicas : The replicas a covariance is matched against.
    uacpy.sonar.mfp_mvdr : MVDR of one frequency, scaled to its own peak.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> cov = uacpy.Covariance(covariance=np.ones((1, 4, 4), complex),
    ...                        frequencies=100.0)
    >>> replicas = uacpy.Replicas(replicas=np.ones((1, 3, 4), complex),
    ...                           candidates={'depth': [10.0, 20.0, 30.0]},
    ...                           frequencies=100.0)
    >>> cov.n_receivers, cov.bartlett(replicas).shape
    (4, (1, 3))
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_covariance'

    def __init__(
        self,
        *,
        covariance: np.ndarray,
        receiver_positions: Optional[np.ndarray] = None,
        unit: str = '',
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.unit = str(unit)
        # Copy on ingest so a caller mutating their source array can't silently
        # corrupt this result.
        cov = np.array(covariance)
        if cov.ndim != 3 or cov.shape[1] != cov.shape[2]:
            raise ConfigurationError(
                f"Covariance.covariance: must be 3-D (n_freq, n_rcv, n_rcv); "
                f"got shape {cov.shape}."
            )
        _check_frequency_axis(self, cov.shape[0], "Covariance")
        self.covariance = cov
        self.receiver_positions = _check_receiver_positions(
            receiver_positions, cov.shape[1], "Covariance")

    @property
    def n_frequencies(self) -> int:
        """The frequency slices held, ``covariance.shape[0]``, equal to ``len(frequencies)`` when that is set.
        """
        return int(self.covariance.shape[0])

    @property
    def n_receivers(self) -> int:
        """The number of receivers, ``covariance.shape[1]``."""
        return int(self.covariance.shape[1])

    def _repr_bits(self) -> list:
        return [count(self.n_receivers, 'receiver')]

    def to_dict(self) -> dict:
        """Return this covariance as plain arrays and the identity, as ``Field.to_dict`` writes it.

        ``covariance`` ``(n_f, n_rcv, n_rcv)`` and ``receiver_positions``
        (None when not recorded). ``np.savez(f, **d)`` stores it; ``np.load(f, allow_pickle=True)``
        unpickles, so load only files you wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            Rebuilt by :meth:`from_dict`.
        """
        return {
            'covariance': self.covariance.copy(),
            'receiver_positions': _copy_or_none(self.receiver_positions),
            'unit': self.unit,
            **self._identity_dict(),
        }

    def _payload(self):
        # A dimension name is not repeated in xarray: the rows run along
        # 'receiver' (which carries the positions), the columns along
        # 'receiver_column'.
        return {'covariance': (self.covariance,
                               ('frequency', 'receiver', 'receiver_column'),
                               self.unit)}

    def _export_attrs(self):
        return {**super()._export_attrs(), 'unit': self.unit}

    def _coords(self):
        return {**_frequency_coord(self),
                **_receiver_coords(self.receiver_positions)}

    @classmethod
    def _from_export(cls, arrays, attrs):
        return cls(covariance=arrays['covariance'],
                   receiver_positions=_positions_from(arrays),
                   unit=str(attrs.get('unit', '')),
                   **cls._identity_from_attrs(attrs, reserved=('unit',)))

    @classmethod
    def from_dict(cls, d: dict) -> "Covariance":
        """Rebuild a Covariance from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of its
            ``np.savez`` file, which unpickles: load only files you wrote.

        Returns
        -------
        Covariance
            As it was written.
        """
        d = cls._unwrap_saved(d, payload=('covariance',),
                              required=('receiver_positions', 'unit'))
        return cls(covariance=d['covariance'],
                   receiver_positions=d.get('receiver_positions'),
                   unit=str(d.get('unit', '')),
                   **cls._identity_from_dict(d))

    def _ambiguity_candidates(self, replicas: "Replicas") -> dict:
        """The candidate grid of an ambiguity surface of ``replicas`` against
        this covariance: ``'frequency'`` first, then the replicas' own
        candidate axes. Refuses replicas of another frequency count or
        another array, and a frequency axis neither result records."""
        if replicas.n_frequencies != self.n_frequencies:
            raise ConfigurationError(
                f"Covariance MFP: frequency mismatch — "
                f"covariance has {self.n_frequencies} freq, "
                f"replicas has {replicas.n_frequencies}."
            )
        if replicas.n_receivers != self.n_receivers:
            raise ConfigurationError(
                f"Covariance MFP: receiver-count mismatch — "
                f"covariance has {self.n_receivers}, "
                f"replicas has {replicas.n_receivers}."
            )
        frequencies = (self.frequencies if self.frequencies is not None
                       else replicas.frequencies)
        if frequencies is None:
            raise ConfigurationError(
                "Covariance MFP: neither the covariance nor the replicas "
                "record their frequencies, so the ambiguity surface has no "
                "frequency axis to stand on. Build them with frequencies=.")
        return {'frequency': frequencies, **replicas.candidates}

    def _ambiguity(self, surface, candidates: dict):
        """``surface`` as the ambiguity Field over ``candidates`` (from
        :meth:`_ambiguity_candidates`), relative to its peak in this
        covariance's unit (:attr:`unit`; ``''`` when it records none),
        carrying this covariance run's identity (model, backend, run mode,
        run settings, provenance, source depths). A level relative to its
        own peak, it carries no source level, weights or phase reference,
        and none of the covariance's metadata."""
        field = ambiguity_field(
            surface, candidates,
            reference_unit=self.unit,
            frequencies=candidates['frequency'], model=self.model)
        identity = self.id_kwargs()
        identity.update(frequencies=field.frequencies, phase_reference=None,
                        source_level_dB=None, source_weights=None,
                        metadata=None)
        return field.replace(**identity)

    def bartlett(self, replicas: "Replicas"):
        """Return the Bartlett ambiguity surface of ``replicas`` against this covariance.

        Per frequency, :func:`uacpy.acoustic_signal.bartlett` with
        ``normalize=None``: ``wᴴ C w`` with ``w`` each candidate's replica at unit
        length; a zero-norm replica scores 0, ``-inf`` dB.

        Parameters
        ----------
        replicas : Replicas
            The candidate replica set, of this frequency and receiver count.

        Returns
        -------
        Field
            ``kind='ambiguity'``, dB re the peak over every frequency and candidate,
            on ``('frequency', *replicas.candidates)``; ``reference`` the peak power,
            in ``unit``.

        Raises
        ------
        ConfigurationError
            Replicas of another frequency or receiver count, frequencies recorded
            by neither, a surface with no finite positive peak.
        """
        from uacpy.acoustic_signal.beamforming import bartlett
        candidates = self._ambiguity_candidates(replicas)
        return self._ambiguity(bartlett(self.covariance, replicas.replicas),
                               candidates)

    def mvdr(self, replicas: "Replicas", *,
             diagonal_loading: float = MVDR_DIAGONAL_LOADING):
        """Return the MVDR (Capon) ambiguity surface of ``replicas`` against this covariance.

        Per frequency, :func:`uacpy.acoustic_signal.mvdr` with ``normalize=None``:
        ``1 / (wᴴ (C + δI)⁻¹ w)``, ``δ = diagonal_loading · trace(C)/N``; a
        zero-norm replica is NaN.

        Parameters
        ----------
        replicas : Replicas
            The candidate replica set, of this frequency and receiver count.
        diagonal_loading : float, optional
            Loading as a fraction of ``trace(C)/N``, finite and non-negative; more
            flattens toward Bartlett. Default is 0.01.

        Returns
        -------
        Field
            As :meth:`bartlett` returns it, in the power of each frequency.

        Raises
        ------
        ConfigurationError
            A negative or non-finite ``diagonal_loading``, and the refusals of
            :meth:`bartlett`.

        Warns
        -----
        ValidityWarning
            A frequency bin carrying no power: NaN throughout.
        """
        from uacpy.acoustic_signal.beamforming import mvdr
        candidates = self._ambiguity_candidates(replicas)
        return self._ambiguity(
            mvdr(self.covariance, replicas.replicas,
                 diagonal_loading=diagonal_loading),
            candidates)


class Replicas(Result):
    """Matched-field replicas: the array response to a source at every candidate position.

    OASN's option ``R`` (a ``.rpo`` file), or :func:`uacpy.sonar.replica_bank`;
    :meth:`Covariance.bartlett` and :meth:`Covariance.mvdr` contract them with a
    covariance across the element axis.

    Parameters
    ----------
    replicas : array_like
        Complex responses, shape ``(n_frequencies, *candidate_grid,
        n_receivers)``, the element axis last; copied.
    candidates : dict
        Candidate axis name to coordinates (m), one per grid axis in order:
        ``depth, x, y`` from OASN, ``depth, range`` from a replica bank.
    receiver_positions : array_like, optional
        ``(x, y, z)`` of each receiver (m), shape ``(n_receivers, 3)``. Default
        is None.
    **kwargs
        The identity keywords of :class:`~uacpy.Result` (``model``,
        ``frequencies``, ``source_depths``, ``metadata``, ...).

    Raises
    ------
    ConfigurationError
        Without a code: ``candidates`` not a non-empty dict, ``replicas`` of
        another dimension or grid, a ``frequencies`` count other than ``n_f``,
        ``receiver_positions`` of another shape; and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Covariance : The covariance they are matched against.
    uacpy.sonar.replica_bank_from_field : Replicas from a computed field.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> replicas = uacpy.Replicas(replicas=np.ones((1, 3, 4), complex),
    ...                           candidates={'depth': [10.0, 20.0, 30.0]})
    >>> replicas.n_replica_points, replicas.n_receivers
    (3, 4)
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_replicas'

    def __init__(
        self,
        *,
        replicas: np.ndarray,
        candidates: Dict[str, np.ndarray],
        receiver_positions: Optional[np.ndarray] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Copy on ingest so a caller mutating their source array can't silently
        # corrupt this result.
        rep = np.array(replicas)
        if not isinstance(candidates, dict) or not candidates:
            raise ConfigurationError(
                "Replicas.candidates: must be a non-empty dict of candidate "
                "axis name → coordinates (m), one per grid axis in order; got "
                f"{type(candidates).__name__}.")
        grid = {str(name): np.atleast_1d(np.array(values, dtype=float))
                for name, values in candidates.items()}
        if rep.ndim != len(grid) + 2:
            raise ConfigurationError(
                f"Replicas.replicas: must be (n_freq, *candidate_grid, "
                f"n_rcv) with one grid axis per candidate {list(grid)}, "
                f"{len(grid) + 2}-D; got shape {rep.shape}.")
        _check_frequency_axis(self, rep.shape[0], "Replicas")
        expected = tuple(values.size for values in grid.values())
        if rep.shape[1:-1] != expected:
            raise ConfigurationError(
                f"Replicas.replicas: the grid axes {rep.shape[1:-1]} must "
                f"match the candidates {list(grid)} = {expected}."
            )
        self.replicas = rep
        self.candidates = grid
        self.receiver_positions = _check_receiver_positions(
            receiver_positions, rep.shape[-1], "Replicas")

    @property
    def n_frequencies(self) -> int:
        """The frequency slices held, ``replicas.shape[0]``, equal to ``len(frequencies)`` when that is set.
        """
        return int(self.replicas.shape[0])

    @property
    def n_receivers(self) -> int:
        """The number of receivers, the last axis of ``replicas``."""
        return int(self.replicas.shape[-1])

    @property
    def n_replica_points(self) -> int:
        """The number of candidate positions in the grid."""
        return int(np.prod(self.replicas.shape[1:-1]))

    def _repr_bits(self) -> list:
        return [*(coordinate_axis(name, values)
                  for name, values in self.candidates.items()),
                count(self.n_receivers, 'receiver')]

    def to_dict(self) -> dict:
        """Return these replicas as plain arrays and the identity, as ``Field.to_dict`` writes it.

        ``replicas`` ``(n_f, *candidate_grid, n_rcv)``, ``candidates`` (m)
        and ``receiver_positions`` (None when not recorded). ``np.savez(f, **d)`` stores it; ``np.load(f, allow_pickle=True)``
        unpickles, so load only files you wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            Rebuilt by :meth:`from_dict`.
        """
        return {
            'replicas': self.replicas.copy(),
            'candidates': {name: values.copy()
                           for name, values in self.candidates.items()},
            'receiver_positions': _copy_or_none(self.receiver_positions),
            **self._identity_dict(),
        }

    def _payload(self):
        return {'replicas': (self.replicas,
                             ('frequency', *self.candidates, 'receiver'), '')}

    def _coords(self):
        return {**_frequency_coord(self),
                **{name: (values, coordinate_unit(name))
                   for name, values in self.candidates.items()},
                **_receiver_coords(self.receiver_positions)}

    @classmethod
    def from_xarray(cls, obj) -> "Replicas":
        """Build Replicas from the ``xarray.Dataset`` that ``to_xarray`` writes.

        The candidate axes are the dimensions between ``frequency`` and
        ``receiver``, in order.

        Parameters
        ----------
        obj : xarray.Dataset
            A dataset as ``to_xarray`` writes it.

        Returns
        -------
        Replicas
            The replicas it holds.
        """
        from uacpy.core._export import join_complex
        obj = join_complex(obj)
        names = [str(d) for d in obj['replicas'].dims[1:-1]]
        return cls(replicas=np.asarray(obj['replicas'].values),
                   candidates={name: np.asarray(obj[name].values)
                               for name in names},
                   receiver_positions=_positions_from(
                       {name: np.asarray(c.values)
                        for name, c in obj.coords.items()}),
                   **cls._identity_from_attrs(dict(obj.attrs)))

    @classmethod
    def from_dict(cls, d: dict) -> "Replicas":
        """Rebuild a Replicas from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of its
            ``np.savez`` file, which unpickles: load only files you wrote.

        Returns
        -------
        Replicas
            As it was written.
        """
        d = cls._unwrap_saved(d, payload=('replicas',),
                              required=('candidates', 'receiver_positions'))
        return cls(replicas=d['replicas'], candidates=d['candidates'],
                   receiver_positions=d.get('receiver_positions'),
                   **cls._identity_from_dict(d))
