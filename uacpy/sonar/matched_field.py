"""Matched-field processing (MFP) from a KRAKEN normal-mode set.

A *replica* is the modeled complex pressure at the array sensors for a
hypothesized source position. MFP scans candidate positions, correlating each
replica against a measured spatial covariance matrix (CSDM); the position
maximizing a processor output is the localization estimate.

This module is self-contained: it depends only on a KRAKEN
:class:`~uacpy.core.results.Modes` set and numpy — no OASES/OASN code path. The
replica is synthesized from the modes via the far-field modal sum

    p(r, z) = r^{-1/2} * sum_m  phi_m(z_s) phi_m(z) k_m^{-1/2} exp(-i k_m r)

which reproduces ``field.exe``'s complex pressure up to one global complex
scalar (verified in ``tests/test_matched_field.py``). Because the eigenpairs
``(k_m, phi_m)`` depend only on the environment, the modes are computed once and
every replica in the search grid is a cheap analytic re-sum.

Typical use::

    modes = Kraken().compute_modes(env, source)
    bank  = replica_bank(modes, array_depths=zs, candidate_depths=cz,
                         candidate_ranges=cr)   # Replicas on (depth, range)
    K     = csdm(measured_snapshots)          # (n_rcv, n_snap) -> (n_rcv, n_rcv)
    amb   = mfp_bartlett(K, bank)             # ambiguity Field, dB re peak
    best  = amb.max()                         # the estimate, with its coords

Against ``acoustic_signal.beamforming``
---------------------------------------
:func:`mfp_bartlett` and :func:`mfp_mvdr` are
:func:`uacpy.acoustic_signal.bartlett` / :func:`~uacpy.acoustic_signal.mvdr`
over a :class:`~uacpy.core.results.Replicas` bank, returned as an ambiguity
Field; :meth:`uacpy.core.results.Covariance.mvdr` calls the array function
once per frequency of an OASN covariance. The normalisation is theirs:
Bartlett here is ``normalize='trace'`` (a perfect match to a rank-one CSDM
scores 1) and MVDR ``normalize='max'``, where the array functions default to
``None`` (the power in the covariance's units). The MVDR loading defaults to
``MVDR_DIAGONAL_LOADING`` (1e-2, uacpy guidance; see :func:`mfp_mvdr`).
:func:`csdm` is the covariance estimate, with optional ``diagonal_loading``.
"""

from __future__ import annotations

from typing import Union


import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results._base import environment_identity
from uacpy.core.acoustics import modal_field, mode_shapes_at
from uacpy.core._beamforming import MVDR_DIAGONAL_LOADING, snapshot_covariance

__all__ = [
    "synthesize_replica",
    "replica_bank",
    "replica_bank_from_field",
    "csdm",
    "mfp_bartlett",
    "mfp_mvdr",
]

_ArrayLike = Union[float, np.ndarray]


def synthesize_replica(
    modes,
    *,
    source_depth: float,
    ranges: _ArrayLike,
    array_depths: _ArrayLike,
) -> np.ndarray:
    """Return the complex pressure at an array for a source at the given ranges.

    The far-field modal sum of ``modes`` at unit source density: the replica up
    to a scalar common to every sensor, which the processors divide out.

    Parameters
    ----------
    modes : Modes
        Horizontal wavenumbers and mode shapes (``k``, ``phi``, ``depths``).
    source_depth : float
        Hypothesised source depth, m, inside the depths the modes are tabulated at.
    ranges : float or array_like
        Source-array ranges, m, each above 0; shape ``(R,)``.
    array_depths : float or array_like
        Sensor depths, m, inside the tabulated depths; shape ``(N,)``.

    Returns
    -------
    ndarray
        Complex pressure, shape ``(N, R)``; a scalar ``ranges`` drops the range
        axis, a scalar ``array_depths`` the sensor axis.

    Raises
    ------
    ConfigurationError
        Without a code: a range not above 0, a depth outside the tabulated
        mode depths.

    See Also
    --------
    replica_bank : The replicas over a grid of candidate positions.
    uacpy.acoustics.modal_field : The modal sum evaluated.

    Notes
    -----
    Valid for ``k_m r >> 1``: not a near-source field.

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
    >>> from uacpy.sonar import synthesize_replica
    >>> p = synthesize_replica(modes, source_depth=30.0, ranges=[1000.0, 2000.0],
    ...                        array_depths=[20.0, 40.0, 60.0])
    >>> p.shape, p.dtype
    ((3, 2), dtype('complex128'))
    """
    r = np.atleast_1d(np.asarray(ranges, dtype=float))
    if np.any(r <= 0):
        raise ConfigurationError(
            f"synthesize_replica: ranges must be > 0; got "
            f"{int(np.count_nonzero(r <= 0))} value(s) <= 0, first at index "
            f"{int(np.argmax(r <= 0))} ({r[r <= 0][0]:g} m)")
    z = np.atleast_1d(np.asarray(array_depths, dtype=float))

    # The shapes at the source and the sensors come from the tabulation the
    # way every modal sum in the package reads them (refused outside it, not
    # clamped), and the sum is the package's asymptotic one. Its
    # e^{-i pi/4} sqrt(2 pi) and the unit source density are the global
    # scalar this replica leaves out anyway.
    phi_s = mode_shapes_at(modes.phi, modes.depths,
                           np.atleast_1d(np.asarray(source_depth, dtype=float)),
                           outside='raise')[0]               # (M,)
    phi_r = mode_shapes_at(modes.phi, modes.depths, z,
                           outside='raise')                  # (N, M)
    p = modal_field(modes.k, phi_s, phi_r, r, source_density=1.0)  # (N, R)

    if np.ndim(ranges) == 0:
        p = p[:, 0]
    if np.ndim(array_depths) == 0:
        p = p[0]
    return p


def _vertical_array(depths) -> np.ndarray:
    """``(N, 3)`` ``(x, y, z)`` positions of a vertical line array at the
    origin with its elements at ``depths``: the geometry a replica bank over
    ``(depth, range)`` candidates is computed for."""
    z = np.atleast_1d(np.asarray(depths, dtype=float))
    return np.column_stack([np.zeros_like(z), np.zeros_like(z), z])


def replica_bank(
    modes,
    *,
    array_depths: np.ndarray,
    candidate_depths: np.ndarray,
    candidate_ranges: np.ndarray,
):
    """Return the replica vectors of a vertical array over candidate depths and ranges.

    Every sensor shares the candidate range: a vertical line array, not a
    horizontal or tilted one.

    Parameters
    ----------
    modes : Modes
        The modes the replicas are synthesised from, as on
        :func:`synthesize_replica`.
    array_depths : array_like
        Sensor depths of the vertical array, m.
    candidate_depths : array_like
        Candidate source depths, m.
    candidate_ranges : array_like
        Candidate source ranges, m, each above 0.

    Returns
    -------
    Replicas
        One frequency, ``modes.frequencies``; candidates ``{'depth', 'range'}``;
        ``replicas[0, i, j]`` the vector over ``array_depths`` for a source at
        ``(candidate_depths[i], candidate_ranges[j])``; ``receiver_positions``
        the array at the origin. It carries the modes' ``model``, ``backend``, ``model_source`` and environment identity
        (``location``, ``transect``, ``date``, ``data_sources``).

    Raises
    ------
    ConfigurationError
        Without a code: as :func:`synthesize_replica`.

    See Also
    --------
    replica_bank_from_field : A bank from any model's coherent field.
    uacpy.sonar.mfp_bartlett : Matches a CSDM against the bank.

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
    >>> from uacpy.sonar import replica_bank
    >>> bank = replica_bank(modes, array_depths=np.linspace(10.0, 90.0, 9),
    ...                     candidate_depths=[20.0, 40.0, 60.0],
    ...                     candidate_ranges=[1000.0, 2000.0])
    >>> bank.replicas.shape, list(bank.candidates)
    ((1, 3, 2, 9), ['depth', 'range'])
    """
    from uacpy.core.results import Replicas
    z_arr = np.atleast_1d(np.asarray(array_depths, dtype=float))
    cz = np.atleast_1d(np.asarray(candidate_depths, dtype=float))
    cr = np.atleast_1d(np.asarray(candidate_ranges, dtype=float))
    bank = np.empty((1, cz.size, cr.size, z_arr.size), dtype=np.complex128)
    for i, zs in enumerate(cz):
        bank[0, i] = synthesize_replica(modes, source_depth=zs, ranges=cr,
                                        array_depths=z_arr).T
    return Replicas(replicas=bank, candidates={'depth': cz, 'range': cr},
                    receiver_positions=_vertical_array(z_arr),
                    frequencies=getattr(modes, 'frequencies', None),
                    model=getattr(modes, 'model', ''),
                    backend=getattr(modes, 'backend', None),
                    model_source=getattr(modes, 'model_source', None),
                    **environment_identity(modes))


def replica_bank_from_field(field, *, array_depths=None):
    """Return the replica bank a coherent pressure Field from any model holds.

    Run the model with the receivers at the array's element depths and the
    source over the candidate grid; the ``depth`` axis becomes the elements.

    Parameters
    ----------
    field : Field
        Complex narrowband pressure of one frequency, axes among
        ``source_depth``, ``depth`` (the elements) and ``range``.
    array_depths : array_like, optional
        Expected element depths, m, checked against the ``depth`` axis. Default
        is None: not checked.

    Returns
    -------
    Replicas
        One frequency, the field's; candidates the other axes in canonical
        order, ``source_depth`` named ``'depth'``; the elements last;
        ``receiver_positions`` the array at the field's depths. Each source's
        unit-amplitude field, whatever weights the Source carried. It carries
        the field's ``model``, ``backend``, ``model_source`` and environment identity
        (``location``, ``transect``, ``date``, ``data_sources``).

    Raises
    ------
    ConfigurationError
        Without a code: not a Field, a field not complex pressure, an axis
        other than those three (``frequency`` included), no ``depth`` axis, a
        ``depth`` axis that does not match ``array_depths``.

    See Also
    --------
    replica_bank : The bank from Kraken modes.
    uacpy.Field.at : Slices a band to one frequency first.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.sonar import replica_bank_from_field
    >>> field = uacpy.Field(data=np.ones((3, 2), dtype=complex),
    ...                     coords={'depth': [10.0, 20.0, 30.0],
    ...                             'range': [1000.0, 2000.0]})
    >>> bank = replica_bank_from_field(field)
    >>> bank.replicas.shape, list(bank.candidates)
    ((1, 2, 3), ['range'])
    """
    from uacpy.core.results import Field, Replicas
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"replica_bank_from_field: takes a coherent pressure Field; got "
            f"a {type(field).__name__}.",
            remediation="Pass the Field a COHERENT_TL run returns: a run "
                        "over a multi-depth Source returns one Field with a "
                        "source_depth axis, which this takes whole.")
    if getattr(field, "kind", None) != "pressure" or not field.is_complex:
        raise ConfigurationError(
            "replica_bank_from_field: needs complex narrowband pressure "
            f"(kind='pressure', complex dtype); got "
            f"kind={getattr(field, 'kind', None)!r}, unit={field.unit!r}, "
            f"dtype={field.data.dtype}. "
            "Slice one frequency with field.at(frequency=…) and ensure the "
            "field is coherent (complex), not TL."
        )
    coords = list(field.coords)
    extra = set(coords) - {"source_depth", "depth", "range"}
    if extra:
        raise ConfigurationError(
            "replica_bank_from_field: unsupported axes "
            f"{sorted(extra)}; supported: source_depth/depth/range. Slice a "
            "'frequency' axis to one frequency first (field.at(frequency=…))."
        )
    if "depth" not in coords:
        raise ConfigurationError(
            "replica_bank_from_field: field needs a 'depth' axis (the array "
            f"elements, as receivers); got axes {coords}."
        )
    if array_depths is not None:
        want = np.atleast_1d(np.asarray(array_depths, dtype=float))
        got = field.coords["depth"]
        if got.shape != want.shape or not np.allclose(got, want):
            raise ConfigurationError(
                "replica_bank_from_field: field 'depth' axis does not match "
                "array_depths — resample receivers to the element depths first "
                "(field.eval / field.resample_to). Got a field 'depth' axis "
                f"of shape {got.shape} against array_depths of shape "
                f"{want.shape}."
            )
    sensor_pos = coords.index("depth")
    # ``data``, not ``p``: the bank is each source's unit-amplitude field,
    # so the Source weights a multi-depth run records are not applied.
    bank = np.moveaxis(np.asarray(field.data, dtype=np.complex128),
                       sensor_pos, -1)
    candidates = {('depth' if name == 'source_depth' else name):
                  field.coords[name] for name in coords if name != 'depth'}
    return Replicas(replicas=bank[None], candidates=candidates,
                    receiver_positions=_vertical_array(field.coords['depth']),
                    frequencies=field.frequencies, model=field.model,
                    backend=field.backend, model_source=field.model_source,
                    **environment_identity(field))


def csdm(snapshots: np.ndarray, *,
         diagonal_loading: float = 0.0) -> np.ndarray:
    """Return the sample cross-spectral density matrix of complex snapshots.

    ``K = (1/L) Σ d d^H`` over the ``L`` snapshots, optionally loaded on the
    diagonal by a fraction of the average eigenvalue ``tr(K)/N``.

    Parameters
    ----------
    snapshots : ndarray
        Complex single-frequency snapshots, shape ``(N, L)``: ``N`` sensors,
        ``L`` snapshots.
    diagonal_loading : float, optional
        Loading as a fraction of ``tr(K)/N``, finite and at least 0. Default
        is 0.0.

    Returns
    -------
    ndarray
        ``K``, Hermitian, shape ``(N, N)``.

    Raises
    ------
    ConfigurationError
        Without a code: ``snapshots`` not 2-D, with no snapshot column or
        holding a NaN or inf; a ``diagonal_loading`` negative, not finite or a
        bool.

    See Also
    --------
    uacpy.sonar.mfp_bartlett : The linear processor on ``K``.
    uacpy.sonar.mfp_mvdr : The adaptive processor, which loads ``K`` itself.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.sonar import csdm
    >>> rng = np.random.default_rng(0)
    >>> snapshots = rng.normal(size=(4, 16)) + 1j * rng.normal(size=(4, 16))
    >>> K = csdm(snapshots, diagonal_loading=0.1)
    >>> K.shape, bool(np.allclose(K, K.conj().T))
    ((4, 4), True)
    """
    return snapshot_covariance(snapshots, "csdm",
                               diagonal_loading=diagonal_loading)


def _single_frequency_bank(covariance, replicas, who):
    """``(K, rows)``: the CSDM as a complex ``(N, N)`` matrix and the one
    frequency's replica rows of ``replicas``. Refuses anything but a
    one-frequency :class:`~uacpy.core.results.Replicas` over the CSDM's
    ``N`` elements."""
    from uacpy.core.results import Replicas
    if not isinstance(replicas, Replicas):
        raise ConfigurationError(
            f"{who}: replicas must be a Replicas set (replica_bank or "
            f"replica_bank_from_field); got {type(replicas).__name__}.")
    if replicas.n_frequencies != 1:
        raise ConfigurationError(
            f"{who}: a CSDM is one frequency, but the replicas hold "
            f"{replicas.n_frequencies}; pick one, or use "
            f"Covariance.{who.removeprefix('mfp_')} for a covariance per "
            f"frequency.")
    K = np.asarray(covariance, dtype=np.complex128)
    if K.shape != (replicas.n_receivers, replicas.n_receivers):
        raise ConfigurationError(
            f"{who}: the CSDM is {K.shape}, but the replicas are over "
            f"{replicas.n_receivers} array elements; build both on the same "
            f"array.")
    return K, replicas.replicas[0]


def mfp_bartlett(covariance: np.ndarray, replicas):
    """Return the Bartlett matched-field ambiguity surface of a CSDM over a replica bank.

    ``P_B = e^H K e / tr K`` over unit-norm replicas ``e``, so a replica
    matching a rank-one ``K`` exactly scores 1: robust, broad-lobed.

    Parameters
    ----------
    covariance : ndarray
        CSDM ``K`` (:func:`csdm`), shape ``(N, N)``.
    replicas : Replicas
        One frequency's bank over the same ``N`` elements
        (:func:`replica_bank`, :func:`replica_bank_from_field`).

    Returns
    -------
    Field
        ``kind='ambiguity'``, dB re the surface's peak, on the replicas'
        candidate axes; ``.max()`` is the location estimate. ``reference`` is
        the peak ``P_B`` (``reference_unit='1'``). It carries the replicas'
        ``model``, ``backend``, ``model_source`` and environment identity
        (``location``, ``transect``, ``date``, ``data_sources``).

    Raises
    ------
    ConfigurationError
        Without a code: ``replicas`` not a Replicas, replicas of several
        frequencies, a ``covariance`` not ``(N, N)`` over the replicas'
        elements, a surface with no finite positive peak (a covariance with
        no power).

    See Also
    --------
    uacpy.sonar.mfp_mvdr : The adaptive processor on the same inputs.
    uacpy.acoustic_signal.bartlett : The processor on weight rows.
    uacpy.Covariance.bartlett : The same over an OASN covariance, unnormalised.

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
    >>> from uacpy.sonar import csdm, replica_bank, synthesize_replica
    >>> array = np.linspace(10.0, 90.0, 9)
    >>> bank = replica_bank(modes, array_depths=array,
    ...                     candidate_depths=[20.0, 40.0, 60.0],
    ...                     candidate_ranges=[1000.0, 2000.0, 3000.0])
    >>> data = synthesize_replica(modes, source_depth=40.0, ranges=2000.0,
    ...                           array_depths=array)
    >>> K = csdm(data[:, None])
    >>> from uacpy.sonar import mfp_bartlett
    >>> mfp_bartlett(K, bank).max().pinned
    {'depth': 40.0, 'range': 2000.0}
    """
    from uacpy.acoustic_signal.beamforming import bartlett as power
    from uacpy.core.results import ambiguity_field
    K, rows = _single_frequency_bank(covariance, replicas, 'mfp_bartlett')
    return ambiguity_field(
        power(K, rows, normalize='trace'), replicas.candidates,
        reference_unit='1', frequencies=replicas.frequencies,
        model=replicas.model).replace(backend=replicas.backend,
                                      model_source=replicas.model_source,
                                      **environment_identity(replicas))


def mfp_mvdr(
    covariance: np.ndarray, replicas, *,
    diagonal_loading: float = MVDR_DIAGONAL_LOADING
):
    """Return the minimum-variance (Capon) matched-field ambiguity surface.

    ``P_MV = 1 / (e^H K^-1 e)`` over unit-norm replicas, ``K`` loaded by
    ``diagonal_loading * tr(K)/N`` on its diagonal, the surface scaled to its
    maximum.

    Parameters
    ----------
    covariance : ndarray
        CSDM ``K`` (:func:`csdm`), shape ``(N, N)``.
    replicas : Replicas
        One frequency's bank over the same ``N`` elements.
    diagonal_loading : float, optional
        Loading as a fraction of ``tr(K)/N``, at least 0: larger flattens the
        surface toward Bartlett. Default is 0.01.

    Returns
    -------
    Field
        As :func:`mfp_bartlett`; ``reference`` is 1, the peak, and a candidate the
        processor cannot evaluate is NaN.

    Raises
    ------
    ConfigurationError
        Without a code: ``replicas`` not a Replicas, replicas of several
        frequencies, a ``covariance`` not ``(N, N)`` over the replicas'
        elements, a surface with no finite positive peak (a covariance with
        no power).

    Warns
    -----
    ValidityWarning
        A covariance carrying no power.

    See Also
    --------
    uacpy.sonar.mfp_bartlett : The linear processor.
    uacpy.acoustic_signal.mvdr : The processor on weight rows.
    uacpy.Covariance.mvdr : The same per frequency of an OASN covariance.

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
    >>> from uacpy.sonar import csdm, replica_bank, synthesize_replica
    >>> array = np.linspace(10.0, 90.0, 9)
    >>> bank = replica_bank(modes, array_depths=array,
    ...                     candidate_depths=[20.0, 40.0, 60.0],
    ...                     candidate_ranges=[1000.0, 2000.0, 3000.0])
    >>> data = synthesize_replica(modes, source_depth=40.0, ranges=2000.0,
    ...                           array_depths=array)
    >>> K = csdm(data[:, None])
    >>> from uacpy.sonar import mfp_mvdr
    >>> mfp_mvdr(K, bank).max().pinned
    {'depth': 40.0, 'range': 2000.0}
    """
    from uacpy.acoustic_signal.beamforming import mvdr as power
    from uacpy.core.results import ambiguity_field
    K, rows = _single_frequency_bank(covariance, replicas, 'mfp_mvdr')
    return ambiguity_field(
        power(K, rows, diagonal_loading=diagonal_loading, normalize='max'),
        replicas.candidates, reference_unit='1',
        frequencies=replicas.frequencies,
        model=replicas.model).replace(backend=replicas.backend,
                                      model_source=replicas.model_source,
                                      **environment_identity(replicas))
