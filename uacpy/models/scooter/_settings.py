"""The settings record one :class:`~uacpy.models.scooter.Scooter` run
resolves before it launches."""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.run_settings import (
    EngineSettings, _DerivativeLimits, _mesh_count_meeting,
)

#: The fewest points ``scooter.f90:106-111`` meshes a medium on, whatever
#: count the deck asks for.
_SCOOTER_MIN_MESH_POINTS = 100


def _mesh_points(count, frequency, freq0) -> int:
    """The points the deck meshes a medium on at ``frequency`` (Hz) from its
    ``count`` at the reference ``freq0``: ``N = MAX(INT(f/freq0 · NG),
    100)`` (``Scooter/scooter.f90:106-111``), in that order of
    operations."""
    return max(int(frequency / freq0 * count), _SCOOTER_MIN_MESH_POINTS)


@dataclass(frozen=True, eq=False)
class ScooterSettings(EngineSettings):
    """The settings one :class:`Scooter` run resolved, before launching:
    ``Scooter().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the field it produced.

    Attributes
    ----------
    c_low, c_high : float
        The phase-speed window (m/s) of the wavenumber integration, the
        deck's ``cLow`` / ``cHigh``. Unpinned, ``c_low`` is 0.90 × the
        slowest wave of the problem: every medium's compressional and shear
        speed (half-spaces included) and every Scholte wave
        (``scooter.f90:258``; Brekhovskikh & Lysanov eq. 3.4.29;
        :func:`~uacpy.core.engine_defaults.default_c_low`), and ``c_high``
        is the unbounded ``DEFAULT_C_MAX_UNBOUNDED`` (1e9 m/s, ``k_min = 0``,
        Jensen et al., ch. 4 App. 1) over every seabed.
    c_low_origin, c_high_origin : str
        Where each bound came from: the constructor, or the rule above.
    rmax : float
        The spectral ``RMax`` (m), ``receiver.ranges.max() ×
        rmax_factor``, written in km; it fixes the wavenumber sampling.
    rmax_factor : float
        The multiplier that ``rmax`` was built with.
    rmax_factor_origin : str
        Where ``rmax_factor`` came from: the constructor, or the default
        (2.0 in every run mode, the toolbox's Scooter decks).
    n_mesh : int or tuple of int
        The mesh points the deck asks for: one count for every medium, or
        one per medium, water first (``0``: the binary sizes that medium
        itself).
    interp_ssp : str
        The SSP interpolation the deck carries: the constructor's, or for
        ``None`` ``'linear'``, the single-profile decks' rule
        (:func:`~uacpy.io.oalib_writer.single_profile_ssp_interp`).
    mesh_reference_frequency : float
        The deck's header frequency ``freq0`` (Hz), the lowest bin of a band
        deck (:func:`~uacpy.io.oalib_writer.at_deck_frequency`): AT checks
        the mesh floor at it, and ``scooter.f90:106-111`` scales the mesh of
        every swept frequency from it, with a 100-point floor per medium.
    deck_max_frequency : float
        ``freqVec(Nfreq)`` (Hz), the frequency ``scooter.f90:67-69`` sizes
        the wavenumber grid at.
    n_wavenumbers : int
        The wavenumber samples ``scooter.f90:69`` derives from this deck.
    taper : float
        The fraction of the wavenumber span rolled off at each edge before
        the Hankel transform (``0``: none). The pass band is placed on the
        phase-speed grid the binary writes into the ``.grn``.
    peak_memory_bytes : int
        The memory one launch reaches at peak (bytes): twice the complex64
        Green's-function cube ``read_grn_file`` allocates, plus the
        transform kernel.
    notices : tuple of Notice
        One per condition of these settings the run warns about: its
        short ``note`` and the ``message`` ``run`` and ``run_settings``
        announce (``validate_inputs`` announces nothing).
    """

    c_low: float
    c_low_origin: str
    c_high: float
    c_high_origin: str
    rmax: float
    rmax_factor: float
    rmax_factor_origin: str
    n_mesh: Union[int, Tuple[int, ...]]
    interp_ssp: str
    mesh_reference_frequency: float
    deck_max_frequency: float
    n_wavenumbers: int
    taper: float
    peak_memory_bytes: int

    def __post_init__(self):
        # A list (the to_dict form) is stored as the tuple a frozen record
        # holds.
        if not isinstance(self.n_mesh, int):
            object.__setattr__(self, 'n_mesh',
                               tuple(int(n) for n in self.n_mesh))
        super().__post_init__()

    def _derivative_limits(self, env, depths, ranges, frequencies
                           ) -> Optional[_DerivativeLimits]:
        """The finite-difference mesh of every medium, in depth, at each of
        ``frequencies``: the Green's function is solved on it and
        interpolated linearly onto the receiver depths
        (``Scooter/scooter.f90:667``), so a depth derivative inside one mesh
        cell is a chord slope. The Hankel transform is evaluated at every
        range, which has no such limit.

        At frequency ``f`` the binary meshes a medium on
        ``N = MAX(INT(f/freq0 · NG), 100)`` points
        (``Scooter/scooter.f90:106-111``), ``freq0`` being
        ``mesh_reference_frequency`` and ``NG`` the ``n_mesh`` count,
        pinned or, for 0, AT's own count at ``freq0``: 20 points per
        wavelength at the medium's last compressional speed (its shear
        speed where it has one), rounded down, and at least 10
        (``misc/ReadEnvironmentMod.f90:101-108``). The cell is the medium's
        thickness over ``N``.

        Parameters
        ----------
        env : Environment
            The environment the run used, whose media the deck meshed
            (:func:`~uacpy.io.oalib_writer.at_env_media`).
        depths : array_like
            Depths (m) of the field (unused).
        ranges : array_like
            Range axis (m) of the field (unused).
        frequencies : array_like
            The field's frequencies (Hz), none above ``deck_max_frequency``.

        Returns
        -------
        _DerivativeLimits
            The depth interval of every medium, with its cell at each
            frequency, named for ``n_mesh``.

        Raises
        ------
        ConfigurationError
            ``code='velocity.environment_mismatch'`` when ``n_mesh`` holds
            one count per medium for a deck of other media than ``env``
            gives: it is not the environment the run used;
            ``code='velocity.frequency_mismatch'`` for a frequency above
            ``deck_max_frequency``, which the deck never reached.
        """
        from uacpy.io.oalib_writer import at_env_media, at_mesh_count
        media = at_env_media(env)
        counts = self.n_mesh
        if isinstance(counts, tuple) and len(counts) != len(media):
            n = len(media)
            raise ConfigurationError(
                f"ScooterSettings: the run wrote n_mesh={counts}, one count "
                f"per medium, but this environment gives the deck {n} "
                f"{'medium' if n == 1 else 'media'}; it is not the "
                f"environment the run used.",
                remediation="Pass the environment the engine ran on: "
                            "model.projected_environment(...) with the call "
                            "the run was given.",
                code='velocity.environment_mismatch', parameter='env')
        freq0 = self.mesh_reference_frequency
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float)).ravel()
        above = freqs[freqs > self.deck_max_frequency * (1.0 + 1e-9)]
        if above.size:
            raise ConfigurationError(
                f"ScooterSettings: the deck of this run reached "
                f"{self.deck_max_frequency:g} Hz, but the field is asked "
                f"for at {above[0]:g} Hz; the field is not the one the run "
                f"produced.",
                remediation="Pass the frequencies of the field the run "
                            "returned (field.frequencies).",
                code='velocity.frequency_mismatch', parameter='frequencies')
        interpolation, top = [], 0.0
        for m, (thickness, speed) in enumerate(media):
            count = counts[m] if isinstance(counts, tuple) else counts
            if count == 0:
                count = at_mesh_count(thickness, speed, freq0)
            cells = tuple(thickness / _mesh_points(count, f, freq0)
                          for f in freqs)
            interpolation.append(('depth', top, top + thickness, cells,
                                  'n_mesh'))
            top += thickness
        return _DerivativeLimits(interpolation=tuple(interpolation))

    def _derivative_remedy(self, limit, axis, knob, need, *, frequency,
                           cell=None, unmeshed=None,
                           frequencies=None) -> str:
        """The ``n_mesh`` count each medium that warned needs, the value to
        pass: the least count that meshes the medium, at every bin of
        ``frequencies`` (:func:`_mesh_points`, from
        ``mesh_reference_frequency``), finely enough for that bin
        (:func:`~uacpy.core.run_settings._mesh_count_meeting`); ``''`` for
        any other limit. See :meth:`EngineSettings._derivative_remedy`."""
        if limit != 'interpolation' or knob != 'n_mesh':
            return ''
        bins = np.atleast_1d(np.asarray(
            frequency if frequencies is None else frequencies,
            dtype=float)).ravel()
        lines = [(float(f), self.mesh_reference_frequency) for f in bins]
        counts = ' and '.join(
            f"the medium at {lower:g}-{upper:g} m needs n_mesh={count} "
            f"({upper - lower:g} m at {speed:.6g} m/s)"
            for lower, upper, meets, speed in need
            for count in [_mesh_count_meeting(
                upper - lower, meets, frequency, lines, _mesh_points)])
        low, high = float(bins.min()), float(bins.max())
        covered = (f"every bin from {low:g} to {high:g} Hz" if high > low
                   else f"{high:g} Hz")
        return (f"{counts}; n_mesh is one count for every medium or one per "
                f"medium, water first, at the deck's frequency line (f0 = "
                f"{self.mesh_reference_frequency:g} Hz), from which the deck "
                f"meshes "
                f"frequency f on MAX(INT(f/f0·n_mesh), "
                f"{_SCOOTER_MIN_MESH_POINTS}) points, and the count named is "
                f"the one to pass for {covered}")
