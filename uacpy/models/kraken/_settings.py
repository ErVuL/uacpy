"""The settings records of a Kraken run: :class:`KrakenLaunch` (one
launch of the modes binary and, on a field run, field.exe) and
:class:`KrakenSettings` (every launch of a run and how their outputs make
the result)."""

import math
from dataclasses import dataclass
import numpy as np
from typing import Optional, Tuple, Union
from uacpy.core._records import FrozenRecord
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.run_settings import (
    EngineSettings, _DerivativeLimits, _mesh_count_meeting,
)
from uacpy.io.oalib_writer import at_mesh_count


def _mesh_points(count, frequency, deck_frequency) -> int:
    """The points a launch meshes a medium on at ``frequency`` (Hz) from its
    ``count`` at the deck frequency ``deck_frequency``: ``N =
    INT(NG·f/freq0)`` (``Kraken/kraken.f90:75``, ``Kraken/krakenc.f90:77``;
    no floor), in that order of operations."""
    return int(count * frequency / deck_frequency)


def _media_count(n) -> str:
    """``'1 medium'``, ``'3 media'``."""
    return f"{n} {'medium' if n == 1 else 'media'}"


def _launch_solving(launches, frequency):
    """The launch of ``launches`` that solved ``frequency`` (Hz): the one
    whose deck frequency it is, or whose band holds it.

    Raises
    ------
    ConfigurationError
        ``code='velocity.frequency_mismatch'`` when none did.
    """
    for launch in launches:
        solved = (launch.marched_frequencies
                  if launch.marched_frequencies is not None
                  else np.array([launch.deck_frequency]))
        if np.isclose(solved, frequency, rtol=1e-9, atol=0.0).any():
            return launch
    raise ConfigurationError(
        f"KrakenSettings: no launch of this run solved {frequency:g} Hz; the "
        f"field is not the one the run produced.",
        remediation="Pass the frequencies of the field the run returned "
                    "(field.frequencies).",
        code='velocity.frequency_mismatch', parameter='frequencies')


def _deck_media(env, profile_ranges):
    """``(top, bottom, thickness, speed)`` (m, m, m, m/s) of every medium of
    every profile of the modes deck a launch wrote on ``env``, one list per
    profile, water first; ``thickness`` is the difference of the two deck
    depths, as AT's reader takes it, and ``speed`` the one AT sizes the
    medium's mesh at, its last compressional sample or its shear speed
    where it has one.

    A single-profile deck carries :func:`~uacpy.io.oalib_writer.at_env_media`.
    A multi-profile deck carries the profiles at ``profile_ranges``
    (:func:`~uacpy.models.kraken._segments.segments_at_ranges`), each with
    the sub-bottom media
    :func:`~uacpy.io.oalib_writer.plan_multi_profile_media` lays out,
    pads onto the common bottom included."""
    from uacpy.io.oalib_writer import at_env_media, plan_multi_profile_media
    if profile_ranges is None:
        media, top = [], 0.0
        for thickness, speed in at_env_media(env):
            media.append((top, top + thickness, thickness, speed))
            top += thickness
        return [media]
    from uacpy.models.kraken._segments import segments_at_ranges
    segments = segments_at_ranges(env, profile_ranges)
    _n_media, _bottom, plans = plan_multi_profile_media(segments)
    profiles = []
    for (_range, segment), plan in zip(segments, plans):
        seafloor, water_speed = at_env_media(segment)[0]
        media = [(0.0, seafloor, seafloor, water_speed)]
        for top, bottom, cp, cs, *_rest in plan:
            shear = float(cs or 0.0)
            media.append((float(top), float(bottom),
                          float(bottom) - float(top),
                          shear if shear > 0.0 else float(cp)))
        profiles.append(media)
    return profiles


#: How a Kraken run turns its launches into a result
#: (:attr:`KrakenSettings.route`): ``'modes'`` a mode set; ``'field'`` one
#: narrowband field (a stack over a multi-depth source); ``'band'`` one
#: ``TopOpt(6)='B'`` deck carrying the whole band, or one per block of a band
#: longer than field.exe reads whole (``_grid.field_exe_blocks``), every
#: block's deck the band's settings; ``'band_bin'`` a band of
#: one bin, solved narrowband; ``'band_by_frequency'`` one narrowband launch
#: per bin (a range-dependent band: the multi-profile deck carries one
#: frequency).
_ROUTES = ('modes', 'field', 'band', 'band_bin', 'band_by_frequency')
_BAND_ROUTES = ('band', 'band_bin', 'band_by_frequency')


@dataclass(frozen=True, eq=False)
class KrakenLaunch(FrozenRecord):
    """One solve of the modes binary in a :class:`Kraken` run, and the
    ``field.exe`` run that sums its modes (none on a MODES run).

    Attributes
    ----------
    deck_frequency : float
        The modes deck's header frequency ``freq0`` (Hz): the frequency of a
        narrowband solve, and the one AT checks the mesh floor at.
    marched_frequencies : ndarray or None
        The frequency vector of a ``TopOpt(6)='B'`` deck (one ``.mod`` block
        per frequency), ``None`` on a narrowband deck.
    tabulation_depths : ndarray
        The receiver-depth line of the modes deck (m): where the ``.mod``
        tabulates the mode shapes, merged with the source depths by
        ``kraken.f90:573``.
    profile_ranges : ndarray or None
        Start range (m) of every profile of a multi-profile deck; ``None``
        for a single profile.
    c_low : float
        The deck's ``cLow`` (m/s), the same in every profile.
    c_high : tuple of float
        The deck's ``cHigh`` (m/s), one per profile.
    rmax : float
        The deck's ``RMax`` (m), the mesh-convergence scale of the solve.
    n_mesh : int or tuple of int
        The ``NG`` mesh count written on every medium line (0: the binary
        sizes each medium at ``deck_frequency``), or one count per medium,
        water first, on a band deck where a medium's own count would leave
        fewer than AT's 10 points at the band's lowest frequency
        (:func:`~uacpy.models.kraken._grid.band_n_mesh`).
    field_option : str or None
        ``field.exe``'s four-letter option (source geometry, coupling, beam
        pattern, coherence); ``None`` when no field is summed.
    check_depths : ndarray or None
        The depths (m) of the lost-mode check's grid that
        ``tabulation_depths`` holds beside the run's own depths
        (:mod:`~uacpy.models.kraken._mode_check`): empty when the run's own
        depths already sample the acoustic column finely enough. ``None``
        on kraken.exe, which runs no check. A MODES result leaves them
        out.
    """

    _REPR_UNITS = {'deck_frequency': 'Hz', 'marched_frequencies': 'Hz',
                   'tabulation_depths': 'm', 'profile_ranges': 'm', 'rmax': 'm',
                   'c_low': 'm/s', 'c_high': 'm/s', 'check_depths': 'm'}

    deck_frequency: float
    marched_frequencies: Optional[np.ndarray]
    tabulation_depths: np.ndarray
    profile_ranges: Optional[np.ndarray]
    c_low: float
    c_high: Tuple[float, ...]
    rmax: float
    n_mesh: Union[int, Tuple[int, ...]]
    field_option: Optional[str] = None
    check_depths: Optional[np.ndarray] = None

    _ARRAY_FIELDS = ('marched_frequencies', 'tabulation_depths', 'profile_ranges',
                     'check_depths')

    def __post_init__(self):
        # A list (the to_dict form) is stored as the tuple a frozen record
        # holds.
        object.__setattr__(self, 'c_high',
                           tuple(float(c) for c in self.c_high))
        if isinstance(self.n_mesh, (list, tuple, np.ndarray)):
            object.__setattr__(self, 'n_mesh',
                               tuple(int(n) for n in self.n_mesh))
        self._freeze_arrays()

    @classmethod
    def from_dict(cls, d) -> 'KrakenLaunch':
        return cls(**d)

    @property
    def n_profiles(self) -> int:
        """Profiles of the deck (1 for a single-profile deck)."""
        return len(self.c_high)

    def summary(self) -> str:
        freq = (f"{self.marched_frequencies.size} frequencies, {self.marched_frequencies[0]:g}-"
                f"{self.marched_frequencies[-1]:g} Hz" if self.marched_frequencies is not None
                else f"{self.deck_frequency:g} Hz")
        window = (f"{self.c_high[0]:.6g}" if len(set(self.c_high)) == 1
                  else f"{min(self.c_high):.6g}-{max(self.c_high):.6g}")
        text = (f"{freq}: c {self.c_low:.6g}..{window} m/s, RMax "
                f"{self.rmax:.6g} m, {self.tabulation_depths.size} "
                f"tabulation depths, n_mesh {self.n_mesh}")
        if self.n_profiles > 1:
            text += f", {self.n_profiles} profiles"
        if self.field_option is not None:
            text += f", field option {self.field_option!r}"
        return text


@dataclass(frozen=True, eq=False)
class KrakenSettings(EngineSettings):
    """The settings one :class:`Kraken` run resolved, before launching:
    ``Kraken().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the result it produced.

    Attributes
    ----------
    backend : str
        The modes binary, ``'kraken'`` or ``'krakenc'``.
    backend_origin : str
        ``'Kraken(backend=…)'`` when pinned, else the condition of the
        environment that chose it (:meth:`Kraken.select_backend`).
    interp_ssp : str
        The SSP interpolation the deck carries: the constructor's, or for
        ``None`` ``'linear'``, the rule of every deck that holds one
        sound-speed profile
        (:func:`~uacpy.io.oalib_writer.single_profile_ssp_interp`).
    route : str
        How the launches become the result (``'modes'``, ``'field'``,
        ``'band'``, ``'band_bin'``, ``'band_by_frequency'``). Every route
        but ``'modes'`` sums the modes with ``field.exe``.
    c_low_origin, c_high_origin : str
        Which rule of the phase-speed window
        (:func:`_window.phase_speed_window`) set each bound.
    rmax_origin : str
        Where every launch's ``RMax`` came from.
    mode_points_per_meter : float or None
        The density (points/m) of the mode tabulation grid of a field run;
        ``None`` on a MODES run, whose grid is the receiver's depths.
    mode_coupling : str
        ``'adiabatic'`` or ``'coupled'`` on a multi-profile deck, ``'none'``
        on a single profile.
    n_modes : int or None
        The cap on the modes ``field.exe`` sums (FLP ``MLimit``) and a MODES
        result keeps.
    evaluated_depths : ndarray or None
        The receiver depths ``field.exe`` evaluates, when some requested
        depths lie in an elastic sub-bottom medium it cannot evaluate;
        ``None`` when it evaluates every requested depth.
    receiver_keep : tuple of bool or None
        Which requested receiver depths are evaluated (the others come back
        NaN); ``None`` when all are.
    launches : tuple of KrakenLaunch
        Every modes solve of the run, in launch order.
    notices : tuple of Notice
        One per condition of these settings the run warns about: its
        short ``note`` and the ``message`` ``run`` and ``run_settings``
        announce (``validate_inputs`` announces nothing).
    """

    backend: str
    backend_origin: str
    interp_ssp: str
    route: str
    c_low_origin: str
    c_high_origin: str
    rmax_origin: str
    mode_points_per_meter: Optional[float]
    mode_coupling: str
    n_modes: Optional[int]
    evaluated_depths: Optional[np.ndarray]
    receiver_keep: Optional[Tuple[bool, ...]]
    launches: Tuple[KrakenLaunch, ...]

    _ARRAY_FIELDS = ('evaluated_depths',)
    _TABLE_FIELD = 'launches'

    def __post_init__(self):
        if self.route not in _ROUTES:
            raise ConfigurationError(
                f"KrakenSettings.route must be one of {_ROUTES}; "
                f"got {self.route!r}.")
        # The to_dict forms (lists, dicts) are stored as the tuples and
        # records a frozen record holds.
        object.__setattr__(self, 'launches', tuple(
            launch if isinstance(launch, KrakenLaunch)
            else KrakenLaunch.from_dict(launch) for launch in self.launches))
        if self.receiver_keep is not None:
            object.__setattr__(self, 'receiver_keep',
                               tuple(bool(k) for k in self.receiver_keep))
        super().__post_init__()

    def _derivative_limits(self, env, depths, ranges, frequencies
                           ) -> Optional[_DerivativeLimits]:
        """The finite-difference mesh of every medium, in depth, at each of
        ``frequencies``: the mode shapes come from the first, coarsest mesh
        of the Richardson sequence (``Kraken/kraken.f90:269``,
        ``Kraken/krakenc.f90:263``) and are interpolated linearly onto the
        tabulation depths (``misc/calculateweights.f90:49``), so a depth
        derivative inside one mesh cell is a chord slope. The modal sum is
        evaluated at every range, which has no such limit.

        Each frequency is read off the launch that solved it: the one whose
        deck frequency it is, or whose band (``TopOpt(6)='B'``) holds it.
        That launch meshes a medium on
        ``N = INT(NG·f/freq0)`` points (``Kraken/kraken.f90:75``,
        ``Kraken/krakenc.f90:77``; no floor), ``freq0`` its deck frequency
        and ``NG`` its ``n_mesh`` count, pinned or, for 0, AT's own count at
        ``freq0`` (:func:`~uacpy.io.oalib_writer.at_mesh_count`); the cell
        is the medium's
        thickness over ``N``. A multi-profile deck gives one interval per
        medium of each profile, each the coarsest of the profiles holding
        it.

        Parameters
        ----------
        env : Environment
            The environment the run used, whose media the decks meshed.
        depths : array_like
            Depths (m) of the field (unused).
        ranges : array_like
            Range axis (m) of the field (unused).
        frequencies : array_like
            The field's frequencies (Hz), each one a launch of this run
            solved.

        Returns
        -------
        _DerivativeLimits
            The depth interval of every medium, with its cell at each
            frequency, named for ``n_mesh``.

        Raises
        ------
        ConfigurationError
            ``code='velocity.frequency_mismatch'`` for a frequency no launch
            of this run solved; ``code='velocity.environment_mismatch'``
            when a launch recorded one count per medium for a deck of other
            media than ``env`` gives. Either way the field or the
            environment is not the run's.
        """
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float)).ravel()
        cells, decks = {}, {}
        for i, frequency in enumerate(freqs):
            launch = _launch_solving(self.launches, frequency)
            counts = launch.n_mesh
            # The launches of a band solved bin by bin share a few
            # segmentations, each laid out once.
            key = (None if launch.profile_ranges is None
                   else tuple(launch.profile_ranges.tolist()))
            if key not in decks:
                decks[key] = _deck_media(env, launch.profile_ranges)
            for media in decks[key]:
                if isinstance(counts, tuple) and len(counts) != len(media):
                    raise ConfigurationError(
                        f"KrakenSettings: the run wrote n_mesh={counts}, one "
                        f"count per medium, but this environment gives the "
                        f"deck {_media_count(len(media))}; it is not the "
                        f"environment the run used.",
                        remediation="Pass the environment the engine ran "
                                    "on: model.projected_environment(...) "
                                    "with the call the run was given.",
                        code='velocity.environment_mismatch',
                        parameter='env')
                for m, (top, bottom, thickness, speed) in enumerate(media):
                    count = counts[m] if isinstance(counts, tuple) else counts
                    if count == 0:
                        count = at_mesh_count(
                            thickness, speed, launch.deck_frequency)
                    n = _mesh_points(count, frequency, launch.deck_frequency)
                    cell = thickness / n if n > 0 else math.inf
                    row = cells.setdefault((top, bottom), [0.0] * freqs.size)
                    row[i] = max(row[i], cell)
        return _DerivativeLimits(interpolation=tuple(
            ('depth', top, bottom, tuple(row), 'n_mesh')
            for (top, bottom), row in sorted(cells.items())))

    def _derivative_remedy(self, limit, axis, knob, need, *, frequency,
                           cell=None, unmeshed=None,
                           frequencies=None) -> str:
        """The ``n_mesh`` count each medium that warned needs, the value to
        pass: the least count that meshes the medium, at every bin of
        ``frequencies`` on the launch that solved it
        (``N = INT(n_mesh·f/f0)``, :func:`_mesh_points`), finely enough for
        that bin (:func:`~uacpy.core.run_settings._mesh_count_meeting`);
        ``''`` for any other limit. A medium the deck meshed on no point is
        covered, since every bin needs at least one. See
        :meth:`EngineSettings._derivative_remedy`."""
        if limit != 'interpolation' or knob != 'n_mesh':
            return ''
        bins = np.atleast_1d(np.asarray(
            frequency if frequencies is None else frequencies,
            dtype=float)).ravel()
        lines = [(float(f), _launch_solving(self.launches, f).deck_frequency)
                 for f in bins]
        counts = ' and '.join(
            f"the medium at {lower:g}-{upper:g} m needs n_mesh={count} "
            f"({upper - lower:g} m at {speed:.6g} m/s)"
            for lower, upper, meets, speed in need
            for count in [_mesh_count_meeting(
                upper - lower, meets, frequency, lines, _mesh_points)])
        low, high = float(bins.min()), float(bins.max())
        covered = (f"every bin from {low:g} to {high:g} Hz" if high > low
                   else f"{high:g} Hz")
        decks = sorted({f0 for _f, f0 in lines})
        line = (f"f0 = {decks[0]:g} Hz" if len(decks) == 1 else
                "f0, each launch's own")
        return (f"{counts}; n_mesh is one count for every medium or one per "
                f"medium, water first, at the deck's frequency line ({line}), "
                f"from which a band deck meshes bin f on INT(n_mesh·f/f0) "
                f"points, and the count named is the one to pass for "
                f"{covered}")

    def summary_lines(self):
        """One ``(name, text)`` pair per field, one line per launch (a band
        solved bin by bin is summarised), the notices shortened."""
        out = [(name, text) for name, text in super().summary_lines()
               if name not in ('launches', 'note', 'notices',
                               'receiver_keep')]
        if self.receiver_keep is not None:
            out.append(('receiver_keep', f"{sum(self.receiver_keep)} of "
                                         f"{len(self.receiver_keep)} depths"))
        if len(self.launches) <= 3:
            out.extend((f"launch {i}", launch.summary())
                       for i, launch in enumerate(self.launches))
        else:
            freqs = [launch.deck_frequency for launch in self.launches]
            out.append(('launches', (
                f"{len(self.launches)}, one per frequency, "
                f"{min(freqs):g}-{max(freqs):g} Hz; first: "
                f"{self.launches[0].summary()}")))
        out.extend((name, text) for name, text in super().summary_lines()
                   if name == 'note')
        return out
