"""Exposure of a moving source over a real seafloor.

:func:`exposure_fans` runs a fan of transects at each waypoint of a track;
:meth:`uacpy.Field.accumulate_shots` sums the shots of the track over them, and
:meth:`uacpy.Field.accumulate_passage` a continuous source.
"""

from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from typing import Optional

import numpy as np

from uacpy.core._validate import require_finite, require_real_array
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._weighting_inputs import warn_in_air_group_in_water
from uacpy.core.acoustics._bins import bin_edges
from uacpy.core.acoustics.weighting import frequency_weighting
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError, UACPYError
from uacpy.core.geo import as_coordinates
from uacpy.core.receiver import Receiver
from uacpy.core.results import Field
from uacpy.core.results._base import joint_environment_identity
from uacpy.core.results._exposure_fans import FAN_AXES
from uacpy.core.run_settings import RunMode
from uacpy.parallel import Job, _scratch_policy, run_parallel

__all__ = ['exposure_fans']

#: degrees, the default step between the bearings of a fan.
_BEARING_STEP = 10.0

#: Frequencies a weighting function is read at up to the Nyquist frequency of
#: a waveform, besides those of the source.
_WEIGHTING_SAMPLES = 4097

#: A transect runs past the last receiver by this factor, so the rounding of
#: its end coordinates leaves none outside it.
_RANGE_MARGIN = 1.0 + 1e-6


def __dir__():
    return sorted(set(__all__) | {n for n in globals() if n.startswith('__')})


class _ReceivedMap:
    """A model whose run returns the map ``received`` (:class:`_Shot`,
    :class:`_Continuous`) makes of its ``H(f)``, so a worker sends back no
    ``H(f)``."""

    def __init__(self, model, received, place):
        self.model, self.received, self.place = model, received, place

    def scratch_policy(self):
        return _scratch_policy(self.model)

    def run(self, env, source, receiver, *, run_mode):
        try:
            return self.received(self.model.run(env, source, receiver,
                                                run_mode=run_mode))
        except UACPYError as error:
            error.add_note(f"exposure_fans, at {self.place}")
            raise


class _Tabulated:
    """A weighting function read at ``frequencies`` (Hz) once, linear in power
    between them: a worker takes it whatever the function is."""

    def __init__(self, weighting, frequencies):
        self.frequencies = np.unique(frequencies)
        self.gain = 10.0 ** (frequency_weighting(self.frequencies, weighting)
                             / 10.0)

    def __call__(self, frequency):
        with np.errstate(divide='ignore'):
            return 10.0 * np.log10(np.interp(frequency, self.frequencies,
                                             self.gain))


class _Shot:
    """The SEL map of one shot of a waveform."""

    def __init__(self, **exposure):
        self.exposure = exposure

    def __call__(self, field):
        return field.sound_exposure_level(**self.exposure)


class _Continuous:
    """The received-level map of a continuous source: ``power`` its mean
    square source pressure (µPa² m²) in the bin of each frequency."""

    def __init__(self, power, frequencies, weighting):
        gain = (1.0 if weighting is None else
                10.0 ** (frequency_weighting(frequencies, weighting) / 10.0))
        self.power, self.weighting = power, weighting
        self.total = np.sum(power * gain)

    def __call__(self, field):
        loss = field.broadband_loss(np.sqrt(self.power),
                                    weighting=self.weighting)
        # The weighted level of the source is no source level of the run.
        return loss.at_source_level(10.0 * np.log10(self.total)).replace(
            source_level_dB=None)


def _power_per_bin(psd_dB, frequencies, who):
    """Mean square source pressure (µPa² m²) in the bin of each of the
    ``frequencies`` (Hz), of a density level given as a function or a table."""
    if frequencies.size < 2:
        raise ConfigurationError(
            f"{who}: a spectral density needs a band, two frequencies or more "
            f"in the source.", code='frequencies.no_band', parameter='source')
    if callable(psd_dB):
        level = require_real_array(psd_dB(frequencies),
                                   f'{who}: source_psd_dB',
                                   parameter='source_psd_dB')
        if level.shape not in ((), frequencies.shape):
            raise ConfigurationError(
                f"{who}: source_psd_dB returned shape {level.shape} for "
                f"{frequencies.size} frequencies; it gives one level for each.",
                code='source_psd.wrong_form', parameter='source_psd_dB')
        level = np.broadcast_to(level, frequencies.shape)
    else:
        if not isinstance(psd_dB, (tuple, list)) or len(psd_dB) != 2:
            raise ConfigurationError(
                f"{who}: source_psd_dB is a function of the frequency or a "
                f"(frequencies, levels) pair.", code='source_psd.wrong_form',
                parameter='source_psd_dB')
        at, levels = (require_real_array(values, f'{who}: source_psd_dB',
                                         parameter='source_psd_dB')
                      for values in psd_dB)
        if (at.ndim != 1 or at.shape != levels.shape or not at.size
                or not at[0] > 0.0 or not np.all(np.diff(at) > 0.0)):
            raise ConfigurationError(
                f"{who}: source_psd_dB is two 1-D arrays of one length, the "
                f"frequencies positive and increasing.",
                code='source_psd.wrong_form', parameter='source_psd_dB')
        if frequencies[0] < at[0] or frequencies[-1] > at[-1]:
            raise ConfigurationError(
                f"{who}: source_psd_dB spans {at[0]:g}-{at[-1]:g} Hz, and the "
                f"source {frequencies[0]:g}-{frequencies[-1]:g} Hz.",
                remediation="Give the spectrum over the whole band of the "
                            "source, or narrow the source to it.",
                code='source_psd.not_covered', parameter='source_psd_dB')
        level = np.interp(np.log(frequencies), np.log(at), levels)
    require_finite(level, f'{who}: source_psd_dB', parameter='source_psd_dB')
    low, high = bin_edges(frequencies)
    return 10.0 ** (level / 10.0) * (high - low)


def _received_from(source_waveform, sample_rate, source_psd_dB, source,
                   weighting, who):
    """What a worker makes of an ``H(f)``, from the one source signal given."""
    frequencies = np.asarray(source.frequencies, dtype=float)
    if weighting is not None:
        frequency_weighting(frequencies, weighting)      # refuses a wrong one
    if source_psd_dB is not None:
        if source_waveform is not None or sample_rate is not None:
            raise ConfigurationError(
                f"{who}: source_psd_dB is a continuous source, source_waveform "
                f"and sample_rate are a pulse; give one of the two.",
                code='source_signal.given_twice', parameter='source_psd_dB')
        warn_in_air_group_in_water(weighting, REFERENCE_PRESSURE_WATER, who)
        if callable(weighting):
            weighting = _Tabulated(weighting, frequencies)
        return _Continuous(_power_per_bin(source_psd_dB, frequencies, who),
                           frequencies, weighting)
    if source_waveform is None or sample_rate is None:
        raise ConfigurationError(
            f"{who}: the source needs a signal.",
            remediation="Pass source_waveform= and sample_rate= for a pulse, "
                        "or source_psd_dB= for a continuous source.",
            code='value.missing', parameter='source_waveform' if
            source_waveform is None else 'sample_rate')
    if callable(weighting):
        # The whole band of the waveform: the energy outside the source's
        # frequencies is weighted too, to say how much of it they leave out.
        weighting = _Tabulated(weighting, np.concatenate([
            frequencies, np.linspace(0.0, sample_rate / 2.0,
                                     _WEIGHTING_SAMPLES)]))
    return _Shot(source_waveform=source_waveform, sample_rate=sample_rate,
                 weighting=weighting)


@contextmanager
def _gathered(said, place):
    """Add the warnings of the block to ``said`` as ``(place, warning)``, and
    ``place`` to an error that leaves it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            yield
        except UACPYError as error:
            error.add_note(f"exposure_fans, at {place}")
            raise
        finally:
            said += [(place, w) for w in caught]


def _raise_like_ones_once(said, who):
    """Raise the gathered warnings, those that differ in their numbers alone as
    one: the first, with where it arose and their count."""
    like = {}
    for place, w in said:
        message = str(w.message)
        named = re.match(r'run_parallel job \'(.*?)\': ', message)
        if named:
            place, message = named[1], message[named.end():]
        like.setdefault((w.category, re.sub(r'[-\d.]+', '#', message)),
                        []).append((place, message))
    for (category, _), ones in like.items():
        place, message = ones[0]
        warnings.warn(f"{who}, {len(ones)} time(s), first at {place}: "
                      f"{message}", category,
                      skip_file_prefixes=USER_FRAME_SKIP)


def _coast_source(environment) -> str:
    """Where :func:`~uacpy.data.fetch_radials` reads the coast: the installed
    grid alone where the bathymetry is told to, else GEBCO."""
    named = environment.get('bathymetry_sources')
    named = [named] if isinstance(named, str) else list(named or ())
    local = bool(named) and all(str(n).lower() == 'local' for n in named)
    return 'local' if local else 'gebco'


def exposure_fans(model, environment, points, source, receiver, *,
                  source_waveform=None, sample_rate: Optional[float] = None,
                  source_psd_dB=None, weighting=None, bearings_deg=None,
                  depth_min: float = 0.0,
                  n_workers: Optional[int] = None) -> Field:
    """Compute what a source delivers along a fan of transects at each waypoint.

    The propagation of a moving source, run once in parallel;
    :meth:`uacpy.Field.accumulate_shots` then sums any shots along the track, and
    :meth:`uacpy.Field.accumulate_passage` a continuous source.

    Parameters
    ----------
    model : PropagationModel
        The engine, run in ``BROADBAND`` mode.
    environment : dict or Environment
        Keywords of :func:`uacpy.data.fetch_environment` for every transect, or
        one environment for all of them.
    points : array_like
        Waypoints ``(lat, lon)`` in track order, decimal degrees, shape
        ``(n, 2)``.
    source : Source
        The frequencies and every source depth of the track.
    receiver : Receiver
        The depth and range grid; its last range is the length of a transect.
    source_waveform : ndarray, optional
        The 1-D waveform of a shot, Pa at 1 m; or else ``source_psd_dB``.
    sample_rate : float, optional
        Rate of the waveform, Hz, required with it.
    source_psd_dB : callable or (array_like, array_like), optional
        Spectral density level of a continuous source, dB re 1 µPa² m²/Hz: a
        function of the frequency (Hz) or a ``(frequencies, levels)`` table,
        interpolated in log-frequency.
    weighting : str, callable or (array_like, array_like), optional
        As in :meth:`uacpy.Field.sound_exposure_level`. Default is None.
    bearings_deg : array_like, optional
        Compass bearings of a fan, degrees. Default is None: every 10.
    depth_min : float, optional
        Water depth (m) at which a fetched transect stops. Default is 0: the
        coast.
    n_workers : int, optional
        Runs at once, as in :func:`uacpy.run_parallel`. Default is None.

    Returns
    -------
    Field
        ``kind='sound_exposure'`` of one shot, or the received ``kind='level'``
        of a continuous source, on ``(waypoint, source_depth, bearing_deg,
        depth, range)``; ``-inf`` past a coast and below the seabed.

    Raises
    ------
    ConfigurationError
        ``points.wrong_shape`` (``points``), ``bearings.repeated``,
        ``value.empty`` (``bearings_deg``), ``environment.wrong_type``,
        ``environment.keyword_set_here`` (``point``, ``transect_to``),
        ``receiver.no_positive_range``, ``receiver.none_in_water``,
        ``value.missing``, ``source_signal.given_twice`` (a waveform and a
        spectrum), ``source_psd.wrong_form``, ``source_psd.not_covered``,
        ``frequencies.no_band`` (a spectrum on one frequency),
        ``value.not_finite``, ``value.not_a_number``; the refusals of
        :func:`uacpy.data.fetch_radials` and of the runs.
    DataFetchError
        A waypoint on land or no deeper than ``depth_min``; a failed fetch. This
        and every error of a transect notes its waypoint and bearing.

    Warns
    -----
    UACPYWarning
        The warnings of the fetches and the runs, like ones as one with their
        count.

    See Also
    --------
    uacpy.Field.accumulate_shots : Sums the shots of the track on a map.
    uacpy.Field.accumulate_passage : Sums a continuous source on a map.
    uacpy.data.points_along : Waypoints and shots from the corners of a track.
    uacpy.data.fetch_radials : How a transect stops at the coast.

    Notes
    -----
    A script calls it under ``if __name__ == '__main__':``, as
    :func:`uacpy.run_parallel`.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import tone_burst
    >>> track = [(56.90, -6.35), (56.92, -6.30)]
    >>> fans = uacpy.exposure_fans(
    ...     uacpy.Bellhop(), dict(date='2024-06-15', bottom='sand'), track,
    ...     uacpy.Source(depths=5.0, frequencies=np.arange(500.0, 1500.0, 5.0)),
    ...     uacpy.Receiver(depths=[20.0], ranges=np.arange(50.0, 5000.0, 50.0)),
    ...     source_waveform=tone_burst(1000.0, 10, sample_rate=8000.0),
    ...     sample_rate=8000.0)  # doctest: +SKIP
    >>> plan = fans.accumulate_shots(track, lats=np.linspace(56.88, 56.94, 60),
    ...                              lons=np.linspace(-6.4, -6.25, 80)
    ...                              )  # doctest: +SKIP
    """
    who = 'exposure_fans'
    points = as_coordinates(points, f'{who}: points', 'points')
    bearings = np.atleast_1d(require_real_array(
        np.arange(0.0, 360.0, _BEARING_STEP) if bearings_deg is None
        else bearings_deg, f'{who}: bearings_deg', parameter='bearings_deg'))
    require_finite(bearings, f'{who}: bearings_deg', parameter='bearings_deg')
    if not bearings.size:
        raise ConfigurationError(f"{who}: bearings_deg is empty.",
                                 code='value.empty', parameter='bearings_deg')
    wrapped = np.unique(bearings % 360.0)
    if wrapped.size != bearings.size:
        raise ConfigurationError(
            f"{who}: bearings_deg holds one direction twice.",
            code='bearings.repeated', parameter='bearings_deg')
    if not isinstance(environment, (dict, Environment)):
        raise ConfigurationError(
            f"{who}: environment is an Environment or a dict of "
            f"fetch_environment keywords; got {type(environment).__name__}.",
            code='environment.wrong_type', parameter='environment')
    own = ({'point', 'transect_to'}.intersection(environment)
           if isinstance(environment, dict) else ())
    if own:
        raise ConfigurationError(
            f"{who}: environment gives {sorted(own)}, which each transect "
            f"sets.", remediation="Leave them out: points and bearings_deg "
                                  "place the transects.",
            code='environment.keyword_set_here', parameter='environment')
    ranges, depths = receiver.ranges, receiver.depths
    if ranges[0] <= 0.0:
        raise ConfigurationError(
            f"{who}: the receiver starts at range {ranges[0]:g} m, where a "
            f"run has no level and the track passes.",
            remediation="Start the ranges at a few metres.",
            code='receiver.no_positive_range', parameter='receiver')
    received = _received_from(source_waveform, sample_rate, source_psd_dB,
                              source, weighting, who)
    jobs, cells, said = [], [], []

    def add(env, reached, waypoint, bearing, place):
        """One run over the receivers in the water of ``env``."""
        seabed = np.interp(ranges[:reached], env.bathymetry.ranges,
                           env.bathymetry.depths)
        wet = int(np.count_nonzero(depths < seabed.max()))
        if wet:
            jobs.append(Job(_ReceivedMap(model, received, place), env, source,
                            Receiver(depths=depths[:wet],
                                     ranges=ranges[:reached]),
                            run_mode=RunMode.BROADBAND, label=place))
            cells.append((waypoint, bearing, depths[:wet, None] >= seabed))

    if isinstance(environment, Environment):
        add(environment, ranges.size, slice(None), slice(None),
            'every waypoint')
    else:
        from uacpy.data import fetch_environment, fetch_radials
        fetch = {k: environment[k] for k in ('timeout', 'verbose')
                 if k in environment}
        try:
            for w, point in enumerate(points):
                place = f'waypoint {w} ({point[0]:.4f}, {point[1]:.4f})'
                with _gathered(said, place):
                    ends, lengths = fetch_radials(
                        point, bearings_deg=wrapped, depth_min=depth_min,
                        range_max=ranges[-1] * _RANGE_MARGIN,
                        source=_coast_source(environment), **fetch)
                for b, (end, length) in enumerate(zip(ends, lengths)):
                    reached = int(np.count_nonzero(ranges <= length))
                    if not reached:
                        continue
                    along = f'{place}, bearing {wrapped[b]:g}°'
                    with _gathered(said, along):
                        env = fetch_environment(point, transect_to=end,
                                                **environment)
                    add(env, reached, slice(w, w + 1), slice(b, b + 1), along)
        finally:
            _raise_like_ones_once(said, who)
    if not jobs:
        raise ConfigurationError(
            f"{who}: no receiver lies in the water of any transect.",
            remediation="Give the receiver shallower depths or shorter "
                        "ranges.", code='receiver.none_in_water',
            parameter='receiver')

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            maps = run_parallel(jobs, n_workers=n_workers).results
    finally:
        _raise_like_ones_once([(who, w) for w in caught], who)

    data = np.full((len(points), len(source.depths), wrapped.size,
                    depths.size, ranges.size), -np.inf)
    for (waypoint, bearing, buried), shot in zip(cells, maps):
        levels = shot.data.reshape(len(source.depths), 1, *buried.shape)
        data[waypoint, :, bearing, :buried.shape[0], :buried.shape[1]] = (
            np.where(buried, -np.inf, levels))
    first = maps[0]
    lats, lons = np.transpose(points)
    return first.replace(
        data=data, metadata={}, run_settings=None,
        coords=dict(zip(FAN_AXES, (np.arange(len(points)), source.depths,
                                   wrapped, depths, ranges))),
        pinned={k: v for k, v in first.pinned.items() if k not in FAN_AXES},
        aux_coords={'latitude_deg': ('waypoint', lats),
                    'longitude_deg': ('waypoint', lons)},
        **joint_environment_identity(maps))
