"""
Source class for defining acoustic sources in underwater environments
"""

import numbers

import numpy as np
from pathlib import Path
from typing import TYPE_CHECKING, Union, List, Optional

from uacpy.core._repr import axis, build, qty
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._plotting import plotter
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.deck_limits import (
    DECK_DEPTH_RESOLUTION, SBP_ANGLE_RESOLUTION_DEG,
)
from uacpy.core._validate import (
    require_frequency_bins, require_non_negative, require_real_array,
    require_real_scalar, require_source_frequencies,
    require_strictly_increasing,
)
from uacpy.core._carrier import (
    DeepCopyMixin, RevalidateOnAssignMixin, carrier,
)
from uacpy.core._export import CarrierExport
from uacpy.core.acoustics.arrays import (
    array_factor, element_directivity,
)

__all__ = [
    'VALID_SOURCE_TYPES', 'Source',
]


#: The source geometries a deck may ask for. This is the only declaration:
#: ``Source`` validates against it and ``uacpy.models.base`` re-exports it, so
#: a geometry added here reaches every layer that checks one.
VALID_SOURCE_TYPES: frozenset = frozenset({'point', 'line', 'scaled'})


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
# The constructor keeps the input types the Parameters section documents
# (the attributes hold the float64 ndarrays ``__post_init__`` makes of them),
# so ``inspect.signature`` / ``help()`` say what the block below says.
@carrier(eq=False, init_annotations=dict(
    depths=Union[float, List[float], np.ndarray],
    frequencies=Optional[Union[float, List[float], np.ndarray]],
    weights=Optional[Union[complex, List[complex], np.ndarray]],
    source_level_dB=Optional[float],
))
class Source(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """Acoustic sources at one or more depths, and the frequencies of the run.

    Every depth holds a source of the same geometry and beam pattern. A run
    states its band once: the Source's ``frequencies``, or the source waveform
    of a ``TIME_SERIES`` run beside a Source that lists none.

    Parameters
    ----------
    depths : float or array_like
        Source depths, m, positive down from the surface, strictly increasing.
    frequencies : float or array_like, optional
        Frequencies, Hz, positive, each once, in any order: one for a
        single-frequency mode, several for a band. Default is None: the band a
        ``TIME_SERIES`` run's ``source_waveform`` implies; refused elsewhere
        (``source.no_frequencies``).
    source_type : {'point', 'line', 'scaled'}, optional
        A point (spherical spreading), an infinite coherent line (cylindrical),
        or a point without the cylindrical spreading factor; an engine's
        ``spec.source_types`` lists those it runs. Default is ``'point'``.
    beam_pattern : ndarray, BeamPatternTable or path-like, optional
        Directivity, ``(N, 2)`` rows of ``[angle_deg, level_dB]``, angles
        increasing, from the horizontal and positive downward; or a ``.sbp``
        file the engine reads. Read by Bellhop, Kraken, MultimodalPE and STAR. Default is
        None: omnidirectional.
    weights : complex or array_like, optional
        Complex amplitude, one per depth or one for all, finite; the engines
        never read it, ``Field.superpose`` sums with it. Default is None: 1.
    source_level_dB : float, optional
        Level of a unit-weight source, dB re 1 µPa² m², finite; recorded as
        each result's ``source_level_dB``, not read by the engines. Default is
        None: unstated, results are re a unit source.

    Attributes
    ----------
    depths : ndarray
        The depths as a float64 array.
    frequencies : ndarray or None
        The frequencies as a float64 array, None when the Source lists none.
    beam_pattern : ndarray, Path or None
        The ``(N, 2)`` table, a ``BeamPatternTable``'s included, or the path.
    weights : ndarray
        Complex weight per depth, shape ``(n_sources,)``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.negative`` (depths), ``value.not_positive`` (frequencies),
        ``axis.not_increasing`` and ``axis.step_too_small`` (depths and
        beam-pattern angles), ``frequencies.duplicated``; without a code: an
        empty or 2-D axis, an unknown ``source_type``, a ``beam_pattern`` not
        ``(N, 2)`` or of one row, ``weights`` not numbers, not finite or not
        one per depth, a ``source_level_dB`` not finite, and assigning
        ``depths`` of another count to a source whose weights differ.

    See Also
    --------
    Receiver : The receiver grid a run pairs with the source.
    uacpy.PropagationModel.run : One run per Source, one result plane per depth.
    uacpy.io.read_source_beam_pattern : Reads a ``.sbp`` table.

    Examples
    --------
    >>> import uacpy
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> print(source.n_sources, source.n_frequencies, source.source_type)
    1 1 point
    >>> band = uacpy.Source(depths=50.0, frequencies=[90.0, 100.0, 110.0])
    >>> band.frequencies.tolist()
    [90.0, 100.0, 110.0]
    >>> uacpy.Source(depths=50.0).n_frequencies
    0
    """

    depths: np.ndarray
    frequencies: Optional[np.ndarray] = None
    source_type: str = 'point'
    beam_pattern: Optional[Union[np.ndarray, str, Path]] = None
    weights: Optional[Union[complex, List[complex], np.ndarray]] = None
    source_level_dB: Optional[float] = None

    # The export protocol: the depths and frequencies as coordinates; the
    # other fields travel as the carriers' JSON attribute.
    _XARRAY_FIELDS = {'depth': 'depths', 'frequency': 'frequencies'}

    def _coords(self):
        # A Source without frequencies has no frequency coordinate.
        coords = {'depth': (self.depths, 'm'),
                  'frequency': (self.frequencies, 'Hz')}
        return {name: c for name, c in coords.items() if c[0] is not None}

    if TYPE_CHECKING:
        # The two roles of a dataclass field annotation, separated: the
        # attributes hold what ``__post_init__`` normalizes them to (float64
        # ndarrays, as the Attributes section above says), while the
        # constructor keeps taking the wide input union the Parameters
        # section documents. Declaring both through the field annotation
        # alone gives the union to every attribute read, so ``len(s.depths)``
        # and ``s.depths.shape`` are reported as errors in downstream code
        # that runs correctly. Never executed; the runtime ``__init__`` is
        # ``@carrier``'s, with the same parameters.
        def __init__(
            self,
            depths: Union[float, List[float], np.ndarray],
            frequencies: Optional[Union[float, List[float],
                                        np.ndarray]] = None,
            source_type: str = 'point',
            beam_pattern: Optional[Union[np.ndarray, str, Path]] = None,
            weights: Optional[Union[complex, List[complex],
                                    np.ndarray]] = None,
            source_level_dB: Optional[float] = None,
        ) -> None: ...

    def __post_init__(self):
        # Normalised values are stored with object.__setattr__: a plain store
        # to a set field is an assignment, which rebuilds the Source through
        # this method (_RevalidateOnAssignMixin).
        # Read by the package's one rule for numbers, whose guard makes the
        # float64 cast: a bool, complex value or text is refused, not read
        # as 1, its real part or what it spells.
        object.__setattr__(self, 'depths', np.atleast_1d(require_real_array(
            self.depths, "source depths",
            hint="metres, positive down from surface")))
        axes = ('depths',)
        if self.frequencies is not None:
            object.__setattr__(self, 'frequencies', np.atleast_1d(
                require_real_array(self.frequencies, "source frequencies",
                                   hint="Hz")))
            axes += ('frequencies',)
        for name in axes:
            shape = getattr(self, name).shape
            if len(shape) != 1:
                raise ConfigurationError(
                    f"Source {name} must be a scalar or a 1-D vector; got "
                    f"shape {shape}.")

        if self.depths.size == 0:
            raise ConfigurationError(
                "Source requires at least one depth; got an empty array."
            )
        if self.frequencies is not None and self.frequencies.size == 0:
            raise ConfigurationError(
                "Source requires at least one frequency; got an empty array.",
                remediation="Leave frequencies unset (None) for a "
                            "TIME_SERIES run whose source_waveform states "
                            "the band."
            )

        require_non_negative(
            self.depths, "source depths",
            hint="metres, positive down from surface",
            sign_hint="pass -z for a z-up axis")
        # Strictly increasing, matching Receiver — outputs are indexed by source
        # depth, so a defined order keeps result rows unambiguous across models.
        require_strictly_increasing(self.depths, "source depths",
                                    min_step=DECK_DEPTH_RESOLUTION)
        if self.frequencies is not None:
            require_frequency_bins(self.frequencies, "source frequencies",
                                   who="Source: frequencies")

        if self.source_type not in VALID_SOURCE_TYPES:
            raise ConfigurationError(
                f"source_type must be one of {sorted(VALID_SOURCE_TYPES)}; "
                f"got {self.source_type!r}."
            )

        if self.beam_pattern is not None:
            if isinstance(self.beam_pattern, (str, Path)):
                object.__setattr__(self, 'beam_pattern',
                                   Path(self.beam_pattern))
            else:
                pattern = require_real_array(
                    self.beam_pattern, "Source beam_pattern",
                    hint="[angle_deg, level_dB] rows")
                if pattern.ndim != 2 or pattern.shape[1] != 2:
                    raise ConfigurationError(
                        "Source beam_pattern must have shape (N, 2): "
                        f"[angle_deg, level_dB]; got shape {pattern.shape}."
                    )
                # The engines interpolate between adjacent rows, so a single row
                # leaves no pair to interpolate over: Bellhop's
                # ``bellhop.f90:270`` clamps its index to ``NSBPPts - 1 = 0``
                # and reads below the allocated bound, returning an all-NaN
                # field with exit code 0. Its own monotone guard
                # (``misc/monotonicMod.f90:31``) passes a one-element vector.
                if pattern.shape[0] < 2:
                    raise ConfigurationError(
                        "Source beam_pattern needs at least 2 (angle, level) "
                        f"rows; got {pattern.shape[0]}.",
                        remediation="Pass beam_pattern=None for an "
                                    "omnidirectional source, or give at least "
                                    "two angles spanning the launch fan.",
                    )
                # The ``.sbp`` angle column's resolution, so a pattern that
                # would collapse two angles into one token is refused here
                # rather than at write. A step of exactly the resolution is
                # refused here and accepted by ``write_source_beam_pattern``,
                # which writes the two distinct tokens it produces.
                require_strictly_increasing(
                    pattern[:, 0], "source beam-pattern angles",
                    min_step=SBP_ANGLE_RESOLUTION_DEG, unit='deg')
                object.__setattr__(self, 'beam_pattern', pattern)

        object.__setattr__(self, 'weights',
                           self._normalise_weights(self.weights))

        if self.source_level_dB is not None:
            level = require_real_scalar(self.source_level_dB,
                                        "Source source_level_dB",
                                        hint="dB re 1 µPa² m²")
            if not np.isfinite(level):
                raise ConfigurationError(
                    f"Source source_level_dB must be finite (dB re 1 µPa² "
                    f"m²); got {self.source_level_dB!r}."
                )
            object.__setattr__(self, 'source_level_dB', level)

    def _fields_for_assignment(self, name, value) -> dict:
        """Assigning ``depths`` keeps the weights consistent with them: a
        uniform weight (the unit default, or one scalar) is one weight and
        broadcasts to the new depths; per-depth weights that differ must
        still match the new depth count, or the assignment is refused."""
        fields = super()._fields_for_assignment(name, value)
        if name == 'depths':
            weights = self.weights
            if np.all(weights == weights[0]):
                fields['weights'] = weights[0]
            elif np.size(value) != weights.size:
                raise ConfigurationError(
                    f"Source.depths: this source drives its {weights.size} "
                    f"depths with different weights, and {np.size(value)} "
                    f"new depth(s) leave them unmatched.",
                    remediation="Set both at once: dataclasses.replace("
                                "source, depths=..., weights=...).")
        return fields

    def _normalise_weights(self, weights) -> np.ndarray:
        """One finite complex weight per depth: ``None`` is all ones, a
        scalar broadcasts, and a vector must match ``depths`` in length."""
        n = self.depths.size
        if weights is None:
            return np.ones(n, dtype=np.complex128)
        scalar = np.ndim(weights) == 0
        # A weight is a number: a bool would cast to 1 or 0, and text to a
        # bare ValueError, as the carriers' real fields refuse both.
        given = np.asarray(weights, dtype=object).ravel()
        if not all(isinstance(w, numbers.Number)
                   and not isinstance(w, (bool, np.bool_)) for w in given):
            raise ConfigurationError(
                f"Source weights must be numbers (real or complex); got "
                f"{weights!r}.",
                remediation="Pass one complex (or real) weight, or one per "
                            "source depth.")
        arr = np.atleast_1d(np.asarray(weights, dtype=np.complex128))
        if arr.ndim != 1:
            raise ConfigurationError(
                f"Source weights must be a scalar or a 1-D vector; got shape "
                f"{arr.shape}."
            )
        if scalar and n > 1:
            arr = np.repeat(arr, n)
        if arr.size != n:
            raise ConfigurationError(
                f"Source weights must give one weight per depth: "
                f"{n} depth(s) but {arr.size} weight(s)"
            )
        if not np.all(np.isfinite(arr)):
            bad = int(np.flatnonzero(~np.isfinite(arr))[0])
            raise ConfigurationError(
                f"Source weights must be finite (no NaN/inf); "
                f"weights[{bad}] = {arr[bad]}."
            )
        return arr

    @property
    def has_unit_weights(self) -> bool:
        """Whether every weight is exactly 1, so a superposition is a plain sum.
        """
        return bool(np.all(self.weights == 1.0))

    def at_depth(self, index: int) -> 'Source':
        """A copy holding ``depths[index]`` alone, at unit weight.

        :meth:`~uacpy.PropagationModel.run` runs one per depth, so each plane of a
        result's ``source_depth`` axis is the field of one unit source.

        Parameters
        ----------
        index : int
            Index into ``depths``.

        Returns
        -------
        Source
            The single-depth source, with the frequencies, type, beam pattern and
            level of this one.
        """
        return Source(
            depths=float(self.depths[index]),
            frequencies=self.frequencies,
            source_type=self.source_type,
            beam_pattern=self.beam_pattern,
            source_level_dB=self.source_level_dB,
        )

    def array_factor(self, angles_deg, *, frequency=None,
                     sound_speed: float = DEFAULT_SOUND_SPEED) -> np.ndarray:
        """Complex free-field array factor ``A(θ)`` of this source array.

        Depths are measured from their mean, the array's phase centre, which an
        unevenly spaced array does not have at its mid-depth.

        Parameters
        ----------
        angles_deg : array_like
            Angles from the horizontal, deg, positive downward.
        frequency : float, optional
            Frequency, Hz, positive. Default is None: the source's one frequency,
            required for a source with several.
        sound_speed : float, optional
            Speed setting the wavenumber, m/s, positive. Default is 1500.0.

        Returns
        -------
        ndarray of complex
            ``A(θ)``, one entry per angle; a single-depth source gives its weight
            at every angle.

        Raises
        ------
        ConfigurationError
            ``source.no_frequencies``: no ``frequency`` for a source that lists
            none. Without a code: no ``frequency`` for a source with several; a
            ``frequency`` or ``sound_speed`` not positive and finite.

        Notes
        -----
        :func:`uacpy.acoustic_signal.steering_vectors` is the conjugate convention
        and measures depth from zero: this factor is
        ``sqrt(N) * conj(steering_vectors(z - z.mean(), θ, f, c)) @ w``.
        """
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        if frequency is None:
            frequencies = require_source_frequencies(
                self, "Source.array_factor without frequency=")
            if frequencies.size != 1:
                raise ConfigurationError(
                    f"Source.array_factor: this source carries "
                    f"{frequencies.size} frequencies, so the one the "
                    f"factor is formed at has to be named: "
                    f"array_factor(angles, frequency=...)."
                )
            frequency = float(frequencies[0])
        frequency = float(frequency)
        if not (np.isfinite(frequency) and frequency > 0.0):
            raise ConfigurationError(
                f"Source.array_factor: frequency must be positive and "
                f"finite; got {frequency!r}.")
        if not (np.isfinite(sound_speed) and sound_speed > 0.0):
            raise ConfigurationError(
                f"Source.array_factor: sound_speed must be positive and "
                f"finite; got {sound_speed!r}.")
        return array_factor(self.depths, self.weights, angles, frequency,
                            sound_speed)

    def element_directivity(self, angles_deg) -> np.ndarray:
        """The beam pattern as a linear amplitude ``f(θ)`` at each angle.

        Interpolated as the engines read the ``.sbp``, in amplitude; ones for an
        omnidirectional source.

        Parameters
        ----------
        angles_deg : array_like
            Angles from the horizontal, deg, positive downward.

        Returns
        -------
        ndarray
            Amplitude per angle, 1 at 0 dB.

        Raises
        ------
        ConfigurationError
            A ``beam_pattern`` given as a file path, which only the engine reads.
        """
        if isinstance(self.beam_pattern, Path):
            raise ConfigurationError(
                f"Source.element_directivity: beam_pattern is a file path "
                f"({self.beam_pattern}); the table is read by the engine, "
                f"not here. Pass the (N, 2) [angle_deg, level_dB] array to "
                f"evaluate it in-process."
            )
        return element_directivity(self.beam_pattern, angles_deg)

    def array_beam_pattern(self, angles_deg, *, frequency=None,
                           sound_speed: float = DEFAULT_SOUND_SPEED) -> np.ndarray:
        """Complex far-field beam pattern ``f(θ) A(θ)`` this source array radiates.

        The element pattern, :meth:`element_directivity`, times the array factor,
        :meth:`array_factor`: the pattern to compare with a measurement.

        Parameters
        ----------
        angles_deg : array_like
            Angles from the horizontal, deg, positive downward.
        frequency : float, optional
            Frequency, Hz, positive. Default is None: the source's one frequency,
            required for a source with several.
        sound_speed : float, optional
            Speed setting the wavenumber, m/s, positive. Default is 1500.0.

        Returns
        -------
        ndarray of complex
            The pattern, one entry per angle.

        Raises
        ------
        ConfigurationError
            As :meth:`element_directivity` and :meth:`array_factor` refuse.
        """
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        return (self.element_directivity(angles)
                * self.array_factor(angles, frequency=frequency,
                                    sound_speed=sound_speed))

    def plot_beam_pattern(self, ax=None, **kwargs):
        """Plot the source's beam pattern, its ``.sbp`` directivity table.

        No pattern draws the flat 0 dB circle. The source's position is drawn by
        ``env.plot(source=...)`` or ``field.plot(source=...)``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw in, polar unless ``polar=False``. Default is None: a new
            figure.
        **kwargs
            Keywords of :func:`~uacpy.plot.plot_beam_pattern`.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            The axes drawn in.
        """
        return plotter('plot_beam_pattern')(self.beam_pattern, ax=ax,
                                            **kwargs)

    @property
    def n_sources(self) -> int:
        """Number of source depths.
        """
        return len(self.depths)

    @property
    def n_frequencies(self) -> int:
        """Number of frequencies, 0 for a Source that lists none.
        """
        return 0 if self.frequencies is None else len(self.frequencies)

    def __repr__(self) -> str:
        bits = [axis(self.depths, 'depths', 'm'),
                ('no frequencies' if self.frequencies is None
                 else axis(self.frequencies, 'frequencies', 'Hz')),
                self.source_type]
        if not self.has_unit_weights:
            bits.append(axis(self.weights, 'weights'))
        if isinstance(self.beam_pattern, Path):
            bits.append(f"beam pattern {self.beam_pattern.name}")
        elif self.beam_pattern is not None:
            bits.append(f"beam pattern {len(self.beam_pattern)} angles")
        if self.source_level_dB is not None:
            bits.append(f"SL={qty(self.source_level_dB, 'dB')}")
        return build('Source', bits)
