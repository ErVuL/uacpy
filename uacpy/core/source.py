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
    require_real_scalar, require_strictly_increasing,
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
    frequencies=Union[float, List[float], np.ndarray],
    weights=Optional[Union[complex, List[complex], np.ndarray]],
    source_level_dB=Optional[float],
))
class Source(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """
    Acoustic source definition

    Represents one or more acoustic sources with specified depths and
    frequencies.

    Parameters
    ----------
    depths : float or array-like
        Source depth(s) in meters. Positive down from surface.
    frequencies : float or array-like
        Source frequency or frequencies in Hz
    source_type : str, optional
        Source *geometry*. 'point' (default) is a point source, solved in
        cylindrical coordinates (it spreads spherically); 'line' is an
        infinite coherent line source, solved in Cartesian coordinates (it
        spreads cylindrically); 'scaled' is a point source with the
        cylindrical spreading factor removed. Support is per-model — see each model's
        ``spec.source_types``.
    beam_pattern : ndarray, BeamPatternTable or Path, optional
        Source directivity: an ``(N, 2)`` array of ``[angle_deg, level_dB]``
        with strictly increasing angles, the
        :class:`~uacpy.io.BeamPatternTable` that
        :func:`~uacpy.io.read_source_beam_pattern` returns (stored as its
        ``(N, 2)`` array), or a path to an existing ``.sbp`` file. ``None``
        (default) is omnidirectional. Read by Bellhop and
        Kraken. The engines convert levels to linear amplitude
        (``10**(dB/20)``, ``beampattern.f90:59``) *before* interpolating
        between samples, so a coarsely sampled pattern interpolates in
        amplitude rather than in dB — sample finely across steep roll-offs.
        Angles are degrees from the horizontal, **positive downward**
        (Bellhop's declination: ``SrcDeclAngle``, ``bellhop.f90:267``), the
        opposite of the positive-up elevation many sonar datasheets use — a
        pattern written in elevation comes out mirrored about the horizontal,
        with no error. Angles should span the full range the model queries:
        Bellhop uses launch angles (the reference ``shaded.sbp`` covers
        ±180°), Kraken uses mode angles in [0°, 90°], which carry no up/down
        sign.
    weights : complex or array-like, optional
        Complex amplitude of each source: a scalar broadcasts to every
        depth, otherwise exactly one weight per depth (a length-1 array
        on a multi-depth source is a length mismatch); ``None`` (default)
        is unit weight everywhere. The engines never read it: each plane
        of a multi-depth run's field (its ``source_depth`` axis) is the
        unit-amplitude field of one source, and the weights become the
        coefficients of :meth:`Field.superpose`, which adds the sources'
        complex pressure as ``Σ wᵢ·pᵢ``; a single-depth run scales its field by
        the one weight. ``[1, -1]`` drives two sources in antiphase;
        ``[1, 1j]`` puts them in quadrature. Every weight must be finite.
    source_level_dB : float, optional
        How hard a unit-weight element is driven, in dB re 1 µPa² m².
        ``None`` (default) leaves it unstated, which is what transmission
        loss assumes -- TL is referenced to a *unit* source, so a run
        without this says how much quieter each cell is than the source
        rather than how loud it is. Giving it records it as every result's
        ``source_level_dB`` attribute, and
        :meth:`~uacpy.core.results.Field.at_source_level` then turns a loss
        into the absolute level a hydrophone there would read, with no
        argument to repeat at the call site. The engines never consume it:
        like ``weights`` it is applied to the field afterwards, so a run's
        TL is unchanged by setting it.

    Attributes
    ----------
    depths : ndarray
        Source depth(s)
    frequencies : ndarray
        Source frequency/frequencies
    source_type : str
        Source geometry
    beam_pattern : ndarray or Path or None
        Source directivity
    weights : ndarray
        Complex amplitude per depth, shape ``(n_sources,)``

    Notes
    -----
    ``frequencies`` is the single source of truth for the frequency content.
    How it is consumed depends on the run mode:

    * Single-frequency modes (``COHERENT_TL`` / ``INCOHERENT_TL`` / rays /
      ``ARRIVALS`` / ``MODES``) require a length-1 ``frequencies``.
    * Broadband modes (``BROADBAND`` / ``TIME_SERIES``) use it as the grid:
      a multi-element array *is* the band, listed in any order (a run
      marches it ascending, so a result's frequency axis ascends); a
      single value
      expands to the engine's default band — on Bellhop, Kraken, Scooter
      and RAM 128 bins over ``fc·(1 ± 0.25)`` (any other band is a
      ``Source`` listing it); each model's guide states its own.

    ``source.frequencies`` is the one place a run's frequencies are given:
    ``run()`` takes no frequency keyword, and with ``run_mode=None`` a
    ``Source`` listing several frequencies runs ``BROADBAND`` on an engine
    that has that mode.

    Examples
    --------
    Single source at 50m depth, 100 Hz:

    >>> source = Source(depths=50, frequencies=100)

    Vertical source array:

    >>> source = Source(depths=[10, 20, 30], frequencies=200)

    Two sources in antiphase, summed after the run:

    >>> source = Source(depths=[40, 60], frequencies=200, weights=[1, -1])
    >>> field = model.run(env, source, receiver).superpose()
    """

    depths: np.ndarray
    frequencies: np.ndarray
    source_type: str = 'point'
    beam_pattern: Optional[Union[np.ndarray, str, Path]] = None
    weights: Optional[Union[complex, List[complex], np.ndarray]] = None
    source_level_dB: Optional[float] = None

    # The export protocol: the depths and frequencies as coordinates; the
    # other fields travel as the carriers' JSON attribute.
    _XARRAY_FIELDS = {'depth': 'depths', 'frequency': 'frequencies'}

    def _coords(self):
        return {'depth': (self.depths, 'm'),
                'frequency': (self.frequencies, 'Hz')}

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
            frequencies: Union[float, List[float], np.ndarray],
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
        object.__setattr__(self, 'frequencies', np.atleast_1d(
            require_real_array(self.frequencies, "source frequencies",
                               hint="Hz")))
        for name in ('depths', 'frequencies'):
            shape = getattr(self, name).shape
            if len(shape) != 1:
                raise ConfigurationError(
                    f"Source {name} must be a scalar or a 1-D vector; got "
                    f"shape {shape}.")

        if self.depths.size == 0:
            raise ConfigurationError(
                "Source requires at least one depth; got an empty array."
            )
        if self.frequencies.size == 0:
            raise ConfigurationError(
                "Source requires at least one frequency; got an empty array."
            )

        require_non_negative(
            self.depths, "source depths",
            hint="metres, positive down from surface",
            sign_hint="pass -z for a z-up axis")
        # Strictly increasing, matching Receiver — outputs are indexed by source
        # depth, so a defined order keeps result rows unambiguous across models.
        require_strictly_increasing(self.depths, "source depths",
                                    min_step=DECK_DEPTH_RESOLUTION)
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
        """True when every weight is exactly 1, so a superposition is a
        plain sum of the sources' fields."""
        return bool(np.all(self.weights == 1.0))

    def at_depth(self, index: int) -> 'Source':
        """A single-depth copy of this source: ``depths[index]`` alone,
        unit weight, everything else shared.

        The per-depth loop in :meth:`PropagationModel.run` runs one of
        these per depth, so each plane of the returned field's
        ``source_depth`` axis is the field of one unit-amplitude source; the
        weight is applied at :meth:`Field.superpose`.

        Parameters
        ----------
        index : int
            Index into ``depths``.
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
        """Complex free-field array factor ``AF(θ)`` of this source array.

        ``AF(θ) = Σₙ wₙ·exp(i·k·(zₙ - z̄)·sin θ)``, with ``θ`` in degrees
        from the horizontal (positive downward) and ``z̄`` the **mean** of
        the element depths — the array's phase centre, which for an
        unevenly spaced array is not its mid-depth. A caller composing
        this complex factor with a single element's field has to place
        that element at the same mean depth.
        By the product theorem the array's far field is the field of one
        element at that centre times this factor (Balanis, *Antenna Theory*,
        eq. 6-5).

        **Its relation to** :func:`~uacpy.acoustic_signal.steering_vectors`,
        which is the same geometry seen from the beamformer::

            AF(θ) = sqrt(N) * conj(steering_vectors(z - z.mean(), θ, f, c)) @ w

        which :func:`~uacpy.core.acoustics.arrays.array_factor` computes for
        this source's depths and weights. Two things differ and neither shows in
        the modulus, so composing the two without them agrees in level and
        can be more than a radian out in phase: ``steering_vectors`` returns
        the **conjugate** convention (``exp(-ikz sinθ)``, the replica you
        correlate against), and it measures depth from **zero** where this
        measures it from the array's phase centre. The ``sqrt(N)`` undoes
        the replica's unit-norm scaling. The theorem is stated for arrays of **identical**
        elements — which a uacpy ``Source`` satisfies, since one
        ``beam_pattern`` and one ``source_type`` describe every depth —
        and within that it holds for any magnitudes, phases and spacings.

        **This is a free-field quantity, and a waveguide is not free field.**
        A trapped mode is a standing wave — equal up- and down-going halves —
        so what the array actually does in a channel is set each mode's
        amplitude, ``Σₙ wₙ·φₘ(zₙ)``: the *mode filter* of Medwin & Clay
        §11.3.1, which :meth:`~uacpy.core.results.Modes.excitation` computes
        and which is exact there. Use this one for design intuition — where
        the lobes point, how steering moves them — and that one for what
        reaches the receiver. The two agree only while the pattern stays
        symmetric in ±θ, which steering is precisely what breaks.

        Parameters
        ----------
        angles_deg : array-like
            Angles from the horizontal, in degrees.
        frequency : float, optional
            Hz. Defaults to this source's single frequency, and is required
            when it carries a band.
        sound_speed : float
            Reference speed (m/s) setting the wavenumber. Default 1500.

        Returns
        -------
        ndarray
            Complex ``AF(θ)``, one entry per angle. A single-depth source
            returns its own weight at every angle.
        """
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        if frequency is None:
            if self.frequencies.size != 1:
                raise ConfigurationError(
                    f"Source.array_factor: this source carries "
                    f"{self.frequencies.size} frequencies, so the one the "
                    f"factor is formed at has to be named: "
                    f"array_factor(angles, frequency=...)."
                )
            frequency = float(self.frequencies[0])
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
        """This source's ``beam_pattern`` as a linear amplitude at
        ``angles_deg`` — ``f(θ)`` in the product theorem.

        Interpolated the way the engines read the ``.sbp``: levels are
        converted to amplitude (``10**(dB/20)``, ``beampattern.f90:59``)
        *before* interpolating between samples, so a coarsely sampled table
        gives the same numbers here as in the run. Ones everywhere when the
        source is omnidirectional; a table given as a path is not read, and
        raises.

        Parameters
        ----------
        angles_deg : array_like
            Angles (deg).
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
        """Complex **array beam pattern** ``P(θ) = f(θ)·A(θ)`` — what this
        source array actually radiates in the far field.

        The product theorem in the form Butler & Sherman state it for
        underwater arrays (*Transducers and Arrays for Underwater Sound*,
        §7.1.1): ``P(θ,φ) = f(θ,φ)·A(θ,φ)``, where ``f`` is the beam pattern
        of the identical elements — this source's :attr:`beam_pattern`, via
        :meth:`element_directivity` — and ``A`` is the beam pattern of the
        array of point sources at their centres, :meth:`array_factor`.

        The theorem needs the elements to be identical and *co-aligned*; it
        "does not apply to arrays on curved surfaces where the transducer
        axes do not all point in the same direction" (ibid.). A uacpy
        ``Source`` satisfies both by construction — one ``beam_pattern`` and
        one ``source_type`` describe every depth.

        This is the quantity to compare against a measurement or a
        specification. :meth:`array_factor` is the geometry alone, which is
        what the theorem isolates and what stays the same when the elements
        are swapped; it is **not** what a shaded array radiates. As with
        ``array_factor``, this is a free-field pattern: in a waveguide the
        array's effect is its modal excitation
        (:meth:`~uacpy.core.results.Modes.excitation`).

        Parameters
        ----------
        angles_deg : array_like
            Angles (deg).
        frequency : float, optional
            Frequency (Hz); ``None`` is the source's single frequency, and is
            required when it has several.
        sound_speed : float, optional
            Sound speed (m/s). Default :data:`~uacpy.core.constants.DEFAULT_SOUND_SPEED`.
        """
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        return (self.element_directivity(angles)
                * self.array_factor(angles, frequency=frequency,
                                    sound_speed=sound_speed))

    def plot_beam_pattern(self, ax=None, **kwargs):
        """Plot this source's directivity — the ``.sbp`` beam pattern.

        Dispatches to :func:`uacpy.plot.plot_beam_pattern`. Named for
        the attribute it draws rather than spelled ``plot()`` like the other
        carriers, because a source's other rendering is the marker
        ``env.plot(source=...)`` / ``field.plot(source=...)`` draw, which needs
        an environment to sit in; ``.plot()`` would not say which of the two
        was meant. ``beam_pattern=None`` draws the flat 0 dB circle rather
        than raising, so the method answers "is this source directional?" for
        every source. ``ax`` draws into an existing Axes — a polar one unless
        ``polar=False`` — spelled the way every other uacpy plot method spells
        it; the remaining ``kwargs`` are forwarded.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Existing axes; a new figure is made when omitted.
        **kwargs
            Keywords of :func:`uacpy.plot.plot_beam_pattern`.
        """
        return plotter('plot_beam_pattern')(self.beam_pattern, ax=ax,
                                            **kwargs)

    @property
    def n_sources(self) -> int:
        """Number of sources."""
        return len(self.depths)

    @property
    def n_frequencies(self) -> int:
        """Number of frequencies."""
        return len(self.frequencies)

    def __repr__(self) -> str:
        bits = [axis(self.depths, 'depths', 'm'),
                axis(self.frequencies, 'frequencies', 'Hz'), self.source_type]
        if not self.has_unit_weights:
            bits.append(axis(self.weights, 'weights'))
        if isinstance(self.beam_pattern, Path):
            bits.append(f"beam pattern {self.beam_pattern.name}")
        elif self.beam_pattern is not None:
            bits.append(f"beam pattern {len(self.beam_pattern)} angles")
        if self.source_level_dB is not None:
            bits.append(f"SL={qty(self.source_level_dB, 'dB')}")
        return build('Source', bits)
