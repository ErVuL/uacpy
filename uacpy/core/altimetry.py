"""Altimetry shape carrier: sea-surface height as a function of range.

The top-surface analogue of :class:`uacpy.core.bathymetry.Bathymetry` — a 1-D
profile (``height`` vs ``range``). Heights are positive **up** (z = 0 at mean
sea level), so a crest is positive and a trough negative. Re-exported from
:mod:`uacpy.core.environment` for stable import paths.

Also the Pierson-Moskowitz sea-surface generator that realises one from a wind
speed (:func:`generate_sea_surface`, :meth:`Altimetry.from_sea_state`).
"""

import warnings
from typing import Optional, Tuple

import numpy as np
from uacpy.core._carrier import carrier

from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.units import KNOTS_PER_M_PER_S, knots_to_mps
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._grid import _RangeProfile
from uacpy.core._validate import (
    real_array_or_none, refuse_two_columns, require_finite,
    require_generator, require_whole_count)
from uacpy.core.constants import STANDARD_GRAVITY
from uacpy.core._provenance import coerce_data_sources

__all__ = [
    'Altimetry', 'SEA_SURFACE_SAMPLES_PER_PEAK', 'SEA_SURFACE_MIN_POINTS',
    'SEA_SURFACE_MAX_POINTS', 'SEA_SURFACE_CALM_WIND',
    'DEFAULT_SEA_SURFACE_WIND_KN', 'PM_WAVE_HEIGHT_COEFFICIENT',
    'sea_surface_n_points', 'generate_sea_surface',
]


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
@carrier(eq=False)
class Altimetry(_RangeProfile):
    """Sea-surface height, m, positive up, as a function of range, m.

    Its selectors ``at`` (nearest), ``isel`` (by position) and ``eval``
    (interpolated) take ``range=`` and return heights: a float for one range,
    an array for several.

    Parameters
    ----------
    ranges : array_like, shape (N,)
        Range axis, m, non-negative, increasing by more than 1 mm.
    heights : array_like, shape (N,)
        Surface height at each range, m, positive up (a crest), finite.
    data_sources : tuple of DataProvenance, optional
        Where the values came from. Default is ``()``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.negative``, ``axis.not_increasing``, ``axis.step_too_small``. Without a code: axes of different
        lengths, or empty.

    See Also
    --------
    generate_sea_surface : A random wind-driven surface.
    Bathymetry : The seafloor counterpart.

    Examples
    --------
    >>> import uacpy
    >>> swell = uacpy.Altimetry(ranges=[0.0, 1000.0], heights=[0.5, -0.5])
    >>> float(swell.eval(range=250.0))
    0.25
    """

    ranges: np.ndarray
    heights: np.ndarray
    data_sources: tuple = ()

    _VALUE_FIELD = 'heights'
    _PAYLOAD_NAME = 'height'
    _XARRAY_FIELDS = {'height': 'heights', 'range': 'ranges'}
    _PAYLOAD_ATTRS = {'height': {'long_name': 'sea-surface height'}}
    _VALUE_LABEL = 'sea-surface height'

    def __post_init__(self):
        self.data_sources = coerce_data_sources(self.data_sources, "Altimetry")
        self._init_range_profile()

    def _validate_values(self) -> None:
        require_finite(self.heights, "Altimetry heights",
                       hint="metres, positive up")

    # ── constructors ────────────────────────────────────────────────────────
    @classmethod
    def coerce(cls, value):
        """An :class:`Altimetry` from an ``Environment(altimetry=...)`` value.

        Parameters
        ----------
        value : None, Altimetry or array_like
            None (a flat surface) or a carrier, returned as is; or ``(range,
            height)`` pairs of shape (N, 2), a 2 x 2 input read as two pairs.

        Returns
        -------
        Altimetry or None
            The carrier, or None.

        Raises
        ------
        ConfigurationError
            ``table.two_columns``: ``(ranges, heights)`` columns; the
            constructor's codes. Without a code: text, another shape.
        """
        if value is None or isinstance(value, Altimetry):
            return value
        # The third positional slot of Environment: a seabed passed there
        # by position lands here, so the refusal names the slot and bottom=.
        slot = ("Altimetry: altimetry= (Environment's third positional "
                "argument, after bathymetry and ssp) takes (range, height) "
                "pairs of shape (N, 2) or an Altimetry")
        seabed = ("A seabed goes in bottom=, by keyword: Environment("
                  "bathymetry, ssp, bottom=...). altimetry=None is a flat "
                  "sea surface.")
        arr = real_array_or_none(value)
        if arr is None:
            raise ConfigurationError(
                f"{slot}; got non-numeric {value!r}.", remediation=seabed)
        refuse_two_columns(
            value, who='Altimetry', name='altimetry',
            columns='ranges, heights', pair='range, height',
            carrier='an Altimetry',
            remediation="Pass altimetry=np.column_stack([ranges, heights]) "
                        "or Altimetry(ranges=ranges, heights=heights).")
        if arr.ndim != 2 or arr.shape[1] != 2:
            # A table of the wrong width is an altimetry mistake; a scalar
            # or a vector is what a seabed passed by position looks like.
            raise ConfigurationError(
                f"{slot}; got shape {arr.shape}.",
                remediation=seabed if arr.ndim < 2 else None)
        return cls(ranges=arr[:, 0], heights=arr[:, 1])

    @classmethod
    def from_sea_state(
        cls,
        rmax: float,
        wind_speed_19_5m_kn: Optional[float] = None,
        n_points: Optional[int] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> 'Altimetry':
        """A Pierson-Moskowitz sea surface as an :class:`Altimetry`.

        The carrier form of :func:`generate_sea_surface`, which takes every
        argument as given.

        Parameters
        ----------
        rmax : float
            Range extent, m.
        wind_speed_19_5m_kn : float, optional
            Wind speed 19.5 m above the sea, knots. Default is None: 10 m/s.
        n_points : int, optional
            Range samples. Default is None: sized from the sea state.
        rng : numpy.random.Generator, optional
            The generator drawn from; a seeded one gives a reproducible sea.
            Default is None: a fresh unseeded generator.

        Returns
        -------
        Altimetry
            The surface.

        Raises
        ------
        ConfigurationError
            The refusals of :func:`generate_sea_surface`: ``count.not_whole``,
            ``rng.not_a_generator`` and the uncoded ones.

        Warns
        -----
        NumericsWarning
            As :func:`generate_sea_surface`: a grid too coarse for the sea.
        """
        return cls.coerce(generate_sea_surface(
            rmax, wind_speed_19_5m_kn, n_points, rng=rng))


#: The Pierson-Moskowitz spectrum's constants, M&C eq. (13.1.11):
#: ``S(omega) = (alpha g^2 / omega^5) exp(-beta (omega_p / omega)^4)``.
_PM_ALPHA = 8.1e-3
_PM_BETA = 0.74


#: Fully developed significant wave height of the Pierson-Moskowitz sea per
#: squared wind speed (s²/m): ``Hs = PM_WAVE_HEIGHT_COEFFICIENT · U²``, ``U``
#: in m/s at 19.5 m. It is ``4 sqrt(alpha/beta) / (2g)``, four times the RMS
#: height of the spectrum above, 0.0213. :func:`generate_sea_surface` draws
#: at this height and :func:`uacpy.data.hs_to_pm_wind` inverts it. Etter,
#: *Underwater Acoustic Modeling and Simulation*, gives the relation as
#: H(1/3) = 0.566e-2·V² for V in knots, which is 0.0214 in m/s.
PM_WAVE_HEIGHT_COEFFICIENT = (4.0 * np.sqrt(_PM_ALPHA / _PM_BETA)
                              / (2.0 * STANDARD_GRAVITY))


def _pm_significant_wave_height(wind_ms):
    """Fully developed significant wave height (m) of the Pierson-Moskowitz
    sea at wind ``wind_ms`` (m/s, 19.5 m up):
    :data:`PM_WAVE_HEIGHT_COEFFICIENT` times its square."""
    return PM_WAVE_HEIGHT_COEFFICIENT * wind_ms ** 2


#: Range samples per Pierson-Moskowitz nominal peak wavelength
#: ``lambda_p = 2*pi*U**2/g`` that a realization needs. Eight holds the
#: realized Hs within a few percent; a fixed 500 samples at U = 10 m/s
#: realizes 86 % of the requested Hs over 10 km, 2.7 % over 50 km and
#: numerically zero over 427 km, which is why the count scales with range.
SEA_SURFACE_SAMPLES_PER_PEAK = 8
#: Floor on a sea-state-sized realization, so a short range keeps a smooth
#: surface rather than the ~130 samples the peak wavelength alone asks for
#: over 1 km.
SEA_SURFACE_MIN_POINTS = 500
#: Ceiling on a sea-state-sized realization: 200 000 samples is a 3.2 MB
#: altimetry array and resolves the peak of a 5 m/s wind over 400 km. Past it
#: the count is capped and the under-resolution warned about, not allocated.
SEA_SURFACE_MAX_POINTS = 200_000
#: Wind (m/s) at or below which the sea is calm: its peak wavelength is
#: 0.16 m and its Hs 5 mm at the threshold, so the realization stands in for a flat
#: surface, keeps SEA_SURFACE_MIN_POINTS and is not warned about.
SEA_SURFACE_CALM_WIND = 0.5
#: The sea-surface generators' default wind, in knots: 10 m/s (Hs about
#: 2.1 m), uacpy guidance — the first example wind of the Pierson-Moskowitz
#: spectra in Brekhovskikh & Lysanov, *Fundamentals of Ocean Acoustics*,
#: Fig. 1.24 (wind at 19.5 m), written as that m/s value converted so the
#: default realisation is the 10 m/s one exactly.
DEFAULT_SEA_SURFACE_WIND_KN = 10.0 * KNOTS_PER_M_PER_S


def sea_surface_n_points(rmax: float, wind_speed_19_5m_kn: float) -> Tuple[int, int]:
    """``(n_points, needed)`` for a Pierson-Moskowitz realization.

    ``needed`` is the count that puts SEA_SURFACE_SAMPLES_PER_PEAK samples
    on the nominal peak wavelength ``2*pi*U**2/g`` over ``rmax``;
    ``n_points`` is that count clipped to [SEA_SURFACE_MIN_POINTS,
    SEA_SURFACE_MAX_POINTS], or SEA_SURFACE_MIN_POINTS for a calm sea. The
    one sizing rule behind :func:`generate_sea_surface` and
    :func:`uacpy.data.fetch_sea_surface`.
    """
    wind_ms = float(knots_to_mps(wind_speed_19_5m_kn))    # the PM spectrum's U, in m/s
    lambda_p = 2.0 * np.pi * wind_ms ** 2 / STANDARD_GRAVITY
    needed = int(np.ceil(SEA_SURFACE_SAMPLES_PER_PEAK * float(rmax)
                         / lambda_p)) + 1
    if wind_ms <= SEA_SURFACE_CALM_WIND:
        return SEA_SURFACE_MIN_POINTS, needed
    return (int(min(max(needed, SEA_SURFACE_MIN_POINTS),
                    SEA_SURFACE_MAX_POINTS)), needed)


def generate_sea_surface(
    rmax: float,
    wind_speed_19_5m_kn: Optional[float] = None,
    n_points: Optional[int] = None,
    *,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """A random sea surface drawn from the Pierson-Moskowitz spectrum.

    One realization of a fully developed wind sea, as ``(range, height)``
    rows that ``Environment(altimetry=...)`` takes.

    Parameters
    ----------
    rmax : float
        Range extent, m, positive; the samples span 0 to ``rmax``.
    wind_speed_19_5m_kn : float, optional
        Wind speed 19.5 m above the sea, knots, positive. Default is None:
        ``DEFAULT_SEA_SURFACE_WIND_KN``, 10 m/s (19.44 kn).
    n_points : int, optional
        Range samples, at least 2. Default is None: 8 per nominal peak
        wavelength over ``rmax``, 500 to 200 000; 500 at 0.5 m/s or less.
    rng : numpy.random.Generator, optional
        The generator drawn from; a seeded one gives a reproducible sea.
        Default is None: a fresh unseeded generator, a new sea each call.

    Returns
    -------
    ndarray, shape (n_points, 2)
        Range, m, and surface height, m, positive up.

    Raises
    ------
    ConfigurationError
        ``count.not_whole`` (``n_points``), ``rng.not_a_generator``. Without a
        code: ``rmax`` or the wind not positive and finite, ``n_points`` under
        2.

    Warns
    -----
    NumericsWarning
        Fewer than 8 samples per peak wavelength (``n_points`` given, or the
        200 000 cap): the surface falls short of the wind's wave height.

    See Also
    --------
    Altimetry.from_sea_state : The same surface as an Altimetry.
    uacpy.data.fetch_sea_surface : A surface for a fetched wind or wave height.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> sea = uacpy.generate_sea_surface(10000.0, rng=np.random.default_rng(1))
    >>> sea.shape
    (1250, 2)
    """
    if not np.isfinite(rmax) or rmax <= 0:
        raise ConfigurationError(
            f"generate_sea_surface: rmax must be a positive distance (m); "
            f"got {rmax}."
        )
    if wind_speed_19_5m_kn is None:
        wind_speed_19_5m_kn = DEFAULT_SEA_SURFACE_WIND_KN
    if not np.isfinite(wind_speed_19_5m_kn) or wind_speed_19_5m_kn <= 0:
        raise ConfigurationError(
            f"generate_sea_surface: wind_speed_19_5m_kn must be a positive speed in "
            f"knots; got {wind_speed_19_5m_kn}."
        )
    wind_ms = float(knots_to_mps(wind_speed_19_5m_kn))    # the PM spectrum's U, in m/s
    auto_n_points, needed = sea_surface_n_points(rmax, wind_speed_19_5m_kn)
    if n_points is not None:
        # A count is used as given: 600.9 is refused, not truncated to 600.
        n_points = require_whole_count(n_points, "generate_sea_surface",
                                       "n_points", "points")
    else:
        n_points = auto_n_points
    if n_points < 2:
        raise ConfigurationError(
            f"generate_sea_surface: n_points must be >= 2; got {n_points}."
        )
    rng = require_generator(rng, "generate_sea_surface")
    g = STANDARD_GRAVITY

    ranges = np.linspace(0, rmax, n_points)
    dx = ranges[1] - ranges[0]

    # Spatial frequency grid (cycles/m)
    n_fft = n_points
    dk = 1.0 / (n_fft * dx)  # spatial freq resolution
    k = np.arange(1, n_fft // 2 + 1) * dk  # positive frequencies
    omega = np.sqrt(g * 2 * np.pi * k)  # deep-water dispersion: omega^2 = g*k_wave

    # Pierson-Moskowitz spectrum S(omega), M&C eq. (13.1.11):
    # S(omega) = (alpha * g^2 / omega^5) * exp(-beta * (omega_p / omega)^4)
    # with alpha = 8.1e-3, beta = 0.74 and the nominal spectral peak at
    # omega_p = g/W, W the wind speed 19.5 m above the surface.
    omega_p = g / wind_ms  # peak angular frequency
    S_omega = ((_PM_ALPHA * g**2 / omega**5)
               * np.exp(-_PM_BETA * (omega_p / omega)**4))

    # Convert to spatial spectrum S(k) via S(k) = S(omega) * domega/dk
    # with k in cycles/m: omega = sqrt(2*pi*g*k) so domega/dk = pi*g/omega
    domega_dk = np.pi * g / omega
    S_k = S_omega * domega_dk

    # The variance sits around the spectral peak (M&C 13.1.11's nominal
    # omega_p = g/W; the true maximum sits lower, at (4*beta/5)^(1/4)*omega_p,
    # so a grid sized on the nominal one errs on the fine side). A grid coarser
    # than SEA_SURFACE_SAMPLES_PER_PEAK samples per peak wavelength aliases
    # the spectrum away and returns a surface flatter than the wind's Hs.
    if wind_ms > SEA_SURFACE_CALM_WIND and n_points < needed:
        lambda_p = 2.0 * np.pi * wind_ms ** 2 / g
        remedy = (f"Shorten rmax: resolving it needs {needed} samples, "
                  f"past the {SEA_SURFACE_MAX_POINTS} cap"
                  if needed > SEA_SURFACE_MAX_POINTS
                  and n_points >= SEA_SURFACE_MAX_POINTS else
                  f"Pass n_points >= {needed}, or n_points=None to size the "
                  f"realization from the wind")
        warnings.warn(
            f"generate_sea_surface: {n_points} samples over {rmax:.0f} m "
            f"give dx = {dx:.1f} m, coarser than the "
            f"{lambda_p / SEA_SURFACE_SAMPLES_PER_PEAK:.1f} m that resolves "
            f"the {lambda_p:.1f} m wavelength of the *nominal* "
            f"Pierson-Moskowitz peak (omega_p = g/W, M&C 13.1.11) at "
            f"U = {wind_ms:g} m/s ({float(wind_speed_19_5m_kn):g} kn). "
            f"The realization aliases the wave spectrum away and its "
            f"significant wave height falls short of the fully developed "
            f"{_pm_significant_wave_height(wind_ms):.2f} m. "
            f"{remedy}.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    # Random-phase realisation: each component carries variance S_k*dk, and a
    # cosine of amplitude a has variance a^2/2.
    amplitude = np.sqrt(2 * S_k * dk)
    phase = rng.uniform(0, 2 * np.pi, len(k))

    # Sum of a_j*cos(2*pi*k_j*x_m + phi_j) with k_j = j/(n_fft*dx) and
    # x_m = m*dx is an inverse DFT: the cosine arguments reduce to
    # 2*pi*j*m/n_fft, so placing a_j*exp(i*phi_j) at bin j and taking
    # Re(n_fft * ifft) evaluates the identical sum in O(n log n).
    spec = np.zeros(n_fft, dtype=complex)
    spec[1:n_fft // 2 + 1] = amplitude * np.exp(1j * phase)
    surface = n_fft * np.fft.ifft(spec).real

    return np.column_stack([ranges, surface])
