"""
Ambient-noise model — Tollefsen / Pecknold packaging.

`wind_noise_level` and the :class:`WenzNoise` class follow Tollefsen &
Pecknold "A simple yet practical ambient noise model"
(DRDC-RDDC-2022-D051, May 2022): wind / shipping / rain / thermal /
turbulence components summed in dB re 1 µPa²/Hz.

References (as listed in the DRDC report)
-----------------------------------------
Tollefsen, C. D. S. & Pecknold, S. (2022). *A simple yet practical
   ambient noise model.* DRDC-RDDC-2022-D051, DRDC-Atlantic.
Wenz, G. M. (1962). Acoustic ambient noise in the ocean: Spectra
   and sources. (cited via the DRDC report.)
Mellen, R. H. (1952). The thermal-noise limit. (cited via the report.)
Piggott, C. L. (1964). Ambient sea noise at low frequencies in shallow
   water. (cited via the report.)
Merklinger, H. M. (1979). Formulae for estimation of undersea noise
   spectra. (cited via the report.)
Torres, C. & Costa, C. (2019). Underwater ambient noise — an
   estimation. (cited via the report.)
Nichols, S. M. & Bradley, D. L. (2016). Global examination of the
   wind-dependence of low-frequency ambient noise. (cited via the
   report.)
"""
import inspect
import warnings
from collections import namedtuple
from collections.abc import Mapping

import numpy as np

from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core._export import Exportable
from uacpy.core._plotting import plotter
from uacpy.core._repr import axis, build, qty
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics import band_level, sum_levels_dB
from uacpy.core.units import knots_to_mps
from uacpy.acoustic_signal._results import ResultTuple


class NoiseComponents(ResultTuple, namedtuple(
        "NoiseComponents", "total_dB wind_dB shipping_dB rain_dB thermal_dB "
                           "turbulence_dB")):
    """The Wenz noise spectrum level and its five terms, dB re 1 µPa²/Hz.

    A named tuple, so ``total_dB, wind_dB, shipping_dB, rain_dB, thermal_dB,
    turbulence_dB = noise.components`` unpacks it; each on the frequencies
    evaluated at.

    Parameters
    ----------
    total_dB : ndarray
        Incoherent sum of the five terms.
    wind_dB : ndarray
        Wind-driven noise.
    shipping_dB : ndarray
        Distant-shipping noise.
    rain_dB : ndarray
        Rain noise.
    thermal_dB : ndarray
        Thermal (molecular) noise.
    turbulence_dB : ndarray
        Turbulence noise.

    See Also
    --------
    WenzNoise : Returns it as ``components``.

    Examples
    --------
    >>> from uacpy.noise import WenzNoise
    >>> c = WenzNoise([100.0, 1000.0], wind_speed_kn=10.0).components
    >>> c._fields
    ('total_dB', 'wind_dB', 'shipping_dB', 'rain_dB', 'thermal_dB', 'turbulence_dB')
    """

    __slots__ = ()

    def _field_units(self):
        return {'total_dB': "dB re 1 µPa²/Hz", 'wind_dB': "dB re 1 µPa²/Hz",
                'shipping_dB': "dB re 1 µPa²/Hz", 'rain_dB': "dB re 1 µPa²/Hz",
                'thermal_dB': "dB re 1 µPa²/Hz",
                'turbulence_dB': "dB re 1 µPa²/Hz"}


# ─────────────────────────────────────────────────────────────────────────────
# Wind noise (free function, used inside WenzNoise too)
# ─────────────────────────────────────────────────────────────────────────────


def _positive_frequencies(frequencies, who):
    """``frequencies`` as a flat float array (a scalar becomes one bin),
    refused unless every bin is > 0 Hz and finite.

    Every component is a log10(f) fit, so a DC (0 Hz) or negative bin — common
    when a caller passes a raw rfft grid — would yield log10(0) = -inf/NaN
    before the sentinel masks run. ``~(f > 0)`` rather than ``f <= 0`` so a
    NaN bin is refused as well.
    """
    f = np.asarray(frequencies, dtype=float).flatten()
    if f.size == 0 or np.any(~(f > 0)):
        raise ConfigurationError(
            f"{who}: frequencies must be > 0 Hz and finite (the "
            "empirical fits are log10(f)); drop the DC bin, e.g. "
            "frequencies[frequencies > 0]."
        )
    return f


def wind_noise_level(frequencies, *, wind_speed_kn, water_depth='deep'):
    """Return the wind-driven ambient noise level, dB re 1 µPa²/Hz, with Piggott's shallow-water adjustment.

    Merklinger's wind submodel of :class:`WenzNoise`, as Tollefsen & Pecknold
    (2022) package it.

    Parameters
    ----------
    frequencies : float or array_like
        Frequencies, Hz, above 0 and finite; a scalar is a 1 Hz band.
    wind_speed_kn : float
        Wind speed at 10 m, knots, at least 0 and finite; 0 silences the
        component, ``-inf`` dB everywhere.
    water_depth : {'deep', 'shallow'}, optional
        Coefficient family, matched exactly and case-sensitively. Default is
        ``'deep'``.

    Returns
    -------
    ndarray
        Spectral level, dB re 1 µPa²/Hz, shape ``(len(frequencies),)``, 1-D
        for a scalar too.

    Raises
    ------
    ConfigurationError
        Without a code: a frequency not above 0 or not finite, a negative or
        non-finite wind speed, an unknown ``water_depth``.

    See Also
    --------
    WenzNoise : The composite spectrum it is one term of.
    WenzNoise.band_level : A band level from the spectrum.

    Examples
    --------
    >>> from uacpy.noise import wind_noise_level
    >>> wind_noise_level([100.0, 1000.0], wind_speed_kn=10.0).round(1).tolist()
    [58.9, 59.7]
    """
    f = _positive_frequencies(frequencies, 'wind_noise_level')

    # Written as the negation of the admissible condition so NaN is refused
    # too: ``nan < 0`` is False, and a NaN wind would then fall through to the
    # ``u == 0`` branch below and come back as the -inf switched-off sentinel,
    # i.e. a plausible finite spectrum tens of dB low.
    if not (float(wind_speed_kn) >= 0):
        raise ConfigurationError(
            f"wind_noise_level: wind_speed_kn must be non-negative (knots) "
            f"and finite, got {float(wind_speed_kn)}."
        )
    u = float(wind_speed_kn)    # DRDC eq. 8's u, in knots

    # The deep/shallow offset c0 of DRDC §2.3 eq. 10, resolved before the
    # ``u == 0`` short circuit so an unusable ``water_depth`` is refused on
    # every path rather than only the ones that reach the fit.
    #
    # ``'deep'`` is the right value for an *omitted* argument — the signature
    # says so — which is exactly what makes it wrong for an unrecognised one:
    # defaulting a typo or a case variant ('SHALLOW') to it returns the deep
    # curve, 3.0 dB below the shallow one the caller asked for at 50 Hz. So
    # the match is exact and anything else raises here. ``WenzNoise.__init__``
    # raises on this same parameter with this same value set, which leaves the
    # direct ``wind_noise_level`` / ``WIND_MODELS['merklinger']`` calls — both
    # public exports — as the paths this guard covers.
    if water_depth == 'deep':
        cst = 42
    elif water_depth == 'shallow':
        cst = 45
    else:
        raise ConfigurationError(
            f"wind_noise_level: water_depth must be 'deep' or 'shallow', got "
            f"{water_depth!r} (the match is exact and case-sensitive). The two "
            f"select different Piggott (1964) offsets — c0 = 42 vs 45 dB, a "
            f"3.0 dB difference at 50 Hz."
        )

    # u == 0 silences the surface-noise source: return -inf dB at every
    # frequency so an incoherent dB sum with the other Wenz components
    # behaves correctly (10**(-inf/10) == 0, no contribution).
    if u == 0:
        NL = np.full_like(f, -np.inf)
    else:

        # Symbols follow DRDC-RDDC-2022-D051 §2.3: f0w/L0w the peak frequency
        # and peak level of the wind curve (eqs. 8, 9), s1w/s2w its rising and
        # falling slopes in dB per **octave** (eqs. 14, 15 — the 1/log10(2)
        # factors below turn those into a coefficient on log10(f)), a the
        # exponent melding the two branches (eq. 16), cst the report's
        # deep/shallow offset c0 (eq. 10). The empirical fit is valid only up
        # to f_wind; above it the report continues as a power law of exponent
        # ``slope`` — s2w restated on linear power (m0, eq. 17), so
        # 10*log10(f**slope) falls s2w dB per doubling of f.
        f_wind = 2000
        s1w = 1.5
        s2w = -5.0
        a = -25
        slope = s2w * (0.1 / np.log10(2))
        NL = np.zeros_like(f)

        i_wind = f <= f_wind
        f0w = 770 - 100 * np.log10(u)
        L0w = cst + 20 * np.log10(u) - 17 * np.log10(f0w / 770)
        f_below_cutoff = f[i_wind]
        L1w = L0w + (s1w / np.log10(2)) * np.log10(f_below_cutoff / f0w)
        L2w = L0w + (s2w / np.log10(2)) * np.log10(f_below_cutoff / f0w)
        # The exponent is 1/a. DRDC's typeset eq. (13)/(20) prints -1/a, but
        # that is a sign typo: with -1/a the branch above f0w *rises* at
        # +9.1 dB/octave, contradicting the report's own eq. (12)/(15), which
        # define that branch by s2 = -5 dB/octave. With 1/a it falls at
        # -4.5 dB/octave, converging on s2. The Annex A.2 Matlab also has 1/a.
        #
        # With a < 0 the melding is a smooth minimum of the two branches: they
        # cross at f0w, so the rising L1w governs below it and the falling L2w
        # above, and the melding rounds off that corner (a few dB below the
        # crossing); the melded curve's maximum sits about 25 % below f0w —
        # 527 Hz against f0w = 700 Hz at 5 kn, 452 Hz against 640 Hz at 20 kn.
        # It raises ``1 + (L1w/L2w)**(-a)`` to a fractional power, which is real
        # only while that base is positive. Below about 0.01 kn the two
        # asymptotes fall through zero and the base goes negative — the same
        # physical statement as ``u == 0``: the surface source is silent, so
        # those bins contribute no power.
        # An empty `i_wind` carries the empty arrays straight through — the
        # sub-cutoff branch is only ever read at the same mask that selected
        # its frequencies. The above-cutoff branch below anchors on the level
        # at f_wind itself, not on anything computed here.
        with np.errstate(invalid='ignore', divide='ignore'):
            blend = 1 + (L1w / L2w) ** (-a)
            Lw = np.where(blend > 0, L1w * np.abs(blend) ** (1 / a), -np.inf)
        NL[i_wind] = 10 ** (Lw / 10)

        # Meld with a sensible line at freqs greater than 2000 Hz, per DRDC
        # eq. (18)-(19): K = Lw,2000 - m0*(10 log10 2000), Lw = K + m0*10 log10 f.
        # The anchor is the level at the f_wind cutoff *itself*, as those
        # equations specify — not whatever in-grid sample happens to be the last
        # one below it, which is the shortcut the Annex A.2 listing takes and
        # which makes every level above 2 kHz depend on the caller's frequency
        # spacing (measured: 17.6 dB
        # between a grid whose last sub-cutoff point is 1999 Hz and one where
        # it is 100 Hz). Same reasoning as the rain roll-off below.
        if np.any(~i_wind):
            L1c = L0w + (s1w / np.log10(2)) * np.log10(f_wind / f0w)
            L2c = L0w + (s2w / np.log10(2)) * np.log10(f_wind / f0w)
            with np.errstate(invalid='ignore', divide='ignore'):
                blend_c = 1 + (L1c / L2c) ** (-a)
                Lc = (L1c * abs(blend_c) ** (1 / a)
                      if blend_c > 0 else -np.inf)
            prop_const = 10 ** (Lc / 10) / f_wind ** slope
            NL[~i_wind] = prop_const * f[~i_wind] ** slope

        with np.errstate(divide='ignore'):
            NL = 10 * np.log10(NL)

    return NL


# ─────────────────────────────────────────────────────────────────────────────
# Wenz composite — class API
# ─────────────────────────────────────────────────────────────────────────────


# Traffic-density coefficient c2 of the Wenz shipping fit. ``'no'`` is not a
# density in the fit — it is here only so ``WenzNoise`` accepts it as a
# shipping_level; the submodels short-circuit to -inf before reading its value.
_SHIPPING_C2 = {'low': 1, 'medium': 4, 'high': 7, 'no': 4}
_RAIN_INDEX = {'no': 0, 'light': 1, 'moderate': 2, 'heavy': 3, 'veryheavy': 4}
_RAIN_R0 = [0, 51.0769, 61.5358, 65.1107, 74.3464]
_RAIN_R1 = [0, 1.4687,  1.0147,  0.8226,  1.0131]
_RAIN_R2 = [0, -0.5232, -0.4255, -0.3825, -0.4258]
_RAIN_R3 = [0, 0.0335,  0.0277,  0.0251,  0.0277]


# ── Component submodels (registry of swappable formulas) ────────────────────
# Built-ins are the Canadian/DRDC composite (Tollefsen & Pecknold 2022;
# DRDC-RDDC-2022-D051). Each submodel takes the full parameter
# bundle and ignores what it does not need via **_. Returns dB re 1 µPa²/Hz —
# the real (possibly sub-0-dB) spectral level at every band; -inf is reserved
# for a source that is switched *off* (shipping/rain 'no', wind speed 0), which
# the incoherent logaddexp sum then drops.

def _as_frequency_array(frequencies, who: str) -> np.ndarray:
    """Coerce a submodel's ``frequencies`` argument to a 1-D float ndarray.

    ``WenzNoise``'s docstring advertises every registry entry as
    ``model(frequencies, *, wind_speed_kn, water_depth, shipping_level,
    rain_rate, **_)`` and the five registries are public, so a caller may hold
    one and call it directly with a list or a scalar. Unconverted, a list
    would reach ``list / 1000.0`` as a ``TypeError`` in one submodel and a
    0-d array ``'float' object is not subscriptable`` in another, and the
    shapes returned would differ between submodels. Every submodel converts
    here first, so they all answer the same shapes.
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if f.ndim != 1:
        raise ConfigurationError(
            f"{who}: frequencies must be a scalar or a 1-D array of Hz; "
            f"got shape {f.shape}.")
    return f


def _thermal_mellen(frequencies, **_):
    """Thermal (Mellen 1952; DRDC §2.5 eq. 22): ``-75 + 20·log10(f_Hz)``."""
    f = _as_frequency_array(frequencies, "_thermal_mellen")
    return -75.0 + 20.0 * np.log10(f)


def _wind_merklinger(frequencies, *, wind_speed_kn, water_depth, **_):
    """Wind (Merklinger 1979 + Piggott 1964 shallow correction); DRDC §2.3."""
    f = _as_frequency_array(frequencies, "_wind_merklinger")
    return wind_noise_level(f, wind_speed_kn=wind_speed_kn,
                             water_depth=water_depth)


def _wind_coates(frequencies, *, wind_speed_kn, **_):
    """Wind (Coates 1989 / Stojanović 2007, the standard UW-comms form):
    ``50 + 7.5·√w + 20·log10(f) − 40·log10(f + 0.4)`` with ``f`` in kHz and
    ``w`` the wind speed in m/s (``wind_speed_kn`` converted at entry).

    ``wind_speed_kn == 0`` silences the source (-inf dB) exactly as
    :func:`wind_noise_level` does: the formula has no wind term that vanishes
    with ``w``, so it would otherwise return ~44 dB re 1 µPa²/Hz at 1 kHz in a
    flat calm and the incoherent sum would inherit it."""
    fk = _as_frequency_array(frequencies, "_wind_coates") / 1000.0
    if float(wind_speed_kn) == 0:
        return np.full(fk.shape, -np.inf, dtype=float)
    w_ms = float(knots_to_mps(wind_speed_kn))
    return (50.0 + 7.5 * np.sqrt(w_ms) + 20.0 * np.log10(fk)
            - 40.0 * np.log10(fk + 0.4))


def _shipping_wenz(frequencies, *, shipping_level, water_depth, **_):
    """Shipping (Wenz 1962; DRDC §2.2 eq. 5-7)."""
    f = _as_frequency_array(frequencies, "_shipping_wenz")
    # Explicitly two-way, not ``30 if deep else 65``: a bare ``else`` would
    # send an unrecognised string to the *shallow* branch here while
    # ``wind_noise_level`` sends it to the *deep* one — opposite silent
    # defaults for one typo in one module. Checked ahead of the 'no' short
    # circuit so the parameter is refused on every path.
    if water_depth == 'deep':
        c1 = 30
    elif water_depth == 'shallow':
        c1 = 65
    else:
        raise ConfigurationError(
            f"_shipping_wenz: water_depth must be 'deep' or 'shallow', got "
            f"{water_depth!r} (the match is exact and case-sensitive). The "
            f"two select different Wenz spectrum peaks — c1 = 30 vs 65 Hz."
        )
    if shipping_level == 'no':
        # dtype=float, not full_like: an integer frequency vector casts -inf
        # to INT64_MIN, and these registries are public entry points.
        return np.full(np.shape(f), -np.inf, dtype=float)
    try:
        c2 = _SHIPPING_C2[shipping_level]
    except KeyError:
        raise ConfigurationError(
            f"shipping_level={shipping_level!r} is not one of {sorted(_SHIPPING_C2)}.") from None
    return 76 - 20 * (np.log10(f) - np.log10(c1)) ** 2 + 5 * (c2 - 4)


_COATES_SHIP_ACTIVITY = {'no': None, 'low': 0.0, 'medium': 0.5, 'high': 1.0}


def _shipping_coates(frequencies, *, shipping_level, **_):
    """Shipping (Coates 1989 / Stojanović 2007 turbulent-shipping form):
    ``40 + 20(s − 0.5) + 26·log10(f) − 60·log10(f + 0.03)`` with ``f`` in kHz
    and ``s`` the shipping-activity factor in [0, 1] (low/medium/high →
    0/0.5/1; ``'no'`` is silent)."""
    try:
        s = _COATES_SHIP_ACTIVITY[shipping_level]
    except KeyError:
        raise ConfigurationError(
            f"shipping_level={shipping_level!r} is not one of {sorted(_COATES_SHIP_ACTIVITY)}.") from None
    fk = _as_frequency_array(frequencies, "_shipping_coates") / 1000.0
    if s is None:
        return np.full(fk.shape, -np.inf, dtype=float)
    return (40.0 + 20.0 * (s - 0.5) + 26.0 * np.log10(fk)
            - 60.0 * np.log10(fk + 0.03))


def _turbulence_wenz(frequencies, **_):
    """Turbulence (DRDC §2.1): ``NL_turb = NL_t + m_t·log10(f_Hz)`` with
    ``NL_t = 107 dB re 1 µPa²/Hz`` and ``m_t = −10 dB/octave``, i.e.
    ``−10/log10(2) = −33.2 dB/decade``. The slope is the primitive quantity —
    Wenz, Urick and Nichols & Bradley all cite −8 to −10 dB/octave — so it is
    written per octave and converted here.

    DRDC's Annex A listing does not implement these values — it has
    ``108.5 - 32.5*log10(f)`` (= -9.78 dB/octave), 1.5-2.9 dB higher over
    1-100 Hz. Both sit inside the -8 to -10 dB/octave range the report cites, but
    §2.1 is the specification and 107 dB is traceable to Nichols & Bradley Fig. 5
    in its own Table 1, so uacpy implements the specification. That is the same
    rule applied everywhere in this module: the numbered equations are
    normative, and the annex is an implementation that takes shortcuts."""
    f = _as_frequency_array(frequencies, "_turbulence_wenz")
    m_t = -10.0 / np.log10(2.0)
    return 107.0 + m_t * np.log10(f)


def _rain_torres_costa(frequencies, *, rain_rate, **_):
    """Rain (Torres & Costa 2019; DRDC §2.4 eq. 21), valid to ~7 kHz; melded above.

    The report's eq. (21) writes the cubic in a bare ``f``; its Table 2
    coefficients and the Annex A.1 listing (``fk = f/1000``) both take that
    argument in **kHz**, so ``cubic`` below is defined on kHz: the Hz grid is
    divided by 1000 and the 7 kHz anchor is passed as ``7.0``.
    """
    f = _as_frequency_array(frequencies, "_rain_torres_costa")
    if rain_rate == 'no':
        return np.full(np.shape(f), -np.inf, dtype=float)
    try:
        ir = _RAIN_INDEX[rain_rate]
    except KeyError:
        raise ConfigurationError(
            f"rain_rate={rain_rate!r} is not one of {sorted(_RAIN_INDEX)}.") from None

    def cubic(f_khz):
        return (_RAIN_R0[ir] + _RAIN_R1[ir] * f_khz
                + _RAIN_R2[ir] * f_khz ** 2 + _RAIN_R3[ir] * f_khz ** 3)

    out = cubic(f / 1000.0)
    slope = -5.0 * (0.1 / np.log10(2))
    above = f > 7000.0
    if np.any(above):
        # §2.4 extends the fit "with constant slope ... in a similar manner to
        # that described for the wind noise (Section 2.3)", i.e. by eq. (18)-(19),
        # so the anchor is the cubic's value at the 7 kHz validity limit itself
        # — independent of whether the frequency grid contains a sub-7 kHz
        # sample (without an in-grid anchor the raw cubic would be extrapolated
        # to physically impossible levels).
        prop_const = 10 ** (cubic(7.0) / 10) / 7000.0 ** slope
        out[above] = 10 * np.log10(prop_const * f[above] ** slope)
    return out


#: The submodels of each WenzNoise component, by name. Added to only through
#: :func:`register_noise_model`; read through the ``*_MODELS`` views below.
_SUBMODELS = {
    'wind': {'merklinger': _wind_merklinger,
             'coates': _wind_coates},
    'shipping': {'wenz': _shipping_wenz, 'coates': _shipping_coates},
    'rain': {'torres_costa': _rain_torres_costa},
    'thermal': {'mellen': _thermal_mellen},
    'turbulence': {'wenz': _turbulence_wenz},
}


class _SubmodelRegistry(Mapping):
    """A read-only view of one component's submodels: lookup, ``in``,
    iteration and ``len`` work as on a dict, and an assignment is refused
    naming :func:`register_noise_model`, the one way to add a submodel."""

    def __init__(self, kind):
        self._kind = kind

    def __getitem__(self, name):
        return _SUBMODELS[self._kind][name]

    def __iter__(self):
        return iter(_SUBMODELS[self._kind])

    def __len__(self):
        return len(_SUBMODELS[self._kind])

    def __repr__(self):
        return f"{self._kind.upper()}_MODELS({sorted(self)})"

    def _refuse(self, name):
        raise ConfigurationError(
            f"{self._kind.upper()}_MODELS is read-only.",
            remediation=f"Register a submodel with register_noise_model("
                        f"{self._kind!r}, {name!r}, fn), or pass the "
                        f"callable directly as {self._kind}_model=fn.")

    def __setitem__(self, name, fn):
        self._refuse(name)

    def __delitem__(self, name):
        self._refuse(name)


#: Wind-noise submodels by name, read-only; :func:`register_noise_model`
#: adds one.
WIND_MODELS = _SubmodelRegistry('wind')
#: Shipping-noise submodels by name, read-only.
SHIPPING_MODELS = _SubmodelRegistry('shipping')
#: Rain-noise submodels by name, read-only.
RAIN_MODELS = _SubmodelRegistry('rain')
#: Thermal-noise submodels by name, read-only.
THERMAL_MODELS = _SubmodelRegistry('thermal')
#: Turbulence-noise submodels by name, read-only.
TURBULENCE_MODELS = _SubmodelRegistry('turbulence')


def register_noise_model(kind, name, fn):
    """Register ``fn`` as the ``kind`` submodel called ``name``, for every ``WenzNoise`` of the process.

    ``WenzNoise(..., <kind>_model=name)`` then selects it and ``models``
    records the name; a registration lasts as long as the process.

    Parameters
    ----------
    kind : {'wind', 'shipping', 'rain', 'thermal', 'turbulence'}
        The WenzNoise component.
    name : str
        Non-empty name to select it by; a name the caller registered is
        replaced, a shipped submodel's name refused.
    fn : callable
        ``fn(frequencies, **params)`` returning one level, dB re 1 µPa²/Hz,
        per frequency; it receives ``wind_speed_kn``, ``water_depth``,
        ``shipping_level`` and ``rain_rate`` and ignores the rest via ``**_``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``kind``, an empty or non-str ``name``, a
        shipped submodel's name, an ``fn`` not callable; writing to a
        ``*_MODELS`` registry directly.

    See Also
    --------
    WenzNoise : Selects a submodel by name or takes a callable.

    Examples
    --------
    Here the shipped Mellen thermal model under a second name; a function
    of your own registers the same way.

    >>> from uacpy.noise import THERMAL_MODELS, WenzNoise, register_noise_model
    >>> register_noise_model('thermal', 'mellen1952', THERMAL_MODELS['mellen'])
    >>> WenzNoise([100.0], wind_speed_kn=10.0,
    ...           thermal_model='mellen1952').models['thermal']
    'mellen1952'
    """
    if kind not in _SUBMODELS:
        raise ConfigurationError(
            f"register_noise_model: kind={kind!r} is not a WenzNoise "
            f"component; choose from {sorted(_SUBMODELS)}.")
    if not isinstance(name, str) or not name:
        raise ConfigurationError(
            f"register_noise_model: name must be a non-empty str; got "
            f"{name!r}.")
    if not callable(fn):
        raise ConfigurationError(
            f"register_noise_model: fn must be callable, "
            f"fn(frequencies, **params); got {type(fn).__name__}.")
    current = _SUBMODELS[kind].get(name)
    if current is not None and _is_builtin_submodel(current):
        raise ConfigurationError(
            f"register_noise_model: {name!r} is the shipped {kind} submodel, "
            f"and replacing it would change every WenzNoise that selects "
            f"{kind}_model={name!r}.",
            remediation="Register yours under another name.")
    _SUBMODELS[kind][name] = fn


def _resolve_submodel(value, registry, default, label):
    """Resolve a submodel selector to ``(callable, name)``.

    ``None`` → registry ``default``; a ``str`` → registry lookup (validated);
    a callable → used directly (name ``'custom'``).
    """
    if value is None:
        return registry[default], default
    if callable(value):
        return value, 'custom'
    if isinstance(value, str):
        if value not in registry:
            raise ConfigurationError(
                f"{label}={value!r} is not a known model; choose from "
                f"{sorted(registry)} or pass a callable.")
        return registry[value], value
    raise ConfigurationError(
        f"{label} must be None, a name {sorted(registry)}, or a callable; "
        f"got {type(value).__name__}.")


#: Default of each environmental knob ``WenzNoise`` forwards to its
#: submodels, so a value the user did not choose is never reported as
#: ignored. Kept beside the check rather than read off the signature: a
#: default that changes should change this line deliberately.
_ENVIRONMENT_DEFAULTS = {'water_depth': 'deep', 'shipping_level': 'medium',
                         'rain_rate': 'no'}


def _is_builtin_submodel(fn) -> bool:
    """Whether ``fn`` is one of the submodels shipped in these registries.

    The signature test below can only be trusted for functions whose bodies
    this module owns. A caller's own callable is written however they like —
    ``lambda f, **k: ...`` indexing ``k['rain_rate']`` is a working submodel
    that reads the knob, and its signature says nothing about that.
    """
    # Asked of the function, not of the registries, for two reasons:
    # ``register_noise_model('wind', 'mine', my_fn)`` is the documented way
    # to register your own submodel, which registry membership would put
    # under a signature test it cannot pass; and ``fn in dict_values`` runs
    # the caller's ``__eq__``, so a callable whose ``__eq__`` returns an
    # array would crash ``WenzNoise.__init__`` with a bare ValueError about
    # an ambiguous truth value.
    return getattr(fn, '__module__', None) == __name__


def _consumes(fn, name: str) -> bool:
    """Whether ``fn`` can be shown to read ``name``.

    Every built-in submodel ends in ``**_`` so it can be handed the whole
    parameter set, which means an argument it does not model is accepted in
    silence; naming the parameter is the only signal that it is used, and
    this reads that signal.

    A callable this module did not write is credited with reading
    everything, whatever its signature says. ``lambda f, **k:
    k['rain_rate']`` is a working submodel whose signature names nothing —
    and it is the spelling this package's own tests use — so judging it by
    its signature would warn that a knob it reads (26.8 dB of difference,
    measured) does nothing. Unprovable is not the same as false.
    """
    if not _is_builtin_submodel(fn):
        return True
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):       # pragma: no cover - exotic callables
        return True
    return any(p.name == name
               and p.kind is not inspect.Parameter.VAR_KEYWORD
               for p in params.values())


def _warn_unused_environment(selected, chosen, names, label='WenzNoise'):
    """Warn for each environmental knob no selected submodel reads.

    ``water_depth='shallow'`` with ``wind_model='coates',
    shipping_model='coates'`` is accepted and validated and has no effect
    on any component: neither Coates formula carries a depth term, and both
    take the argument through ``**_``. Without the warning the setting
    would look applied. Both are needed for the example — the default
    ``shipping_model='wenz'`` does read ``water_depth``, so switching the
    wind model alone still moves the total (measured 5.4 dB). Nothing here
    invents a depth dependence for a model that has none: it reports that
    the knob did nothing, which is the part the caller cannot otherwise
    see.
    """
    for name, default in _ENVIRONMENT_DEFAULTS.items():
        if chosen.get(name) == default:
            continue
        readers = [c for c, fn in selected.items() if _consumes(fn, name)]
        if readers:
            continue
        warnings.warn(
            f"{label}: {name}={chosen[name]!r} was not used. None of the "
            f"submodels selected ("
            f"{', '.join(f'{c}={names[c]!r}' for c in sorted(names))}"
            f") carries a {name} term, so the spectrum is identical to the "
            f"one you would get with {name}={default!r}. Pick a submodel "
            f"that models it, or drop the argument.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def _eval_submodel(fn, label, f, params):
    """Call a (built-in or user) submodel and validate its output.

    Custom callables may omit ``**_`` or return a wrong-shaped array; turn both
    into a typed :class:`ConfigurationError` instead of a raw ``TypeError`` /
    broadcasting failure deep inside the incoherent sum.
    """
    try:
        out = np.asarray(fn(f, **params), dtype=float)
    except ConfigurationError:
        raise
    except Exception as e:
        raise ConfigurationError(
            f"{label} model failed: {type(e).__name__}: {e}.") from e
    if out.shape != f.shape:
        raise ConfigurationError(
            f"{label} model returned shape {out.shape}, expected {f.shape} "
            f"(one spectral level per input frequency)")
    return out


_WENZ_COMPONENTS = ('total', 'wind', 'shipping', 'rain', 'thermal',
                    'turbulence')

#: The submodel each Wenz term uses when none is named.
_DEFAULT_SUBMODELS = {'wind': 'merklinger', 'shipping': 'wenz',
                      'rain': 'torres_costa', 'thermal': 'mellen',
                      'turbulence': 'wenz'}


class WenzNoise(Exportable):
    """Composite Wenz ambient-noise spectrum, dB re 1 µPa²/Hz, from five swappable submodels.

    Shipping, wind, rain, thermal and turbulence, summed incoherently; the
    defaults are the DRDC composite of Tollefsen & Pecknold (2022). Every level
    is spectral: :meth:`band_level` gives a band level.

    Parameters
    ----------
    frequencies : array_like, optional
        Frequencies of the spectrum, Hz, above 0 and finite. Default is None:
        no spectrum, only the band levels; the spectra, :meth:`as_psd` and
        :meth:`plot` refuse.
    wind_speed_kn : float
        Wind speed at the 10 m reference height, knots, at least 0 and
        finite; m/s submodels convert inside.
    rain_rate : {'no', 'light', 'moderate', 'heavy', 'veryheavy'}, optional
        Rain rate. Default is ``'no'``.
    water_depth : {'deep', 'shallow'}, optional
        Water-depth family. Default is ``'deep'``.
    shipping_level : {'no', 'low', 'medium', 'high'}, optional
        Shipping activity. Default is ``'medium'``.
    wind_model : str or callable, optional
        A name of :data:`WIND_MODELS` or a callable ``model(frequencies, *,
        wind_speed_kn, water_depth, shipping_level, rain_rate, **_)``. Default
        is None: ``'merklinger'``.
    shipping_model : str or callable, optional
        As ``wind_model``, from :data:`SHIPPING_MODELS`. Default is None:
        ``'wenz'``.
    rain_model : str or callable, optional
        As ``wind_model``, from :data:`RAIN_MODELS`. Default is None:
        ``'torres_costa'``.
    thermal_model : str or callable, optional
        As ``wind_model``, from :data:`THERMAL_MODELS`. Default is None:
        ``'mellen'``.
    turbulence_model : str or callable, optional
        As ``wind_model``, from :data:`TURBULENCE_MODELS`. Default is None:
        ``'wenz'``.

    Attributes
    ----------
    frequencies : ndarray or None
        The frequency vector, Hz, 1-D; None without a spectrum.
    wind_speed_kn : float
        The wind speed, knots.
    models : dict
        The submodel name of each component, ``'custom'`` for a callable.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``water_depth``, ``shipping_level`` or
        ``rain_rate``; a negative or non-finite wind speed; a frequency not
        above 0 or not finite; an unknown submodel name or a selector of
        another type; a submodel that fails or returns another shape.

    Warns
    -----
    FallbackWarning
        A ``water_depth``, ``shipping_level`` or ``rain_rate`` that no selected
        submodel reads.

    See Also
    --------
    register_noise_model : Adds a submodel by name.
    uacpy.plot.plot_wenz : The plotter :meth:`plot` calls.
    uacpy.sonar.noise_background : The NL term of the sonar equation.

    Notes
    -----
    ``wind_speed_kn=0`` silences both shipped wind models (``-inf`` dB): a calm
    sea adds no wind noise.

    Beaufort vs wind-speed reference, :data:`uacpy.units.BEAUFORT_SCALE`:
    Wenz's ranges (JKPS Table 1.6), with force 8 on sea state 6 as the WMO
    sea-state code pairs them (APL-UW TR 9407 §II.A, Table 2; Wenz gives
    force 8 sea state 7):

    ============  =========  ==============  ================
    Beaufort      Sea state  Wind (knots)    Wind (m/s)
    ============  =========  ==============  ================
    0             0          <1              <0.5
    1             1/2        1 – 3           0.5 – 1.7
    2             1          4 – 6           1.8 – 3.3
    3             2          7 – 10          3.4 – 5.4
    4             3          11 – 16         5.5 – 8.4
    5             4          17 – 21         8.5 – 11.1
    6             5          22 – 27         11.2 – 14.1
    7             6          28 – 33         14.2 – 17.2
    8             6          34 – 40         17.3 – 20.8
    ============  =========  ==============  ================

    Examples
    --------
    The total spectrum level (dB re 1 µPa²/Hz) at 10 kn, medium shipping:

    >>> import numpy as np
    >>> from uacpy.noise import WenzNoise
    >>> noise = WenzNoise(np.array([100.0, 1000.0]),
    ...                   wind_speed_kn=10.0)
    >>> np.round(noise.total_dB, 1)
    array([70.8, 59.7])
    """

    def __init__(
        self,
        frequencies=None,
        *,
        wind_speed_kn,
        rain_rate='no',
        water_depth='deep',
        shipping_level='medium',
        wind_model=None,
        shipping_model=None,
        rain_model=None,
        thermal_model=None,
        turbulence_model=None,
    ):
        if water_depth not in ('deep', 'shallow'):
            raise ConfigurationError(
                f"water_depth must be 'deep' or 'shallow', got {water_depth!r}."
            )
        if shipping_level not in _SHIPPING_C2:
            raise ConfigurationError(
                f"shipping_level must be one of {list(_SHIPPING_C2)}, "
                f"got {shipping_level!r}."
            )
        if rain_rate not in _RAIN_INDEX:
            raise ConfigurationError(
                f"rain_rate must be one of {list(_RAIN_INDEX)}, "
                f"got {rain_rate!r}."
            )

        self.frequencies = (None if frequencies is None
                            else _positive_frequencies(frequencies, 'WenzNoise'))
        self.wind_speed_kn = float(wind_speed_kn)
        # ``not (w >= 0)`` rather than ``w < 0``: a NaN wind speed passes the
        # latter and then fails the ``> 0`` blend test inside the wind model,
        # landing on the documented -inf switched-off sentinel — an all-finite
        # total spectrum tens of dB below the true level, with no warning.
        if not (self.wind_speed_kn >= 0):
            raise ConfigurationError(
                f"WenzNoise: wind_speed_kn must be non-negative (knots) and "
                f"finite, got {self.wind_speed_kn:g}; the Coates wind model "
                f"takes √(wind) and would otherwise return NaN."
            )
        self.rain_rate = rain_rate
        self.water_depth = water_depth
        self.shipping_level = shipping_level

        # Resolve each component to a submodel (None → registry default, str →
        # named registry model, callable → custom). Every component is a
        # log10(f) fit returning dB re 1 µPa²/Hz; -inf marks a switched-off
        # source, so the incoherent logaddexp sum drops only silent sources.
        params = dict(wind_speed_kn=self.wind_speed_kn,
                      water_depth=water_depth,
                      shipping_level=shipping_level, rain_rate=rain_rate)
        wfn, wname = _resolve_submodel(wind_model, WIND_MODELS,
                                       _DEFAULT_SUBMODELS['wind'], 'wind_model')
        sfn, sname = _resolve_submodel(shipping_model, SHIPPING_MODELS,
                                       _DEFAULT_SUBMODELS['shipping'],
                                       'shipping_model')
        rfn, rname = _resolve_submodel(rain_model, RAIN_MODELS,
                                       _DEFAULT_SUBMODELS['rain'], 'rain_model')
        tfn, tname = _resolve_submodel(thermal_model, THERMAL_MODELS,
                                       _DEFAULT_SUBMODELS['thermal'],
                                       'thermal_model')
        ufn, uname = _resolve_submodel(turbulence_model, TURBULENCE_MODELS,
                                       _DEFAULT_SUBMODELS['turbulence'],
                                       'turbulence_model')
        _warn_unused_environment(
            {'wind': wfn, 'shipping': sfn, 'rain': rfn,
             'thermal': tfn, 'turbulence': ufn},
            {'water_depth': water_depth, 'shipping_level': shipping_level,
             'rain_rate': rain_rate},
            {'wind': wname, 'shipping': sname, 'rain': rname,
             'thermal': tname, 'turbulence': uname})
        self.models = {'wind': wname, 'shipping': sname, 'rain': rname,
                       'thermal': tname, 'turbulence': uname}
        # Kept so a band level can evaluate the same submodels on a grid
        # dense enough to integrate, whatever grid the spectrum was built on
        # — or with none.
        self._submodels = {'wind': wfn, 'shipping': sfn, 'rain': rfn,
                           'thermal': tfn, 'turbulence': ufn}
        self._params = params
        self._spectra = None
        if self.frequencies is None:
            return
        f = self.frequencies
        spectra = {name: _eval_submodel(self._submodels[name], name, f,
                                        params)
                   for name in ('wind', 'shipping', 'rain', 'thermal',
                                'turbulence')}
        # An incoherent sum through logaddexp, so a very loud component
        # (heavy rain at high frequency) cannot overflow 10**(x/10), and a
        # -inf (switched-off) source contributes nothing.
        spectra['total'] = sum_levels_dB(
            spectra['thermal'], spectra['wind'], spectra['shipping'],
            spectra['turbulence'], spectra['rain'])
        self._spectra = spectra

    # ── the export protocol ───────────────────────────────────────────

    def to_dict(self):
        """Return the constructor arguments that rebuild this spectrum.

        The ``frequencies`` (None without), the environment and each submodel by
        its registry name; :meth:`from_dict` evaluates the spectra anew.

        Returns
        -------
        dict
            The record.

        Raises
        ------
        ConfigurationError
            Without a code: a submodel passed as a callable, which a record cannot
            name.
        """
        custom = sorted(k for k, name in self.models.items()
                        if name == 'custom')
        if custom:
            raise ConfigurationError(
                f"WenzNoise.to_dict: the {custom} submodel(s) were passed "
                f"as callables, which a saved record cannot name.",
                remediation="Register each with register_noise_model("
                            "kind, name, fn) and pass its name.")
        return {'frequencies': (None if self.frequencies is None
                                else np.array(self.frequencies)),
                'wind_speed_kn': self.wind_speed_kn,
                'rain_rate': self.rain_rate,
                'water_depth': self.water_depth,
                'shipping_level': self.shipping_level,
                **{f'{kind}_model': name
                   for kind, name in self.models.items()}}

    @classmethod
    def from_dict(cls, d):
        """Return the spectrum a :meth:`to_dict` record describes.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or the mapping ``np.load(path,
            allow_pickle=True)`` returns for it; load such a file only if you wrote
            it, as that load unpickles.

        Returns
        -------
        WenzNoise
            The rebuilt spectrum.
        """
        d = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0
                 else v) for k, v in dict(d).items()}
        return cls(d.pop('frequencies'), **d)

    def _payload(self):
        if self._spectra is None:
            return {}
        return {f'{name}_dB': (self._spectra[name], ('frequency',),
                               'dB re 1 µPa²/Hz')
                for name in _WENZ_COMPONENTS}

    def _coords(self):
        if self.frequencies is None:
            return {}
        return {'frequency': (self.frequencies, 'Hz')}

    def _export_attrs(self):
        attrs = self.to_dict()
        del attrs['frequencies']
        return attrs

    @classmethod
    def _from_export(cls, arrays, attrs):
        return cls(arrays.get('frequency'),
                   **{k: v for k, v in attrs.items()
                      if k != 'frequencies'})

    def _spectrum(self, name):
        """The ``name`` spectrum (dB re 1 µPa²/Hz) on :attr:`frequencies`;
        refused for a ``WenzNoise`` built without a frequency grid."""
        if self._spectra is None:
            raise ConfigurationError(
                f"WenzNoise.{name}_dB: this WenzNoise was built without "
                f"frequencies=, so it holds no spectrum; band_level() and "
                f"decidecade_levels() need none.",
                remediation="Pass the frequency grid (Hz) the spectrum is "
                            "wanted on, e.g. WenzNoise(frequencies=np."
                            "geomspace(10.0, 1e5, 200), wind_speed_kn=5.0).")
        return self._spectra[name]

    @property
    def total_dB(self):
        """Incoherent sum of the five components.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('total')

    @property
    def wind_dB(self):
        """Wind-noise spectral level.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('wind')

    @property
    def shipping_dB(self):
        """Shipping-noise spectral level.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('shipping')

    @property
    def rain_dB(self):
        """Rain-noise spectral level.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('rain')

    @property
    def thermal_dB(self):
        """Thermal-noise spectral level.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('thermal')

    @property
    def turbulence_dB(self):
        """Turbulence-noise spectral level.

        Returns
        -------
        ndarray
            Spectral level, dB re 1 µPa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return self._spectrum('turbulence')

    # ── Convenience ────────────────────────────────────────────────────

    @property
    def components(self):
        """The component spectra as a named tuple.

        Returns
        -------
        NoiseComponents
            ``(total_dB, wind_dB, shipping_dB, rain_dB, thermal_dB,
            turbulence_dB)``, dB re 1 µPa²/Hz.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return NoiseComponents(self.total_dB, self.wind_dB, self.shipping_dB,
                               self.rain_dB, self.thermal_dB,
                               self.turbulence_dB)

    #: The plotter that draws this spectrum (``.plot()``).
    _plotter = 'plot_wenz'

    def plot(self, **kwargs):
        """Draw this spectrum, the total and its five components, with :func:`uacpy.plot.plot_wenz`.

        Parameters
        ----------
        **kwargs
            Passed to the plotter: ``show_components=False`` for the total alone,
            ``ymin``, ``ymax``, any matplotlib keyword.

        Returns
        -------
        tuple
            ``(fig, ax)``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        self._spectrum('total')
        return plotter(self._plotter)(self, **kwargs)

    def band_level(self, freq_min, freq_max, *, component='total'):
        """Return the band level, dB re 1 µPa², over ``[freq_min, freq_max]`` Hz.

        ``10·log10 ∫ 10^(NL/10) df``, the submodels evaluated at 100 points per
        decade inside the band (at least 33), whatever the spectrum's grid.

        Parameters
        ----------
        freq_min : float
            Lower band edge, Hz, above 0 and finite.
        freq_max : float
            Upper band edge, Hz, above ``freq_min`` and finite.
        component : {'total', 'wind', 'shipping', 'rain', 'thermal', 'turbulence'}, optional
            The spectrum integrated. Default is ``'total'``.

        Returns
        -------
        float
            Band level, dB re 1 µPa²; ``-inf`` for a silent component.

        Raises
        ------
        ConfigurationError
            Without a code: band edges not ``0 < freq_min < freq_max`` and finite,
            an unknown ``component``.
        """
        freq_min, freq_max = float(freq_min), float(freq_max)
        if not (0.0 < freq_min < freq_max) or not np.isfinite(freq_max):
            raise ConfigurationError(
                f"WenzNoise.band_level: need 0 < freq_min < freq_max (Hz), finite; "
                f"got freq_min={freq_min!r}, freq_max={freq_max!r}.")
        if component not in _WENZ_COMPONENTS:
            raise ConfigurationError(
                f"WenzNoise.band_level: component must be one of "
                f"{_WENZ_COMPONENTS}; got {component!r}.")
        n = max(33, int(np.ceil(100.0 * np.log10(freq_max / freq_min))) + 1)
        f = np.geomspace(freq_min, freq_max, n)
        names = (('thermal', 'wind', 'shipping', 'turbulence', 'rain')
                 if component == 'total' else (component,))
        levels = sum_levels_dB(*(
            _eval_submodel(self._submodels[name], name, f, self._params)
            for name in names))
        return band_level(levels, f, freq_min, freq_max)

    def decidecade_levels(self, freq_min, freq_max, *, component='total'):
        """Return the decidecade band levels, dB re 1 µPa², of the bands overlapping ``[freq_min, freq_max]`` Hz.

        Each band's :meth:`band_level`, the bands those of
        :func:`uacpy.acoustic_signal.decidecade_bands`.

        Parameters
        ----------
        freq_min : float
            Lower band edge, Hz, above 0 and finite.
        freq_max : float
            Upper band edge, Hz, at least ``freq_min`` and finite.
        component : {'total', 'wind', 'shipping', 'rain', 'thermal', 'turbulence'}, optional
            The spectrum integrated. Default is ``'total'``.

        Returns
        -------
        BandLevels
            The band centres, one level each, the band edges, ``ref`` 1 µPa.

        Raises
        ------
        ConfigurationError
            Without a code: band edges not ``0 < freq_min <= freq_max``, an
            unknown ``component``.
        """
        # Deferred: acoustic_signal pulls in scipy.signal, which importing
        # the noise models does not need.
        from uacpy.acoustic_signal import BandLevels, decidecade_bands
        lower, centers, upper = decidecade_bands(freq_min, freq_max)
        levels = np.array([self.band_level(lo, hi, component=component)
                           for lo, hi in zip(lower, upper)])
        return BandLevels(centers, levels, lower=lower, upper=upper,
                          band_type="decidecade",
                          ref=REFERENCE_PRESSURE_WATER)

    def as_psd(self):
        """Return the total as a linear PSD in Pa²/Hz.

        ``REFERENCE_PRESSURE_WATER**2 * 10**(total_dB/10)``, ready for
        :func:`uacpy.acoustic_signal.synthesize_noise_from_psd` on a signal in Pa.

        Returns
        -------
        ndarray
            PSD, Pa²/Hz, on ``frequencies``.

        Raises
        ------
        ConfigurationError
            Without a code: a WenzNoise built without ``frequencies``.
        """
        return REFERENCE_PRESSURE_WATER ** 2 * 10 ** (self.total_dB / 10)

    def __repr__(self):
        bits = [None if self.frequencies is None
                else axis(self.frequencies, 'frequencies', 'Hz'),
                f"wind={qty(self.wind_speed_kn, 'kn')}",
                f"depth={self.water_depth}", f"shipping={self.shipping_level}",
                f"rain={self.rain_rate}"]
        bits += [f"{term} model={name}" for term, name in self.models.items()
                 if name != _DEFAULT_SUBMODELS[term]]
        return build('WenzNoise', bits)
