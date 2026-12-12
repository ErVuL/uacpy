"""Seawater sound speed and density, and the Doppler shift they set.

Four sound-speed equations over temperature, salinity and depth — Mackenzie
1981 (:func:`sound_speed_mackenzie`), UNESCO/Chen-Millero
(:func:`sound_speed_unesco`), Del Grosso 1974 (:func:`sound_speed_delgrosso`)
and TEOS-10 (:func:`sound_speed_teos10`) — plus :func:`density` (Fofonoff
IES-80) and :func:`doppler_shifted_frequency`, which reads a frequency shift off one of them.
:func:`depth_to_pressure_dbar` / :func:`pressure_dbar_to_depth` convert the
depth axis, and :func:`insitu_from_potential` turns an ocean model's potential
temperature into the in-situ temperature the equations take (UNESCO 44).

Each sound-speed equation warns outside the range its own authors fit, so a
profile that strays past a published boundary says so rather than returning a
silently extrapolated number. The one relaxation is the cold end of UNESCO and
Del Grosso, fitted from 0 °C: they warn below −3 °C (uacpy guidance, see
:data:`_COLDEST_SEAWATER_C`), so −3 to 0 °C passes silently.

Two different defaults live in the package and neither is "the" default.
A helper handed no sound speed takes the nominal ``DEFAULT_SOUND_SPEED``,
1500 m/s (:mod:`~uacpy.core.acoustics.boundaries` and the bubble models).
A sound speed computed from temperature and salinity — the data routes and
:meth:`uacpy.SoundSpeedProfile.from_temperature_salinity` — defaults to
``DEFAULT_SOUND_SPEED_FORMULA`` (TEOS-10). Anything quoting a sound speed
should say which.
"""

import warnings as _warnings

import numpy as np
from typing import Union, Optional

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ValidityWarning)
from uacpy.core._validate import (canonical_choice,
                                  refuse_depth_above_the_surface,
                                  water_point_values, water_property)
from uacpy.core.constants import (
    DEFAULT_SOUND_SPEED, REFERENCE_DEPTH, REFERENCE_SALINITY,
    REFERENCE_TEMPERATURE, STANDARD_GRAVITY)

#: dbar per kgf/cm²: 1 kgf/cm² = g·1e4 Pa, which is g decibars.
_DBAR_PER_KGF_CM2 = STANDARD_GRAVITY

__all__ = [
    'sound_speed_mackenzie', 'sound_speed_unesco', 'sound_speed_delgrosso',
    'sound_speed_teos10', 'sound_speed_at_depth', 'depth_to_pressure_dbar',
    'pressure_dbar_to_depth', 'insitu_from_potential', 'density', 'doppler_shifted_frequency',
    'REFERENCE_LATITUDE', 'DEFAULT_SOUND_SPEED_FORMULA',
    'SOUND_SPEED_FORMULAS', 'canonical_formula',
]


def _sequence_as_array(x):
    """A list or tuple as a float64 array; a scalar or an ndarray is
    returned as it is, so its dtype and the scalar arithmetic stay the
    caller's."""
    if np.isscalar(x) or isinstance(x, np.ndarray):
        return x
    return np.asarray(x, dtype=float)


#: The temperature warnings' reminder of the unit: the equations take °C,
#: and sea water in kelvin reads near 270-310.
_KELVIN_HINT = "a value in kelvin reads near 270-310"


def _given_span(values) -> str:
    """``'given a'`` or ``'given a to b'``: the span of the water property
    ``values`` a validity warning names beside the range it was fitted
    on."""
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    return f"given {lo:g}" if lo == hi else f"given {lo:g} to {hi:g}"


def sound_speed_mackenzie(
    temperature: Union[float, np.ndarray] = REFERENCE_TEMPERATURE,
    salinity: Union[float, np.ndarray] = REFERENCE_SALINITY,
    *,
    depth: Optional[Union[float, np.ndarray]] = None,
    pressure_dbar: Optional[Union[float, np.ndarray]] = None,
    latitude: Optional[float] = None,
) -> Union[float, np.ndarray]:
    """Return the sound speed of seawater from Mackenzie's (1981) nine-term equation.

    The equation is stated in depth: ``pressure_dbar`` is converted to depth
    with :func:`pressure_dbar_to_depth` at ``latitude``.

    Parameters
    ----------
    temperature : float or array_like, optional
        In-situ temperature, °C (ITS-90): a number, an array of the
        coordinate's shape, or ``(depth, value)`` pairs of shape ``(M, 2)``.
        Default is 10.0.
    salinity : float or array_like, optional
        Practical salinity, PSU, given as ``temperature`` is. Default is 35.0.
    depth : float or array_like, optional
        Depth, m, positive down, used as given (the equation is in depth).
        Default is None: the surface, unless ``pressure_dbar`` is given.
    pressure_dbar : float or array_like, optional
        Sea pressure, dbar (not bar), for pressure-native data, converted to
        depth at ``latitude``; pass ``depth`` or this, not both. Default is
        None.
    latitude : float, optional
        Latitude, degrees, of the pressure-to-depth conversion. Default is
        None: 45°.

    Returns
    -------
    float or ndarray
        Sound speed, m/s, in the shape of the coordinate given; a float when
        every input is a single value.

    Raises
    ------
    ConfigurationError
        ``depth.above_surface``; for the water, ``value.not_a_number``,
        ``value.not_finite``, ``water_property.ragged``,
        ``water_property.wrong_shape``, ``water_property.needs_depth`` (pairs
        without a depth to put them on), ``water_profile.wrong_shape``,
        ``water_profile.negative_depth``. Without a code: both ``depth`` and
        ``pressure_dbar``.

    Warns
    -----
    ValidityWarning
        Water outside the fit: temperature outside -2 to 30 °C, salinity
        outside 25 to 40 PSU, depth outside 0 to 8000 m.
    FallbackWarning
        ``latitude`` given with no ``pressure_dbar``: it is not used.

    See Also
    --------
    sound_speed_teos10 : The package's default equation.
    sound_speed_at_depth : Any of the four equations on a cast held in depth.
    uacpy.SoundSpeedProfile.from_temperature_salinity : A profile from T and S.

    Examples
    --------
    >>> from uacpy.acoustics import sound_speed_mackenzie
    >>> round(sound_speed_mackenzie(), 1)
    1489.8
    >>> round(sound_speed_mackenzie(temperature=25.0, depth=20.0), 1)
    1534.6
    """
    who = 'sound_speed_mackenzie'
    if depth is not None and pressure_dbar is not None:
        raise ConfigurationError(
            f"{who}: pass depth= (m) or pressure_dbar= (dbar), not both.")
    refuse_depth_above_the_surface(depth, f"{who}: depth=")
    if latitude is not None and pressure_dbar is None:
        _warnings.warn(
            f"{who}: latitude={latitude!r} is not used: it converts "
            f"pressure_dbar= to depth, and no pressure_dbar= was given.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    at, at_name = ((depth, 'depth') if pressure_dbar is None
                   else (pressure_dbar, 'pressure_dbar'))
    temperature = _sequence_as_array(water_property(
        temperature, at, name='temperature', who=who, at_name=at_name))
    salinity = _sequence_as_array(water_property(
        salinity, at, name='salinity', who=who, at_name=at_name))
    if pressure_dbar is not None:
        depth = pressure_dbar_to_depth(
            pressure_dbar,
            REFERENCE_LATITUDE if latitude is None else float(latitude))
    depth = _sequence_as_array(REFERENCE_DEPTH if depth is None else depth)
    if np.any(np.asarray(temperature) < -2) or np.any(np.asarray(temperature) > 30):
        _warnings.warn(
            f"Mackenzie sound speed: temperature outside validated range "
            f"[-2, 30] °C ({_KELVIN_HINT}); treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    if np.any(np.asarray(salinity) < 25) or np.any(np.asarray(salinity) > 40):
        _warnings.warn(
            f"Mackenzie sound speed: salinity outside validated range "
            f"[25, 40] PSU ({_given_span(salinity)}); treating as "
            f"extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    if np.any(np.asarray(depth) < 0) or np.any(np.asarray(depth) > 8000):
        _warnings.warn(
            "Mackenzie sound speed: depth outside validated range "
            "[0, 8000] m; treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    # Mackenzie's nine terms, each coefficient on its monomial in T (°C),
    # S - 35 (PSU) and D (m) (MacLennan & Simmonds, Fisheries Acoustics,
    # eq. A2.10).
    T = np.asarray(temperature, dtype=float)
    dS = np.asarray(salinity, dtype=float) - 35.0
    D = np.asarray(depth, dtype=float)
    terms = ((1448.96, 1.0), (4.591, T), (-5.304e-2, T**2),
             (2.374e-4, T**3), (1.340, dS), (1.630e-2, D),
             (1.675e-7, D**2), (-1.025e-2, T * dS),
             (-7.139e-13, T * D**3))
    c = sum(coefficient * monomial for coefficient, monomial in terms)
    return float(c) if np.ndim(c) == 0 else c


def _water_at_pressure(temperature, salinity, depth, pressure_dbar,
                       latitude, who):
    """``(T, S, P, given)``: ``T, S, P`` as float arrays for an equation
    stated in pressure (dbar), evaluated at ``depth`` (m, positive down,
    converted by :func:`depth_to_pressure_dbar` at ``latitude``, default
    ``REFERENCE_LATITUDE``) or at ``pressure_dbar``; neither is the
    surface. ``given`` names that coordinate for the pressure-range
    warning. ``temperature`` and ``salinity`` follow the water-property
    rule (:func:`~uacpy.core._validate.water_property`) on the coordinate
    given: an array of values has its shape, and ``(depth, value)`` pairs
    need ``depth``."""
    if depth is not None and pressure_dbar is not None:
        raise ConfigurationError(
            f"{who}: pass depth= (m) or pressure_dbar= (dbar), not both.")
    refuse_depth_above_the_surface(depth, f"{who}: depth=")
    if latitude is not None and depth is None:
        # An input the call does not use: announced, not refused (it
        # contradicts nothing), as sound_speed_at_depth does for Mackenzie.
        _warnings.warn(
            f"{who}: latitude={latitude!r} is not used: it converts "
            f"depth= to pressure, and no depth= was given.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    at, at_name = ((pressure_dbar, 'pressure_dbar')
                   if depth is None and pressure_dbar is not None
                   else (depth, 'depth'))
    t = water_property(temperature, at, name='temperature', who=who,
                       at_name=at_name)
    s = water_property(salinity, at, name='salinity', who=who,
                       at_name=at_name)
    if depth is not None:
        lat = (REFERENCE_LATITUDE if latitude is None
               else float(latitude))
        p = depth_to_pressure_dbar(depth, lat)
        given = f"the pressure of depth= at {lat:g}° latitude"
    else:
        p = 0.0 if pressure_dbar is None else pressure_dbar
        given = "pressure_dbar= is in DECIBARS"
    return (np.asarray(t, dtype=float), np.asarray(s, dtype=float),
            np.asarray(p, dtype=float), given)


#: Saunders' (1990) scaling of an ITS-90 temperature onto the IPTS-68 scale
#: the EOS-80 polynomials (UNESCO sound speed, density, UNESCO 44's ATG and
#: THETA) and Del Grosso's are stated on: ``t68 = 1.00024·t90`` (TEOS-10
#: Manual §2.1).
_IPTS68_PER_ITS90 = 1.00024


# Chen & Millero and Del Grosso both state the cold end of their fit at 0 °C,
# but seawater is liquid below that: the standard ocean freezes at -1.919 °C
# at the surface, lower with pressure (-0.7483 mK/dbar; TEOS-10 Manual §3.33),
# and polar water lives between. The -3 °C the warnings start at is uacpy
# guidance: both extrapolations are smooth and monotone across the gap (at
# S = 34.7, surface: UNESCO 1434.45 m/s and Del Grosso 1434.51 m/s at -3 °C,
# agreeing to 0.05 m/s, which is Del Grosso's own standard deviation), and
# starting there rather than at the fit boundary keeps the warning off every
# polar profile.
_COLDEST_SEAWATER_C = -3.0


def sound_speed_unesco(temperature=REFERENCE_TEMPERATURE,
                       salinity=REFERENCE_SALINITY, *, depth=None,
                       pressure_dbar=None, latitude=None):
    """Return the sound speed of seawater from the UNESCO (1983) equation.

    Chen & Millero (1977), the EOS-80 standard algorithm that TEOS-10
    (:func:`sound_speed_teos10`) superseded; stated in pressure.

    Parameters
    ----------
    temperature : float or array_like, optional
        In-situ temperature, °C (ITS-90): a number, an array of the
        coordinate's shape, or ``(depth, value)`` pairs of shape ``(M, 2)``.
        Default is 10.0.
    salinity : float or array_like, optional
        Practical salinity, PSU, given as ``temperature`` is. Default is 35.0.
    depth : float or array_like, optional
        Depth, m, positive down, converted to pressure at ``latitude``.
        Default is None: the surface, unless ``pressure_dbar`` is given.
    pressure_dbar : float or array_like, optional
        Sea pressure, dbar (not bar), for pressure-native data; pass ``depth``
        or this, not both. Default is None.
    latitude : float, optional
        Latitude, degrees, of the depth-to-pressure conversion. Default is
        None: 45°.

    Returns
    -------
    float or ndarray
        Sound speed, m/s, in the shape of the coordinate given; a float when
        every input is a single value. NaN for a negative salinity.

    Raises
    ------
    ConfigurationError
        ``depth.above_surface``; for the water, ``value.not_a_number``,
        ``value.not_finite``, ``water_property.ragged``,
        ``water_property.wrong_shape``, ``water_property.needs_depth`` (pairs
        without a depth to put them on), ``water_profile.wrong_shape``,
        ``water_profile.negative_depth``. Without a code: both ``depth`` and
        ``pressure_dbar``.

    Warns
    -----
    ValidityWarning
        Water outside the fit: temperature outside -3 to 40 °C (the fit
        starts at 0 °C; uacpy warns from -3), salinity above 40 PSU or
        below 0 (the result is NaN), pressure outside 0 to 10000 dbar.
    FallbackWarning
        ``latitude`` given with no ``depth``: it is not used.

    See Also
    --------
    sound_speed_teos10 : The equation that superseded it.
    sound_speed_at_depth : Any of the four equations on a cast held in depth.
    uacpy.SoundSpeedProfile.from_temperature_salinity : A profile from T and S.

    Notes
    -----
    The Chen-Millero polynomial carries pressure-dependent biases, over-predicting
    at depth.

    Examples
    --------
    >>> from uacpy.acoustics import sound_speed_unesco
    >>> round(sound_speed_unesco(10.0, 35.0, depth=1000.0), 2)
    1506.52
    """
    t, s, p, given = _water_at_pressure(temperature, salinity, depth,
                                        pressure_dbar, latitude,
                                        'sound_speed_unesco')
    p = p / 10.0                                       # dbar -> bar
    t68 = t * _IPTS68_PER_ITS90                        # ITS-90 -> IPTS-68
    if np.any(t < _COLDEST_SEAWATER_C) or np.any(t > 40):
        _warnings.warn(
            f"UNESCO sound speed: temperature outside validated range "
            f"[{_COLDEST_SEAWATER_C:g}, 40] °C ({_KELVIN_HINT}); treating "
            f"as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    # Split at zero because the two sides are not the same kind of miss: the
    # S^1.5 term of Eqn 36 has no real value for S < 0, so that side returns
    # NaN rather than an extrapolated number, and saying "extrapolation" there
    # would describe a result the function never produces.
    if np.any(s < 0):
        _warnings.warn(
            "UNESCO sound speed: salinity below the validated range "
            "[0, 40] PSU is undefined, not extrapolated — the S^1.5 term has "
            "no real value there, so the result is NaN.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    elif np.any(s > 40):
        _warnings.warn(
            f"UNESCO sound speed: salinity outside validated range "
            f"[0, 40] PSU ({_given_span(s)}); treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    # Bounds are tested on the converted bar so they read as the equation
    # states them; the argument itself is decibars, ten times the number.
    if np.any(p < 0) or np.any(p > 1000):
        _warnings.warn(
            f"UNESCO sound speed: pressure outside validated range "
            f"[0, 1000] bar = [0, 10000] dbar ({given}); treating as "
            f"extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    # Eqn 34: pure-water term Cw(T, P)
    c00, c01, c02, c03, c04, c05 = (1402.388, 5.03711, -5.80852e-2,
                                    3.3420e-4, -1.47800e-6, 3.1464e-9)
    c10, c11, c12, c13, c14 = (0.153563, 6.8982e-4, -8.1788e-6,
                               1.3621e-7, -6.1185e-10)
    c20, c21, c22, c23, c24 = (3.1260e-5, -1.7107e-6, 2.5974e-8,
                               -2.5335e-10, 1.0405e-12)
    c30, c31, c32 = (-9.7729e-9, 3.8504e-10, -2.3643e-12)
    cw = ((((c32 * t68 + c31) * t68 + c30) * p
           + ((((c24 * t68 + c23) * t68 + c22) * t68 + c21) * t68 + c20)) * p
          + ((((c14 * t68 + c13) * t68 + c12) * t68 + c11) * t68 + c10)) * p \
        + ((((c05 * t68 + c04) * t68 + c03) * t68 + c02) * t68 + c01) * t68 + c00

    # Eqn 35: A(T, P)
    a00, a01, a02, a03, a04 = (1.389, -1.262e-2, 7.164e-5, 2.006e-6, -3.21e-8)
    a10, a11, a12, a13, a14 = (9.4742e-5, -1.2580e-5, -6.4885e-8,
                               1.0507e-8, -2.0122e-10)
    a20, a21, a22, a23 = (-3.9064e-7, 9.1041e-9, -1.6002e-10, 7.988e-12)
    a30, a31, a32 = (1.100e-10, 6.649e-12, -3.389e-13)
    a = ((((a32 * t68 + a31) * t68 + a30) * p
          + (((a23 * t68 + a22) * t68 + a21) * t68 + a20)) * p
         + ((((a14 * t68 + a13) * t68 + a12) * t68 + a11) * t68 + a10)) * p \
        + (((a04 * t68 + a03) * t68 + a02) * t68 + a01) * t68 + a00

    # Eqn 36/37: B(T, P), D(P)
    b = -1.922e-2 - 4.42e-5 * t68 + (7.3637e-5 + 1.7945e-7 * t68) * p
    d = 1.727e-3 - 7.9836e-6 * p

    # The S < 0 branch above already says the result is NaN; numpy's own
    # "invalid value encountered in power" would only repeat it less clearly.
    with np.errstate(invalid='ignore'):
        c = cw + a * s + b * s ** 1.5 + d * s ** 2
    return float(c) if np.ndim(c) == 0 else c


def sound_speed_delgrosso(temperature=REFERENCE_TEMPERATURE,
                          salinity=REFERENCE_SALINITY, *, depth=None,
                          pressure_dbar=None, latitude=None):
    """Return the sound speed of seawater from Del Grosso's (1974) NRL II equation.

    Stated in pressure (kg/cm², converted from dbar), and fitted to open-ocean
    water only: 29 to 43 ppt.

    Parameters
    ----------
    temperature : float or array_like, optional
        In-situ temperature, °C (ITS-90): a number, an array of the
        coordinate's shape, or ``(depth, value)`` pairs of shape ``(M, 2)``.
        Default is 10.0.
    salinity : float or array_like, optional
        Practical salinity, PSU, given as ``temperature`` is. Default is 35.0.
    depth : float or array_like, optional
        Depth, m, positive down, converted to pressure at ``latitude``.
        Default is None: the surface, unless ``pressure_dbar`` is given.
    pressure_dbar : float or array_like, optional
        Sea pressure, dbar (not bar), for pressure-native data; pass ``depth``
        or this, not both. Default is None.
    latitude : float, optional
        Latitude, degrees, of the depth-to-pressure conversion. Default is
        None: 45°.

    Returns
    -------
    float or ndarray
        Sound speed, m/s, in the shape of the coordinate given; a float when
        every input is a single value.

    Raises
    ------
    ConfigurationError
        ``depth.above_surface``; for the water, ``value.not_a_number``,
        ``value.not_finite``, ``water_property.ragged``,
        ``water_property.wrong_shape``, ``water_property.needs_depth`` (pairs
        without a depth to put them on), ``water_profile.wrong_shape``,
        ``water_profile.negative_depth``. Without a code: both ``depth`` and
        ``pressure_dbar``.

    Warns
    -----
    ValidityWarning
        Water outside the fit: temperature outside -3 to 35 °C (the fit
        starts at 0 °C; uacpy warns from -3), salinity outside 29 to
        43 ppt, pressure outside 0 to 9807 dbar.
    FallbackWarning
        ``latitude`` given with no ``depth``: it is not used.

    See Also
    --------
    sound_speed_unesco : The equation for brackish water, fitted down to S = 0.
    sound_speed_at_depth : Any of the four equations on a cast held in depth.
    uacpy.SoundSpeedProfile.from_temperature_salinity : A profile from T and S.

    Examples
    --------
    >>> from uacpy.acoustics import sound_speed_delgrosso
    >>> round(sound_speed_delgrosso(10.0, 35.0, depth=1000.0), 2)
    1506.31
    """
    t, s, p, given = _water_at_pressure(temperature, salinity, depth,
                                        pressure_dbar, latitude,
                                        'sound_speed_delgrosso')
    p = p / _DBAR_PER_KGF_CM2                           # dbar -> kg/cm²
    t68 = t * _IPTS68_PER_ITS90                         # ITS-90 -> IPTS-68
    if np.any(t < _COLDEST_SEAWATER_C) or np.any(t > 35):
        _warnings.warn(
            f"Del Grosso sound speed: temperature outside validated range "
            f"[{_COLDEST_SEAWATER_C:g}, 35] °C ({_KELVIN_HINT}); treating "
            f"as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    if np.any(s < 29) or np.any(s > 43):
        _warnings.warn(
            f"Del Grosso sound speed: salinity outside validated range "
            f"[29, 43] ppt ({_given_span(s)}); treating as extrapolation. "
            "This equation was fitted "
            "to open-ocean salinities only — for fresher water use "
            "sound_speed_unesco, which is validated to S = 0.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    # Bounds are tested on the converted kg/cm² so they read as the paper
    # states them; the argument itself is decibars, 9.80665 times the number.
    if np.any(p < 0) or np.any(p > 1000):
        _warnings.warn(
            "Del Grosso sound speed: pressure outside validated range "
            f"[0, 1000] kg/cm² = [0, 9807] dbar ({given}); "
            "treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    t = t68
    c000 = 1402.392
    dct = (0.501109398873e1 * t - 0.550946843172e-1 * t ** 2
           + 0.221535969240e-3 * t ** 3)
    dcs = 0.132952290781e1 * s + 0.128955756844e-3 * s ** 2
    dcp = (0.156059257041e0 * p + 0.244998688441e-4 * p ** 2
           - 0.883392332513e-8 * p ** 3)
    dcstp = (-0.127562783426e-1 * t * s
             + 0.635191613389e-2 * t * p
             + 0.265484716608e-7 * t ** 2 * p ** 2
             - 0.159349479045e-5 * t * p ** 2
             + 0.522116437235e-9 * t * p ** 3
             - 0.438031096213e-6 * t ** 3 * p
             - 0.161674495909e-8 * s ** 2 * p ** 2
             + 0.968403156410e-4 * t ** 2 * s
             + 0.485639620015e-5 * t * s ** 2 * p
             - 0.340597039004e-3 * s * t * p)
    c = c000 + dct + dcs + dcp + dcstp
    return float(c) if np.ndim(c) == 0 else c


# TEOS-10 Gibbs function of seawater, g(S_A, t, p) = g_W(t, p) + g_S(S_A, t, p),
# as a polynomial in the reduced variables x = sqrt(S_A / S_u), y = t / t_u,
# z = p / p_u with S_u = 40 × 35.16504/35 g/kg, t_u = 40 °C, p_u = 1e8 Pa
# (TEOS-10 manual, IOC Manuals and Guides 56, Table D.4). Pure-water
# coefficients g_jk from appendix G (IAPWS-09, 41 terms); saline coefficients
# g_ijk from appendix H (IAPWS-08, 64 terms), where i = 1 multiplies x²·ln x
# and i ≥ 2 multiplies x^i. Both tables are transcribed from the manual and
# pinned against the GSW toolbox in test_acoustics_check_values.py.
_TEOS10_SU_G_PER_KG = 40.0 * 35.16504 / 35.0


_TEOS10_TU_C = 40.0


_TEOS10_PU_PA = 1.0e8


_TEOS10_PSS78_TO_G_PER_KG = 35.16504 / 35.0    # Practical → Reference Salinity


_TEOS10_GW = (                                   # (j, k, g_jk)
    (0, 0, 0.101342743139674e3), (0, 1, 0.100015695367145e6),
    (0, 2, -0.254457654203630e4), (0, 3, 0.284517778446287e3),
    (0, 4, -0.333146754253611e2), (0, 5, 0.420263108803084e1),
    (0, 6, -0.546428511471039),
    (1, 0, 0.590578347909402e1), (1, 1, -0.270983805184062e3),
    (1, 2, 0.776153611613101e3), (1, 3, -0.196512550881220e3),
    (1, 4, 0.289796526294175e2), (1, 5, -0.213290083518327e1),
    (2, 0, -0.123577859330390e5), (2, 1, 0.145503645404680e4),
    (2, 2, -0.756558385769359e3), (2, 3, 0.273479662323528e3),
    (2, 4, -0.555604063817218e2), (2, 5, 0.434420671917197e1),
    (3, 0, 0.736741204151612e3), (3, 1, -0.672507783145070e3),
    (3, 2, 0.499360390819152e3), (3, 3, -0.239545330654412e3),
    (3, 4, 0.488012518593872e2), (3, 5, -0.166307106208905e1),
    (4, 0, -0.148185936433658e3), (4, 1, 0.397968445406972e3),
    (4, 2, -0.301815380621876e3), (4, 3, 0.152196371733841e3),
    (4, 4, -0.263748377232802e2),
    (5, 0, 0.580259125842571e2), (5, 1, -0.194618310617595e3),
    (5, 2, 0.120520654902025e3), (5, 3, -0.552723052340152e2),
    (5, 4, 0.648190668077221e1),
    (6, 0, -0.189843846514172e2), (6, 1, 0.635113936641785e2),
    (6, 2, -0.222897317140459e2), (6, 3, 0.817060541818112e1),
    (7, 0, 0.305081646487967e1), (7, 1, -0.963108119393062e1),
)


_TEOS10_GS = (                                   # (i, j, k, g_ijk)
    (1, 0, 0, 5812.81456626732), (1, 1, 0, 851.226734946706),
    (2, 0, 0, 1416.27648484197), (3, 0, 0, -2432.14662381794),
    (4, 0, 0, 2025.80115603697), (5, 0, 0, -1091.66841042967),
    (6, 0, 0, 374.601237877840), (7, 0, 0, -48.5891069025409),
    (2, 1, 0, 168.072408311545), (3, 1, 0, -493.407510141682),
    (4, 1, 0, 543.835333000098), (5, 1, 0, -196.028306689776),
    (6, 1, 0, 36.7571622995805), (2, 2, 0, 880.031352997204),
    (3, 2, 0, -43.0664675978042), (4, 2, 0, -68.5572509204491),
    (2, 3, 0, -225.267649263401), (3, 3, 0, -10.0227370861875),
    (4, 3, 0, 49.3667694856254), (2, 4, 0, 91.4260447751259),
    (3, 4, 0, 0.875600661808945), (4, 4, 0, -17.1397577419788),
    (2, 5, 0, -21.6603240875311), (4, 5, 0, 2.49697009569508),
    (2, 6, 0, 2.13016970847183),
    (2, 0, 1, -3310.49154044839), (3, 0, 1, 199.459603073901),
    (4, 0, 1, -54.7919133532887), (5, 0, 1, 36.0284195611086),
    (2, 1, 1, 729.116529735046), (3, 1, 1, -175.292041186547),
    (4, 1, 1, -22.6683558512829), (2, 2, 1, -860.764303783977),
    (3, 2, 1, 383.058066002476), (2, 3, 1, 694.244814133268),
    (3, 3, 1, -460.319931801257), (2, 4, 1, -297.728741987187),
    (3, 4, 1, 234.565187611355),
    (2, 0, 2, 384.794152978599), (3, 0, 2, -52.2940909281335),
    (4, 0, 2, -4.08193978912261), (2, 1, 2, -343.956902961561),
    (3, 1, 2, 83.1923927801819), (2, 2, 2, 337.409530269367),
    (3, 2, 2, -54.1917262517112), (2, 3, 2, -204.889641964903),
    (2, 4, 2, 74.7261411387560),
    (2, 0, 3, -96.5324320107458), (3, 0, 3, 68.0444942726459),
    (4, 0, 3, -30.1755111971161), (2, 1, 3, 124.687671116248),
    (3, 1, 3, -29.4830643494290), (2, 2, 3, -178.314556207638),
    (3, 2, 3, 25.6398487389914), (2, 3, 3, 113.561697840594),
    (2, 4, 3, -36.4872919001588),
    (2, 0, 4, 15.8408172766824), (3, 0, 4, -3.41251932441282),
    (2, 1, 4, -31.6569643860730), (2, 2, 4, 44.2040358308000),
    (2, 3, 4, -11.1282734326413),
    (2, 0, 5, -2.62480156590992), (2, 1, 5, 7.04658803315449),
    (2, 2, 5, -7.92001547211682),
)


def _teos10_gibbs_derivative(n_t, n_p, x, y, z):
    """``∂^(n_t+n_p) g / ∂t^n_t ∂p^n_p`` of the TEOS-10 Gibbs function, in
    SI units (J/kg per K^n_t per Pa^n_p), at reduced ``(x, y, z)``.

    Only temperature and pressure derivatives are needed for sound speed, so
    the salinity factor ``X_i(x)`` (``1`` for the pure-water table, ``x²·ln x``
    for ``i = 1``, ``x^i`` for ``i ≥ 2``) is never differentiated. Terms
    whose power is below the derivative order vanish and are skipped rather
    than evaluated as ``0 × y^(negative)``, which would be ``nan`` at ``y = 0``.
    """
    def falling(power, order):
        out = 1.0
        for r in range(order):
            out *= power - r
        return out

    # x²·ln x → 0 as x → 0⁺: the limit, not 0 × (−inf).
    with np.errstate(divide='ignore', invalid='ignore'):
        x2lnx = np.where(x > 0, x * x * np.log(np.where(x > 0, x, 1.0)), 0.0)

    total = np.zeros(np.broadcast(x, y, z).shape, dtype=float)
    for j, k, g in _TEOS10_GW:
        if j < n_t or k < n_p:
            continue
        total = total + (g * falling(j, n_t) * falling(k, n_p)
                         * y ** (j - n_t) * z ** (k - n_p))
    for i, j, k, g in _TEOS10_GS:
        if j < n_t or k < n_p:
            continue
        xi = x2lnx if i == 1 else x ** i
        total = total + (g * falling(j, n_t) * falling(k, n_p)
                         * xi * y ** (j - n_t) * z ** (k - n_p))
    return total / (_TEOS10_TU_C ** n_t * _TEOS10_PU_PA ** n_p)


def sound_speed_teos10(temperature=REFERENCE_TEMPERATURE,
                       salinity=REFERENCE_SALINITY, *, depth=None,
                       pressure_dbar=None, latitude=None):
    """Return the sound speed of seawater from TEOS-10, the package default.

    The ``sound_speed_t_exact`` of the GSW toolbox in numpy: the full Gibbs
    function of seawater, Practical Salinity taken to Reference Salinity.

    Parameters
    ----------
    temperature : float or array_like, optional
        In-situ temperature, °C (ITS-90): a number, an array of the
        coordinate's shape, or ``(depth, value)`` pairs of shape ``(M, 2)``.
        Default is 10.0.
    salinity : float or array_like, optional
        Practical salinity, PSU, given as ``temperature`` is. Default is 35.0.
    depth : float or array_like, optional
        Depth, m, positive down, converted to pressure at ``latitude``.
        Default is None: the surface, unless ``pressure_dbar`` is given.
    pressure_dbar : float or array_like, optional
        Sea pressure, dbar (not bar), for pressure-native data; pass ``depth``
        or this, not both. Default is None.
    latitude : float, optional
        Latitude, degrees, of the depth-to-pressure conversion. Default is
        None: 45°.

    Returns
    -------
    float or ndarray
        Sound speed, m/s, in the shape of the coordinate given; a float when
        every input is a single value. NaN for a negative salinity.

    Raises
    ------
    ConfigurationError
        ``depth.above_surface``; for the water, ``value.not_a_number``,
        ``value.not_finite``, ``water_property.ragged``,
        ``water_property.wrong_shape``, ``water_property.needs_depth`` (pairs
        without a depth to put them on), ``water_profile.wrong_shape``,
        ``water_profile.negative_depth``. Without a code: both ``depth`` and
        ``pressure_dbar``.

    Warns
    -----
    ValidityWarning
        Water outside the fit: temperature outside -6 to 40 °C, salinity
        above 41.80 PSU or below 0 (the result is NaN), pressure outside 0 to
        10000 dbar.
    FallbackWarning
        ``latitude`` given with no ``depth``: it is not used.

    See Also
    --------
    sound_speed_unesco : The EOS-80 equation it superseded.
    sound_speed_at_depth : Any of the four equations on a cast held in depth.
    uacpy.SoundSpeedProfile.from_temperature_salinity : A profile from T and S.

    Examples
    --------
    >>> from uacpy.acoustics import sound_speed_teos10
    >>> round(sound_speed_teos10(10.0, 35.0, depth=1000.0), 2)
    1506.31
    """
    t, s, p, given = _water_at_pressure(temperature, salinity, depth,
                                        pressure_dbar, latitude,
                                        'sound_speed_teos10')
    s_max = 42.0 / _TEOS10_PSS78_TO_G_PER_KG          # 42 g/kg on the PSS-78 scale
    if np.any(t < -6.0) or np.any(t > 40.0):
        _warnings.warn(
            f"TEOS-10 sound speed: temperature outside validated range "
            f"[-6, 40] °C ({_KELVIN_HINT}); treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    if np.any(s < 0):
        _warnings.warn(
            "TEOS-10 sound speed: salinity below 0 is undefined, not "
            "extrapolated — x = sqrt(S_A/S_u) has no real value there, so "
            "the result is NaN.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    elif np.any(s > s_max):
        _warnings.warn(
            f"TEOS-10 sound speed: salinity outside validated range "
            f"[0, {s_max:.2f}] PSU (S_A = 42 g/kg; {_given_span(s)}); "
            f"treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    if np.any(p < 0) or np.any(p > 10000.0):
        _warnings.warn(
            f"TEOS-10 sound speed: pressure outside validated range "
            f"[0, 10000] dbar ({given}); treating as extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    with np.errstate(invalid='ignore'):
        x = np.sqrt(s * _TEOS10_PSS78_TO_G_PER_KG / _TEOS10_SU_G_PER_KG)
    y = t / _TEOS10_TU_C
    z = p * 1.0e4 / _TEOS10_PU_PA                     # dbar → Pa → reduced
    g_p = _teos10_gibbs_derivative(0, 1, x, y, z)
    g_tt = _teos10_gibbs_derivative(2, 0, x, y, z)
    g_tp = _teos10_gibbs_derivative(1, 1, x, y, z)
    g_pp = _teos10_gibbs_derivative(0, 2, x, y, z)
    with np.errstate(invalid='ignore'):
        c = g_p * np.sqrt(g_tt / (g_tp * g_tp - g_tt * g_pp))
    return float(c) if np.ndim(c) == 0 else c


def depth_to_pressure_dbar(depth, latitude) -> np.ndarray:
    """Return the sea pressure (dbar) at a depth, in Leroy & Parthiot's standard ocean.

    The regional corrective term of the paper is not applied.

    Parameters
    ----------
    depth : float or array_like
        Depth, m, positive down.
    latitude : float
        Latitude, degrees.

    Returns
    -------
    numpy.ndarray
        Pressure, dbar, the shape of ``depth``.

    See Also
    --------
    pressure_dbar_to_depth : The inverse.

    Examples
    --------
    >>> from uacpy.acoustics import depth_to_pressure_dbar
    >>> round(float(depth_to_pressure_dbar(1000.0, 45.0)), 1)
    1010.6
    """
    z = np.asarray(depth, dtype=float)
    phi = np.radians(latitude)
    g_phi = 9.7803 * (1 + 5.3e-3 * np.sin(phi) ** 2)
    h45 = (1.00818e-2 * z + 2.465e-8 * z ** 2
           - 1.25e-13 * z ** 3 + 2.8e-19 * z ** 4)          # MPa
    k = (g_phi - 2e-5 * z) / (9.80612 - 2e-5 * z)
    return h45 * k * 100.0                                   # MPa → dbar


def pressure_dbar_to_depth(pressure_dbar, latitude) -> np.ndarray:
    """Return the depth (m) of a sea pressure, inverting :func:`depth_to_pressure_dbar`.

    For pressure-indexed data such as Argo casts.

    Parameters
    ----------
    pressure_dbar : float or array_like
        Sea pressure, dbar.
    latitude : float
        Latitude, degrees.

    Returns
    -------
    numpy.ndarray
        Depth, m, positive down, the shape of ``pressure_dbar``.

    See Also
    --------
    depth_to_pressure_dbar : The forward conversion.

    Examples
    --------
    >>> from uacpy.acoustics import pressure_dbar_to_depth
    >>> round(float(pressure_dbar_to_depth(1010.6, 45.0)), 1)
    1000.0
    """
    p = np.asarray(pressure_dbar, dtype=float)
    z = p * 0.9905                                   # ~1 m per dbar initial guess
    for _ in range(5):
        f = depth_to_pressure_dbar(z, latitude) - p
        df = (depth_to_pressure_dbar(z + 1.0, latitude)
              - depth_to_pressure_dbar(z - 1.0, latitude)) / 2.0
        z = z - f / df
    return z


def _adiabatic_gradient(salinity, temp, pres):
    """Adiabatic temperature gradient (°C/dbar), Bryden (1973).

    The polynomial as published in UNESCO Technical Papers in Marine Science
    44 (1983), Fofonoff & Millard, routine ``ATG``. Salinity is practical
    salinity (PSS-78), ``temp`` in-situ °C, ``pres`` in decibars. The paper's
    check value ``ATG(S=40, T=40, P=10000) = 3.255976e-4 °C/dbar`` is pinned
    in the tests.
    """
    ds = np.asarray(salinity, dtype=float) - 35.0
    t = np.asarray(temp, dtype=float)
    p = np.asarray(pres, dtype=float)
    return ((((-2.1687e-16 * t + 1.8676e-14) * t - 4.6206e-13) * p
             + ((2.7759e-12 * t - 1.1351e-10) * ds
                + ((-5.4481e-14 * t + 8.733e-12) * t - 6.7795e-10) * t
                + 1.8741e-8)) * p
            + (-4.2393e-8 * t + 1.8932e-6) * ds
            + ((6.6228e-10 * t - 6.836e-8) * t + 8.5258e-6) * t + 3.5803e-5)


def _shift_adiabatically(salinity, temp, pres_from, pres_to):
    """Move a water parcel adiabatically from ``pres_from`` to ``pres_to``.

    Fourth-order Runge-Kutta integration of :func:`_adiabatic_gradient` over
    the pressure interval, in the coefficient form of UNESCO 44's ``THETA``
    (Fofonoff 1977). One RK4 step spans the whole interval, which is what the
    reference routine does and what its check value
    ``THETA(S=40, T=40, P=10000, Pr=0) = 36.89073 °C`` certifies; the gradient
    is a slowly varying polynomial, so the round trip closes to better than
    2e-4 °C over the full oceanic range (both pinned in the tests).
    """
    p = np.asarray(pres_from, dtype=float)
    t = np.asarray(temp, dtype=float)
    h = np.asarray(pres_to, dtype=float) - p
    xk = h * _adiabatic_gradient(salinity, t, p)
    t = t + 0.5 * xk
    q = xk
    p = p + 0.5 * h
    xk = h * _adiabatic_gradient(salinity, t, p)
    t = t + 0.29289322 * (xk - q)
    q = 0.58578644 * xk + 0.121320344 * q
    xk = h * _adiabatic_gradient(salinity, t, p)
    t = t + 1.707106781 * (xk - q)
    q = 3.414213562 * xk - 4.121320344 * q
    p = p + 0.5 * h
    xk = h * _adiabatic_gradient(salinity, t, p)
    return t + (xk - 2.0 * q) / 6.0


def insitu_from_potential(*, salinity, potential_temperature,
                          pressure_dbar) -> np.ndarray:
    """Return the in-situ temperature (°C) of water given its potential temperature.

    Ocean models report potential temperature (``thetao``); the sound-speed
    equations take in-situ temperature. Keyword-only, ITS-90 in and out.

    Parameters
    ----------
    salinity : float or array_like
        Practical salinity, PSU: a number or an array of ``pressure_dbar``'s
        shape.
    potential_temperature : float or array_like
        Potential temperature referenced to 0 dbar, °C, given as ``salinity``
        is.
    pressure_dbar : float or array_like
        In-situ sea pressure, dbar.

    Returns
    -------
    numpy.ndarray
        In-situ temperature, °C, the shape of ``pressure_dbar``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``water_property.ragged``,
        ``water_property.wrong_shape``, ``water_property.needs_depth``
        (``(depth, value)`` pairs, which need a depth).

    See Also
    --------
    depth_to_pressure_dbar : The pressure of a depth.
    sound_speed_teos10 : An equation that takes the in-situ temperature.

    Examples
    --------
    >>> from uacpy.acoustics import insitu_from_potential
    >>> t = insitu_from_potential(salinity=34.7, potential_temperature=1.5,
    ...                           pressure_dbar=5000.0)
    >>> round(float(t), 2)
    1.95
    """
    # The water-property rule on the pressure coordinate: a scalar, or one
    # value per pressure; any other shape, pairs on depths included, is
    # refused rather than broadcast against pressure_dbar.
    who = 'insitu_from_potential'
    potential_temperature = water_property(
        potential_temperature, pressure_dbar, name='potential_temperature',
        who=who, at_name='pressure_dbar')
    salinity = water_property(salinity, pressure_dbar, name='salinity',
                              who=who, at_name='pressure_dbar')
    # UNESCO 44's ATG and THETA are IPTS-68 polynomials, as UNESCO's sound
    # speed is: the ITS-90 potential temperature goes in on that scale, the
    # result comes back.
    theta68 = np.asarray(potential_temperature, dtype=float) * _IPTS68_PER_ITS90
    insitu68 = _shift_adiabatically(salinity, theta68, 0.0, pressure_dbar)
    return np.asarray(insitu68, dtype=float) / _IPTS68_PER_ITS90


#: The reference latitude the depth<->pressure standard ocean is stated at.
#: Leroy & Parthiot write h(Z, phi) = h(Z, 45) * k(Z, phi), so 45 deg is the
#: equation's own base case rather than an invented value: using it where the
#: caller's latitude is unknown costs at most half the 0.53 % equator-to-pole
#: spread of pressure (0.27 %), which is 0.24 m/s of sound speed at 5000 m and
#: 0.04 at 1000 m -- under the difference between the formulas themselves.
REFERENCE_LATITUDE = 45.0


#: The formula every public ``formula=`` keyword defaults to. Named once so
#: every signature carries the same default rather than its own literal.
DEFAULT_SOUND_SPEED_FORMULA = 'teos10'

def _on_pressure(equation):
    """``equation`` on the positional ``(T, S, p_dbar)`` signature of
    :data:`SOUND_SPEED_FORMULAS`: its ``pressure_dbar=`` keyword."""
    def at_pressure(temperature, salinity, pressure_dbar):
        return equation(temperature, salinity, pressure_dbar=pressure_dbar)
    at_pressure.__name__ = f"{equation.__name__}_at_pressure"
    at_pressure.__doc__ = (f":func:`{equation.__name__}` at a pressure "
                           f"(dbar) given positionally.")
    return at_pressure


#: The three equations stated in pressure, by ``formula`` name.
_PRESSURE_EQUATIONS = {
    'unesco': sound_speed_unesco,
    'delgrosso': sound_speed_delgrosso,
    'teos10': sound_speed_teos10,
}

#: ``formula`` name -> ``(T °C, S PSU, p dbar) -> c m/s``, for pressure-native
#: columns. It lives here, with the four equations it indexes, and every
#: consumer imports it: the fetchers and ``extend_ssp_below_data`` (which
#: continues a column under the formula that built it,
#: ``SoundSpeedProfile.formula``).
SOUND_SPEED_FORMULAS = {
    **{name: _on_pressure(eq) for name, eq in _PRESSURE_EQUATIONS.items()},
    # Stated in depth: its pressure_dbar= inverts the pressure through the
    # Leroy & Parthiot standard ocean the callers converted with, at the
    # 45° reference latitude extend_ssp_below_data defaults to (exact there;
    # a column converted at another latitude comes back within the ±0.26 %
    # of k(Z, φ), under 15 m at 5500 m).
    'mackenzie': _on_pressure(sound_speed_mackenzie),
}


def canonical_formula(formula, who: str) -> str:
    """The :data:`SOUND_SPEED_FORMULAS` key ``formula`` names, in any case
    (``'TEOS10'`` → ``'teos10'``); ``None`` is
    :data:`DEFAULT_SOUND_SPEED_FORMULA`. Refuses an unknown name."""
    if formula is None:
        return DEFAULT_SOUND_SPEED_FORMULA
    return canonical_choice(formula, tuple(SOUND_SPEED_FORMULAS), who,
                            'formula')


def sound_speed_at_depth(
    temperature: Union[float, np.ndarray],
    salinity: Union[float, np.ndarray],
    depth: Union[float, np.ndarray],
    *,
    formula: Optional[str] = None,
    latitude: Optional[float] = None,
) -> Union[float, np.ndarray]:
    """Return the sound speed of a cast held in depth, under any of the four equations.

    UNESCO, Del Grosso and TEOS-10 take the pressure of ``depth`` at
    ``latitude``; Mackenzie takes ``depth`` itself.

    Parameters
    ----------
    temperature : float or array_like
        In-situ temperature, °C: a number, an array of ``depth``'s shape, or
        ``(depth, value)`` pairs of shape ``(M, 2)``.
    salinity : float or array_like
        Practical salinity, PSU, given as ``temperature`` is.
    depth : float or array_like
        Depth, m, positive down.
    formula : {'teos10', 'unesco', 'delgrosso', 'mackenzie'}, optional
        The equation, in any case. Default is None: ``'teos10'``.
    latitude : float, optional
        Latitude, degrees, of the depth-to-pressure conversion. Default is
        None: 45°.

    Returns
    -------
    float or ndarray
        Sound speed, m/s, in the shape of the coordinate given; a float when
        every input is a single value.

    Raises
    ------
    ConfigurationError
        ``choice.unknown`` (``formula``), ``depth.above_surface`` and the water
        refusals of :func:`sound_speed_teos10`.

    Warns
    -----
    ValidityWarning
        Water outside the fit of the equation chosen.
    FallbackWarning
        ``latitude`` given with ``formula='mackenzie'``: it is not used.

    See Also
    --------
    uacpy.SoundSpeedProfile.from_temperature_salinity : A profile built with it.
    depth_to_pressure_dbar : The conversion of ``depth``.

    Examples
    --------
    >>> from uacpy.acoustics import sound_speed_at_depth
    >>> round(sound_speed_at_depth(2.0, 34.7, 3000.0, formula='mackenzie'), 2)
    1507.9
    """
    return _sound_speed_at_depth(temperature, salinity, depth,
                                 formula=formula, latitude=latitude,
                                 who='sound_speed_at_depth')


def _sound_speed_at_depth(temperature, salinity, depth, *, formula,
                          latitude, who: str):
    """:func:`sound_speed_at_depth`, its refusals and notices in the name
    of the call ``who`` that delegates to it
    (:meth:`~uacpy.core.ssp.SoundSpeedProfile.from_temperature_salinity`)."""
    formula = canonical_formula(formula, who)
    refuse_depth_above_the_surface(depth, f"{who}: depth")
    temperature = water_property(temperature, depth, name='temperature',
                                 who=who)
    salinity = water_property(salinity, depth, name='salinity', who=who)
    if formula == 'mackenzie':
        if latitude is not None:
            _warnings.warn(
                f"{who}: latitude={latitude!r} is not used: Mackenzie (1981) "
                f"is stated in depth, so no depth-to-pressure conversion is "
                f"made.", FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return sound_speed_mackenzie(temperature=temperature,
                                     salinity=salinity, depth=depth)
    return _PRESSURE_EQUATIONS[formula](
        temperature, salinity, depth=depth, latitude=latitude)

#: EOS-80 at one atmosphere (UNESCO 1981; Millero & Poisson 1981), in
#: ascending powers of t (IPTS-68 °C), kg/m³: pure water's density, then the
#: coefficients of S and of S^1.5 (Jackson & Richardson, High-Frequency
#: Seafloor Acoustics, eqs. B.2-B.3).
_EOS80_PURE_WATER = (999.842594, 6.793952e-2, -9.095290e-3, 1.001685e-4,
                     -1.120083e-6, 6.536332e-9)
_EOS80_S = (8.24493e-1, -4.0899e-3, 7.6438e-5, -8.2467e-7, 5.3875e-9)
_EOS80_S_1_5 = (-5.72466e-3, 1.0227e-4, -1.6546e-6)
#: The coefficient of S², kg/m³ per PSU².
_EOS80_S_2 = 4.8314e-4


def density(
    temperature: Union[float, np.ndarray] = REFERENCE_TEMPERATURE,
    salinity: Union[float, np.ndarray] = REFERENCE_SALINITY,
) -> Union[float, np.ndarray]:
    """Return the density (g/cm³) of seawater at the surface, from EOS-80.

    Fofonoff's (1985) one-atmosphere equation, in the package's density unit.

    Parameters
    ----------
    temperature : float or array_like, optional
        Temperature, °C (ITS-90): a number or an array of values. Default is
        10.0.
    salinity : float or array_like, optional
        Practical salinity, PSU, given as ``temperature`` is; two arrays have
        one shape. Default is 35.0.

    Returns
    -------
    float or ndarray
        Density, g/cm³, the arrays' shape; a float for two numbers.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``water_property.ragged``,
        ``water_property.shapes_differ``,
        ``water_property.profile_without_depth`` (a depth profile, which
        needs a depth to be read at).

    See Also
    --------
    uacpy.Environment : Takes the result as ``water_density``.

    Examples
    --------
    >>> from uacpy.acoustics import density
    >>> round(float(density()), 4)
    1.027
    """
    # rho(S, t, 0) = rho_w(t) + a(t)·S + b(t)·S^1.5 + c·S²: the
    # one-atmosphere equation of state, so the surface density; deeper water
    # needs the full EOS-80 with its secant bulk modulus.
    from numpy.polynomial.polynomial import polyval
    water = water_point_values(who='density', temperature=temperature,
                               salinity=salinity)
    t = water['temperature'] * _IPTS68_PER_ITS90                  # -> IPTS-68
    s = water['salinity']
    rho_kg_m3 = (polyval(t, _EOS80_PURE_WATER) + polyval(t, _EOS80_S) * s
                 + polyval(t, _EOS80_S_1_5) * s**1.5 + _EOS80_S_2 * s**2)
    return rho_kg_m3 / 1000.0                              # kg/m³ → g/cm³


def doppler_shifted_frequency(
    speed: Union[float, np.ndarray],
    frequency: Union[float, np.ndarray],
    sound_speed: Optional[float] = None,
) -> Union[float, np.ndarray]:
    """Return the frequency (Hz) a receiver hears from a source closing at ``speed``.

    The one-way Doppler shift for a speed small against the sound speed;
    element-wise on arrays.

    Parameters
    ----------
    speed : float or array_like
        Relative speed, m/s, positive approaching, negative receding.
    frequency : float or array_like
        Transmitted frequency, Hz.
    sound_speed : float, optional
        Sound speed, m/s. Default is None: 1500 m/s, the package's nominal
        speed.

    Returns
    -------
    float or ndarray
        The received frequency, Hz, in the broadcast shape.

    See Also
    --------
    uacpy.comms.doppler_from_speed : The scale factor ``v/c`` on the same speed.

    Examples
    --------
    >>> from uacpy.acoustics import doppler_shifted_frequency
    >>> round(doppler_shifted_frequency(2.0, 50000.0), 2)
    50066.67
    >>> round(doppler_shifted_frequency(-1.0, 50000.0), 2)
    49966.67
    """
    if sound_speed is None:
        sound_speed = DEFAULT_SOUND_SPEED
    speed = _sequence_as_array(speed)
    frequency = _sequence_as_array(frequency)
    return frequency * (1.0 + speed / sound_speed)
