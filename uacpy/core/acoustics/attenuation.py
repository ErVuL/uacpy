"""Seawater volume attenuation on plain arrays.

The formulas the absorption models of :mod:`uacpy.core.absorption` are written
on, and the conversion between attenuation units:

* :func:`absorption_thorp` — Thorp (1967), frequency only;
* :func:`absorption_francois_garrison` — Francois & Garrison (1982): frequency,
  temperature, salinity, pH and depth;
* :func:`absorption_biological` — one fish swim-bladder resonance layer;
* :func:`ph_to_nbs` — a pH moved onto the NBS scale Francois–Garrison was
  fitted on;
* :func:`convert_attenuation_units` — dB/km, dB/m, dB/wavelength, Nepers/m,
  Q and L.

The laws (:class:`~uacpy.core.absorption.Thorp`,
:class:`~uacpy.core.absorption.FrancoisGarrison`,
:class:`~uacpy.core.absorption.Biological`,
:class:`~uacpy.core.absorption.ConstantAbsorption`) return an
:class:`~uacpy.core.absorption.AbsorptionCoefficient`, which carries its unit,
through ``.table()``; the ``absorption_*`` functions here return dB/km arrays
(:func:`convert_attenuation_units` for any other unit).
"""

from typing import Optional, Union

import numpy as np

from uacpy.core.constants import (
    DEFAULT_SOUND_SPEED, NEPER_TO_DB, REFERENCE_DEPTH, REFERENCE_PH,
    REFERENCE_SALINITY, REFERENCE_TEMPERATURE,
)
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import water_point_values, water_property

__all__ = [
    'absorption_thorp', 'PH_SCALES', 'ph_to_nbs',
    'absorption_francois_garrison', 'absorption_biological',
    'convert_attenuation_units',
]


_ArrayLike = Union[float, np.ndarray]


def absorption_thorp(frequency: _ArrayLike,
                     depth: Optional[_ArrayLike] = None) -> np.ndarray:
    """Return Thorp's seawater absorption (dB/km), a function of frequency alone.

    The formula of :class:`~uacpy.Thorp` on plain arrays, as the Acoustics
    Toolbox evaluates it.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz.
    depth : float or array_like, optional
        Depth, m, broadcast against ``frequency``; the value is the same at
        every depth. Default is None: the shape of ``frequency``.

    Returns
    -------
    ndarray
        Absorption, dB/km, the broadcast shape of ``frequency`` and ``depth``;
        0-d for scalars.

    See Also
    --------
    uacpy.Thorp : The law an environment takes.
    absorption_francois_garrison : Absorption from the water's T, S and pH.

    Examples
    --------
    >>> from uacpy.acoustics import absorption_thorp
    >>> round(float(absorption_thorp(1000.0)), 4)
    0.0693
    """
    f = np.asarray(frequency, dtype=float) / 1000.0
    f2 = f * f
    a = (
        3.3e-3
        + 0.11 * f2 / (1.0 + f2)
        + 44.0 * f2 / (4100.0 + f2)
        + 3.0e-4 * f2
    )
    if depth is not None:
        a = a + np.zeros(np.shape(depth))
    return a


PH_SCALES = ('nbs', 'total', 'seawater')

def ph_to_nbs(pH, scale, *, temperature, salinity):
    """Return a seawater pH moved onto the NBS scale Francois-Garrison was fitted on.

    The conversion CO2SYS applies, Takahashi et al.'s (1982) activity
    coefficient; ``'total'`` is taken as ``'seawater'``, about 0.01 high.

    Parameters
    ----------
    pH : float or array_like
        The measured pH: a number or an array of values.
    scale : {'nbs', 'total', 'seawater'}
        The scale of ``pH``; ``'nbs'`` returns it unchanged.
    temperature : float or array_like
        In-situ temperature of the water, °C, given as ``pH`` is.
    salinity : float or array_like
        Practical salinity of the water, PSU, given as ``pH`` is; the arrays
        have one shape.

    Returns
    -------
    float or ndarray
        The pH on the NBS scale, the arrays' shape; a float for numbers.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``water_property.ragged``,
        ``water_property.shapes_differ``,
        ``water_property.profile_without_depth``. Without a code: an unknown
        ``scale``.

    See Also
    --------
    uacpy.FrancoisGarrison : Takes ``ph_scale`` and converts with this.

    Examples
    --------
    >>> from uacpy.acoustics import ph_to_nbs
    >>> round(ph_to_nbs(8.0, 'total', temperature=4.0, salinity=35.0), 3)
    8.1
    """
    if scale not in PH_SCALES:
        raise ConfigurationError(
            f"ph_to_nbs: unknown pH scale {scale!r}.",
            remediation="Use 'nbs' (Francois-Garrison's own), 'total' "
                        "(GLODAP, Copernicus BGC) or 'seawater'.",
        )
    water = water_point_values(who='ph_to_nbs', pH=pH,
                               temperature=temperature, salinity=salinity)
    p = water['pH']
    if scale == 'nbs':
        return float(p) if np.ndim(p) == 0 else p
    t_k = water['temperature'] + 273.15
    s = water['salinity']
    # Takahashi's f_H rather than Marion's Pitzer-model offset: the 1970s
    # atlas data were electrode readings against NBS buffers.
    f_h = 1.2948 - 0.002036 * t_k + (0.0004607 - 0.000001475 * t_k) * s * s
    out = p - np.log10(f_h)
    return float(out) if np.ndim(out) == 0 else out


def absorption_francois_garrison(
    frequency: _ArrayLike,
    temperature: _ArrayLike = REFERENCE_TEMPERATURE,
    salinity: _ArrayLike = REFERENCE_SALINITY,
    pH: _ArrayLike = REFERENCE_PH,
    *,
    depth: Optional[_ArrayLike] = None,
) -> np.ndarray:
    """Return the Francois-Garrison (1982) seawater absorption (dB/km).

    The formula of :class:`~uacpy.FrancoisGarrison` on plain arrays, following
    the Acoustics Toolbox; it checks no validity envelope, where the law warns
    (``ValidityWarning``).

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz, broadcast against ``depth``.
    temperature : float or array_like, optional
        Temperature, °C: a number, an array of ``depth``'s shape, or
        ``(depth, value)`` pairs of shape ``(M, 2)``. Default is 10.0.
    salinity : float or array_like, optional
        Salinity, PSU, given as ``temperature`` is. Default is 35.0.
    pH : float or array_like, optional
        The pH on the NBS scale, given as ``temperature`` is. Default is 8.0.
    depth : float or array_like, optional
        Depth, m, positive down; a negative depth is evaluated as given.
        Default is None: the surface, 0 m.

    Returns
    -------
    ndarray
        Absorption, dB/km, the broadcast shape of ``frequency`` and ``depth``;
        0-d for scalars; NaN for a negative salinity or a temperature at or
        below -273 °C.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``,
        ``water_property.ragged``, ``water_property.wrong_shape``,
        ``water_property.needs_depth``, ``water_profile.wrong_shape``,
        ``water_profile.negative_depth``.

    See Also
    --------
    uacpy.FrancoisGarrison : The law, which checks its envelope.
    ph_to_nbs : A pH on another scale, moved to NBS.

    Examples
    --------
    >>> from uacpy.acoustics import absorption_francois_garrison
    >>> round(float(absorption_francois_garrison(1000.0, depth=1000.0)), 4)
    0.0584
    """
    who = 'absorption_francois_garrison'
    f = np.asarray(frequency, dtype=float) / 1000.0
    T = np.asarray(water_property(temperature, depth, name='temperature',
                                  who=who), dtype=float)
    S = np.asarray(water_property(salinity, depth, name='salinity', who=who),
                   dtype=float)
    pH = np.asarray(water_property(pH, depth, name='pH', who=who),
                    dtype=float)
    z = np.asarray(REFERENCE_DEPTH if depth is None else depth,
                   dtype=float)

    c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * z

    # Three additive mechanisms, each ``A * P * f_relax * f^2 / (f_relax^2 +
    # f^2)``: two chemical relaxations plus pure-water viscosity. ``A`` is the
    # strength, ``P`` the pressure (depth) correction, ``f1``/``f2`` the
    # relaxation frequencies in kHz.

    # Boric acid B(OH)3, relaxing near 1 kHz — the only pH-dependent term.
    # 8.86/c is Francois & Garrison's coefficient, the one AttenMod.f90:151
    # evaluates. Medwin & Clay, *Fundamentals of Acoustical Oceanography*,
    # eq. (3.4.33), print 8.68/c: a misprint, which F&G's own Table IV
    # (Part II) settles — its 0.063 dB/km at 1 kHz, 4 degC, 35 psu, pH 8 is
    # what 8.86 gives (0.0631) and 8.68 does not (0.0621).
    A1 = 8.86 / c * 10.0 ** (0.78 * pH - 5.0)
    P1 = 1.0
    # A negative salinity makes the root NaN, which numpy reports as a raw
    # ``RuntimeWarning`` — the one warning category uacpy would emit that is
    # not a ``UACPYWarning``. :class:`FrancoisGarrison` rejects S < 0 at
    # construction; this bare function is documented to answer out-of-domain
    # input with NaN, so the invalid flag is silenced and the NaN carried.
    with np.errstate(invalid='ignore'):
        f1 = 2.8 * np.sqrt(S / 35.0) * 10.0 ** (4.0 - 1245.0 / (T + 273.0))

    # Magnesium sulphate MgSO4, relaxing near 65 kHz.
    A2 = 21.44 * S / c * (1.0 + 0.025 * T)
    P2 = 1.0 - 1.37e-4 * z + 6.2e-9 * z * z
    f2 = 8.17 * 10.0 ** (8.0 - 1990.0 / (T + 273.0)) / (1.0 + 0.0018 * (S - 35.0))

    # Viscosity of pure water: no relaxation frequency, so it enters as plain
    # f^2. Francois & Garrison fit A3 piecewise about 20 degC. P3's
    # 3.83e-5 is the coefficient AttenMod.f90:161 evaluates; Medwin & Clay
    # eq. (3.4.33) print 3.83e-3, a misprint: with it P3, and the
    # pure-water absorption, turn negative below 261 m.
    P3 = 1.0 - 3.83e-5 * z + 4.9e-10 * z * z
    A3_cold = 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T * T - 1.5e-8 * T * T * T
    A3_warm = 3.964e-4 - 1.146e-5 * T + 1.45e-7 * T * T - 6.5e-10 * T * T * T
    A3 = np.where(T < 20.0, A3_cold, A3_warm)

    a = (
        A1 * P1 * (f1 * f * f) / (f1 * f1 + f * f)
        + A2 * P2 * (f2 * f * f) / (f2 * f2 + f * f)
        + A3 * P3 * f * f
    )
    return a


def absorption_biological(frequency: _ArrayLike, f0: float, Q: float,
                         a0: float) -> np.ndarray:
    """Return the absorption (dB/km) of one biological (swim-bladder) resonance layer.

    The form the Acoustics Toolbox evaluates inside a biological layer;
    :class:`~uacpy.Biological` sums it over the layers a depth falls in.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz.
    f0 : float
        Resonance frequency of the layer, Hz.
    Q : float
        Quality factor of the resonance.
    a0 : float
        Amplitude, dB/km, scaled by ``Q**2`` at resonance.

    Returns
    -------
    ndarray
        Absorption, dB/km, the shape of ``frequency``; 0-d for a scalar.

    See Also
    --------
    uacpy.Biological : The law an environment takes.

    Examples
    --------
    >>> from uacpy.acoustics import absorption_biological
    >>> float(absorption_biological(1000.0, f0=1000.0, Q=5.0, a0=0.1))
    2.5
    """
    f = np.asarray(frequency, dtype=float)
    # At f = 0 the ratio f0²/f² is inf and the layer's attenuation is 0, the
    # exact limit; numpy's divide-by-zero RuntimeWarning on the way is not a
    # uacpy warning, so it is silenced and the limit returned.
    with np.errstate(divide='ignore'):
        return a0 / ((1.0 - f0 ** 2 / f ** 2) ** 2 + 1.0 / Q ** 2)


# The units of :func:`convert_attenuation_units` whose definition carries a
# frequency: dB per wavelength lambda = c/f, and Q and L, both written against
# omega = 2*pi*f.
_FREQUENCY_DEPENDENT_UNITS = frozenset({'dB/wavelength', 'Q', 'L'})
# Every unit :func:`convert_attenuation_units` converts between.
_ATTENUATION_UNITS = ('dB/km', 'dB/m', 'dB/wavelength', 'Nepers/m', 'Q', 'L')


def _first_bad(values: np.ndarray) -> str:
    """A value that is not positive and finite, for a refusal: the number
    itself, or an array's first such entry and the array's size."""
    if values.ndim == 0:
        return f"{float(values)!r}"
    flat = values.ravel()
    bad = flat[~(np.isfinite(flat) & (flat > 0.0))]
    return f"{float(bad[0])!r} (one of {flat.size} values)"


def convert_attenuation_units(
    alpha: _ArrayLike,
    frequency: _ArrayLike,
    from_unit: str,
    to_unit: str,
    sound_speed: _ArrayLike = DEFAULT_SOUND_SPEED,
) -> np.ndarray:
    """Return a volume attenuation converted from one unit to another.

    Every path goes through dB/m. ``'dB/wavelength'``, ``'Q'`` and ``'L'`` need
    the frequency and the sound speed, broadcast with ``alpha``.

    Parameters
    ----------
    alpha : float or array_like
        Attenuation in ``from_unit``.
    frequency : float or array_like
        Frequency, Hz, positive and finite on the per-wavelength paths;
        unused on the others.
    from_unit : str
        Unit of ``alpha``: ``'dB/km'``, ``'dB/m'``, ``'dB/wavelength'``, ``'Nepers/m'``, ``'Q'`` or ``'L'``.
    to_unit : str
        Unit of the result, one of the same.
    sound_speed : float or array_like, optional
        Sound speed, m/s, of the per-wavelength paths. Default is 1500.0.

    Returns
    -------
    ndarray
        The attenuation in ``to_unit``, in the broadcast shape (``alpha``'s on
        the other paths); 0-d for scalars; ``inf`` to ``'Q'`` from a zero
        attenuation.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown unit (the spelling is exact), a frequency or
        sound speed not positive and finite on a per-wavelength path, a
        ``'Q'`` not above 0.

    See Also
    --------
    uacpy.AbsorptionCoefficient : A tabulated attenuation that converts itself.

    Notes
    -----
    The Acoustics Toolbox's ``'m'`` (a frequency power law) and ``'F'``
    (dB/(m·kHz)) units are not converted: pass them to the toolbox directly.

    Examples
    --------
    >>> from uacpy.acoustics import convert_attenuation_units
    >>> round(float(convert_attenuation_units(1.0, 1000.0, 'dB/km',
    ...                                       'dB/wavelength')), 4)
    0.0015
    """
    alpha = np.asarray(alpha, dtype=float)
    for label, unit in (('from_unit', from_unit), ('to_unit', to_unit)):
        if unit not in _ATTENUATION_UNITS:
            raise ConfigurationError(
                f"convert_attenuation_units: unknown unit {label}={unit!r}.",
                remediation=f"Use one of {list(_ATTENUATION_UNITS)}; the "
                            f"spelling is exact ('dB', not 'db').")

    # lambda = c/f, Q = omega/(2 c a) and L = a c/omega all divide by the
    # frequency, so f = 0 reaches the arithmetic as a bare ZeroDivisionError
    # on the wavelength paths and as a silent 0 or inf on the Q and L ones.
    # The rest of the table is a pure scaling and converts at any frequency.
    needs_frequency = {from_unit, to_unit} & _FREQUENCY_DEPENDENT_UNITS
    if needs_frequency:
        frequency = np.asarray(frequency, dtype=float)
        sound_speed = np.asarray(sound_speed, dtype=float)
    if needs_frequency and not np.all(np.isfinite(frequency)
                                      & (frequency > 0.0)):
        raise ConfigurationError(
            f"convert_attenuation_units: {sorted(needs_frequency)} is defined "
            f"per wavelength or per cycle, so it needs a positive finite "
            f"frequency; got frequency={_first_bad(frequency)}.",
            remediation="Pass the frequency the attenuation was measured at, "
                        "or convert between dB/km, dB/m and Nepers/m, which "
                        "carry no frequency.")
    # The same three units carry a sound speed, and it divides on every one of
    # them, so it needs the same guard as the frequency. Unguarded,
    # ``sound_speed=0`` would give 0.0 dB/wavelength from a real dB/km loss —
    # a lossless medium — and a negative speed a negative, i.e. amplifying,
    # attenuation, both silently.
    if needs_frequency and not np.all(np.isfinite(sound_speed)
                                      & (sound_speed > 0.0)):
        raise ConfigurationError(
            f"convert_attenuation_units: {sorted(needs_frequency)} is defined "
            f"per wavelength or per cycle, so it needs a positive finite "
            f"sound speed; got sound_speed={_first_bad(sound_speed)}.",
            remediation="Pass the sound speed of the medium the attenuation "
                        "was measured in, or convert between dB/km, dB/m and "
                        "Nepers/m, which carry no sound speed.")

    # The Acoustics Toolbox converts the same units to nepers/m
    # (misc/AttenMod.f90:57-80): Q as omega/(2 c Q), L as L omega/c. Its 'm'
    # (a frequency power law) and 'F' (dB/(m kHz)) have no counterpart here.
    if from_unit == 'dB/km':
        alpha_dB_m = alpha / 1000.0
    elif from_unit == 'dB/m':
        alpha_dB_m = alpha
    elif from_unit == 'dB/wavelength':
        wavelength = sound_speed / frequency
        alpha_dB_m = alpha / wavelength
    elif from_unit == 'Nepers/m':
        alpha_dB_m = alpha * NEPER_TO_DB
    elif from_unit == 'Q':
        # Q sits in the denominator of alphaT = omega / (2 * c * Q), so a
        # non-positive Q has no attenuation to convert (Q -> inf is the
        # lossless limit).
        if np.any(alpha <= 0):
            raise ConfigurationError(
                f"convert_attenuation_units: from_unit='Q' requires a "
                f"positive quality factor (alphaT = omega / (2*c*Q)); "
                f"got {float(np.min(alpha)):g}."
            )
        alpha_nepers_m = np.pi * frequency / (alpha * sound_speed)
        alpha_dB_m = alpha_nepers_m * NEPER_TO_DB
    else:
        # 'L': alphaT = L * omega / c
        alpha_nepers_m = alpha * 2.0 * np.pi * frequency / sound_speed
        alpha_dB_m = alpha_nepers_m * NEPER_TO_DB

    if to_unit == 'dB/km':
        result = alpha_dB_m * 1000.0
    elif to_unit == 'dB/m':
        result = alpha_dB_m
    elif to_unit == 'dB/wavelength':
        wavelength = sound_speed / frequency
        result = alpha_dB_m * wavelength
    elif to_unit == 'Nepers/m':
        result = alpha_dB_m / NEPER_TO_DB
    elif to_unit == 'Q':
        alpha_nepers_m = alpha_dB_m / NEPER_TO_DB
        # A zero attenuation is the lossless limit and ``Q = omega/(2*c*a)``
        # -> inf is its exact value, so the division is answered rather than
        # trapped: ``inf`` converts back through ``from_unit='Q'`` to a = 0.
        # The mirror direction raises because Q = 0 is not the limit of
        # anything representable — it is a -> inf.
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.pi * frequency / (alpha_nepers_m * sound_speed)
    else:
        # 'L'
        alpha_nepers_m = alpha_dB_m / NEPER_TO_DB
        result = alpha_nepers_m * sound_speed / (2.0 * np.pi * frequency)

    return result
