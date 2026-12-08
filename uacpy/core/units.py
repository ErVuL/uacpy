"""Scale conversions between the units the public uacpy API speaks (metres,
Hz, radians, knots) and the ones other layers need.

Pure conversions over numpy, plus the two meteorological scales a caller
arrives with (Beaufort force, sea state), so every layer —
``io`` at the file-format boundary, ``visualization`` at the axis-label
boundary — can reach them without importing a sibling package for arithmetic.
The io writers and readers import them from here: every writer that emits
a km-on-disk axis goes through ``m_to_km`` and every reader that returns a
metres-API axis through ``km_to_m``, so the "did I convert?" question stays
grep-able for lengths.
"""

from __future__ import annotations

import numpy as np

from uacpy.core.exceptions import ConfigurationError


def km_to_m(x):
    """Convert lengths in km to metres.

    Parameters
    ----------
    x : float or array_like
        Lengths, km.

    Returns
    -------
    float or ndarray
        ``x`` times 1000, m.

    See Also
    --------
    m_to_km : The inverse.

    Examples
    --------
    >>> from uacpy.units import km_to_m
    >>> print(km_to_m(2.5), km_to_m([1, 2]).tolist())
    2500.0 [1000.0, 2000.0]
    """
    return np.asarray(x, dtype=float) * 1000.0


def m_to_km(x):
    """Convert lengths in metres to km.

    Parameters
    ----------
    x : float or array_like
        Lengths, m.

    Returns
    -------
    float or ndarray
        ``x`` divided by 1000, km.

    See Also
    --------
    km_to_m : The inverse.

    Examples
    --------
    >>> from uacpy.units import m_to_km
    >>> m_to_km([500, 1500]).tolist()
    [0.5, 1.5]
    """
    return np.asarray(x, dtype=float) / 1000.0


def deg_to_rad(x):
    """Convert angles in degrees to radians.

    Parameters
    ----------
    x : float or array_like
        Angles, degrees.

    Returns
    -------
    float or ndarray
        The angles, rad.

    See Also
    --------
    rad_to_deg : The inverse.

    Examples
    --------
    >>> from uacpy.units import deg_to_rad
    >>> round(float(deg_to_rad(180.0)), 6)
    3.141593
    """
    return np.asarray(x, dtype=float) * (np.pi / 180.0)


def rad_to_deg(x):
    """Convert angles in radians to degrees.

    uacpy carries phase in radians; the ``.brc`` and ``.trc`` reflection tables
    hold it in degrees.

    Parameters
    ----------
    x : float or array_like
        Angles, rad.

    Returns
    -------
    float or ndarray
        The angles, degrees.

    See Also
    --------
    deg_to_rad : The inverse.
    uacpy.io.write_reflection_coefficient : Writes a table's phase through it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.units import rad_to_deg
    >>> round(float(rad_to_deg(np.pi / 2)), 6)
    90.0
    """
    return np.asarray(x, dtype=float) * (180.0 / np.pi)


#: Knots per metre per second. The public wind arguments take knots
#: (``wind_speed_kn``), as every fetcher returns them; the fits stated in m/s
#: convert inside. Passing a m/s value as knots understates the Wenz total by a
#: measured 5.7 dB at 1 kHz for 10 m/s, which is why the unit is in the
#: name. One nautical mile per hour, from the SI definition: 1852 m in
#: an hour, written as the definition rather than as a rounded decimal so the
#: package holds the exact value once.
KNOTS_PER_M_PER_S = 3600.0 / 1852.0


def mps_to_knots(x):
    """Convert wind speeds in m/s to knots.

    Parameters
    ----------
    x : float or array_like
        Wind speeds, m/s.

    Returns
    -------
    float or ndarray
        The speeds, knots.

    See Also
    --------
    knots_to_mps : The inverse.

    Examples
    --------
    >>> from uacpy.units import mps_to_knots
    >>> round(float(mps_to_knots(10.0)), 3)
    19.438
    """
    return np.asarray(x, dtype=float) * KNOTS_PER_M_PER_S


def knots_to_mps(x):
    """Convert wind speeds in knots to m/s.

    Parameters
    ----------
    x : float or array_like
        Wind speeds, knots.

    Returns
    -------
    float or ndarray
        The speeds, m/s.

    See Also
    --------
    mps_to_knots : The inverse.

    Examples
    --------
    >>> from uacpy.units import knots_to_mps
    >>> round(float(knots_to_mps(37.0)), 3)
    19.034
    """
    return np.asarray(x, dtype=float) / KNOTS_PER_M_PER_S


#: Beaufort force -> (sea state, wind speed range in knots). Forces 0-7 are
#: Wenz's descriptors as Jensen et al. reproduce them (*Computational Ocean
#: Acoustics*, §1.8, Table 1.6 "from Wenz": the Beaufort ranges in knots and
#: the sea states 0, 1/2, 1 … 6; the same ranges are Ainslie 2010 Table 4.11's
#: WMO code 1100). At force 8 Wenz's table gives sea state 7; this table gives
#: sea state 6, the WMO sea-state code's pairing: APL-UW TR 9407 §II.A
#: recommends the WMO code ("the most widely used") and its Table 2 puts WMO
#: sea state 6 at 37.5 kn, inside force 8's 34-40 kn, where Wenz's sea state 6
#: is force 7 (mean 30.5 kn). Sea state 0 here is force 0 (0.5 kn, Wenz) where
#: the WMO table lists 1.5 kn, and sea state 1/2 exists only in Wenz's scale.
#: So a reader reproducing a curve indexed by Wenz's sea state 6 should ask
#: for force 7 (30.5 kn), not sea state 6 (37 kn) — worth 1.67 dB in the
#: default wind term at 1 kHz.
#:
#: Sea state 6 appears twice (forces 7 and 8), which is why the inverse
#: direction below is a one-way map: a sea state names a *band* of winds and
#: cannot recover the force that produced it; :func:`sea_state_to_wind_speed`
#: resolves it to force 8, as the WMO code does.
BEAUFORT_SCALE = {
    0: (0.0, (0.0, 1.0)),
    1: (0.5, (1.0, 3.0)),
    2: (1.0, (4.0, 6.0)),
    3: (2.0, (7.0, 10.0)),
    4: (3.0, (11.0, 16.0)),
    5: (4.0, (17.0, 21.0)),
    6: (5.0, (22.0, 27.0)),
    7: (6.0, (28.0, 33.0)),
    8: (6.0, (34.0, 40.0)),
}


def beaufort_to_wind_speed(force, *, units="kn"):
    """Representative wind speed of a Beaufort force: the middle of its range.

    The ranges are those of :data:`~uacpy.units.BEAUFORT_SCALE`. A force names a
    band of speeds, so the midpoint is a choice; pass a wind speed when known.

    Parameters
    ----------
    force : int or array_like of int
        Beaufort force, 0 to 8, or an array of them (a record).
    units : {'kn', 'm/s'}, optional
        Unit of the returned speed. Default is ``'kn'``.

    Returns
    -------
    float or ndarray
        The speed: a float for one force, else an array of ``force``'s shape.

    Raises
    ------
    ConfigurationError
        Without a code: a force that is not one of 0 to 8, an unknown ``units``.

    See Also
    --------
    wind_speed_to_beaufort : The inverse, at band resolution.
    sea_state_to_wind_speed : The same from a sea state.

    Examples
    --------
    >>> from uacpy.units import beaufort_to_wind_speed
    >>> beaufort_to_wind_speed(3)
    8.5
    >>> beaufort_to_wind_speed([3, 4], units='m/s').round(2).tolist()
    [4.37, 6.94]
    """
    forces, values = _table_keys(force)
    bad = [v for v in values if v not in BEAUFORT_SCALE]
    if bad:
        raise ConfigurationError(
            f"beaufort_to_wind_speed: force must be one of "
            f"{sorted(BEAUFORT_SCALE)}; got {bad[0]!r}. The table this "
            f"reads (BEAUFORT_SCALE, Wenz's ranges) stops at force 8 "
            f"(40 knots).")
    kn = np.reshape([0.5 * sum(BEAUFORT_SCALE[v][1]) for v in values],
                    forces.shape)
    return _in_wind_units(kn, units, "beaufort_to_wind_speed")


def sea_state_to_wind_speed(sea_state, *, units="kn"):
    """Representative wind speed of a sea state, through its Beaufort force.

    A sea state maps to the highest force of :data:`~uacpy.units.BEAUFORT_SCALE`
    holding it: 6 to force 8, as the WMO code does. For data with no wind speed.

    Parameters
    ----------
    sea_state : float or array_like
        A sea state of the table, 0, 0.5 or 1 to 6, or an array of them.
    units : {'kn', 'm/s'}, optional
        Unit of the returned speed. Default is ``'kn'``.

    Returns
    -------
    float or ndarray
        The force's midpoint speed: a float for one sea state, else an array of
        ``sea_state``'s shape.

    Raises
    ------
    ConfigurationError
        Without a code: a sea state not in the table, an unknown ``units``.

    See Also
    --------
    beaufort_to_wind_speed : The same from a Beaufort force.

    Examples
    --------
    >>> from uacpy.units import sea_state_to_wind_speed
    >>> print(sea_state_to_wind_speed(0.5), sea_state_to_wind_speed(6))
    2.0 37.0
    """
    states, values = _table_keys(sea_state)
    known = sorted({ss for ss, _ in BEAUFORT_SCALE.values()})
    forces = []
    for value in values:
        matches = [f for f, (ss, _) in BEAUFORT_SCALE.items() if ss == value]
        if not matches:
            raise ConfigurationError(
                f"sea_state_to_wind_speed: sea_state must be one of "
                f"{known}; got {value!r}.")
        forces.append(max(matches))
    forces = np.reshape(forces, states.shape)
    return beaufort_to_wind_speed(forces if forces.ndim else int(forces),
                                  units=units)


def wind_speed_to_beaufort(speed, *, units="kn"):
    """The Beaufort force whose range holds a wind speed.

    The inverse of :func:`beaufort_to_wind_speed`, by the ranges of
    :data:`~uacpy.units.BEAUFORT_SCALE`; past force 8's range it gives 8.

    Parameters
    ----------
    speed : float or array_like
        Wind speed, at least 0, or an array of them (a wind record).
    units : {'kn', 'm/s'}, optional
        Unit of ``speed``. Default is ``'kn'``.

    Returns
    -------
    int or ndarray of int
        The force: an int for one speed, else an array of ``speed``'s shape.

    Raises
    ------
    ConfigurationError
        Without a code: a negative or NaN speed, an unknown ``units``.

    See Also
    --------
    beaufort_to_wind_speed : A force's representative speed.

    Examples
    --------
    >>> from uacpy.units import wind_speed_to_beaufort
    >>> print(wind_speed_to_beaufort(8.5), wind_speed_to_beaufort([0.5, 50.0]).tolist())
    3 [0, 8]
    """
    if units not in ("kn", "m/s"):
        raise ConfigurationError(
            f"wind_speed_to_beaufort: units must be 'kn' or 'm/s'; got "
            f"{units!r}.")
    kn = np.asarray(speed, dtype=float)
    if units == "m/s":
        kn = np.asarray(mps_to_knots(kn), dtype=float)
    if not np.all(kn >= 0.0):
        bad = kn[~(kn >= 0.0)].ravel()[0]
        raise ConfigurationError(
            f"wind_speed_to_beaufort: wind speed must be >= 0; got "
            f"{float(bad):g}{'' if kn.ndim == 0 else ' in the array'}.")
    edges = [BEAUFORT_SCALE[f][1][1] for f in sorted(BEAUFORT_SCALE)]
    force = np.searchsorted(edges, kn, side="left").clip(
        0, max(BEAUFORT_SCALE))
    return int(force) if force.ndim == 0 else force.astype(int)


def _table_keys(value):
    """``(array, values)``: ``value`` as an array, and its entries as plain
    Python values, the keys :data:`BEAUFORT_SCALE` is looked up with."""
    array = np.asarray(value)
    return array, array.ravel().tolist()


def _in_wind_units(kn, units, who):
    """Return a knots value (or array) in the requested wind unit: a float
    for one value, an array otherwise."""
    if units not in ("kn", "m/s"):
        raise ConfigurationError(
            f"{who}: units must be 'kn' or 'm/s'; got {units!r}.")
    out = np.asarray(kn if units == "kn" else knots_to_mps(kn), dtype=float)
    return float(out) if out.ndim == 0 else out


__all__ = ["km_to_m", "m_to_km", "deg_to_rad", "rad_to_deg",
           "KNOTS_PER_M_PER_S", "mps_to_knots", "knots_to_mps",
           "BEAUFORT_SCALE", "beaufort_to_wind_speed",
           "sea_state_to_wind_speed", "wind_speed_to_beaufort"]
