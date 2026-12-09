"""
I/O writers for mpiramS (Fortran PE model)

Generates input files for the mpiramS binary:
- in.pe: main configuration file
- SSP file: sound speed profiles
- BTH file: bathymetry
- ranges file: output ranges

Every format here is fixed by ``mpiramS/src/peramx.f90``, which is uacpy's
own I/O rewrite of the vendored source (``third_party/MODIFICATIONS.md``):
it is authority on what this build reads and none at all on the physics.
The stock ``mpiramS/in.pe`` carries a different layout.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Union

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.units import m_to_km


def write_mpirams_inpe(
    filepath: Union[str, Path],
    *,
    fc: float,
    q_factor: float,
    record_duration: float,
    zs: float,
    dz: float,
    dr: float,
    n_pade: int,
    n_stability: int,
    stability_range: float,
    depth_decimation: int,
    ssp_filename: str,
    earth_curvature: bool,
    horizontal_interpolation: bool,
    bathymetry_from_file: bool,
    bth_filename: str,
    sedlayer: float = 300.0,
    n_sediment_points: int = 50,
    cs: Optional[np.ndarray] = None,
    rho: Optional[np.ndarray] = None,
    attn: Optional[np.ndarray] = None,
    range_dependent_sediment: bool = False,
    sed_filename: str = '',
    c0: float,
    water_attn_filename: str = '',
):
    """Write the mpiramS input deck ``in.pe``.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    fc : float
        Centre frequency, Hz.
    q_factor : float
        Quality factor, bandwidth ``fc/Q``; 1e6 for narrowband.
    record_duration : float
        Time window width, s.
    zs : float
        Source depth, m.
    dz : float
        Depth step, m.
    dr : float
        Range step, m.
    n_pade : int
        Number of Padé coefficients.
    n_stability : int
        Number of stability constraints.
    stability_range : float
        Stability range, m.
    depth_decimation : int
        Output depth decimation.
    ssp_filename : str
        Sound-speed profile file name.
    earth_curvature : bool
        Apply the flat-earth transform; written 0/1.
    horizontal_interpolation : bool
        Interpolate the profiles linearly in range; written 0/1.
    bathymetry_from_file : bool
        Read the bathymetry from ``bth_filename``; False: flat, 400 m above the deepest SSP depth.
    bth_filename : str
        Bathymetry file name, read when ``bathymetry_from_file``.
    sedlayer : float, optional
        Sediment layer thickness, m. Default is 300.0.
    n_sediment_points : int, optional
        Sediment depth control points, at least 4. Default is 50.
    cs : ndarray, optional
        Sediment sound-speed offset from water, m/s, ``(n_sediment_points,)``.
        Default is None: 0 at the surface and seafloor points, +200 below.
    rho : ndarray, optional
        Sediment density relative to water, ``(n_sediment_points,)``. Default is None: 1.2.
    attn : ndarray, optional
        Sediment attenuation, dB/λ, ``(n_sediment_points,)``. Default is None:
        0.5, and 5 on the domain-floor point.
    range_dependent_sediment : bool, optional
        Read the sediment from ``sed_filename``; written 0/1. Default is False.
    sed_filename : str, optional
        Sediment profile file name, read when ``range_dependent_sediment``. Default is ``''``.
    c0 : float
        PE reference sound speed, m/s, positive.
    water_attn_filename : str, optional
        A :func:`~uacpy.io.write_water_attenuation_file` table; empty for
        lossless water. Default is ``''``.

    Raises
    ------
    ConfigurationError
        Without a code: ``n_sediment_points`` below 4, or a ``cs``, ``rho`` or
        ``attn`` row of another length.

    See Also
    --------
    uacpy.io.write_mpirams_ssp : The profile file.
    uacpy.RAM : The model that writes the deck set.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_mpirams_inpe
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'in.pe')
    ...     write_mpirams_inpe(path, fc=100.0, q_factor=1e6, record_duration=1.0,
    ...                        zs=50.0, dz=1.0, dr=10.0, n_pade=8, n_stability=1,
    ...                        stability_range=0.0, depth_decimation=1,
    ...                        ssp_filename='ssp.dat', earth_curvature=False,
    ...                        horizontal_interpolation=False,
    ...                        bathymetry_from_file=True, bth_filename='bth.dat',
    ...                        c0=1500.0)
    ...     print(open(path).read().splitlines()[10])
    ssp.dat
    """
    # profl lays the sediment control points out as [surface, seafloor,
    # n_sediment_points-3 interior, domain floor] (mpiramS/src/ram.f90:334-342): fewer
    # than 4 points cannot express that layout, and the binary stops on
    # n_sediment_points < 4 (peramx.f90:101-104) because n_sediment_points=1 would write zwork(2)
    # past the end of a 1-element array.
    if int(n_sediment_points) < 4:
        raise ConfigurationError(
            f"write_mpirams_inpe: n_sediment_points must be at least 4 (got {int(n_sediment_points)}). profl "
            f"builds the sub-bottom from [surface, seafloor, n_sediment_points-3 interior, "
            f"domain floor] control points (mpiramS/src/ram.f90:334-342), so "
            f"a deck with n_sediment_points < 4 cannot express the layout and is rejected "
            f"by the binary (peramx.f90:101-104)."
        )

    # Placeholder sediment column for a caller that supplies none — uacpy's
    # RAM wrapper always passes arrays built from env.bottom. It is upstream
    # mpiramS's hardcoded bottom (cs 0/0/200/200 m/s, rho 1.2, attn
    # 0.5/0.5/5/5 dB/wavelength over four points; MODIFICATIONS.md
    # "Configurable sediment properties") spread over n_sediment_points
    # (uacpy guidance: the floor point alone keeps the 5.0). ``profl`` puts
    # control point 1 at the sea surface, point 2 at the seafloor, points
    # 3..n_sediment_points-1 through the sediment and point n_sediment_points on the domain floor
    # (mpiramS/src/ram.f90:334-342 — uacpy's own rewrite of ``profl``, see
    # MODIFICATIONS.md, so it defines what this build expects and is no
    # authority on the physics). ``cs`` is added to the water profile at
    # :346, so this is water speed down to the seafloor and +200 m/s below
    # it, with a raised attenuation on the floor point that damps the
    # absorbing layer.
    if cs is None:
        cs = np.zeros(n_sediment_points)
        cs[2:] = 200.0
    if rho is None:
        rho = np.full(n_sediment_points, 1.2)
    if attn is None:
        attn = np.full(n_sediment_points, 0.5)
        attn[-1] = 5.0

    if range_dependent_sediment != 1:
        for name, row in (('cs', cs), ('rho', rho), ('attn', attn)):
            n_row = len(np.atleast_1d(np.asarray(row)))
            if n_row != int(n_sediment_points):
                raise ConfigurationError(
                    f"write_mpirams_inpe: n_sediment_points={int(n_sediment_points)} but the {name} row holds "
                    f"{n_row} value(s). peramx.f90:151-153 reads exactly "
                    f"n_sediment_points values per row, so a longer row is truncated "
                    f"without a diagnostic and a shorter one runs the "
                    f"read off the end of the deck."
                )

    with open(filepath, 'w') as f:
        # Dummy line, read and discarded at peramx.f90:74. It has to carry a
        # value: the list-directed read would skip a blank record and eat the
        # fc/Q line instead.
        f.write("0.0\n")
        f.write(f"{fc}  {q_factor}\n")
        f.write(f"{record_duration}\n")
        f.write(f"{zs}\n")
        f.write(f"{dz}\n")
        f.write(f"{dr}\n")
        f.write(f"{int(n_pade)} {int(n_stability)}\n")
        f.write(f"{stability_range}\n")
        f.write(f"{int(depth_decimation)}\n")
        f.write(f"{c0}\n")
        f.write(f"{ssp_filename}\n")
        f.write(f"{int(earth_curvature)}\n")
        f.write(f"{int(horizontal_interpolation)}\n")
        f.write(f"{int(bathymetry_from_file)}\n")
        f.write(f"{bth_filename}\n")
        # peramx.f90:91-92 takes the output-ranges filename from this line,
        # so this writer is what pins it to 'ranges.dat'. Keep in sync with
        # :func:`write_mpirams_ranges`.
        f.write("ranges.dat\n")
        # Bottom properties. ``peramx.f90:151-153`` reads the three sediment
        # rows as ``read (nunit,*) (cs(jj,1), jj=1,nzs)`` — a list-directed
        # read of exactly ``n_sediment_points`` values, which stops mid-record and discards
        # the rest. A row longer than ``n_sediment_points`` is therefore truncated in
        # silence, taking the absorbing-layer attenuation that lives at the
        # end of it with it: measured with n_sediment_points=5 against 10-element rows,
        # s_mpiram exits 0, echoes "Sediment speed (cs): 0.00 0.00 200.00
        # 200.00 200.00", and the water-column TL moves by a median 0.82 dB /
        # max 29.5 dB against the deck that honours all ten. The mirror case
        # (n_sediment_points larger than the rows) is loud — "End of file", exit 2 — so only
        # the truncating direction needs catching. Same guard as
        # :func:`write_mpirams_bathymetry`.
        f.write(f"{sedlayer}\n")
        f.write(f"{int(n_sediment_points)}\n")
        f.write(f"{int(range_dependent_sediment)}\n")
        if range_dependent_sediment == 1:
            # Range-dependent: write sediment filename
            f.write(f"{sed_filename}\n")
        else:
            # Range-independent: write n_sediment_points-element arrays
            f.write("  ".join(f"{v}" for v in cs) + "\n")
            f.write("  ".join(f"{v}" for v in rho) + "\n")
            f.write("  ".join(f"{v}" for v in attn) + "\n")
        if water_attn_filename:
            f.write(f"{water_attn_filename}\n")


def write_water_attenuation_file(
    filepath: Union[str, Path],
    depths: np.ndarray,
    frequencies: np.ndarray,
    attenuation: np.ndarray,
) -> None:
    """Write the water-column attenuation table uacpy's mpiramS build reads.

    A ``nz nf`` header, the frequency row (Hz), then per depth the depth (m)
    and its attenuations, dB/λ.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    depths : ndarray
        Strictly increasing depths, m, ``(nz,)``, in the frame of the deck's other depths.
    frequencies : ndarray
        The bin frequencies, Hz, ``(nf,)``: the binary stops unless one matches the marched bin.
    attenuation : ndarray
        Attenuation, dB/λ, ``(nz, nf)``; a ``(nz,)`` vector when ``nf == 1``.

    Raises
    ------
    ConfigurationError
        Without a code: an empty table, a shape other than ``(nz, nf)`` (the
        transpose included), depths not strictly increasing, a negative or
        non-finite value.

    See Also
    --------
    uacpy.io.write_mpirams_inpe : Names the table on its last line.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import write_water_attenuation_file
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'wattn.dat')
    ...     write_water_attenuation_file(path, [0.0, 100.0], [100.0],
    ...                                  np.array([[0.001], [0.002]]))
    ...     print(open(path).readline().split())
    ['2', '1']
    """
    z = np.atleast_1d(np.asarray(depths, dtype=float))
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    a = np.asarray(attenuation, dtype=float)
    if z.size == 0 or f.size == 0:
        raise ConfigurationError(
            "write_water_attenuation_file: the table needs at least one depth "
            "and one frequency.")
    if f.size == 1 and a.shape == (z.size,):
        a = a[:, None]
    if a.shape != (z.size, f.size):
        raise ConfigurationError(
            f"write_water_attenuation_file: attenuation has shape "
            f"{a.shape}; the table is (n_depths, n_frequencies) = "
            f"({z.size}, {f.size}).",
            remediation="One row per depth, one column per frequency; "
                        "transpose an (n_frequencies, n_depths) array.")
    if np.any(np.diff(z) <= 0.0):
        raise ConfigurationError(
            "write_water_attenuation_file: depths must increase strictly; the "
            "binary walks the table assuming monotone depths.")
    if not np.all(np.isfinite(a)) or np.any(a < 0.0):
        raise ConfigurationError(
            "write_water_attenuation_file: attenuation must be finite and "
            "non-negative dB/wavelength.")
    with open(filepath, 'w') as fh:
        fh.write(f"{z.size} {f.size}\n")
        fh.write(" ".join(f"{v:.12g}" for v in f) + "\n")
        for zi, row in zip(z, a):
            fh.write(f"{zi:.12g} " + " ".join(f"{v:.12g}" for v in row) + "\n")


def write_mpirams_sediment(
    filepath: Union[str, Path],
    ranges: np.ndarray,
    cs_profiles: np.ndarray,
    rho_profiles: np.ndarray,
    attn_profiles: np.ndarray,
    n_sediment_points: Optional[int] = None,
):
    """Write an mpiramS range-dependent sediment file: per profile a ``-1 range_km`` header and three rows.

    The rows are ``cs``, ``rho`` and ``attn``, ``n_sediment_points`` values
    each, as :func:`~uacpy.io.write_mpirams_inpe` describes them.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    ranges : ndarray
        Profile ranges, m, ``(N,)``, written in km.
    cs_profiles : ndarray
        Sound-speed offsets from the water, m/s, ``(n_sediment_points, N)``.
    rho_profiles : ndarray
        Densities relative to the water, ``(n_sediment_points, N)``.
    attn_profiles : ndarray
        Attenuations, dB/λ, ``(n_sediment_points, N)``.
    n_sediment_points : int, optional
        The deck's count, checked against every row (the binary truncates a
        longer one). Default is None: not checked.

    Raises
    ------
    ConfigurationError
        Without a code: a row of another length than ``n_sediment_points``, a
        profile starting with a negative value (read as a header).

    See Also
    --------
    uacpy.io.write_mpirams_inpe : The deck that names this file.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import write_mpirams_sediment
    >>> ones = np.ones((4, 2))
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'sed.dat')
    ...     write_mpirams_sediment(path, [0.0, 5000.0], 100.0 * ones,
    ...                            1.5 * ones, 0.5 * ones, n_sediment_points=4)
    ...     print(len(open(path).read().splitlines()))
    8
    """
    ranges_km = m_to_km(ranges)
    n_profiles = len(ranges_km)

    if n_sediment_points is not None:
        for name, arr in (('cs', cs_profiles), ('rho', rho_profiles),
                          ('attn', attn_profiles)):
            n_row = int(np.asarray(arr).shape[0])
            if n_row != int(n_sediment_points):
                raise ConfigurationError(
                    f"write_mpirams_sediment: the deck declares n_sediment_points={int(n_sediment_points)} "
                    f"but {name}_profiles holds {n_row} depth point(s). "
                    f"peramx.f90:141-143 reads exactly n_sediment_points values per row, so "
                    f"a longer row is truncated without a diagnostic."
                )

    # peramx.f90:128-131 counts profiles by testing the first token of every
    # record for < 0 (the "-1 range" header sentinel); a data row whose first
    # value is negative is miscounted as a header and the second read pass
    # aborts on EOF. cs is a signed offset (cp - surface water speed), so a
    # seabed slower than the surface water hits this format limitation.
    for name, arr in (('cs', cs_profiles), ('rho', rho_profiles),
                      ('attn', attn_profiles)):
        first_row = np.asarray(arr, dtype=float)[0, :]
        if np.any(first_row < 0):
            raise ConfigurationError(
                f"mpiramS sediment file: {name} profile(s) start with a "
                f"negative value (min {float(first_row.min()):g}), which the "
                f"binary's profile counter reads as a '-1 range' header "
                f"sentinel (peramx.f90:128-131) — the deck cannot express "
                f"it.",
                remediation="Use a Collins backend (RAM(backend='ramgeo' or "
                            "'ramsurf')), which writes sediment speeds "
                            "absolutely.",
            )

    with open(filepath, 'w') as f:
        for ip in range(n_profiles):
            f.write(f"-1 {ranges_km[ip]}\n")
            f.write("  ".join(f"{v}" for v in cs_profiles[:, ip]) + "\n")
            f.write("  ".join(f"{v}" for v in rho_profiles[:, ip]) + "\n")
            f.write("  ".join(f"{v}" for v in attn_profiles[:, ip]) + "\n")


def write_mpirams_ssp(
    filepath: Union[str, Path],
    depths: np.ndarray,
    sound_speed: np.ndarray,
    ranges: Optional[np.ndarray] = None,
):
    """Write an mpiramS sound-speed file: per profile a ``-1 range_km`` header, then ``depth speed`` rows.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    depths : ndarray
        Depths, m, ``(n_depths,)``, non-negative (a negative one reads as a profile header).
    sound_speed : ndarray
        Sound speed, m/s: ``(n_depths,)``, or ``(n_depths, n_profiles)`` for a range-dependent profile.
    ranges : ndarray, optional
        Each profile's range, m, written in km; required for a 2-D
        ``sound_speed``. Default is None: one profile at range 0.

    Raises
    ------
    ConfigurationError
        Without a code: ``sound_speed`` not one row per depth, a 2-D one without
        ``ranges`` or with another count of them, a negative depth.

    See Also
    --------
    uacpy.io.write_mpirams_inpe : The deck that names this file.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_mpirams_ssp
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'ssp.dat')
    ...     write_mpirams_ssp(path, [0.0, 100.0], [1500.0, 1490.0])
    ...     print(len(open(path).read().splitlines()))
    3
    """
    depths = np.asarray(depths)
    sound_speed = np.asarray(sound_speed)
    if sound_speed.ndim not in (1, 2) or sound_speed.shape[0] != depths.size:
        raise ConfigurationError(
            f"write_mpirams_ssp: sound_speed has shape {sound_speed.shape} for "
            f"{depths.size} depth(s); it must be (n_depths,) or "
            f"(n_depths, n_profiles).",
            remediation="One row per depth; transpose an (n_profiles, "
                        "n_depths) array.")

    if sound_speed.ndim == 1:
        # Range-independent: single profile
        n_profiles = 1
        sound_speed = sound_speed.reshape(-1, 1)
        ranges_km = np.array([0.0])
    else:
        n_profiles = sound_speed.shape[1]
        if ranges is None:
            raise ConfigurationError(
                "write_mpirams_ssp: ranges is required for a range-dependent "
                "sound_speed.")
        ranges = np.asarray(ranges)
        if ranges.size != n_profiles:
            raise ConfigurationError(
                f"write_mpirams_ssp: ranges holds {ranges.size} range(s) but "
                f"sound_speed declares {n_profiles} profile(s); the two are written "
                f"as one header per profile, so a mismatch either indexes past "
                f"the range vector or silently drops the trailing profiles."
            )
        ranges_km = m_to_km(ranges)

    # peramx.f90:228-232 makes both counts from the sign of each record's first
    # token: a first token < 0 is the "-1 range" profile header, and only the
    # non-negative ones inside the first profile are counted as depths. A
    # negative depth is therefore counted as a profile AND missed as a depth,
    # so the second read pass walks records the file does not have.
    depth_values = np.asarray(depths, dtype=float)
    if np.any(depth_values < 0):
        raise ConfigurationError(
            f"mpiramS SSP file: {int(np.count_nonzero(depth_values < 0))} of "
            f"{depth_values.size} depth point(s) are negative (min "
            f"{float(depth_values.min()):g}), and the binary's counter reads a "
            f"negative first column as a '-1 range' profile-header sentinel "
            f"(peramx.f90:228-232) — inflating the profile count and deflating "
            f"the depth count. The deck cannot express it.",
            remediation="Give depths as non-negative metres below the surface.",
        )

    with open(filepath, 'w') as f:
        for ip in range(n_profiles):
            f.write(f"-1 {ranges_km[ip]}\n")
            for iz in range(len(depths)):
                f.write(f"{depths[iz]} {sound_speed[iz, ip]}\n")


def write_mpirams_bathymetry(
    filepath: Union[str, Path],
    ranges: np.ndarray,
    depths: np.ndarray,
):
    """Write an mpiramS bathymetry file, ``range depth`` rows in metres.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    ranges : ndarray
        Bathymetry ranges, m.
    depths : ndarray
        Water depth at each range, m.

    Raises
    ------
    ConfigurationError
        Without a code: ``ranges`` and ``depths`` of different lengths.

    See Also
    --------
    uacpy.io.write_mpirams_inpe : The deck that names this file.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_mpirams_bathymetry
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'bth.dat')
    ...     write_mpirams_bathymetry(path, [0.0, 5000.0], [100.0, 120.0])
    ...     print(len(open(path).read().splitlines()))
    2
    """
    ranges = np.asarray(ranges)
    depths = np.asarray(depths)
    if ranges.shape != depths.shape:
        raise ConfigurationError(
            f"write_mpirams_bathymetry: ranges ({ranges.size}) and depths "
            f"({depths.size}) must have the same length; a mismatch would "
            f"silently truncate the bathymetry."
        )
    with open(filepath, 'w') as f:
        for r, d in zip(ranges, depths):
            f.write(f"{r} {d}\n")


def write_mpirams_ranges(
    filepath: Union[str, Path],
    ranges: np.ndarray,
):
    """Write the mpiramS output-ranges file, one range per line in metres, no count header.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    ranges : ndarray
        Output ranges, m.

    See Also
    --------
    uacpy.io.write_mpirams_inpe : The deck the binary reads beside it.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_mpirams_ranges
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'ranges.dat')
    ...     write_mpirams_ranges(path, [1000.0, 2000.0, 3000.0])
    ...     print(len(open(path).read().splitlines()))
    3
    """
    ranges = np.asarray(ranges)
    with open(filepath, 'w') as f:
        for r in ranges:
            f.write(f"{r}\n")
