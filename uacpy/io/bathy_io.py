"""Bathymetry / altimetry file I/O.

Readers and writers for the geometric-boundary auxiliary files attached to
a Bellhop or Acoustics-Toolbox env description:

* ``.bty`` — bathymetry (:func:`read_bathymetry`, :func:`write_bty_file`,
  :func:`write_bty_long_format`)
* ``.ati`` — altimetry (:func:`read_altimetry`, :func:`write_ati_file`)
* 3-D boundary grids (:func:`read_boundary_3d`, :func:`write_bty_3d`)

Reflection coefficients (`.brc`, `.irc`, `.trc`) and source beam patterns
(`.sbp`) live in :mod:`uacpy.io.refl_io`.

**The two 3-D entry points are deliberately retained and are not dead
code.** :func:`read_boundary_3d` and :func:`write_bty_3d` read and write the
BELLHOP3D boundary grid (``bdry3DMod.f90:216-330``). No uacpy model runs
``bellhop3d`` — Bellhop's RunType position 6 is hardwired to the 2-D
blank and ``Bellhop(dimension='3D')`` raises — so nothing in the 2-D public API
calls them. They are the foundation a future 3-D implementer builds on, and
``uacpy/tests/test_io_public_names_without_callers.py`` pins them against a
dead-code sweep proposing their removal.
"""

import warnings
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

from uacpy.core._export import ExportRecord
from uacpy.core.altimetry import Altimetry
from uacpy.core.bathymetry import Bathymetry
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, FileFormatError, IOWarning,
    MissingFileError,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.units import km_to_m, m_to_km
from uacpy.io.at_codes import GEOMETRY_INTERP_CODES
from uacpy.io.input_checks import _collapsed_pair_index
from uacpy.io._fortran_records import (
    list_directed_int, path_with_default_suffix, read_list_directed_values,
    read_vector, strip_fortran_quotes, typed_format_error,
)


def _read_boundary_2d(
    filepath: Union[str, Path], suffix: str, kind: str,
) -> Tuple[np.ndarray, str]:
    """Read a BELLHOP 2-D boundary file (``.bty`` or ``.ati``).

    ``ReadATI`` and ``ReadBTY`` (``bdryMod.f90:61-110`` / ``:161-215``) are the
    same parser on two units, down to the long-format branch, so one reader
    serves both. Returns ``(rows, interpolation)``: one row per file column
    — range (m), depth (m, positive down, as the file carries it) and, on a
    long-format file, the five geoacoustic columns — and ``TYPE(1:1)``.
    """
    filepath = path_with_default_suffix(filepath, suffix)
    if not filepath.exists():
        raise MissingFileError(
            f"{kind.capitalize()} file not found: {filepath}.",
            remediation=f"Check the path passed for the {kind} file; a bare "
                        f"root name without an extension resolves to "
                        f"<root>{suffix}.",
        )

    with open(filepath, "r") as fid:

        type_str = strip_fortran_quotes(fid.readline())

        # TYPE is up to 2 chars: TYPE(1:1) sets the interpolation, TYPE(2:2)
        # selects short (geometry only) or long (geometry + geoacoustics).
        # The comparison is case-sensitive because the Fortran's is:
        # bdryMod.f90's SELECT CASE blocks test only 'C'/'L' (:162-165) and
        # 'S'/''/'L' (:193-199) and ERROUT on anything else, so a lowercase
        # letter that parsed here would still abort the binary.
        interp_type = type_str[:1]
        format_char = type_str[1:2].strip()
        if interp_type == "R":
            raise FileFormatError(
                f"{filepath}: TYPE 'R' is the BELLHOP3D regular (x, y) grid "
                f"(Bellhop/bdry3DMod.f90:76, :242), not a 2-D range-depth {kind} file.",
                remediation="Read it with uacpy.io.read_boundary_3d.",
            )
        if interp_type not in ("L", "C"):
            raise FileFormatError(
                f"Unknown {kind} type: {interp_type!r} (must be 'L' or 'C'; "
                f"the Fortran SELECT CASE is case-sensitive, bdryMod.f90:162-"
                f"165, so 'l'/'c' abort the engine with ERROUT)"
            )
        if format_char not in ("", "S", "L"):
            raise FileFormatError(
                f"Unknown {kind} format flag TYPE(2:2) = {format_char!r} "
                f"(must be 'S', 'L' or absent; case-sensitive in the Fortran, "
                f"bdryMod.f90:193-199)"
            )
        is_long = format_char == "L"

        # The count is a list-directed scalar READ (bdryMod.f90:71 / :171), so
        # '3, ! npts' and '3   ! number of points' are both valid records.
        n_pts = list_directed_int(fid.readline())
        # Name the count here: without this the empty row list below indexes an
        # empty array and the typed_format_error wrapper reports a generic
        # IndexError, pointing the user at the data rows rather than the count
        # line that is actually wrong. The binary is no better off — with a
        # non-positive count bdryMod.f90:70-77 allocates NatiPts + 2 entries and
        # its ``DO ii = 2, NatiPts - 1`` fill runs zero times, leaving the
        # boundary uninitialised.
        if n_pts <= 0:
            raise FileFormatError(
                f"{filepath}: the {kind} deck declares {n_pts} points; at "
                f"least one boundary point is required.",
                remediation="Check the count line above the range/depth rows — "
                            "a truncated or misaligned deck reads the wrong "
                            "record as the count.",
            )

        # A long row is the 7 numbers of bdryMod.f90:200-201 — range, depth
        # and the five geoacoustic columns; a short row is range, depth.
        # Each point is ONE list-directed READ (bdryMod.f90:98 / :195), which
        # keeps consuming records until its n_cols values are read and then
        # skips the remainder of its final record — so a row may wrap across
        # any number of lines, and this reader accepts the same files the
        # binary does.
        n_cols = 7 if is_long else 2
        rows = [
            read_list_directed_values(
                fid, n_cols,
                f"{kind} point {i + 1} ({n_cols} columns for "
                f"TYPE {type_str!r})", filepath)
            for i in range(n_pts)
        ]

        data = np.array(rows).T

    data[0, :] = km_to_m(data[0, :])
    return data, interp_type


#: The long-format columns of a 2-D boundary file (``bdryMod.f90:200-201``):
#: file column -> BoundaryTable field.
_GEOACOUSTIC_COLUMNS = {2: 'sound_speed', 3: 'shear_speed', 4: 'density',
                        5: 'attenuation', 6: 'shear_attenuation'}


@dataclass(frozen=True, eq=False)
class BoundaryTable(ExportRecord):
    """A 2-D ``.bty`` or ``.ati`` as the file holds it, as the bathymetry and altimetry readers read it.

    Every table Bellhop reads is held, negative ranges and ``'C'`` included;
    :meth:`to_bathymetry` and :meth:`to_altimetry` refuse what a carrier cannot hold.

    Parameters
    ----------
    kind : {'bathymetry', 'altimetry'}
        Which boundary the file describes.
    path : str
        The file read.
    interpolation : {'L', 'C'}
        ``TYPE(1:1)``: piecewise-linear or curvilinear.
    ranges : ndarray
        The points' ranges, m (km on disk).
    depths : ndarray
        The points' depths, m, positive down for both kinds (+2 on an ``.ati`` is 2 m below sea level).
    sound_speed : ndarray, optional
        A long-format file's compressional speed per point, m/s. Default is None: a short file.
    shear_speed : ndarray, optional
        A long-format file's shear speed per point, m/s. Default is None.
    density : ndarray, optional
        A long-format file's density per point, g/cm³. Default is None.
    attenuation : ndarray, optional
        A long-format file's compressional attenuation, in the env deck's ``TopOpt(3)`` unit. Default is None.
    shear_attenuation : ndarray, optional
        A long-format file's shear attenuation, in the same unit. Default is None.

    See Also
    --------
    uacpy.io.read_bathymetry : Reads a ``.bty`` into this record.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import read_bathymetry, write_bty_file
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'track.bty')
    ...     write_bty_file(path, [[0.0, 100.0], [5000.0, 120.0]])
    ...     bathymetry = read_bathymetry(path).to_bathymetry()
    >>> bathymetry.depths.tolist()
    [100.0, 120.0]
    """

    kind: str
    path: str
    interpolation: str
    ranges: np.ndarray
    depths: np.ndarray
    sound_speed: Optional[np.ndarray] = None
    shear_speed: Optional[np.ndarray] = None
    density: Optional[np.ndarray] = None
    attenuation: Optional[np.ndarray] = None
    shear_attenuation: Optional[np.ndarray] = None

    # The attenuations carry no repr unit: they are in whatever TopOpt(3)
    # unit the env deck names, which the .bty itself does not record.
    _REPR_UNITS = {'ranges': 'm', 'depths': 'm', 'sound_speed': 'm/s',
                   'shear_speed': 'm/s', 'density': 'g/cm³'}

    _ARRAY_FIELDS = ('ranges', 'depths') + tuple(_GEOACOUSTIC_COLUMNS.values())

    @classmethod
    def _from_parsed(cls, parsed, kind: str, path) -> 'BoundaryTable':
        """The table of :func:`_read_boundary_2d`'s ``(rows,
        interpolation)``, one row per file column."""
        rows, interpolation = parsed
        long_format = ({name: rows[column]
                        for column, name in _GEOACOUSTIC_COLUMNS.items()}
                       if rows.shape[0] > 2 else {})
        return cls(kind=kind, path=str(path), interpolation=interpolation,
                   ranges=rows[0], depths=rows[1], **long_format)

    @property
    def is_long_format(self) -> bool:
        """Whether the file is long-format: geoacoustic values per point."""
        return self.sound_speed is not None

    def _table(self):
        """One row per point: ``range``, ``depth`` and, on a long-format
        file, the five geoacoustic columns."""
        table = {'range': np.asarray(self.ranges),
                 'depth': np.asarray(self.depths)}
        if self.is_long_format:
            table.update({name: np.asarray(getattr(self, name))
                          for name in _GEOACOUSTIC_COLUMNS.values()})
        return table

    def _refuse_what_the_carrier_cannot_hold(self, kind: str) -> None:
        carrier = kind.capitalize()
        if self.kind != kind:
            raise ConfigurationError(
                f"{self.path} is a {self.kind} table, not {kind}.",
                remediation=f"Call to_{self.kind}() on it, or read the "
                            f"{kind} file with read_{kind}.")
        if self.interpolation == 'C':
            raise ConfigurationError(
                f"{self.path}: interpolation 'C' (curvilinear). "
                f"{carrier} holds a piecewise-linear profile; building one "
                f"from these points would replace the file's curvilinear "
                f"interpolation with straight segments.",
                remediation=f"If straight segments between the file's points "
                            f"are what you want, build the carrier from the "
                            f"table yourself: {carrier}(ranges=table.ranges, "
                            f"...) from table.depths.")
        if self.is_long_format:
            raise ConfigurationError(
                f"{self.path} is a long-format {kind} file: it carries "
                f"per-range geoacoustics, which {carrier} does not hold.",
                remediation="Read the deck with read_env, which builds the "
                            "boundary from these columns in the deck's "
                            "attenuation unit; or build the carrier from "
                            "table.ranges and table.depths for the "
                            "geometry alone.")

    def to_bathymetry(self) -> Bathymetry:
        """The :class:`~uacpy.Bathymetry` of a short, piecewise-linear ``.bty``.

        Returns
        -------
        Bathymetry
            The seafloor through the file's points.

        Raises
        ------
        ConfigurationError
            Without a code, naming the file: an altimetry table, ``'C'``
            interpolation, long-format geoacoustics, a negative or non-increasing
            range, a depth not above 0.
        """
        self._refuse_what_the_carrier_cannot_hold('bathymetry')
        try:
            return Bathymetry(ranges=np.array(self.ranges),
                              depths=np.array(self.depths))
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"{self.path}: {exc.message.rstrip('.')}.",
                remediation="Bathymetry needs ranges >= 0, strictly "
                            "increasing at the deck resolution, and depths "
                            "> 0; shift or trim the table into that domain "
                            "and build the carrier from the result.",
            ) from exc

    def to_altimetry(self) -> Altimetry:
        """The :class:`~uacpy.Altimetry` of a short, piecewise-linear ``.ati``, heights positive up.

        Returns
        -------
        Altimetry
            The surface through the file's points, its positive-down values negated.

        Raises
        ------
        ConfigurationError
            As :meth:`to_bathymetry`, for an altimetry table; a non-finite height.
        """
        self._refuse_what_the_carrier_cannot_hold('altimetry')
        try:
            return Altimetry(ranges=np.array(self.ranges),
                             heights=-np.array(self.depths))
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"{self.path}: {exc.message.rstrip('.')}.",
                remediation="Altimetry needs ranges >= 0, strictly "
                            "increasing at the deck resolution, and finite "
                            "heights; shift or trim the table into that "
                            "domain and build the carrier from the result.",
            ) from exc


@typed_format_error
def read_bathymetry(filepath: Union[str, Path]) -> BoundaryTable:
    """Read a 2-D Bellhop bathymetry file (``.bty``), short or long format.

    Parameters
    ----------
    filepath : str or Path
        The file, read as given whatever its extension; a bare root resolves to ``<root>.bty``.

    Returns
    -------
    BoundaryTable
        ``kind='bathymetry'``, the ``interpolation`` letter, ``ranges`` (m; km
        on disk) and ``depths`` (m), and a long-format file's five geoacoustic
        columns; ``np.column_stack([t.ranges, t.depths])`` is what
        :func:`~uacpy.io.write_bty_file` takes.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        A BELLHOP3D ``'R'`` grid (read it with
        :func:`~uacpy.io.read_boundary_3d`), an unknown interpolation or format
        letter, a point count below 1, a malformed or truncated file.

    See Also
    --------
    uacpy.io.write_bty_file : Writes the file.
    uacpy.io.BoundaryTable.to_bathymetry : Builds the carrier.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import read_bathymetry, write_bty_file
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'track.bty')
    ...     write_bty_file(path, [[0.0, 100.0], [5000.0, 120.0]])
    ...     bty = read_bathymetry(path)
    >>> bty.interpolation, bty.ranges.tolist(), bty.depths.tolist()
    ('L', [0.0, 5000.0], [100.0, 120.0])
    """
    return BoundaryTable._from_parsed(
        _read_boundary_2d(filepath, ".bty", "bathymetry"),
        'bathymetry', filepath)


@typed_format_error
def read_altimetry(filepath: Union[str, Path]) -> BoundaryTable:
    """Read a 2-D Bellhop altimetry file (``.ati``), surface positions positive down.

    Parameters
    ----------
    filepath : str or Path
        The file, read as given whatever its extension; a bare root resolves to ``<root>.ati``.

    Returns
    -------
    BoundaryTable
        ``kind='altimetry'``, the ``interpolation`` letter, ``ranges`` (m) and
        the surface positions as ``depths`` (m), positive down as the file holds
        them (+2 is a trough 2 m below mean sea level); a long-format file's
        top geoacoustics.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        As :func:`~uacpy.io.read_bathymetry`.

    See Also
    --------
    uacpy.io.write_ati_file : Writes the file.
    uacpy.io.BoundaryTable.to_altimetry : Builds the positive-up carrier.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import read_altimetry, write_ati_file
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'waves.ati')
    ...     write_ati_file(path, [[0.0, 1.0], [100.0, -1.0], [200.0, 1.0]])
    ...     ati = read_altimetry(path)
    >>> ati.kind, ati.depths.tolist()
    ('altimetry', [1.0, -1.0, 1.0])
    """
    return BoundaryTable._from_parsed(
        _read_boundary_2d(filepath, ".ati", "altimetry"),
        'altimetry', filepath)


@dataclass(frozen=True, eq=False)
class Boundary3dFile(ExportRecord):
    """A BELLHOP3D boundary grid as :func:`~uacpy.io.read_boundary_3d` reads it.

    Parameters
    ----------
    interpolation : {'R', 'C'}
        ``TYPE(1:1)``: regular grid or curvilinear, not the 2-D letters of :class:`~uacpy.io.BoundaryTable`.
    x : ndarray
        The x axis, m, ``(n_x,)`` (km on disk).
    y : ndarray
        The y axis, m, ``(n_y,)`` (km on disk).
    depths : ndarray
        Depths, m, positive down, ``(n_y, n_x)``: ``depths[iy, ix]`` at ``(x[ix], y[iy])``.

    See Also
    --------
    uacpy.io.read_boundary_3d : Reads the file into this record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import Boundary3dFile
    >>> grid = Boundary3dFile('R', np.array([0.0, 1000.0]), np.array([0.0]),
    ...                       np.array([[100.0, 90.0]]))
    >>> grid.n_x, grid.n_y
    (2, 1)
    """

    interpolation: str
    x: np.ndarray
    y: np.ndarray
    depths: np.ndarray

    _REPR_UNITS = {'x': 'm', 'y': 'm', 'depths': 'm'}

    _ARRAY_FIELDS = ('x', 'y', 'depths')
    _XARRAY_FIELDS = {'depths': 'depths', 'x': 'x', 'y': 'y'}

    @property
    def n_x(self) -> int:
        """Grid points along x.

        Returns
        -------
        int
            The length of ``x``.
        """
        return int(np.asarray(self.x).size)

    @property
    def n_y(self) -> int:
        """Grid points along y.

        Returns
        -------
        int
            The length of ``y``.
        """
        return int(np.asarray(self.y).size)

    def _payload(self):
        return {'depths': (self.depths, ('y', 'x'), 'm')}

    def _coords(self):
        return {'x': (self.x, 'm'), 'y': (self.y, 'm')}


#: Why :func:`read_boundary_3d` refuses a non-positive axis count:
#: BELLHOP3D reads it unchecked (``ReadBTY3D``, ``bdry3DMod.f90:261``,
#: ``:276``; ``ReadATI3D``, ``:95``, ``:110``) and sizes the grid from it.
_BOUNDARY_3D_COUNT_REASON = (
    "BELLHOP3D reads the count unchecked (ReadBTY3D, bdry3DMod.f90:261, "
    ":276; ReadATI3D, :95, :110) and sizes the grid from it, and a grid "
    "with no point on an axis describes no boundary")


@typed_format_error
def read_boundary_3d(
    filepath: Union[str, Path],
) -> Boundary3dFile:
    """Read a BELLHOP3D boundary grid (``.bty`` bathymetry or ``.ati`` altimetry).

    Kept for planned 3-D support: no uacpy model runs ``bellhop3d``, so nothing
    in the 2-D API calls it.

    Parameters
    ----------
    filepath : str or Path
        The file, used as given (no suffix is guessed: both names hold the same layout).

    Returns
    -------
    Boundary3dFile
        The ``interpolation`` (``'R'`` or ``'C'``), the axes ``x`` and ``y`` in
        m (km on disk), and ``depths`` ``(n_y, n_x)`` in m, positive down.

    Raises
    ------
    MissingFileError
        ``file.missing``: the file does not exist.
    FileFormatError
        A TYPE record the engine does not accept, a count not positive, a file
        ending inside the grid.

    Warns
    -----
    IOWarning
        A non-finite depth, which ``bellhop3d`` only warns about too.

    See Also
    --------
    uacpy.io.write_bty_3d : Writes the grid.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import read_boundary_3d, write_bty_3d
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'seamount.bty')
    ...     write_bty_3d(path, np.array([0.0, 1000.0, 2000.0]),
    ...                  np.array([0.0, 1000.0]),
    ...                  np.array([[100.0, 90.0, 100.0], [110.0, 95.0, 110.0]]))
    ...     grid = read_boundary_3d(path)
    >>> grid.x.tolist(), grid.depths.shape
    ([0.0, 1000.0, 2000.0], (2, 3))
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise MissingFileError(
            f"3-D boundary file not found: {filepath}.",
            remediation="Pass the path with its extension (.bty bathymetry "
                        "or .ati altimetry); this reader guesses neither, "
                        "because the same 3-D grid is legal under both.",
        )

    with open(filepath, "r") as fid:

        type_str = strip_fortran_quotes(fid.readline())
        interp_type = type_str[:1]
        format_char = type_str[1:2].strip()
        # Case-sensitive, because the Fortran SELECT CASE is: a lowercase
        # letter that parsed here would still ERROUT the binary.
        if interp_type not in ("R", "C"):
            raise FileFormatError(
                f"{filepath}: unknown 3-D boundary type {interp_type!r}; "
                f"BELLHOP3D accepts 'R' (regular grid) or 'C' (curvilinear) "
                f"and ERROUTs on anything else (bdry3DMod.f90:241-247). Note "
                f"these are not the 2-D codes — read_bathymetry's TYPE(1:1) "
                f"is 'L' or 'C'.",
                remediation="Fix the TYPE record, or read a 2-D boundary "
                            "with read_bathymetry / read_altimetry.",
            )
        if format_char not in ("", "S"):
            raise FileFormatError(
                f"{filepath}: TYPE(2:2) = {format_char!r} selects the long "
                f"3-D format, whose per-row bottom-province blocks and "
                f"province table (bdry3DMod.f90:330-350) this reader does "
                f"not parse; only the short format ('S' or absent) is read.",
                remediation="Re-export the grid in the short format, or "
                            "extend read_boundary_3d with the province "
                            "block.",
            )

        # ReadVector semantics: count record, then a list-directed value
        # record expanded by SubTab (bdry3DMod.f90:270-271, :285-286).
        # BELLHOP3D reads each count unchecked and sizes the grid from it,
        # so read_vector refuses a non-positive one with that reason.
        x_bot, n_x = read_vector(fid, 'x boundary point',
                                 count_reason=_BOUNDARY_3D_COUNT_REASON)
        y_bot, n_y = read_vector(fid, 'y boundary point',
                                 count_reason=_BOUNDARY_3D_COUNT_REASON)

        # One whole-vector READ per y row (bdry3DMod.f90:300-301). Reading row
        # by row rather than flattening the rest of the file is what makes a
        # truncated grid name the row it died on, and what lets a row wrap
        # across lines the way the Fortran allows.
        z_bot = np.array([
            read_list_directed_values(
                fid, n_x,
                f"3-D depth row {iy + 1} of {n_y} ({n_x} values)", filepath)
            for iy in range(n_y)
        ])

    if not np.all(np.isfinite(z_bot)):
        warnings.warn(
            f"read_boundary_3d: {filepath} contains "
            f"{np.count_nonzero(~np.isfinite(z_bot))} non-finite depth(s) of "
            f"{z_bot.size}; bellhop3d only warns about these "
            f"(bdry3DMod.f90:310-312) and then carries them into every "
            f"boundary tangent and normal derived from the grid.",
            IOWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    return Boundary3dFile(interpolation=interp_type, x=km_to_m(x_bot),
                          y=km_to_m(y_bot), depths=z_bot)


def _validate_interp_type(interp_type: str) -> str:
    """Return a single-character interpolation code, or raise
    :class:`~uacpy.core.exceptions.ConfigurationError`.

    Only the first character of TYPE ('L' piecewise linear or 'C'
    curvilinear) is user-selectable; the second character (format flag)
    is chosen by the writer depending on the number of columns it emits
    (see ``write_bty_file`` vs ``write_bty_long_format``). The names the
    models take (``'linear'``, ``'curvilinear'``,
    :data:`~uacpy.io.at_codes.GEOMETRY_INTERP_CODES`) map to their letters.
    """
    text = str(interp_type).strip()
    t = GEOMETRY_INTERP_CODES.get(text.lower(), text.upper())
    if t not in GEOMETRY_INTERP_CODES.values():
        raise ConfigurationError(
            f"Invalid interpolation type {interp_type!r}; expected 'L' or 'C' "
            f"(or {sorted(GEOMETRY_INTERP_CODES)})."
        )
    return t


def _boundary_rows(label: str, data) -> np.ndarray:
    """``data`` as a float ``(N, 2)`` array of ``(range, value)`` rows, or
    raise :class:`~uacpy.core.exceptions.ConfigurationError` naming the shape.

    Runs before the file is opened, so a wrong orientation leaves nothing on
    disk. A :class:`BoundaryTable` goes back as
    ``np.column_stack([table.ranges, table.depths])``.
    """
    rows = np.array(data, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 2:
        hint = (" A (2, N) array has its rows and columns swapped: pass "
                "its transpose." if rows.ndim == 2 and rows.shape[0] == 2
                else "")
        raise ConfigurationError(
            f"{label}: expected an (N, 2) array of (range, value) rows, "
            f"got shape {rows.shape}.{hint}",
            remediation="Stack the columns: np.column_stack([ranges, "
                        "values]). A read_bathymetry/read_altimetry table "
                        "goes back as np.column_stack([table.ranges, "
                        "table.depths]).")
    return rows


def _validate_boundary_axis(label: str, axis: np.ndarray) -> None:
    """Reject a boundary axis the engines cannot interpolate on.

    Bellhop brackets a coordinate by searching the axis in ascending order
    and interpolates within the bracketing segment
    (``bdryMod.f90`` ``GetTopSeg``/``GetBotSeg``, :344-388); a repeated
    value makes a zero-length segment whose tangent normalisation
    (``ComputeBdryTangentNormal``, :256-282) divides by zero, and
    a decreasing value breaks the segment search silently. Non-finite
    values pass straight into the geometry and poison every tangent/normal
    derived from it.
    """
    axis = np.asarray(axis, dtype=float)
    # An empty axis is not a boundary. A file declaring 0 points is refused
    # by uacpy's own `read_bathymetry` but accepted by `bellhop.exe`, which
    # prints "Number of bathymetry points = 0", terminates every beam, and
    # writes an all-zero .shd at exit 0. One point is legal — bdryMod.f90:174
    # reserves two extra points and :266-271 extends a file boundary to
    # +/- infinity — so only the empty case is refused here.
    if axis.size == 0:
        raise ConfigurationError(
            f"{label}: no points. A boundary file declaring 0 points is read "
            f"by bellhop.exe as a boundary that terminates every ray at step "
            f"1, returning an all-zero field at exit 0.",
            remediation="Pass at least one (range, value) pair; a single pair "
                        "is extended to +/- infinity by the engine.",
        )
    if not np.all(np.isfinite(axis)):
        raise ConfigurationError(
            f"{label}: contains non-finite values "
            f"({np.count_nonzero(~np.isfinite(axis))} of {axis.size}); the "
            f"engines interpolate the boundary from these coordinates and a "
            f"NaN/Inf poisons the segment tangents."
        )
    if axis.size > 1 and np.diff(axis).min() <= 0.0:
        i = int(np.argmin(np.diff(axis)))
        raise ConfigurationError(
            f"{label}: values must be strictly increasing, but "
            f"index {i} -> {i + 1} goes {axis[i]:g} -> {axis[i + 1]:g}. The "
            f"engines' segment search assumes an ascending axis and a "
            f"repeated value creates a zero-length segment.",
            remediation="Sort the axis and remove duplicate coordinates "
                        "before writing.",
        )


def _check_km_column_resolves(
        label: str, ranges_km, *,
        engine_ref: str = "Bellhop/bdryMod.f90:230-231, ReadBTY") -> None:
    """Refuse ranges that collide once written to the km column.

    The axis is validated in METRES but written in km at ``%.6f``, so the
    file's own resolution is 1e-6 km = 1 mm: two metre-domain ranges closer
    than that pass :func:`_validate_boundary_axis` and then land on the same
    token. Measured, ``[[0,200],[5000.0,190],[5000.0004,180],[10000,200]]``
    emits two ``5.000000`` rows and ``bellhop.exe`` stops with "Bathymetry
    ranges are not monotonically increasing" (``bdryMod.f90:230`` ->
    ``monotonicMod.f90:32``) — at exit 0, with no ``.shd``, because
    ``misc/FatalError.f90:30`` is ``STOP '<string>'``. Same guard as
    :func:`refl_io.write_source_beam_pattern`'s angle-resolution check.

    Tests what the file will hold rather than the axis handed in, so it cannot
    disagree with the format string it is protecting.

    ``engine_ref`` names the READ that aborts, because the caller knows which
    one it is: a 2-D ``.bty`` reaches ``Bellhop/bdryMod.f90:230-231``
    (ReadBTY), a ``.ati`` ``:131-132`` (ReadATI, "Altimetry ranges are not
    monotonically increasing"), and :func:`write_bty_3d`
    ``bdry3DMod.f90:324,328``.
    """
    written = np.round(np.asarray(ranges_km, dtype=float), 6)
    i = _collapsed_pair_index(written)
    if i is not None:
        raise ConfigurationError(
            f"{label}: ranges {km_to_m(written[i]):.6g} m and "
            f"{km_to_m(written[i + 1]):.6g} m both write {written[i]:.6f} km, "
            f"so the file's 1 mm resolution cannot separate them. Bellhop"
            f" then "
            f"aborts on a non-increasing range axis ({engine_ref}) at exit "
            f"0, leaving no output.",
            remediation="Separate the ranges by at least 1 mm, or drop the "
                        "duplicate.",
        )


def _write_boundary_2d(
    filepath: Union[str, Path], data: np.ndarray, interp_type: str,
) -> None:
    """Emit the short (2-column) ATI/BTY record: TYPE, count, ``(range_km,
    value_m)`` rows.

    ``.ati`` and ``.bty`` are the same writer on two units — the counterpart
    of :func:`_read_boundary_2d`. ``data`` is an ``(N, 2)`` array of
    ``(range, value)`` or any carrier exposing ``to_pairs()``; ranges are
    converted to km for the file.

    ``bdryMod.f90:98`` (.ati) and ``:195`` (.bty) read the rows list-directed,
    so the field widths do not matter; the 6 decimals do — on a km axis they
    are what keeps a metre-domain range exact to the millimetre.
    """
    filepath = Path(filepath)
    # One character, not ``<interp>S``. ``atiType``/``btyType`` are
    # ``CHARACTER(LEN=2)`` (``bdryMod.f90:17``) and Bellhop tests them whole —
    # ``IF ( atiType == 'C' )`` at ``bellhop.f90:535`` and ``btyType == 'C'``
    # at ``:552`` — so Fortran blank-pads the literal to ``'C '`` and ``'CS'``
    # never matches. The node normals ARE built curvilinearly, because
    # ``bdryMod.f90:299`` slices ``(1:1)``, so a ``'CS'`` deck runs a hybrid
    # that is neither curvilinear nor flat: measured 26.59 dB max / 1.28 dB
    # mean against a bare ``'C'``, with both runs exiting 0 and both .prt
    # files printing "Curvilinear Interpolation". The two shipped backends
    # read it differently too — bellhopcuda tests ``type[0]`` only
    # (``src/trace.hpp:321``), so it honours a deck bellhop.exe does not.
    # A bare character still selects the short format: ``bdryMod.f90:179-181``
    # switches on ``btyType(2:2)`` with ``CASE ( 'S', '' )``, and AT's own
    # decks write one character (``tests/ParaBot/ParaBot.bty`` is ``'C'``).
    type_str = _validate_interp_type(interp_type)

    if hasattr(data, "to_pairs"):
        data = data.to_pairs()
    rows = _boundary_rows(filepath.suffix or '.bty/.ati', data)
    _validate_boundary_axis(f"{filepath.suffix or '.bty/.ati'} range column",
                            rows[:, 0])
    rows[:, 0] = m_to_km(rows[:, 0])
    _check_km_column_resolves(
        f"{filepath.suffix or '.bty/.ati'} range column", rows[:, 0],
        engine_ref=("Bellhop/bdryMod.f90:131-132, ReadATI"
                    if filepath.suffix == '.ati'
                    else "Bellhop/bdryMod.f90:230-231, ReadBTY"))

    with open(filepath, "w") as f:
        f.write(f"'{type_str}'\n")
        f.write(f"{rows.shape[0]}\n")
        for r, value in rows:
            f.write(f"{r:.6f} {value:.6f}\n")
        f.write("\n")


def write_bty_file(filepath: Union[str, Path], bathymetry: np.ndarray, interp_type: str = "L") -> None:
    """Write a short-format 2-D bathymetry file (``.bty``), ranges in km.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    bathymetry : ndarray
        ``(N, 2)`` rows of range (m) and depth (m).
    interp_type : str, optional
        ``'L'`` (``'linear'``) or ``'C'`` (``'curvilinear'``), written as the bare letter. Default is ``'L'``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``interp_type``, an array not ``(N, 2)``,
        no point, a non-finite value, ranges not strictly increasing or
        colliding at the file's 1 mm resolution.

    See Also
    --------
    uacpy.io.read_bathymetry : Reads the file back.
    uacpy.io.write_bty_long_format : The long format, with geoacoustics.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_bty_file
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'track.bty')
    ...     write_bty_file(path, [[0.0, 100.0], [5000.0, 120.0]], interp_type='C')
    ...     print(open(path).read().split()[:2])
    ["'C'", '2']
    """
    _write_boundary_2d(filepath, bathymetry, interp_type)


def write_bty_long_format(
    filepath: Union[str, Path],
    bathymetry: np.ndarray,
    bottom,
    interp_type: str = "L",
) -> None:
    """Write a long-format bathymetry file (``.bty``) with a range-dependent bottom half-space.

    Each row carries range, depth and the half-space ``cp cs rho alpha_p
    alpha_s``; the rows reproduce :meth:`~uacpy.Bottom.halfspace_at`'s
    nearest-column steps exactly.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    bathymetry : ndarray
        ``(N, 2)`` rows of range (m) and depth (m).
    bottom : Bottom
        A range-dependent ``Bottom`` with per-range half-space properties.
    interp_type : str, optional
        ``'L'`` or ``'linear'``; ``'C'`` cannot be honoured and is written ``'L'``. Default is ``'L'``.

    Raises
    ------
    ConfigurationError
        Without a code: as :func:`~uacpy.io.write_bty_file`.

    Warns
    -----
    FallbackWarning
        ``interp_type='C'``, written as linear.

    See Also
    --------
    uacpy.io.write_bty_file : The short format.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.io import read_bathymetry, write_bty_long_format
    >>> bottom = uacpy.Bottom.from_halfspaces([0.0, 4000.0],
    ...                                       sound_speed=[1600.0, 1700.0],
    ...                                       density=1.8, attenuation=0.5)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'track.bty')
    ...     write_bty_long_format(path, np.array([[0.0, 100.0], [4000.0, 100.0]]),
    ...                           bottom)
    ...     table = read_bathymetry(path)
    >>> table.is_long_format, table.sound_speed.tolist()
    (True, [1600.0, 1700.0, 1700.0])
    """
    filepath = Path(filepath)
    interp_char = _validate_interp_type(interp_type)
    type_str = f"{interp_char}L"
    if interp_char == 'C':
        # The long format has no curvilinear spelling in this AT version.
        # Position 2 must be 'L' to select the geoacoustic columns
        # (``bdryMod.f90:184``), but Bellhop's curvilinear test compares the
        # whole LEN=2 string against 'C' (``bellhop.f90:552``), which 'CL'
        # cannot equal. So the reflection geometry is flat whatever is asked
        # for here, while the node normals are still built curvilinearly
        # (``bdryMod.f90:299`` slices ``(1:1)``) — measured 26.98 dB max /
        # 1.39 dB mean between the two shipped backends on such a deck.
        warnings.warn(
            "write_bty_long_format: interp_type='C' cannot be honoured in the "
            "long format. Bellhop selects curvilinear reflection on "
            "btyType == 'C' (bellhop.f90:552) but the long format needs 'L' "
            "in the second character, and 'CL' never matches, so the run uses "
            "flat segment normals. Use the short format (write_bty_file) for "
            "a genuinely curvilinear bottom, or pass interp_type='L' here to "
            "ask for what the deck will actually do.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)

    if hasattr(bathymetry, "to_pairs"):
        bathymetry = bathymetry.to_pairs()
    bathy_km = _boundary_rows('.bty (long)', bathymetry)
    _validate_boundary_axis(".bty (long) range column", bathy_km[:, 0])
    bathy_km[:, 0] = m_to_km(bathy_km[:, 0])
    _check_km_column_resolves('.bty (long) range column', bathy_km[:, 0])

    rd_r_km = np.atleast_1d(np.asarray(m_to_km(bottom.ranges), dtype=float))
    # Column switches sit midway between consecutive bottom nodes. Each
    # switch is a row, so Bellhop's hold-to-the-right rule reproduces the
    # nearest-column step exactly; the first node anchors the first column.
    switches_km = 0.5 * (rd_r_km[:-1] + rd_r_km[1:])
    r_km = np.union1d(bathy_km[:, 0], rd_r_km[:1])
    # Drop a switch within 1 mm of an existing row: the merged-axis check
    # below refuses tokens that print identically at six decimals, and the
    # row already there takes the switch's column through the segment
    # centre lookup.
    new_switches = switches_km[
        np.abs(switches_km[:, None] - r_km[None, :]).min(axis=1) > 1e-6]
    r_km = np.union1d(r_km, new_switches)
    # Check the axis that is WRITTEN, not just the bathymetry axis checked
    # above. Each carrier enforces its own 1 mm minimum step within itself
    # (Bottom.__post_init__, _grid.py), but nothing enforces one ACROSS them,
    # and np.union1d de-dupes by exact float equality — so the same physical
    # range arrived at by different arithmetic survives twice and prints one
    # token. Measured with bathymetry ranges np.cumsum(np.full(16, 333.3))
    # against bottom ranges np.arange(1, 17)*333.3 — the same 16 ranges,
    # differing by at most 9.1e-13 m — the union is 23 rows carrying 7
    # duplicated '%.6f' tokens, after which bdryMod.f90:230 ->
    # monotonicMod.f90:32 aborts with "not monotonically increasing" and
    # FatalError.f90 STOPs at exit 0, leaving no .shd.
    _check_km_column_resolves('.bty (long) merged range axis', r_km)
    depth = np.interp(r_km, bathy_km[:, 0], bathy_km[:, 1])
    # The column a row carries is the one owning the segment to its right:
    # evaluated at the segment's centre (the last row at itself), so a row
    # sitting exactly on a switch takes the column to the right of it, and
    # the number of switches at or left of that point is the column index.
    seg_centre = np.append(0.5 * (r_km[:-1] + r_km[1:]), r_km[-1])
    col = np.searchsorted(switches_km, seg_centre, side='right')
    cp = np.asarray(bottom.halfspace_sound_speed, dtype=float)[col]
    rho = np.asarray(bottom.halfspace_density, dtype=float)[col]
    alpha = np.asarray(bottom.halfspace_attenuation, dtype=float)[col]
    cs = np.asarray(bottom.halfspace_shear_speed, dtype=float)[col]
    alpha_s = np.asarray(bottom.halfspace_shear_attenuation,
                         dtype=float)[col]
    n_pts = r_km.size

    with open(filepath, "w") as f:
        f.write(f"'{type_str}'\n")
        f.write(f"{n_pts}\n")
        for i in range(n_pts):
            # Column order matches bdryMod.f90:200-201 (range_km depth cp cs rho alpha_p alpha_s).
            # The read there is list-directed, so six decimals on every column
            # is a free choice — and it is the one the .env writers make for
            # the same halfspace, so a range-dependent bottom and a
            # range-independent one built from the same BoundaryProperties
            # describe the same seabed rather than two rounded off differently.
            f.write(
                f"{r_km[i]:.6f} {depth[i]:.6f} "
                f"{cp[i]:.6f} {cs[i]:.6f} {rho[i]:.6f} "
                f"{alpha[i]:.6f} {alpha_s[i]:.6f}\n"
            )
        f.write("\n")


def write_ati_file(filepath: Union[str, Path],
                   altimetry: Union[np.ndarray, Altimetry],
                   interp_type: str = "L") -> None:
    """Write a short-format 2-D altimetry file (``.ati``), ranges in km.

    Parameters
    ----------
    filepath : str or Path
        Output path.
    altimetry : ndarray or Altimetry
        ``(N, 2)`` rows of range (m) and surface position (m) positive down,
        written as given; or an :class:`~uacpy.Altimetry`, heights positive up, negated.
    interp_type : str, optional
        ``'L'`` (``'linear'``) or ``'C'`` (``'curvilinear'``), written as the bare letter. Default is ``'L'``.

    Raises
    ------
    ConfigurationError
        Without a code: as :func:`~uacpy.io.write_bty_file`.

    See Also
    --------
    uacpy.io.read_altimetry : Reads the file back.

    Examples
    --------
    >>> import os, tempfile
    >>> import uacpy
    >>> from uacpy.io import read_altimetry, write_ati_file
    >>> crest = uacpy.Altimetry(ranges=[0.0, 100.0], heights=[2.0, -1.0])
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'waves.ati')
    ...     write_ati_file(path, crest)
    ...     print(read_altimetry(path).depths.tolist())
    [-2.0, 1.0]
    """
    if isinstance(altimetry, Altimetry):
        # The carrier's heights are positive up (core/altimetry.py); the
        # .ati column is Bellhop's positive-down z.
        pairs = altimetry.to_pairs()
        pairs[:, 1] = -pairs[:, 1]
        altimetry = pairs
    _write_boundary_2d(filepath, altimetry, interp_type)


def write_bty_3d(filepath: Union[str, Path], X: np.ndarray, Y: np.ndarray,
                 depth: np.ndarray, interp_type: str = "R") -> None:
    """Write a BELLHOP3D bathymetry grid, axes in km and depths in m.

    Kept for planned 3-D support: nothing in the 2-D API writes a 3-D deck.

    Parameters
    ----------
    filepath : str or Path
        Output path, written as given.
    X : ndarray
        The x axis, m, ``(nx,)``, strictly increasing; written in km.
    Y : ndarray
        The y axis, m, ``(ny,)``, strictly increasing; written in km.
    depth : ndarray
        Depths, m, positive down, ``(ny, nx)``: ``depth[iy, ix]`` at ``(X[ix], Y[iy])``.
    interp_type : str, optional
        ``'R'`` regular grid or ``'C'`` curvilinear, not the 2-D letters. Default is ``'R'``.

    Raises
    ------
    ConfigurationError
        Without a code: another ``interp_type``; an axis empty, non-finite, not
        strictly increasing or colliding at the km column's 1 mm (BELLHOP3D
        stops through ``FatalError`` at exit 0); ``depth`` not ``(ny, nx)`` or
        holding a non-finite value.

    See Also
    --------
    uacpy.io.read_boundary_3d : Reads the grid back.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import write_bty_3d
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'seamount.bty')
    ...     write_bty_3d(path, np.array([0.0, 1000.0]), np.array([0.0, 1000.0]),
    ...                  np.array([[100.0, 90.0], [110.0, 95.0]]))
    ...     print(open(path).read().splitlines()[:3])
    ["'R'", '2', '0.000000 1.000000']
    """
    filepath = Path(filepath)

    type_str = str(interp_type).strip().upper()
    if type_str not in ("R", "C"):
        raise ConfigurationError(
            f"write_bty_3d(interp_type={interp_type!r}) is not a 3-D "
            f"interpolation code; BELLHOP3D accepts 'R' (regular grid) or "
            f"'C' (curvilinear) and ERROUTs on anything else "
            f"(bdry3DMod.f90:241-247).",
            remediation="Use 'R' or 'C'. The 2-D 'L'/'C' pair belongs to "
                        "write_bty_file, not here.",
        )

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    _validate_boundary_axis("3-D .bty x axis", X)
    _validate_boundary_axis("3-D .bty y axis", Y)

    nx = X.size
    ny = Y.size
    depth = np.asarray(depth, dtype=float)
    if depth.shape != (ny, nx):
        raise ConfigurationError(
            f"write_bty_3d: depth has shape {depth.shape}, but the axes "
            f"describe a (ny={ny}, nx={nx}) grid. The file holds one row of "
            f"nx depths per y (bdry3DMod.f90:300-301), so the row axis is y.",
            remediation="Pass depth[iy, ix] = depth at (X[ix], Y[iy]); "
                        "transpose an (nx, ny) array before calling.",
        )
    if not np.all(np.isfinite(depth)):
        raise ConfigurationError(
            f"write_bty_3d: depth contains "
            f"{np.count_nonzero(~np.isfinite(depth))} non-finite value(s) of "
            f"{depth.size}. bellhop3d only warns about a NaN in the grid "
            f"(bdry3DMod.f90:310-312) and then propagates it through every "
            f"boundary tangent and normal.",
            remediation="Interpolate or mask the gaps before writing; this "
                        "writer will not substitute a depth you did not "
                        "choose.",
        )

    X_km = m_to_km(X)
    Y_km = m_to_km(Y)
    _check_km_column_resolves("3-D .bty x axis", X_km,
                              engine_ref="bdry3DMod.f90:324")
    _check_km_column_resolves("3-D .bty y axis", Y_km,
                              engine_ref="bdry3DMod.f90:328")

    with open(filepath, "w") as f:
        # One character, like the 2-D writers: btyType is CHARACTER(LEN=2)
        # and TYPE(2:2) is tested with CASE ( 'S', '' ) at
        # bdry3DMod.f90:251-258, so a bare 'R' selects the short format.
        f.write(f"'{type_str}'\n")

        f.write(f"{nx}\n")
        f.write(" ".join(f"{x:.6f}" for x in X_km) + "\n")

        f.write(f"{ny}\n")
        f.write(" ".join(f"{y:.6f}" for y in Y_km) + "\n")

        # One record per y row, in the order bdry3DMod.f90:300-301 reads them.
        for iy in range(ny):
            f.write(" ".join(f"{z:.6f}" for z in depth[iy, :]) + "\n")
