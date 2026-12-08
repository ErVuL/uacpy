"""
Readers for the output of the Collins-style RAM family binaries
uacpy dispatches to (``rams0.5``, ``ramsurf1.5``, ``ramgeo1.5``).

The files read here are:

- ``tl.line`` — ASCII ``range  TL`` rows at the single receiver depth
  ``zr_line`` from row 2 of ``ram.in``, one row per **march** step
  (:func:`read_tl_line`). No uacpy model consumes it — the RAM wrappers
  build their ``Field`` from ``tl.grid`` — but it is the run's own
  single-depth trace, on a finer range axis than the grid, and the cheapest
  cross-check on it. The Collins results carry its path as
  ``metadata['tl_line_file']`` when the work dir survives.
- ``tl.grid`` — unformatted Fortran binary. Record 1 is a single int32
  ``lz`` (number of stored depth points). Records 2..N hold ``lz``
  ``real*8`` TL samples each, one record per range output step.
  uacpy builds the Collins binaries with ``-fdefault-real-8``
  (``install.sh``, both Makefiles), so these are 8 bytes, not the 4 of a
  stock build. The readers take the precision from the first data record's
  length (``4·lz`` or ``8·lz`` bytes), so a stock single-precision
  ``tl.grid`` reads too, returned as float64. The uacpy-patched builds
  additionally write ``pcomplex.bin`` on the same grid.

The readers return a :class:`PeGrid`, which names the quantity its values
are (transmission loss in dB, or the complex PE envelope before the RAM
wrapper's carrier and Hankel phase). The RAM wrapper reads the same files
through :mod:`uacpy.io._parsers` and builds a regular ``Field`` from them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from uacpy.core._export import ExportRecord

from uacpy.io._fortran_records import require_model_output, typed_format_error
from uacpy.io._parsers import parse_pcomplex_grid, parse_tl_grid
from uacpy.core.exceptions import ConfigurationError, FileFormatError


#: The quantities a Collins output file holds, and their units.
PE_QUANTITY_UNITS = {'transmission_loss': 'dB', 'pe_envelope': ''}


@dataclass(frozen=True, eq=False)
class PeGrid(ExportRecord):
    r"""A Collins RAM output file as the ``tl.line``, ``tl.grid`` and ``pcomplex.bin`` readers read it.

    Parameters
    ----------
    quantity : {'transmission_loss', 'pe_envelope'}
        Transmission loss, or the complex PE envelope (not a pressure).
    unit : str
        ``'dB'`` for transmission loss, ``''`` for the envelope.
    ranges : ndarray
        The output ranges, m.
    depths : ndarray or None
        The output depths, m; None for ``tl.line``, whose depth is in ``ram.in``.
    data : ndarray
        Shape ``(n_depths, n_ranges)``, or ``(n_ranges,)`` for ``tl.line``.

    See Also
    --------
    uacpy.io.read_tl_grid : Reads a ``tl.grid`` into this record.

    Examples
    --------
    >>> from uacpy.io import read_tl_line
    >>> with open('tl.line', 'w') as f:
    ...     _ = f.write('10.0 40.0\n20.0 43.0\n')
    >>> grid = read_tl_line('tl.line')
    >>> grid.quantity, grid.unit, grid.data.shape
    ('transmission_loss', 'dB', (2,))
    """

    quantity: str
    unit: str
    ranges: np.ndarray
    depths: Optional[np.ndarray]
    data: np.ndarray

    _ARRAY_FIELDS = ('ranges', 'depths', 'data')
    _XARRAY_FIELDS = {'data': 'data', 'range': 'ranges',
                      'depth': 'depths'}

    def __post_init__(self):
        if PE_QUANTITY_UNITS.get(self.quantity) != self.unit:
            raise ConfigurationError(
                f"PeGrid: quantity {self.quantity!r} with unit "
                f"{self.unit!r}; the quantities and their units are "
                f"{PE_QUANTITY_UNITS}.")
        super().__post_init__()

    def _payload(self):
        dims = ('range',) if self.depths is None else ('depth', 'range')
        return {'data': (self.data, dims, self.unit)}

    def _coords(self):
        coords = {'range': (self.ranges, 'm')}
        if self.depths is not None:
            coords['depth'] = (self.depths, 'm')
        return coords


@typed_format_error
def read_tl_line(filepath: Union[str, Path]) -> PeGrid:
    r"""Read a Collins ``tl.line``, the ``range TL`` rows at the ``ram.in`` line depth.

    Parameters
    ----------
    filepath : str or Path
        The ``tl.line`` file.

    Returns
    -------
    PeGrid
        ``quantity='transmission_loss'`` in ``'dB'``, ``ranges`` in m,
        ``depths`` None (the depth is ``zr_line`` in ``ram.in``), ``data`` ``(n_ranges,)``.

    Raises
    ------
    MissingFileError
        The file is absent.
    FileFormatError
        The file holds no rows (a run that died during setup), or rows that are
        not two columns.

    See Also
    --------
    uacpy.io.read_tl_grid : The range-depth TL grid of the same run.

    Examples
    --------
    >>> from uacpy.io import read_tl_line
    >>> with open('tl.line', 'w') as f:
    ...     _ = f.write('10.0 40.5\n20.0 43.0\n30.0 44.25\n')
    >>> tl = read_tl_line('tl.line')
    >>> tl.ranges.tolist(), tl.data.tolist(), tl.depths
    ([10.0, 20.0, 30.0], [40.5, 43.0, 44.25], None)
    """
    filepath = Path(filepath)
    require_model_output(filepath, 'read_tl_line')

    # ``ndmin=2`` because the default squeezes both a one-row file and a
    # one-column file to the same 1-D array: a stray single-column file would
    # then read as one row of (range, TL) instead of being refused below.
    with warnings.catch_warnings():
        # An empty file is the one case this reader answers with its own
        # typed error below; numpy's UserWarning about it would arrive first
        # and name a numpy frame, so it is dropped here rather than shown
        # alongside the FileFormatError that actually says what to do.
        warnings.filterwarnings('ignore', message='.*input contained no data',
                                category=UserWarning)
        data = np.loadtxt(str(filepath), ndmin=2)
    if data.size == 0:
        raise FileFormatError(
            f"{filepath}: the file holds no rows. RAM writes a (range, TL) "
            f"row once its starting field is built (setup's outpt, "
            f"ramgeo1.5.f:172) and then at every march step dr, ahead of the "
            f"ndr gate of tl.grid (:420-425), so an empty tl.line means the "
            f"run stopped during setup, before its starting field.",
            remediation="Check the binary's own messages for why setup "
                        "stopped; ndr does not gate this file.",
        )
    if data.shape[1] < 2:
        raise FileFormatError(
            f"{filepath}: rows carry {data.shape[1]} column(s); a tl.line "
            f"row is 'range TL' (rams0.5.f:253).",
            remediation="Verify this is the tl.line of a Collins RAM run, "
                        "not another output file.",
        )
    return PeGrid(quantity='transmission_loss', unit='dB',
                  ranges=data[:, 0].astype(float), depths=None,
                  data=data[:, 1].astype(float))


@typed_format_error
def read_tl_grid(
    filepath: Union[str, Path],
    *,
    dr: float,
    range_decimation: int,
    dz: float,
    depth_decimation: int,
    depth_index_offset: int = 0,
) -> PeGrid:
    """Read a Collins ``tl.grid``, the range-depth transmission loss of a RAM run.

    The file carries no axes: they are rebuilt from the ``ram.in`` steps and
    strides passed here.

    Parameters
    ----------
    filepath : str or Path
        The ``tl.grid`` file (unformatted Fortran binary).
    dr : float
        Range step, m, from ``ram.in``; the k-th output range is ``k * dr * range_decimation``.
    range_decimation : int
        Output range stride, the deck's ``ndr``.
    dz : float
        Depth step, m, from ``ram.in``.
    depth_decimation : int
        Output depth stride, the deck's ``ndz``.
    depth_index_offset : int, optional
        Grid index of the first stored depth: 0 for ramsurf and ramgeo, 1 for rams. Default is 0.

    Returns
    -------
    PeGrid
        ``quantity='transmission_loss'`` in ``'dB'``, ``ranges`` and ``depths``
        in m, ``data`` ``(n_depths, n_ranges)``. The k-th depth is
        ``(depth_index_offset + k * depth_decimation - 1) * dz``.

    Raises
    ------
    MissingFileError
        The file is absent.
    FileFormatError
        A file too short for its header, no data record, a record of the wrong
        length, or fewer range records than the run marched.

    Warns
    -----
    IOWarning
        Bytes after the last whole record, dropped as an incomplete range step.

    See Also
    --------
    uacpy.io.read_tl_line : The TL at one depth, every march step.
    uacpy.io.read_pcomplex_grid : The complex envelope of the same grid.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import read_tl_grid
    >>> head = np.array([4, 5, 4], dtype='<i4').tobytes()     # record: lz = 5
    >>> row = np.linspace(40.0, 44.0, 5).tobytes()            # one range step
    >>> mark = np.array([len(row)], dtype='<i4').tobytes()
    >>> with open('tl.grid', 'wb') as f:
    ...     _ = f.write(head + 3 * (mark + row + mark))
    >>> tl = read_tl_grid('tl.grid', dr=10.0, range_decimation=2, dz=2.0,
    ...                   depth_decimation=1)
    >>> tl.data.shape, tl.ranges.tolist(), tl.depths.tolist()
    ((5, 3), [20.0, 40.0, 60.0], [0.0, 2.0, 4.0, 6.0, 8.0])
    """
    ranges, depths, tl = parse_tl_grid(
        filepath, dr=dr, range_decimation=range_decimation, dz=dz,
        depth_decimation=depth_decimation,
        depth_index_offset=depth_index_offset)
    return PeGrid(quantity='transmission_loss', unit='dB', ranges=ranges,
                  depths=depths, data=tl)


@typed_format_error
def read_pcomplex_grid(
    filepath: Union[str, Path],
    *,
    dr: float,
    range_decimation: int,
    dz: float,
    depth_decimation: int,
    depth_index_offset: int = 0,
) -> PeGrid:
    """Read a ``pcomplex.bin``, the complex PE envelope uacpy's Collins builds write.

    The envelope is what ``tl.grid`` takes the magnitude of, divided by
    ``sqrt(r)``, before the carrier and Hankel phase the RAM model applies.

    Parameters
    ----------
    filepath : str or Path
        The ``pcomplex.bin`` file (unformatted Fortran binary).
    dr : float
        Range step, m, as in :func:`~uacpy.io.read_tl_grid`.
    range_decimation : int
        Output range stride, as in :func:`~uacpy.io.read_tl_grid`.
    dz : float
        Depth step, m, as in :func:`~uacpy.io.read_tl_grid`.
    depth_decimation : int
        Output depth stride, as in :func:`~uacpy.io.read_tl_grid`.
    depth_index_offset : int, optional
        Grid index of the first stored depth, as in :func:`~uacpy.io.read_tl_grid`. Default is 0.

    Returns
    -------
    PeGrid
        ``quantity='pe_envelope'``, unit ``''`` (the binary's normalisation),
        axes in m, complex ``data`` ``(n_depths, n_ranges)``; not a pressure.

    Raises
    ------
    MissingFileError
        The file is absent.
    FileFormatError
        As :func:`~uacpy.io.read_tl_grid`.

    Warns
    -----
    IOWarning
        Bytes after the last whole record, dropped as an incomplete range step.

    See Also
    --------
    uacpy.io.read_tl_grid : The transmission loss on the same grid.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import read_pcomplex_grid
    >>> head = np.array([4, 2, 4], dtype='<i4').tobytes()     # record: lz = 2
    >>> row = np.array([1 + 1j, 2 - 1j]).tobytes()            # complex*16
    >>> mark = np.array([len(row)], dtype='<i4').tobytes()
    >>> with open('pcomplex.bin', 'wb') as f:
    ...     _ = f.write(head + 2 * (mark + row + mark))
    >>> env = read_pcomplex_grid('pcomplex.bin', dr=5.0, range_decimation=1,
    ...                          dz=1.0, depth_decimation=1)
    >>> env.quantity, env.data.shape, complex(env.data[1, 0])
    ('pe_envelope', (2, 2), (2-1j))
    """
    ranges, depths, p = parse_pcomplex_grid(
        filepath, dr=dr, range_decimation=range_decimation, dz=dz,
        depth_decimation=depth_decimation,
        depth_index_offset=depth_index_offset)
    return PeGrid(quantity='pe_envelope', unit='', ranges=ranges,
                  depths=depths, data=p)
