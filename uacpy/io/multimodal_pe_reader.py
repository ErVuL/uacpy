"""
Reader for ``multimodal_pe.out``, the field the multimodal PE solver writes
(``uacpy/native/multimodal_pe``).

The file is a Fortran stream, with no record markers: three 4-byte integers
(receiver depths, receiver ranges, basis functions), then 8-byte reals: the
frequency, the depths, the ranges, and the complex pressure, depth varying
fastest.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import FileFormatError
from uacpy.io._fortran_records import require_model_output, typed_format_error


@dataclass(frozen=True, eq=False)
class MultimodalPEFile(ExportRecord):
    """A ``multimodal_pe.out`` as :func:`~uacpy.io.read_multimodal_pe_output` reads it.

    Parameters
    ----------
    frequency : float
        The frequency, Hz.
    n_basis : int
        The number of sine functions the pressure was expanded on.
    depths : ndarray
        The receiver depths, m, shape ``(n_depths,)``.
    ranges : ndarray
        The receiver ranges, m, shape ``(n_ranges,)``.
    pressure : ndarray
        Complex pressure re a unit source at 1 m, ``(n_depths, n_ranges)``,
        an outgoing wave as ``exp(-ikr)``; 0 at range 0.

    See Also
    --------
    uacpy.io.read_multimodal_pe_output : Reads the file into this record.

    Examples
    --------
    >>> import dataclasses
    >>> from uacpy.io import MultimodalPEFile
    >>> [f.name for f in dataclasses.fields(MultimodalPEFile)][:3]
    ['frequency', 'n_basis', 'depths']
    """

    frequency: float
    n_basis: int
    depths: np.ndarray
    ranges: np.ndarray
    pressure: np.ndarray

    _REPR_FIELDS = ('frequency', 'n_basis', 'depths', 'ranges', 'pressure')
    _REPR_UNITS = {'frequency': 'Hz', 'depths': 'm', 'ranges': 'm'}

    _ARRAY_FIELDS = ('depths', 'ranges', 'pressure')
    _XARRAY_FIELDS = {'pressure': 'pressure', 'depth': 'depths',
                      'range': 'ranges'}

    def _payload(self):
        return {'pressure': (self.pressure, ('depth', 'range'), 'Pa')}

    def _coords(self):
        return {'depth': (self.depths, 'm'), 'range': (self.ranges, 'm')}


@typed_format_error
def read_multimodal_pe_output(filepath: Union[str, Path]) -> MultimodalPEFile:
    """Read a ``multimodal_pe.out``, the complex pressure of one multimodal PE run.

    Parameters
    ----------
    filepath : str or Path
        The ``multimodal_pe.out`` file.

    Returns
    -------
    MultimodalPEFile
        The frequency (Hz), the receiver depths and ranges (m), and the complex
        ``pressure`` ``(n_depths, n_ranges)``.

    Raises
    ------
    MissingFileError
        No file at the path (the run may have failed before writing it).
    FileFormatError
        A file whose size is not the one its header announces.

    See Also
    --------
    uacpy.io.write_multimodal_pe_input : Writes the deck of the run.
    uacpy.MultimodalPE : Runs the solver and returns a ``Field``.

    Examples
    --------
    >>> from uacpy.io import read_multimodal_pe_output
    >>> from uacpy.core.exceptions import MissingFileError
    >>> try:
    ...     read_multimodal_pe_output('absent.out')
    ... except MissingFileError:
    ...     print('no such file')
    no such file
    """
    path = Path(filepath)
    require_model_output(path, 'read_multimodal_pe_output')
    raw = path.read_bytes()
    n_depths, n_ranges, n_basis = (
        int(n) for n in np.frombuffer(raw, dtype='=i4', count=3))
    expected = 12 + 8 * (1 + n_depths + n_ranges + 2 * n_depths * n_ranges)
    if min(n_depths, n_ranges, n_basis) < 1 or len(raw) != expected:
        raise FileFormatError(
            f"{path}: {len(raw)} bytes do not hold the {n_depths} depths x "
            f"{n_ranges} ranges the header announces; the file is truncated "
            f"or no multimodal_pe output.")
    values = np.frombuffer(raw, dtype='=f8', offset=12)
    depths, ranges, pressure = np.split(
        values[1:], [n_depths, n_depths + n_ranges])
    return MultimodalPEFile(
        frequency=float(values[0]), n_basis=n_basis,
        depths=depths.copy(), ranges=ranges.copy(),
        pressure=pressure.view(np.complex128).reshape(
            (n_depths, n_ranges), order='F').copy())
