"""
Reader for ``star.out``, the field the STAR solver writes
(``uacpy/native/star``).

The file is a plain stream with no record markers: five 4-byte integers
(receiver depths, receiver ranges, iterations, sections, whether a CUDA device
took part), then 8-byte reals: the frequency, the residual, and the complex
pressure, range varying fastest.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import FileFormatError
from uacpy.io._fortran_records import require_model_output, typed_format_error


@dataclass(frozen=True, eq=False)
class StarFile(ExportRecord):
    """A ``star.out`` as :func:`~uacpy.io.read_star_output` reads it.

    Parameters
    ----------
    frequency : float
        The frequency, Hz.
    n_iterations : int
        Iterations the solver took, in the section that took most.
    n_sections : int
        Sections the range was solved in, one after the other: 1 where the
        whole range fits in memory.
    on_device : bool
        Whether a CUDA device did the bulk of the work.
    residual : float
        Norm of what is left of the wave equation on the slab faces, relative
        to the source.
    pressure : ndarray
        Complex pressure re a unit source at 1 m, ``(n_depths, n_ranges)``, an
        outgoing wave as ``exp(-ikr)``; NaN at a receiver outside the media.

    See Also
    --------
    uacpy.io.read_star_output : Reads the file into this record.

    Examples
    --------
    >>> import dataclasses
    >>> from uacpy.io import StarFile
    >>> [f.name for f in dataclasses.fields(StarFile)]
    ['frequency', 'n_iterations', 'n_sections', 'on_device', 'residual', 'pressure']
    """

    frequency: float
    n_iterations: int
    n_sections: int
    on_device: bool
    residual: float
    pressure: np.ndarray

    _REPR_FIELDS = ('frequency', 'n_iterations', 'n_sections', 'on_device',
                    'residual', 'pressure')
    _REPR_UNITS = {'frequency': 'Hz'}

    _ARRAY_FIELDS = ('pressure',)
    _XARRAY_FIELDS = {'pressure': 'pressure'}

    def _payload(self):
        return {'pressure': (self.pressure, ('depth', 'range'), 'Pa')}


@typed_format_error
def read_star_output(filepath: Union[str, Path]) -> StarFile:
    """Read a ``star.out``, the complex pressure of one STAR run.

    Parameters
    ----------
    filepath : str or Path
        The ``star.out`` file.

    Returns
    -------
    StarFile
        The frequency (Hz), the iterations and residual of the solution, and
        the complex ``pressure`` ``(n_depths, n_ranges)``.

    Raises
    ------
    MissingFileError
        No file at the path (the run may have failed before writing it).
    FileFormatError
        A file whose size is not the one its header announces.

    See Also
    --------
    uacpy.io.write_star_input : Writes the deck of the run.
    uacpy.STAR : Runs the solver and returns a ``Field``.

    Examples
    --------
    >>> from uacpy.io import read_star_output
    >>> from uacpy.core.exceptions import MissingFileError
    >>> try:
    ...     read_star_output('absent.out')
    ... except MissingFileError:
    ...     print('no such file')
    no such file
    """
    path = Path(filepath)
    require_model_output(path, 'read_star_output')
    raw = path.read_bytes()
    n_depths, n_ranges, n_iterations, n_sections, on_device = (
        int(n) for n in np.frombuffer(raw, dtype='=i4', count=5))
    if (min(n_depths, n_ranges) < 1
            or len(raw) != 36 + 16 * n_depths * n_ranges):
        raise FileFormatError(
            f"{path}: {len(raw)} bytes do not hold the {n_depths} depths x "
            f"{n_ranges} ranges the header announces; the file is truncated "
            f"or no STAR output.")
    frequency, residual = np.frombuffer(raw, dtype='=f8', offset=20, count=2)
    return StarFile(
        frequency=float(frequency), n_iterations=n_iterations,
        n_sections=n_sections, on_device=bool(on_device),
        residual=float(residual),
        pressure=np.frombuffer(raw, dtype='=c16', offset=36).reshape(
            (n_depths, n_ranges)).copy())
