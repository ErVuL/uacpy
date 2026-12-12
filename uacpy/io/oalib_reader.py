"""
Acoustics Toolbox / OALIB output-file readers.

One file per shared output format (Kraken, Scooter, SPARC, Bounce,
Bellhop output formats; modes are kept in their own ``modes_reader.py``).

Provides:

* ``.shd`` — :func:`read_shd_file`, :func:`read_shd_bin`,
  :func:`read_shd_asc` (ASCII shade file)
* ``.arr`` — :func:`read_arr_file` (Bellhop arrivals, ASCII or binary)
* ``.ray`` — :func:`read_ray_file` (Bellhop rays, ASCII)
* ``.ssp`` — :func:`read_ssp_2d`, :func:`read_ssp_3d`
* ``.flp`` — :func:`read_flp`, :func:`read_flp3d`
* ``.rts`` — :func:`read_rts_file` (SPARC time series, ASCII; one frequency's
  pressure from it is :func:`uacpy.models.sparc.rts_to_pressure`)

**The 3-D readers are deliberately retained and are not dead code.**
:func:`read_ssp_3d` (BELLHOP3D hexahedral SSP) and :func:`read_flp3d`
(FIELD3D field-parameter deck) are unreachable from the 2-D public API by
design — no uacpy model runs ``bellhop3d`` / ``field3d``, and the 2-D entry
points here refuse 3-D input by name and point at them. They are the
foundation a future 3-D implementer builds on, together with
:func:`~uacpy.io.bathy_io.read_boundary_3d`,
:func:`~uacpy.io.bathy_io.write_bty_3d` and
:func:`~uacpy.io.oalib_writer.write_field3dflp`;
``uacpy/tests/test_io_public_names_without_callers.py`` pins them against a
dead-code sweep proposing their removal.
"""

import re
import warnings
from dataclasses import dataclass

import numpy as np
from pathlib import Path
from typing import Union, Tuple, Dict, NamedTuple, Optional

from uacpy.core._export import ExportRecord
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, FileFormatError, IOWarning,
    UnsupportedFeatureError,
)
from uacpy.core.results import (
    Field, ResultStack, Arrivals, Rays,
)
from uacpy.core.results.field import SHD_FILE_BACKEND
from uacpy.core.ssp import SoundSpeedProfile
from uacpy.io.at_codes import BELLHOP_GRID_TYPE_CODES, option_code
from uacpy.io._fortran_records import (
    DirectAccessFile, _bound_counts, detect_endian, read_fortran_record,
    path_with_default_suffix, read_vector as _read_vector,
    require_model_output, require_user_input,
    typed_format_error,
    fortran_float,
    expand_repeat_counts,
    AXIS_MATCH_RTOL, list_directed_int, nearest_frequency_index,
    read_list_directed_values, split_fortran_tokens, take_tokens,
    strip_fortran_comment as _strip_fortran_comment,
    strip_fortran_quotes as _strip_fortran_quotes)
from uacpy.core.units import km_to_m


def read_shd_file(filepath: Union[str, Path]):
    """Read a single-bearing binary shade file (``.shd``) as a pressure Field.

    The pressure is the engine's own normalisation (``backend='shd file'``,
    ``phase_reference=None``): the models bring it to the package convention
    after reading, so it can differ from a model result in sign, phase and level.

    Parameters
    ----------
    filepath : str or Path
        The file to read.

    Returns
    -------
    Field
        Complex pressure on ``(depth, range)``, ``'frequency'`` last for several
        frequencies, a leading ``'source_depth'`` axis for several source depths.
        An irregular file gives ``(range,)``, its paired depths in
        ``aux_coords['receiver_depth']``.

    Raises
    ------
    MissingFileError
        ``file.missing``: no file at the path.
    FileFormatError
        No frequency, an irregular file with unpaired depths and ranges, a record
        length that disagrees with the header, truncated pressure data.
    UnsupportedFeatureError
        ``feature.unsupported``: several bearings, several source positions, or
        a BELLHOP3D irregular grid: read them with
        :func:`~uacpy.io.read_shd_bin`.

    Warns
    -----
    FallbackWarning
        As :func:`~uacpy.io.read_shd_bin`.

    See Also
    --------
    uacpy.io.read_shd_bin : The raw header and pressure cube.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.io import read_shd_file
    >>> try:
    ...     read_shd_file('run.shd')
    ... except uacpy.MissingFileError as err:
    ...     print(type(err).__name__)
    MissingFileError
    """
    filepath = path_with_default_suffix(filepath, '.shd')
    shd = read_shd_bin(str(filepath))

    freqs = np.asarray(shd.frequencies, dtype=float)
    nfreq = len(freqs)
    if nfreq == 0:
        raise FileFormatError(
            f"read_shd_file: {filepath} declares zero frequencies; the .shd "
            f"file is malformed (every Acoustics-Toolbox writer emits at "
            f"least one frequency record)."
        )
    pressure = shd.pressure                  # (Ntheta, Nsz, Nrz, Nrr)
    # The receiver-bearing axis is a first-class .shd dimension
    # (misc/RWSHDFile.f90:105,107; BELLHOP3D writes Ntheta record blocks per
    # source, Bellhop/bellhop3D.f90:405-411). A Field carries no bearing axis,
    # so refuse rather than return plane 0 as if it were the whole file.
    n_theta = np.atleast_1d(np.asarray(shd.bearings_deg, dtype=float)).size
    if n_theta > 1:
        raise UnsupportedFeatureError(
            'read_shd_file',
            f"{filepath} carries {n_theta} receiver bearings; this wrapper "
            f"returns single-bearing fields only",
            alternatives=[
                "read_shd_bin(filepath) for the full "
                "(Ntheta, Nsz, Nrz, Nrr) pressure cube, then build the result "
                "from it",
            ],
            alternatives_label='readers',
        )

    # A file with several source (x, y) positions holds one pressure cube
    # per position; read_shd_bin without xs=/ys= returns only slot (0, 0),
    # so returning a Field here would silently present one source's field
    # as the whole file.
    n_sx = np.atleast_1d(np.asarray(shd.source_x, dtype=float)).size
    n_sy = np.atleast_1d(np.asarray(shd.source_y, dtype=float)).size
    if n_sx > 1 or n_sy > 1:
        raise UnsupportedFeatureError(
            'read_shd_file',
            f"{filepath} carries Nsx={n_sx} x Nsy={n_sy} source positions; "
            f"this wrapper returns fields for a single source position only",
            alternatives=[
                "read_shd_bin(filepath, xs=..., ys=...) once per source "
                "position and build the result from each cube",
            ],
            alternatives_label='readers',
        )

    source_depths = np.atleast_1d(np.asarray(shd.source_depths, dtype=float))
    irregular = shd.plot_type.strip() == 'irregular'
    receiver_depths = np.atleast_1d(np.asarray(shd.receiver_depths,
                                               dtype=float))
    receiver_ranges = np.atleast_1d(np.asarray(shd.receiver_ranges,
                                               dtype=float))
    if irregular and receiver_depths.size != receiver_ranges.size:
        # Bellhop/ReadEnvironmentBell.f90:414 ERROUTs unless NRz == NRr for
        # RunType(5:5)='I', so the two header counts must pair up.
        raise FileFormatError(
            f"read_shd_file: {filepath} declares PlotType 'irregular' but "
            f"carries {receiver_depths.size} receiver depths against "
            f"{receiver_ranges.size} receiver ranges; an irregular grid pairs "
            f"them one-to-one."
        )

    # A BELLHOP3D irregular file holds Nrz records per (bearing, source
    # depth) (bellhop3D.f90:405-410), which read_shd_bin returns as Nrz cube
    # rows; a Field carries one paired receiver axis, so refuse rather than
    # return row 0 as if it were the whole file.
    if irregular and pressure.shape[2] > 1:
        raise UnsupportedFeatureError(
            'read_shd_file',
            f"{filepath} is a BELLHOP3D irregular-grid file carrying "
            f"{pressure.shape[2]} receiver rows per source depth; this "
            f"wrapper returns the single paired receiver row of a 2-D "
            f"irregular file only",
            alternatives=[
                "read_shd_bin(filepath) returns the full "
                "(Ntheta, Nsz, Nrz, Nrr) cube",
            ],
            alternatives_label='readers',
        )

    if nfreq > 1:
        # One read per frequency slab, stacked on a trailing frequency axis:
        # (Ntheta, Nsz, Nrz, Nrr, Nfreq). The multi-source and bearing
        # refusals above run first, so every slab is the 2-D layout.
        pressure = np.stack(
            [shd.pressure]
            + [read_shd_bin(str(filepath), frequency=float(f)).pressure
               for f in freqs[1:]],
            axis=-1)
        freq_coords = {'frequency': freqs}
    else:
        freq_coords = {}

    # (Nsz, ...) with the bearing plane dropped; one source depth keeps no
    # axis for it.
    data = pressure[0, :, 0, ...] if irregular else pressure[0]
    source_axis = ({'source_depth': source_depths}
                   if source_depths.size > 1 else {})
    if source_depths.size == 1:
        data = data[0]
    if irregular:
        return Field(
            data=data,
            coords={**source_axis, 'range': receiver_ranges, **freq_coords},
            model='', backend=SHD_FILE_BACKEND,
            source_depths=source_depths,
            frequencies=freqs,
            aux_coords={'receiver_depth': ('range', receiver_depths)},
        )
    return Field(
        data=data,
        coords={**source_axis, 'depth': receiver_depths,
                'range': receiver_ranges, **freq_coords},
        model='', backend=SHD_FILE_BACKEND,
        source_depths=source_depths,
        frequencies=freqs,
    )


#: How much record padding a strided ``.shd`` pressure read may transfer
#: before the seek loop — which skips that padding — is the cheaper reader.
#: A file with many receiver depths and few ranges pads every record several
#: times over, and the two are within a factor of a few once the file is in
#: page cache, so the budget is about what a cold read pulls off disk.
_SHD_STRIDE_PADDING_BUDGET_BYTES = 64 << 20

#: How much of the record run the strided read holds in one buffer. The run is
#: taken in slices of this size so the temporary stays bounded however large
#: the block is.
_SHD_STRIDE_CHUNK_BYTES = 32 << 20


def _read_shd_pressure_rows(fid, filename, first_record, n_rows, recl,
                            n_range, f4):
    """The ``n_rows`` pressure records that start at record ``first_record``.

    Returns an ``(n_rows, n_range)`` complex64 array. Record ``k`` of the run
    begins at byte ``(first_record + k) * 4 * recl`` — ``first_record`` is
    0-based, i.e. Fortran ``REC - 1`` — and opens with ``2 * n_range``
    interleaved real/imaginary REAL*4 words. Whatever follows them in the
    record is the padding ``LRecl = MAX( 41, 2*Nfreq, 2*Ntheta, 2*NSx, 2*NSy,
    NSz, NRz, 2*NRr )`` leaves when a header quantity other than ``2*NRr`` sets
    the record length (``misc/RWSHDFile.f90:100``).

    Both writers step ``IRec`` by one per record with no skip and no reorder
    (``KrakenField/field.f90:227``, ``Bellhop/bellhop.f90:323-326``), so the
    run is gap-free and one strided read replaces one seek per row. That read
    also moves the padding a per-row seek skips, so it is taken only while the
    extra bytes stay under :data:`_SHD_STRIDE_PADDING_BUDGET_BYTES`.

    **The two paths are equivalent and neither is dead.** They decode the
    same bytes into the same array; the budget picks between them on I/O
    cost alone, never on correctness. A file with many receiver depths and
    few ranges pads every record several times over, and there the seek
    loop reads strictly less. Keep both:
    ``uacpy/tests/test_reader_block_reads.py`` pins the equality by forcing
    the budget to zero and comparing the two decodes of one file
    (``test_shd_padding_beyond_the_stride_budget_reads_the_same_samples``),
    so a sweep that finds the strided path sufficient meets that test.
    """
    rec_bytes = 4 * recl
    payload_bytes = 8 * n_range
    if rec_bytes < payload_bytes:
        raise FileFormatError(
            f"{filename}: the header asks for {n_range} ranges "
            f"({payload_bytes} bytes of pressure per record) but the file's "
            f"record length is {rec_bytes} bytes; LRecl is at least 2*NRr "
            f"words (misc/RWSHDFile.f90:100), so the two disagree."
        )
    rows = np.empty((n_rows, n_range), dtype=np.complex64)

    if n_rows * (rec_bytes - payload_bytes) > _SHD_STRIDE_PADDING_BUDGET_BYTES:
        for k in range(n_rows):
            fid.seek((first_record + k) * rec_bytes, 0)
            temp = np.fromfile(fid, dtype=f4, count=2 * n_range)
            if temp.size < 2 * n_range:
                raise FileFormatError(
                    f"{filename}: truncated pressure data — record "
                    f"{first_record + k} carries {temp.size} of the "
                    f"{2 * n_range} REAL*4 words its header promises."
                )
            rows[k].real = temp[0::2]
            rows[k].imag = temp[1::2]
        return rows

    row_dt = np.dtype({
        'names': ['iq'],
        'formats': [(f4, (2 * n_range,))],
        'itemsize': rec_bytes,
    })
    step = max(1, _SHD_STRIDE_CHUNK_BYTES // rec_bytes)
    for start in range(0, n_rows, step):
        count = min(step, n_rows - start)
        fid.seek((first_record + start) * rec_bytes, 0)
        raw = fid.read(count * rec_bytes)
        # A DIRECT-access file pads its final record out to RECL, but one
        # trimmed at the end of the last payload still holds every sample a
        # per-row read would have taken; anything shorter is truncated.
        if len(raw) < (count - 1) * rec_bytes + payload_bytes:
            raise FileFormatError(
                f"{filename}: truncated pressure data — expected {count} "
                f"records of {rec_bytes} bytes from record "
                f"{first_record + start}, got {len(raw)} bytes."
            )
        iq = np.frombuffer(raw.ljust(count * rec_bytes, b'\x00'),
                           dtype=row_dt, count=count)['iq']
        block = rows[start:start + count]
        block.real = iq[:, 0::2]
        block.imag = iq[:, 1::2]
    return rows


class ShdHeader(NamedTuple):
    """Records 1-3 of a ``.shd``-layout file (``misc/RWSHDFile.f90:103-110``):
    the title, the 10-character ``PlotType`` as written, the seven counts
    ``(Nfreq, Ntheta, NSx, NSy, NSz, NRz, NRr)``, ``freq0`` and ``atten``."""

    title: str
    plot_type: str
    counts: Tuple[int, int, int, int, int, int, int]
    freq0: float
    atten: float


@dataclass(frozen=True, eq=False)
class ShdFile(ExportRecord):
    """A shade file as the ``.shd`` readers read it: header, axes and one frequency's pressure.

    Parameters
    ----------
    title : str
        The run title.
    plot_type : str
        The ``PlotType`` record, blanks kept (``'rectilin  '``, ``'irregular '``, …).
    frequencies : ndarray
        Every frequency in the file, Hz.
    source_frequency : float
        The header's ``freq0``, Hz.
    stabilizing_attenuation : float
        The header's ``atten``, 1/m: SCOOTER's contour offset, 0 from the others.
    bearings_deg : ndarray
        Receiver bearings, degrees.
    source_x : ndarray or None
        Source x positions, m; None from an ASCII file.
    source_y : ndarray or None
        Source y positions, m; None from an ASCII file.
    source_depths : ndarray
        Source depths, m.
    receiver_depths : ndarray
        Receiver depths, m, paired with the ranges on an ``'irregular '`` file.
    receiver_ranges : ndarray
        Receiver ranges, m.
    pressure : ndarray
        Complex, ``(n_bearings, n_source_depths, n_rows, n_ranges)``, as written; one row on an irregular file.
    pressure_frequency : float or None
        The frequency ``pressure`` holds, Hz; None when the file declares none.

    See Also
    --------
    uacpy.io.read_shd_bin : Reads a binary file into this record.

    Examples
    --------
    >>> import dataclasses
    >>> from uacpy.io import ShdFile
    >>> [f.name for f in dataclasses.fields(ShdFile)][:3]
    ['title', 'plot_type', 'frequencies']
    """

    title: str
    plot_type: str
    frequencies: np.ndarray
    source_frequency: float
    stabilizing_attenuation: float
    bearings_deg: np.ndarray
    source_x: Optional[np.ndarray]
    source_y: Optional[np.ndarray]
    source_depths: np.ndarray
    receiver_depths: np.ndarray
    receiver_ranges: np.ndarray
    pressure: np.ndarray
    pressure_frequency: Optional[float]

    _REPR_FIELDS = ('title', 'frequencies', 'source_depths', 'receiver_depths',
                    'receiver_ranges', 'pressure')
    _REPR_UNITS = {'frequencies': 'Hz', 'source_depths': 'm',
                   'receiver_depths': 'm', 'receiver_ranges': 'm'}

    _ARRAY_FIELDS = ('frequencies', 'bearings_deg', 'source_x', 'source_y',
                     'source_depths', 'receiver_depths', 'receiver_ranges',
                     'pressure')
    _XARRAY_FIELDS = {'pressure': 'pressure', 'bearing_deg': 'bearings_deg',
                      'source_depth': 'source_depths',
                      'range': 'receiver_ranges',
                      'receiver_depth': 'receiver_depths'}

    def _payload(self):
        return {'pressure': (self.pressure,
                             ('bearing_deg', 'source_depth', 'row', 'range'),
                             '')}

    def _coords(self):
        coords = {'bearing_deg': (self.bearings_deg, 'deg'),
                  'source_depth': (self.source_depths, 'm'),
                  'range': (self.receiver_ranges, 'm')}
        # The receiver depths label the 'row' axis of a rectilinear file
        # and pair with the ranges of an irregular one (one row); a file
        # whose depths match neither keeps them on an axis of their own.
        depths = np.asarray(self.receiver_depths)
        n_rows, n_ranges = np.shape(self.pressure)[2:4]
        if depths.size == n_rows:
            coords['receiver_depth'] = (depths, 'm', 'row')
        elif depths.size == n_ranges:
            coords['receiver_depth'] = (depths, 'm', 'range')
        else:
            coords['receiver_depth'] = (depths, 'm')
        return coords


def read_shd_header(daf: DirectAccessFile) -> ShdHeader:
    """The header records of a ``.shd``-layout file open as ``daf``: the
    ``.shd`` itself and the ``.grn`` SCOOTER and SPARC write through the same
    ``WriteHeader``. Record 1 holds ``LRecl`` then the 80-character title,
    record 2 ``PlotType``, record 3 the seven counts and two ``REAL(KIND=8)``.
    The title is stripped; ``PlotType`` keeps its blanks."""
    daf.seek(0, offset=4)
    title = daf.text(80).strip()
    daf.seek(1)
    plot_type = daf.text(10)
    daf.seek(2)
    counts = tuple(daf.integer() for _ in range(7))
    return ShdHeader(title, plot_type, counts, daf.real8(), daf.real8())


def _shd_header_counts(daf: DirectAccessFile) -> Tuple[int, ...]:
    """The seven record-3 counts of a ``.shd``-layout header, which confirm
    the byte order :class:`DirectAccessFile` reads its record length in."""
    return read_shd_header(daf).counts


@typed_format_error
def read_shd_bin(
    filepath: str,
    *,
    xs: Optional[float] = None,
    ys: Optional[float] = None,
    frequency: Optional[float] = None,
) -> ShdFile:
    """Read a binary shade file (``.shd``): header, axes and one frequency's pressure cube.

    Parameters
    ----------
    filepath : str
        The file to read.
    xs : float, optional
        Source x, m: with ``ys``, read the source nearest that point. Default is None: the first source.
    ys : float, optional
        Source y, m, given with ``xs``. Default is None.
    frequency : float, optional
        Frequency, Hz: the nearest one in the file is read. Default is None: the first.

    Returns
    -------
    ShdFile
        Positions in m, ``pressure`` ``(Ntheta, Nsz, Nrz, Nrr)`` (``Nrz = 1`` on
        a 2-D irregular file) at ``pressure_frequency``, as written, exact zeros included.

    Raises
    ------
    MissingFileError
        No file at the path.
    ConfigurationError
        Without a code: ``xs`` without ``ys`` or the reverse.
    FileFormatError
        A record length that disagrees with the header, truncated pressure data.

    Warns
    -----
    FallbackWarning
        No source or frequency in the file at the one asked (the nearest is
        read); several source positions and no ``xs``/``ys``; ``frequency``
        on a multi-source-position file.

    See Also
    --------
    uacpy.io.read_shd_file : The same file as a Field.

    Examples
    --------
    >>> import uacpy
    >>> from uacpy.io import read_shd_bin
    >>> try:
    ...     read_shd_bin('run.shd')
    ... except uacpy.MissingFileError as err:
    ...     print(type(err).__name__)
    MissingFileError
    """
    filepath = path_with_default_suffix(filepath, '.shd')
    require_model_output(filepath, 'read_shd_bin')

    with open(filepath, "rb") as fid:
        daf = DirectAccessFile(fid, source=f'read_shd_bin:{filepath}',
                               header_counts=_shd_header_counts)
        f4, f8 = daf.f4, daf.f8

        # .shd is a Fortran DIRECT-access file whose logical record length is
        # counted in 4-byte words, not bytes: misc/RWSHDFile.f90:100 sets
        # LRecl = MAX( 41, 2*Nfreq, 2*Ntheta, 2*NSx, 2*NSy, NSz, NRz, 2*NRr )
        # ("words/record") and :102 opens the file with RECL = 4 * LRecl. Record
        # n therefore begins at byte (n - 1) * 4 * recl — the offset every seek
        # below computes. Header records (misc/RWSHDFile.f90:103-114):
        #   1  LRecl (i4) then Title, CHARACTER*80 (= 40 words, whence MAX(41,…))
        #   2  PlotType, CHARACTER*10
        #   3  Nfreq Ntheta NSx NSy NSz NRz NRr (i4) then freq0, atten (f8)
        #   4  freqVec  5  theta  6  Sx  7  Sy  8  Sz  9  Rz  10  Rr
        # The doubled terms of the LRecl formula are the REAL(KIND=8) vectors;
        # NSz and NRz enter undoubled because Sz and Rz are REAL(KIND=4)
        # (misc/SourceReceiverPositions.f90:22-27) — which is why those two
        # alone are read as f4 here. Records 11.. hold the pressure, one row of
        # NRr default-kind COMPLEX (two f4 words apiece) per receiver depth.
        recl = daf.record_words
        header = read_shd_header(daf)
        title, PlotType = header.title, header.plot_type
        Nfreq, Ntheta, Nsx, Nsy, Nsz, Nrz, Nrr = header.counts
        freq0, atten = header.freq0, header.atten
        # Receivers per range record. For PlotType 'irregular ' the receivers
        # are the paired coordinates (Rz(i), Rr(i)) and exactly one row of NRr
        # samples is written per source depth (Bellhop/bellhop.f90:202-206,
        # :323-326), so Nrz indexes the same paired list as Nrr and must not
        # enter the on-disk sample count.
        Nrcvrs_per_range = 1 if PlotType.strip() == "irregular" else Nrz
        file_size = daf.file_size
        # ...but only 2-D BELLHOP strides an irregular grid that way.
        # BELLHOP3D shares ReadEnvironmentBell, so it writes the same
        # ``'irregular '`` PlotType, sets ``NRz_per_range = 1``
        # (bellhop3D.f90:166) — and then never uses it: its record index is
        # ``Pos%NRz`` in every term (bellhop3D.f90:405-410), against 2-D's
        # ``NRz_per_range * (is - 1)`` (bellhop.f90:323). An irregular 3-D file
        # therefore holds Nrz records per (bearing, source depth) where this
        # reader expected one, so every block after the first decoded the wrong
        # record. The two layouts differ in total record count, so the file
        # itself settles which one it is rather than a guess from Ntheta (a
        # 3-D run may carry a single bearing).
        if PlotType.strip() == "irregular" and Nrz > 1 and recl > 0:
            n_records = max(0, file_size // (4 * recl) - 10)
            per_block = Nfreq * Ntheta * Nsz
            if per_block > 0 and n_records >= per_block * Nrz:
                Nrcvrs_per_range = Nrz
        # Record 9 holds Nrz REAL*4 receiver depths (misc/RWSHDFile.f90:113),
        # so that count alone is bounded by file_size // 4.
        _bound_counts(filepath, file_size, 4, Nrz=Nrz)
        # The pressure cube is sized straight off the remaining header words;
        # one complex sample occupies 8 bytes on disk, so no count and no
        # product of counts can exceed file_size // 8.
        _bound_counts(filepath, file_size, 8,
                      Nfreq=Nfreq, Ntheta=Ntheta, Nsx=Nsx, Nsy=Nsy,
                      Nsz=Nsz, Nrz_per_range=Nrcvrs_per_range, Nrr=Nrr)
        freqVec = daf.vector(3, f8, Nfreq)
        theta = daf.vector(4, f8, Ntheta)
        if PlotType[:2] != "TL":
            s_x = daf.vector(5, f8, Nsx)
            s_y = daf.vector(6, f8, Nsy)
        else:
            # Compressed FIELD3D 'TL' layout: records 6 and 7 carry only the
            # first and last source coordinate (misc/RWSHDFile.f90:126-127),
            # the grid between them being uniform.
            s_x_lim = daf.vector(5, f8, 2)
            s_x = np.linspace(s_x_lim[0], s_x_lim[1], Nsx)
            s_y_lim = daf.vector(6, f8, 2)
            s_y = np.linspace(s_y_lim[0], s_y_lim[1], Nsy)
        s_z = daf.vector(7, f4, Nsz)
        r_z = daf.vector(8, f4, Nrz)
        r_r = daf.vector(9, f8, Nrr)
        # Every (bearing, source depth, receiver depth) of one slab is one
        # record of the gap-free run _read_shd_pressure_rows walks.
        rows_per_slab = Ntheta * Nsz * Nrcvrs_per_range
        # Select ONE frequency slice. The returned pressure cube is always
        # single-frequency (the slice pressure_frequency); a broadband caller
        # must pass frequency= per frequency, never treat the pressure as a
        # multi-frequency cube. NB: only the standard 2D path (xs is None)
        # carries a frequency axis in the record stream (KrakenField/field.f90
        # stacks frequency
        # outermost). The 3D / irregular multi-source path (xs given) is written
        # one frequency per file (bellhop3D.f90: iRec has no frequency stride),
        # so there is no frequency to select there.
        if (xs is None) != (ys is None):
            raise ConfigurationError(
                f"read_shd_bin: xs= and ys= select one source position "
                f"together; got only {'xs' if ys is None else 'ys'}.",
                remediation="Pass both, or neither for the (0, 0) slot.")
        if xs is None:
            ifreq = 0
            if frequency is not None:
                ifreq = nearest_frequency_index(freqVec, frequency,
                                                'read_shd_bin')
            if Nsx > 1 or Nsy > 1:
                warnings.warn(
                    f"read_shd_bin: file has Nsx={Nsx}, Nsy={Nsy} source "
                    "positions but no xs=/ys= selector was given; "
                    "returning the (0, 0) slot only. Pass xs=, ys= "
                    "to choose another.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
                )
            # Records after the 10 header ones run frequency-major, then
            # bearing, then source depth, then receiver depth — the nesting the
            # writers step through one record at a time: KrakenField/field.f90
            # resets iRec to 10 on the first frequency (:179) and bumps it once
            # per (source depth, receiver depth) inside its frequency loop
            # (:227), and Bellhop/bellhop.f90:323-326 lands on the same index
            # via ``IRec = 10 + NRz_per_range * ( is - 1 )``. The whole
            # frequency slab is therefore one run of ``rows_per_slab``
            # consecutive records starting at the 0-based index below.
            pressure = _read_shd_pressure_rows(
                fid, filepath, 10 + ifreq * rows_per_slab, rows_per_slab,
                recl, Nrr, f4,
            ).reshape(Ntheta, Nsz, Nrcvrs_per_range, Nrr)
            freq_label = float(freqVec[ifreq]) if len(freqVec) else None

        else:
            # 3D / irregular multi-source files are single-frequency (no frequency
            # stride in the record index), so frequency= cannot select a slice
            # here; it is only compared with the one frequency read.
            if frequency is not None and len(freqVec) > 1:
                warnings.warn(
                    "read_shd_bin: frequency selection (frequency=) is not supported "
                    "for multi-source-position (3D/irregular) shade files, which "
                    "carry a single frequency; returning freqVec[0].",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
                )
            elif frequency is not None:
                nearest_frequency_index(freqVec, frequency, 'read_shd_bin')
            # Sx/Sy are metres on disk: ReadSxSy reads them as 'km' and
            # ReadVector scales by 1000 before WriteHeader runs
            # (misc/SourceReceiverPositions.f90:87-88, :277).
            x_diff = np.abs(s_x - float(xs))
            idxX = np.argmin(x_diff)
            y_diff = np.abs(s_y - float(ys))
            idxY = np.argmin(y_diff)
            if (x_diff[idxX] > AXIS_MATCH_RTOL * max(abs(float(xs)), 1.0)
                    or y_diff[idxY] > AXIS_MATCH_RTOL * max(abs(float(ys)),
                                                            1.0)):
                warnings.warn(
                    f"read_shd_bin: the file holds no source at (xs, ys) = "
                    f"({float(xs):g}, {float(ys):g}) m; the closest, "
                    f"({float(s_x[idxX]):g}, {float(s_y[idxY]):g}) m, is read.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)

            # Source x/y replace frequency as the outer strides here:
            # Bellhop/bellhop3D.f90:407-410 builds exactly this index, so the
            # slab of one source position is again one consecutive run.
            pressure = _read_shd_pressure_rows(
                fid, filepath,
                10 + (int(idxX) * Nsy + int(idxY)) * rows_per_slab,
                rows_per_slab, recl, Nrr, f4,
            ).reshape(Ntheta, Nsz, Nrcvrs_per_range, Nrr)
            freq_label = float(freqVec[0]) if len(freqVec) else None

    return ShdFile(
        title=title, plot_type=PlotType, frequencies=freqVec,
        source_frequency=freq0, stabilizing_attenuation=atten,
        bearings_deg=theta, source_x=s_x, source_y=s_y, source_depths=s_z,
        receiver_depths=r_z, receiver_ranges=r_r, pressure=pressure,
        pressure_frequency=freq_label,
    )



@typed_format_error
def read_shd_asc(filepath: Union[str, Path]) -> ShdFile:
    r"""Read an ASCII shade file, the text sibling of the binary ``.shd``.

    Parameters
    ----------
    filepath : str or Path
        The file, conventionally ``.shd.asc``.

    Returns
    -------
    ShdFile
        As :func:`~uacpy.io.read_shd_bin` returns it: ``source_x`` and
        ``source_y`` None, ``pressure`` ``(1, 1, Nrd, Nrr)``, positions as
        written (m).

    Raises
    ------
    MissingFileError
        ``file.missing``: the file is absent.
    FileFormatError
        A declared count not positive, or a pressure block that ends early.
    UnsupportedFeatureError
        ``feature.unsupported``: ``Nfreq``, ``Ntheta`` or ``Nsd`` above one: no producer establishes the order of several blocks.

    See Also
    --------
    uacpy.io.read_shd_bin : The binary sibling.

    Examples
    --------
    >>> from uacpy.io import read_shd_asc
    >>> rows = ['demo', 'rectilin  ', '1 1 1 2 3 100.0 0.0', '100.0', '0.0',
    ...         '50.0', '10.0 20.0', '100.0 200.0 300.0',
    ...         '1 0 2 0 3 0', '4 0 5 0 6 0']
    >>> with open('run.shd.asc', 'w') as f:
    ...     _ = f.write('\n'.join(rows) + '\n')
    >>> shd = read_shd_asc('run.shd.asc')
    >>> shd.pressure.shape, complex(shd.pressure[0, 0, 1, 2])
    ((1, 1, 2, 3), (6+0j))
    """
    # read_shd.m:58-68 takes an ASCII shade file by its last three
    # characters, 'asc' (or the fixed name ASCFIL).
    filepath = path_with_default_suffix(filepath, '.asc')
    require_model_output(filepath, 'read_shd_asc')

    with open(filepath, "r") as fid:
        title = fid.readline().rstrip("\n")
        plot_type = fid.readline().rstrip("\n")
        # Everything after the two title lines is one ``fscanf`` stream in the
        # reference reader, so record boundaries carry no meaning: tokenise
        # the remainder and walk it.
        tokens = list(expand_repeat_counts(
            fid.read().replace(',', ' ').split()))

    cursor = 0
    header, cursor = take_tokens(tokens, cursor, 7,
                                 "Nfreq Ntheta Nsd Nrd Nrr freq0 atten",
                                 filepath)
    n_freq, n_theta, n_sd, n_rd, n_rr = (int(float(t)) for t in header[:5])
    freq0 = fortran_float(header[5])
    atten = fortran_float(header[6])

    counts = {'Nfreq': n_freq, 'Ntheta': n_theta, 'Nsd': n_sd,
              'Nrd': n_rd, 'Nrr': n_rr}
    non_positive = {k: v for k, v in counts.items() if v <= 0}
    if non_positive:
        raise FileFormatError(
            f"read_shd_asc: {filepath} declares {non_positive}; every axis "
            f"length on the header record must be positive.",
            remediation="Check the count record — a truncated or misaligned "
                        "file reads the wrong tokens as the counts.",
        )

    if n_freq > 1 or n_theta > 1 or n_sd > 1:
        raise UnsupportedFeatureError(
            'read_shd_asc',
            f"Nfreq={n_freq}, Ntheta={n_theta}, Nsd={n_sd} — the ASCII shade "
            f"format carries one pressure block after the axes, and no "
            f"shipped program writes a multi-block one, so the order the "
            f"extra blocks would follow is not established by any producer "
            f"uacpy can read. Returning the first block as the whole field "
            f"would silently drop the rest",
            alternatives=["read_shd_bin (the binary .shd, which does carry "
                          "every frequency, bearing and source depth)"],
        )

    def _axis(n, what):
        nonlocal cursor
        values, cursor = take_tokens(tokens, cursor, n, what, filepath)
        return np.array([fortran_float(v) for v in values], dtype=float)

    freq_vec = _axis(n_freq, f"{n_freq} frequencies")
    theta = _axis(n_theta, f"{n_theta} bearings")
    s_z = _axis(n_sd, f"{n_sd} source depths")
    r_z = _axis(n_rd, f"{n_rd} receiver depths")
    r_r = _axis(n_rr, f"{n_rr} receiver ranges")

    # Nrd groups of Nrr interleaved (Re, Im) pairs: read_shd_asc.m fills a
    # [2*Nrr, Nrd] Fortran-order matrix and then takes the odd rows as the
    # real part and the even rows as the imaginary part, transposed.
    block = _axis(2 * n_rr * n_rd,
                  f"{n_rd} x {n_rr} interleaved (Re, Im) pressure pairs")
    block = block.reshape(n_rd, n_rr, 2)
    pressure = (block[:, :, 0] + 1j * block[:, :, 1])[None, None, :, :]

    return ShdFile(
        title=title, plot_type=plot_type, frequencies=freq_vec,
        source_frequency=freq0, stabilizing_attenuation=atten,
        bearings_deg=theta, source_x=None, source_y=None, source_depths=s_z,
        receiver_depths=r_z, receiver_ranges=r_r, pressure=pressure,
        pressure_frequency=float(freq_vec[0]),
    )


#: ``AddArr``'s bracketing-pair tolerance (``Bellhop/ArrMod.f90:8``):
#: two arrivals at one receiver merge iff ``omega * |Δdelay| < 0.05``
#: (complex delay, so the imaginary part participates) **and**
#: ``|Δphase| < 0.05`` rad (``ArrMod.f90:44-45``).
_ADDARR_PHASE_TOL = 0.05

def _merge_bracketing_pairs(omega, amps, phases, delays_r, delays_i,
                            src_angs, rcv_angs, n_tops, n_bots):
    """Apply sequential Bellhop's ``AddArr`` pair-merge to one receiver cell.

    Sequential Bellhop merges the two bracketing rays of an eigenray pair
    into one arrival as it stores them; bellhopcuda vendors the identical
    rule (``src/arrivals.hpp:35-38``) but gates it off for multithread/GPU
    runs (``src/arrivals.hpp:113-118``), so those backends write every
    contribution unmerged. This reproduces the merge from the file's
    records, making the read result backend-invariant with sequential
    Fortran as the reference.

    Records are visited in ``(source_angle_deg, delay)`` order — sequential
    Bellhop traces rays in launch-angle order, so that is the order
    ``AddArr`` received them in — and each record is tested against the
    **last kept** record under :data:`_ADDARR_PHASE_TOL`. A merge adds the
    amplitudes and amplitude-weights the complex delay and both angles;
    phase and bounce counts keep the first record's values
    (``ArrMod.f90:74-81``). The on-disk amplitudes carry the spreading
    factor, which is constant within one receiver cell
    (``ArrMod.f90:103-110``), so the weights equal ``AddArr``'s internal
    ones. ``MaxNArr`` weakest-replacement (``ArrMod.f90:49-59``) is not
    emulated: the file already holds only the records Bellhop kept.

    Parameters are the eight per-arrival arrays of one receiver cell, with
    ``phases`` in radians, the unit the reader stores (``AddArr`` compares
    phase in radians, ``ArrMod.f90:45``; the file column is degrees,
    ``ArrMod.f90:120``). Returns the eight arrays merged, in visit order.
    """
    order = np.lexsort((delays_r, src_angs))
    kept = []
    for idx in order:
        if kept:
            last = kept[-1]
            d_delay = np.hypot(delays_r[idx] - last[2],
                               delays_i[idx] - last[3])
            d_phase = abs(phases[idx] - last[1])
            if (omega * d_delay < _ADDARR_PHASE_TOL
                    and d_phase < _ADDARR_PHASE_TOL):
                amp_tot = last[0] + amps[idx]
                w1 = last[0] / amp_tot
                w2 = amps[idx] / amp_tot
                last[2] = w1 * last[2] + w2 * delays_r[idx]
                last[3] = w1 * last[3] + w2 * delays_i[idx]
                last[4] = w1 * last[4] + w2 * src_angs[idx]
                last[5] = w1 * last[5] + w2 * rcv_angs[idx]
                last[0] = amp_tot
                continue
        kept.append([amps[idx], phases[idx], delays_r[idx], delays_i[idx],
                     src_angs[idx], rcv_angs[idx], n_tops[idx], n_bots[idx]])

    merged = np.array(kept, dtype=float)
    return (merged[:, 0], merged[:, 1], merged[:, 2], merged[:, 3],
            merged[:, 4], merged[:, 5],
            merged[:, 6].astype('int32'), merged[:, 7].astype('int32'))


#: The per-arrival columns of a 2-D ASCII ``.arr`` record, in the order of
#: the single WRITE at ``Bellhop/ArrMod.f90:119-126`` (A, Phase,
#: REAL(delay), AIMAG(delay), SrcDeclAngle, RcvrDeclAngle, NTopBnc,
#: NBotBnc), with the dtype each column is kept in.
_ARR_COLUMNS = (
    ('amplitudes', 'float64'),
    ('phases', 'float64'),
    ('delays', 'float64'),
    ('delays_imag', 'float64'),
    ('source_angles_deg', 'float64'),
    ('receiver_angles_deg', 'float64'),
    ('n_top_bounces', 'int32'),
    ('n_bot_bounces', 'int32'),
)


def _arrival_cell(values, narr: int, *, merge: bool, omega: float) -> dict:
    """One receiver's arrivals from its ``narr`` records of eight values.

    The Phase column is degrees (``Bellhop/ArrMod.f90:120`` writes
    ``SNGL(RadDeg) * Phase``); every consumer wants ``exp(1j * phase)``, so
    the unit is converted here, once. The bounce counts are truncated to
    integers. ``merge`` applies the engine's bracketing-pair merge and sorts
    the cell on a total key (see :func:`read_arr_file`).
    """
    # A count below one is an empty cell, as the engine writes none.
    rows = np.array(values, dtype=float).reshape(max(narr, 0),
                                                 len(_ARR_COLUMNS))
    cell = {}
    for j, (name, dtype) in enumerate(_ARR_COLUMNS):
        column = rows[:, j]
        cell[name] = (np.array([int(v) for v in column], dtype=dtype)
                      if dtype == 'int32' else np.array(column))
    cell['phases'] = np.deg2rad(cell['phases'])
    if merge and narr > 0:
        merged = _merge_bracketing_pairs(
            omega, *(cell[name] for name, _dtype in _ARR_COLUMNS))
        # File record order is a thread/GPU completion permutation on
        # parallel backends; this total key yields the same Arrivals for any
        # listing of the same records. (delay, amplitude, phase) alone had
        # zero triple ties on real fortran and cuda sets; the angle and
        # bounce suffixes make the key total against exact duplicates.
        (amps, phases, delays_r, _delays_i, src_angs, rcv_angs, n_tops,
         n_bots) = merged
        order = np.lexsort((n_bots, n_tops, rcv_angs, src_angs, phases, amps,
                            delays_r))
        cell = {name: column[order]
                for (name, _dtype), column in zip(_ARR_COLUMNS, merged)}
    cell['n_arrivals'] = int(len(cell['amplitudes']))
    return cell


class _AsciiArrivals:
    """The ``.arr`` written by RunType ``'A'`` as the reader walks it: a
    token stream, since ``WriteArrivalsASCII`` (``Bellhop/ArrMod.f90:
    95-127``) writes every record list-directed and Fortran runtimes wrap
    those at different widths. Every value goes through ``fortran_float``
    like the other AT text readers."""

    def __init__(self, filepath: Path):
        with open(filepath, 'r') as f:
            f.readline()  # skip the '2D' flag line
            tokens = []
            for line in f:
                tokens.extend(line.split())
        self._tokens = expand_repeat_counts(tokens)

    def count(self) -> int:
        """One count; some writers emit counts as floats."""
        return int(fortran_float(next(self._tokens)))

    def values(self, n: int) -> list:
        return [fortran_float(next(self._tokens)) for _ in range(n)]

    def frequency(self) -> float:
        return self.values(1)[0]

    def axis(self) -> np.ndarray:
        """A count followed by that many values."""
        return np.array(self.values(self.count()))

    def arrivals(self, narr: int) -> list:
        """``narr`` arrivals of eight values each."""
        return self.values(8 * narr)


class _BinaryArrivals:
    """The ``.arr`` written by RunType ``'a'``: Fortran sequential records
    (``Bellhop/ReadEnvironmentBell.f90:597-617`` for the header,
    ``Bellhop/ArrMod.f90:136-178`` ``WriteArrivalsBinary`` for the body):
    the flag, ``SNGL(freq)``, ``NSz, Sz`` and ``NRz, Rz`` (REAL*4), ``NRr,
    Rr`` (REAL*8); then per source a ``MAXVAL(NArr)`` record, and per
    receiver a ``NArr`` record and ``NArr`` records of eight REAL*4 — the
    eight columns of the ASCII file, the complex delay as two reals and the
    bounce counts as reals (``Matlab/ReadWrite/read_arrivals_bin.m``)."""

    def __init__(self, fid, endian: str, source: str):
        self._fid, self._endian, self._source = fid, endian, source

    def _record(self) -> bytes:
        return read_fortran_record(self._fid, raw=True, endian=self._endian)

    def count(self) -> int:
        payload = self._record()
        if len(payload) != 4:
            raise FileFormatError(
                f"{self._source}: a count record holds {len(payload)} bytes, "
                f"not one 4-byte integer.")
        return int(np.frombuffer(payload, dtype=self._endian + 'i4')[0])

    def frequency(self) -> float:
        payload = self._record()
        if len(payload) != 4:
            raise FileFormatError(
                f"{self._source}: the frequency record holds {len(payload)} "
                f"bytes, not one REAL*4.")
        return float(np.frombuffer(payload, dtype=self._endian + 'f4')[0])

    def axis(self, kind: str = 'f4') -> np.ndarray:
        """A record of a count followed by that many ``kind`` values."""
        payload = self._record()
        n = int(np.frombuffer(payload[:4], dtype=self._endian + 'i4')[0])
        width = np.dtype(kind).itemsize
        if n < 0 or len(payload) != 4 + n * width:
            raise FileFormatError(
                f"{self._source}: an axis record of {len(payload)} bytes "
                f"does not hold the count {n} and {n} {kind} values it "
                f"declares.")
        return np.frombuffer(payload[4:], dtype=self._endian + kind).astype(
            float)

    def arrivals(self, narr: int) -> list:
        """``narr`` records of eight REAL*4, flattened."""
        values = []
        for _ in range(max(narr, 0)):
            payload = self._record()
            if len(payload) != 32:
                raise FileFormatError(
                    f"{self._source}: an arrival record holds "
                    f"{len(payload)} bytes, not eight REAL*4 values.")
            values.extend(np.frombuffer(payload, dtype=self._endian + 'f4')
                          .astype(float).tolist())
        return values


@typed_format_error
def read_arr_file(filepath: Union[str, Path], *,
                  grid_type: str = 'rectilinear', merge: bool = False):
    r"""Read a Bellhop arrivals file (``.arr``), ASCII (RunType ``'A'``) or binary (``'a'``).

    Parameters
    ----------
    filepath : str or Path
        The file to read.
    grid_type : {'rectilinear', 'irregular'}, optional
        The run's receiver grid, ``RunType(5:5)``: the file does not record it. Default is ``'rectilinear'``.
    merge : bool, optional
        Apply Bellhop's bracketing-pair merge and sort each cell, as for an
        unmerged multithreaded bellhopcxx or bellhopcuda file. Default is False: records as written.

    Returns
    -------
    Arrivals or ResultStack
        One Arrivals per source depth, stacked along ``source_depth`` for
        several; phases in rad (degrees on disk), delays in s, angles in degrees
        from the horizontal (positive down), positions in m.

    Raises
    ------
    MissingFileError
        No file at the path.
    ConfigurationError
        ``choice.unknown``: a ``grid_type`` other than ``'rectilinear'`` or
        ``'irregular'``.
    FileFormatError
        Neither arrivals layout, a BELLHOP3D ``'3D'`` file, an irregular grid
        with unpaired depths and ranges, a malformed or truncated file.

    See Also
    --------
    uacpy.Arrivals : The result.

    Examples
    --------
    >>> from uacpy.io import read_arr_file
    >>> rows = ["'2D'", '100.0', '1 50.0', '1 50.0', '2 1000.0 2000.0', '1',
    ...         '1', '0.001 180.0 0.67 0.0 10.0 -10.0 1 1',
    ...         '1', '0.0005 0.0 1.34 0.0 5.0 -5.0 0 0']
    >>> with open('run.arr', 'w') as f:
    ...     _ = f.write('\n'.join(rows) + '\n')
    >>> arrivals = read_arr_file('run.arr')
    >>> len(arrivals.arrivals), round(float(arrivals.by_receiver[0][0][0]['phases'][0]), 4)
    (2, 3.1416)
    """
    option_code('read_arr_file', 'grid_type', grid_type,
                BELLHOP_GRID_TYPE_CODES)
    filepath = path_with_default_suffix(filepath, '.arr')
    require_model_output(filepath, 'read_arr_file')

    # The ASCII file opens with the quoted '2D'/'3D' tag (RunType 'A'); the
    # binary one (RunType 'a') with the 4-byte marker of a record holding it.
    with open(filepath, "rb") as f:
        head = f.read(16)
    try:
        head_text = head.decode('ascii')
    except UnicodeDecodeError:
        head_text = ''
    binary = not head_text.lstrip().startswith(("'2D'", "'3D'"))
    fid = open(filepath, 'rb') if binary else None
    try:
        if binary:
            endian = detect_endian(head[:4],
                                   source=f'read_arr_file:{filepath.name}')
            flag = read_fortran_record(fid, raw=True, endian=endian)
            if flag not in (b"'2D'", b"'3D'"):
                raise FileFormatError(
                    f"read_arr_file: {filepath} is neither the ASCII arrivals "
                    f"layout (RunType 'A', opening with '2D') nor the binary "
                    f"one (RunType 'a', whose first record is '2D'); its "
                    f"first record holds {flag[:16]!r}.",
                    remediation="Check the path; a .arr is written by "
                                "Bellhop with RunType 'A' or 'a'.")
            flag_text = flag.decode('ascii')
            stream = _BinaryArrivals(fid, endian, f'read_arr_file: {filepath}')
        else:
            flag_text = head_text.lstrip()[:4]
            stream = _AsciiArrivals(filepath)
        if flag_text == "'3D'":
            raise FileFormatError(
                "3-D arrivals format (the '3D' tag written by BELLHOP3D, "
                "which uacpy does not run: Bellhop(dimension='3D') is "
                "refused) is not read: its records carry ten values per "
                "arrival plus a receiver-bearing loop (Bellhop/ArrMod.f90:"
                "256-302), and this parser has no axis for either. The "
                "BELLHOP3D / FIELD3D file readers uacpy ships — "
                "uacpy.io.read_boundary_3d, read_ssp_3d and read_flp3d — are "
                "what a 3-D arrivals reader would be built beside.",
                remediation="Re-run in 2-D (bellhop.exe), which writes the "
                            "eight-value '2D' arrivals file this reader "
                            "parses.",
            )
        return _read_arrivals_body(stream, binary, filepath, grid_type, merge)
    finally:
        if fid is not None:
            fid.close()


def _read_arrivals_body(stream, binary: bool, filepath: Path, grid_type: str,
                        merge: bool):
    """The header axes and receiver cells of a 2-D ``.arr``, read from
    ``stream`` (:class:`_AsciiArrivals` or :class:`_BinaryArrivals`), as
    :func:`read_arr_file` returns them."""
    freq = stream.frequency()
    # AddArr's delay tolerance scales with omega = 2π·freq (ArrMod.f90:44);
    # the .arr header carries the run frequency this rule used.
    omega = 2.0 * np.pi * freq

    sz = stream.axis()
    nsd = sz.size
    rz = stream.axis()
    nrd = rz.size
    # Rr is REAL(KIND=8) (misc/SourceReceiverPositions.f90), the one f8 axis.
    rr = stream.axis('f8') if binary else stream.axis()
    nrr = rr.size

    # Body bound: WriteArrivalsASCII loops DO id = 1, Nrd with Nrd bound to
    # NRz_per_range (Bellhop/ArrMod.f90:101-102, Bellhop/bellhop.f90:329),
    # which is 1 for RunType(5:5)='I' and Pos%NRz otherwise
    # (Bellhop/bellhop.f90:202-206).
    if grid_type == 'irregular':
        if nrd != nrr:
            raise FileFormatError(
                f"read_arr_file({filepath}, grid_type='irregular'): header "
                f"declares {nrd} receiver depths against {nrr} receiver "
                f"ranges. An "
                f"irregular grid pairs them one-to-one — Bellhop refuses the "
                f"deck otherwise (Bellhop/ReadEnvironmentBell.f90:414).",
                remediation="Pass grid_type='rectilinear' if the run used "
                            "a rectilinear receiver grid.",
            )
        n_depth_blocks = 1
    else:
        n_depth_blocks = nrd

    arrivals_by_receiver = []

    for isd in range(nsd):
        sd_list = []
        # WriteArrivalsASCII is called once per source depth
        # (Bellhop/bellhop.f90:329, inside the source loop) and opens each call
        # with MAXVAL( NArr ) over the whole receiver grid
        # (Bellhop/ArrMod.f90:99) — a storage hint, not part of the data.
        stream.count()

        for irz in range(n_depth_blocks):
            rd_list = []
            for irr in range(nrr):
                narr = stream.count()
                rcv_arrivals = _arrival_cell(
                    stream.arrivals(narr), narr, merge=merge, omega=omega)
                rd_list.append(rcv_arrivals)
            sd_list.append(rd_list)
        arrivals_by_receiver.append(sd_list)

    # One :class:`Arrivals` per source-depth slab, each with the same
    # receiver grid and frequency; a single source depth is that one slab.
    slabs = [
        Arrivals(
            by_receiver=[arrivals_by_receiver[isd]],
            receiver_depths=rz,
            receiver_ranges=rr,
            model='', backend='',
            source_depths=np.array([float(sz[isd])]),
            frequencies=float(freq),
            metadata={},
        )
        for isd in range(nsd)
    ]
    return ResultStack.from_slabs(slabs, sz, coordinate_name='source_depth')


@typed_format_error
def read_ray_file(filepath: Union[str, Path]):
    r"""Read a Bellhop ray file (``.ray``, ASCII) as a ray bundle.

    Parameters
    ----------
    filepath : str or Path
        The file to read.

    Returns
    -------
    Rays or ResultStack
        Rays for one source depth, a ResultStack along ``source_depth`` for
        several; an eigenray file with several sources stays flat.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        A BELLHOP3D ``'xyz'`` file, or a file truncated inside a ray.

    Warns
    -----
    IOWarning
        Rays of several source depths the file gives no way to split, returned flat.

    See Also
    --------
    uacpy.Rays : The result.

    Examples
    --------
    >>> from uacpy.io import read_ray_file
    >>> rows = ["'demo'", '100.0', '1 1 1', '2 1', '0.0', '100.0', "'rz'",
    ...         '-5.0', '3 0 0', '0.0 50.0', '500.0 60.0', '1000.0 70.0',
    ...         '5.0', '2 0 1', '0.0 50.0', '1000.0 40.0']
    >>> with open('run.ray', 'w') as f:
    ...     _ = f.write('\n'.join(rows) + '\n')
    >>> read_ray_file('run.ray').n_rays
    2
    """
    return _ray_file_result(filepath, fan=False, single_beam=False)


def _ray_file_result(filepath: Union[str, Path], *, fan: bool,
                     single_beam: bool):
    """What :func:`read_ray_file` returns, read knowing what kind of run
    wrote the file.

    The header counts beams, not rays, and the body is laid out alike for a
    ray trace and an eigenray search, so a file cut after a whole ray block
    is a well-formed file of fewer rays. ``fan=True`` says the run was a ray
    trace (RunType ``'R'``), which writes one block per source depth and
    beam (``Bellhop/bellhop.f90:265``, ``:288-289``): ``NSz × Nalpha`` of
    them, or ``NSz`` when ``single_beam`` cut the fan to one beam, and a
    file holding fewer, or whose last row lacks its newline, raises
    :class:`~uacpy.core.exceptions.FileFormatError`. ``fan=False`` (an
    eigenray search, or a file whose run is not known) reads the blocks
    there are.
    """
    filepath = path_with_default_suffix(filepath, '.ray')
    require_model_output(filepath, 'read_ray_file')

    rays = []
    n_blocks = 0
    n_sz = 1
    n_alpha = 0

    # Seven header records, one per line, written by
    # Bellhop/ReadEnvironmentBell.f90:557-568. The title record holds bytes
    # the engine cut to width, so undecodable bytes are replaced.
    with open(filepath, "r", encoding='utf-8', errors='replace') as f:
        f.readline()                  # title
        f.readline()                  # frequency
        # Line 3: NSx NSy NSz — the trailing token is the source-
        # depth count for 2-D Bellhop.
        sx_sy_sz_tokens = f.readline().split()
        if len(sx_sy_sz_tokens) >= 3:
            n_sz = int(sx_sy_sz_tokens[2])
        # Line 4: Nalpha Nbeta — first token is the launch-angle
        # count, used to split ray blocks per source-depth for
        # RAYS mode (deterministic NSz × Nalpha layout).
        alpha_beta_tokens = f.readline().split()
        if alpha_beta_tokens:
            n_alpha = int(alpha_beta_tokens[0])
        f.readline()                  # top depth
        f.readline()                  # bottom depth
        # Coordinate-system marker: 'rz' (2-D, two columns per ray point,
        # take-off angle in degrees) or 'xyz' (BELLHOP3D / field3d, three
        # columns and radians) — Bellhop/ReadEnvironmentBell.f90:564-568,
        # Bellhop/WriteRay.f90:45 vs :89, Bellhop/bellhop.f90:263,289 vs
        # Bellhop/bellhop3D.f90:360.
        coord_system = _strip_fortran_quotes(f.readline())
        if coord_system != 'rz':
            raise FileFormatError(
                f"read_ray_file: {filepath} declares coordinate system "
                f"{coord_system!r}; only the 2-D 'rz' layout is read here, "
                f"and the 3-D 'xyz' one is BELLHOP3D's, which uacpy does not "
                f"run (Bellhop(dimension='3D') is refused). An 'xyz' "
                f"file stores (x, y, z) per point and its take-off angle in "
                f"radians, so reading it as (range, depth) would return the y "
                f"column as depth. The BELLHOP3D / FIELD3D readers uacpy "
                f"ships — uacpy.io.read_boundary_3d, read_ssp_3d and "
                f"read_flp3d — are what an 'xyz' ray reader would join.",
                remediation="Re-run in 2-D (bellhop.exe), which writes the "
                            "'rz' ray file this reader parses.",
            )
        while True:
            angle_line = f.readline()
            if not angle_line:
                break
            if not angle_line.strip():
                continue
            # fortran_float / expand_repeat_counts, as every other AT text
            # reader: ifort writes list-directed repeats (``2*0.0``) and
            # drops the ``E`` of a three-digit exponent.
            alpha = fortran_float(angle_line.split()[0])
            counts_line = f.readline()
            if not counts_line or not counts_line.split():
                # A ray block is the angle record, the counts record, then
                # the points (Bellhop/WriteRay.f90:41-46); an angle with no
                # counts record is a run killed mid-write.
                raise FileFormatError(
                    f"read_ray_file: {filepath} ends after the take-off "
                    f"angle {alpha:g} with no point-count record; the file "
                    f"is truncated (the Bellhop run did not finish writing).",
                    remediation="Re-run Bellhop, or read only completed "
                                "rays from a fresh .ray file.",
                )

            # Each ray is three records (Bellhop/WriteRay.f90:41-46): the
            # take-off angle, then ``N2, NumTopBnc, NumBotBnc``, then N2 rows of
            # the coordinate pair. N2 counts the points kept after WriteRay2D's
            # subsampling, not the full step count.
            counts = list(expand_repeat_counts(counts_line.split()))
            n_points = int(counts[0])
            n_top_bounces = int(counts[1]) if len(counts) > 1 else 0
            n_bot_bounces = int(counts[2]) if len(counts) > 2 else 0
            n_blocks += 1

            if n_points == 0:
                continue

            ray_r = []
            ray_z = []

            for _ in range(n_points):
                row = f.readline()
                parts = list(expand_repeat_counts(row.split()))
                # An engine ends every record with a newline (formatted
                # WRITEs, Bellhop/WriteRay.f90:41-46), so in the file of a
                # run a row without one was cut mid-record, and what is left
                # of its last number parses as a number. A file from
                # elsewhere may have lost its last newline to an editor.
                if len(parts) < 2 or (fan and not row.endswith('\n')):
                    raise FileFormatError(
                        f"read_ray_file: {filepath} declares {n_points} "
                        f"points for the ray at {alpha:g} degrees but ends "
                        f"after {len(ray_r)}; the file is truncated (the "
                        f"Bellhop run did not finish writing).",
                        remediation="Re-run Bellhop, or read only completed "
                                    "rays from a fresh .ray file.",
                    )
                # Bellhop's WriteRay2D (WriteRay.f90:45) writes
                # ray2D(is)%x directly in meters (the MATLAB
                # plotray.m only divides by 1000 when the user
                # requests km output). No unit conversion here.
                ray_r.append(fortran_float(parts[0]))
                ray_z.append(fortran_float(parts[1]))

            rays.append(
                {
                    "r": np.array(ray_r),
                    "z": np.array(ray_z),
                    "launch_angle_deg": alpha,
                    "n_top_bounces": n_top_bounces,
                    "n_bot_bounces": n_bot_bounces,
                }
            )

    n_fan = n_sz * (1 if single_beam else n_alpha)
    if fan and n_blocks < n_fan:
        raise FileFormatError(
            f"read_ray_file: {filepath} holds {n_blocks} of the {n_fan} ray "
            f"blocks a ray trace of {n_sz} source depth(s) and "
            f"{n_fan // n_sz} beam(s) writes; the file is truncated (the "
            f"Bellhop run did not finish writing).",
            remediation="Re-run Bellhop.",
        )

    if n_sz <= 1 or n_alpha == 0 or len(rays) != n_sz * n_alpha:
        # Single source, or EIGENRAYS (which writes a non-deterministic
        # subset because ``WriteRay2D`` fires only on receiver hits,
        # and Bellhop's eigenray search reorders ``alpha`` for its
        # bracketing heuristic — the .ray file therefore has neither a
        # fixed block size nor a monotonic alpha pattern). The Bellhop
        # wrapper handles multi-source EIGENRAYS by looping in Python.
        if n_sz > 1:
            warnings.warn(
                f"read_ray_file: {filepath} holds rays from {n_sz} source "
                f"depths, but its {len(rays)} rays do not split into "
                f"{n_sz} blocks of {n_alpha} (an eigenray file writes only "
                f"the rays that reach a receiver), and no ray record names "
                f"its source; they come back as one Rays mixing every "
                f"source.",
                IOWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return Rays(rays=rays, model='', backend='')

    # RAYS mode: every (source, alpha) pair writes one ray. The block
    # boundary is deterministic at index ``i * n_alpha``.
    slabs = [
        Rays(rays=rays[isz * n_alpha:(isz + 1) * n_alpha],
             model='', backend='')
        for isz in range(n_sz)
    ]
    # The .ray file carries no source depths, only their order, so the
    # coordinate is the index. The Bellhop wrapper substitutes the real
    # depths (and renames the coordinate) once it knows them.
    return ResultStack.from_slabs(slabs, np.arange(n_sz, dtype=float),
                                  coordinate_name='source_index')


def read_prt(filepath: Union[str, Path], *, tail_bytes: Optional[int] = None) -> str:
    r"""Read an Acoustics-Toolbox ``.prt`` log, where the binaries write diagnostics and fatal errors.

    Parameters
    ----------
    filepath : str or Path
        The ``.prt`` file.
    tail_bytes : int, optional
        Return only the last ``tail_bytes`` bytes. Default is None: the whole log.

    Returns
    -------
    str
        The log text.

    Raises
    ------
    MissingFileError
        The file is absent.

    See Also
    --------
    uacpy.Kraken : Appends the log's tail to a failed run's error.

    Examples
    --------
    >>> from uacpy.io import read_prt
    >>> with open('run.prt', 'w') as f:
    ...     _ = f.write('KRAKEN\nToo many media\n')
    >>> read_prt('run.prt', tail_bytes=15)
    'Too many media\n'
    """
    path = path_with_default_suffix(filepath, '.prt')
    require_model_output(path, 'read_prt')
    if tail_bytes is not None:
        size = path.stat().st_size
        with path.open('rb') as fh:
            if size > tail_bytes:
                fh.seek(size - tail_bytes)
            return fh.read().decode('utf-8', errors='replace')
    return path.read_text(encoding='utf-8', errors='replace')



@dataclass(frozen=True, eq=False)
class SspTable(ExportRecord):
    """A Bellhop range-dependent ``.ssp`` as :func:`~uacpy.io.read_ssp_2d` reads it.

    The file carries no depths: they are the env deck's SSP block, so
    :meth:`to_ssp` takes them.

    Parameters
    ----------
    path : str
        The file read.
    ranges : ndarray
        The profiles' ranges, m (km on disk), negative ones included.
    sound_speed : ndarray
        ``(n_depth, n_profiles)``, m/s: ``sound_speed[i, j]`` at depth ``i`` of profile ``j``.

    See Also
    --------
    uacpy.io.read_ssp_2d : Reads the file into this record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import SspTable
    >>> table = SspTable('track.ssp', np.array([0.0, 5000.0]),
    ...                  np.array([[1500.0, 1510.0], [1490.0, 1495.0]]))
    >>> table.to_ssp([0.0, 100.0]).is_range_dependent
    True
    """

    path: str
    ranges: np.ndarray
    sound_speed: np.ndarray

    _REPR_UNITS = {'ranges': 'm', 'sound_speed': 'm/s'}

    _ARRAY_FIELDS = ('ranges', 'sound_speed')

    def to_ssp(self, depths) -> SoundSpeedProfile:
        """The range-dependent :class:`~uacpy.SoundSpeedProfile` on ``depths``, one per row of ``sound_speed``.

        Parameters
        ----------
        depths : array_like
            The deck's SSP depths, m, increasing, one per row.

        Returns
        -------
        SoundSpeedProfile
            The profiles at the table's ranges.

        Raises
        ------
        ConfigurationError
            Without a code, naming the file: depths not one per row or not
            increasing, a negative or non-increasing range.
        """
        try:
            return SoundSpeedProfile(depths=np.asarray(depths, dtype=float),
                                     sound_speed=np.array(self.sound_speed),
                                     ranges=np.array(self.ranges))
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"{self.path}: {exc.message.rstrip('.')}.",
                remediation="Pass one depth per row of the table, in "
                            "increasing order; a range-dependent "
                            "SoundSpeedProfile needs ranges >= 0, strictly "
                            "increasing, so shift or trim a table that "
                            "starts before 0.",
            ) from exc


@typed_format_error
def read_ssp_2d(filepath: Union[str, Path]) -> SspTable:
    """Read a Bellhop range-dependent sound-speed file (``.ssp``).

    Parameters
    ----------
    filepath : str or Path
        The file, typically ``.ssp``.

    Returns
    -------
    SspTable
        The profiles' ``ranges`` in m (km on disk) and ``sound_speed`` ``(n_depth, n_profiles)`` in m/s.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        A malformed or truncated file.

    See Also
    --------
    uacpy.io.write_ssp : Writes the file.
    uacpy.io.SspTable.to_ssp : Builds the carrier on the deck's depths.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import read_ssp_2d, write_ssp
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'track.ssp')
    ...     write_ssp(path, [0.0, 5000.0], np.array([[1500.0, 1510.0],
    ...                                              [1490.0, 1495.0]]))
    ...     ssp = read_ssp_2d(path)
    >>> ssp.ranges.tolist(), ssp.sound_speed.shape
    ([0.0, 5000.0], (2, 2))
    """
    filepath = path_with_default_suffix(filepath, '.ssp')
    require_user_input(filepath, 'read_ssp_2d')
    # Canonical AT/Bellhop layout (Bellhop/sspMod.f90:407,417,428):
    #   READ 1 : NProf (integer)
    #   READ 2 : NProf range values (one whole-vector list-directed READ)
    #   then one whole-vector READ of NProf speeds per depth row.
    # Each whole-vector READ consumes records until its count is satisfied,
    # so a row may wrap across lines; the remainder of a READ's final line
    # is discarded, exactly as the Fortran does.
    with open(filepath, "r") as fid:
        n_prof = list_directed_int(fid.readline())
        r_prof = read_list_directed_values(
            fid, n_prof, f"{n_prof} profile ranges", filepath)
        # The number of depth rows isn't stored here (it lives in the .env
        # file) so we read rows until the file ends and infer NSSP.
        rows = []
        while True:
            line = fid.readline()
            if line == '':
                break
            if not _strip_fortran_comment(line).replace(',', ' ').split():
                continue
            rows.append(read_list_directed_values(
                fid, n_prof, f"SSP depth row {len(rows) + 1} "
                f"({n_prof} values)", filepath, first_line=line))
        c_mat = np.array(rows)  # shape (n_depth, n_prof)

    return SspTable(path=str(filepath), ranges=km_to_m(r_prof),
                    sound_speed=c_mat)


@dataclass(frozen=True, eq=False)
class Ssp3dFile(ExportRecord):
    """A BELLHOP3D hexahedral sound-speed file as :func:`~uacpy.io.read_ssp_3d` reads it.

    Parameters
    ----------
    n_x : int
        Grid size along x, as declared.
    n_y : int
        Grid size along y, as declared.
    n_z : int
        Grid size along depth, as declared.
    x : ndarray
        The x axis, m (km on disk).
    y : ndarray
        The y axis, m (km on disk).
    z : ndarray
        The depth axis, m, as the file holds it.
    sound_speed : ndarray
        ``(n_z, n_y, n_x)``, m/s: ``sound_speed[iz, iy, ix]`` at ``(x[ix], y[iy], z[iz])``.

    See Also
    --------
    uacpy.io.read_ssp_3d : Reads the file into this record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import Ssp3dFile
    >>> axis = np.array([0.0, 1000.0])
    >>> cube = Ssp3dFile(2, 2, 2, axis, axis, np.array([0.0, 100.0]),
    ...                  np.full((2, 2, 2), 1500.0))
    >>> cube.sound_speed[:, 0, 0].tolist()
    [1500.0, 1500.0]
    """

    n_x: int
    n_y: int
    n_z: int
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    sound_speed: np.ndarray

    _REPR_FIELDS = ('x', 'y', 'z', 'sound_speed')
    _REPR_UNITS = {'x': 'm', 'y': 'm', 'z': 'm', 'sound_speed': 'm/s'}

    _ARRAY_FIELDS = ('x', 'y', 'z', 'sound_speed')
    _XARRAY_FIELDS = {'sound_speed': 'sound_speed', 'x': 'x', 'y': 'y',
                      'z': 'z'}

    def _payload(self):
        return {'sound_speed': (self.sound_speed, ('z', 'y', 'x'), 'm/s')}

    def _coords(self):
        return {'x': (self.x, 'm'), 'y': (self.y, 'm'), 'z': (self.z, 'm')}


@typed_format_error
def read_ssp_3d(filepath: Union[str, Path]) -> Ssp3dFile:
    r"""Read a BELLHOP3D hexahedral sound-speed file (``.ssp``).

    Kept for planned 3-D support: no uacpy model runs ``bellhop3d``, so nothing
    in the 2-D API calls it.

    Parameters
    ----------
    filepath : str or Path
        The file to read.

    Returns
    -------
    Ssp3dFile
        The axes ``x`` and ``y`` in m (km on disk), ``z`` in m, ``sound_speed``
        ``(n_z, n_y, n_x)`` in m/s.

    Raises
    ------
    MissingFileError
        The file is absent.
    FileFormatError
        An axis of fewer than two points (BELLHOP3D stops on one through
        ``FatalError`` at exit 0), or a speed block that ends early.

    See Also
    --------
    uacpy.io.read_ssp_2d : The 2-D file.

    Examples
    --------
    >>> from uacpy.io import read_ssp_3d
    >>> rows = ['2', '0.0 1.0', '2', '0.0 2.0', '2', '0.0 100.0',
    ...         '1500 1501', '1502 1503', '1510 1511', '1512 1513']
    >>> with open('cube.ssp', 'w') as f:
    ...     _ = f.write('\n'.join(rows) + '\n')
    >>> ssp = read_ssp_3d('cube.ssp')
    >>> ssp.x.tolist(), ssp.sound_speed.shape, float(ssp.sound_speed[1, 0, 1])
    ([0.0, 1000.0], (2, 2, 2), 1511.0)
    """
    filepath = path_with_default_suffix(filepath, '.ssp')
    require_user_input(filepath, 'read_ssp_3d')

    with open(filepath, "r") as fid:
        def _axis(label: str) -> Tuple[int, np.ndarray]:
            n = list_directed_int(fid.readline())
            if n < 2:
                raise FileFormatError(
                    f"read_ssp_3d: {filepath} declares {n} point(s) in "
                    f"{label}; the hexahedral SSP needs at least two on every "
                    f"axis (Bellhop/sspMod.f90:600-601 ERROUTs, which is STOP at exit "
                    f"0 with no field written).",
                    remediation=f"Give the {label} axis at least two "
                                f"coordinates bracketing the run.",
                )
            return n, read_list_directed_values(
                fid, n, f"{n} {label} coordinates", filepath)

        Nx, Segx = _axis("x")
        Ny, Segy = _axis("y")
        Nz, Segz = _axis("z")

        # Depth-outermost, then y, one record of Nx speeds
        # (Bellhop/sspMod.f90:610-612).
        c_mat = np.array([
            [read_list_directed_values(
                fid, Nx,
                f"sound speeds for depth {iz + 1}/{Nz}, y {iy + 1}/{Ny} "
                f"({Nx} values)", filepath)
             for iy in range(Ny)]
            for iz in range(Nz)
        ])

    # x and y are km on disk; z is already metres (Bellhop/sspMod.f90:621-622
    # scales only the two horizontal axes).
    return Ssp3dFile(n_x=Nx, n_y=Ny, n_z=Nz, x=km_to_m(Segx),
                     y=km_to_m(Segy), z=Segz, sound_speed=c_mat)


@dataclass(frozen=True, eq=False)
class FlpFile(ExportRecord):
    """A KRAKEN ``field.exe`` field-parameter deck as :func:`~uacpy.io.read_flp` reads it.

    Parameters
    ----------
    title : str
        The deck's title.
    option : str
        The four-letter option word as spelled (a blank fourth column stays
        blank): source type ``R``/``X``/``S``, profile coupling ``C``/``A``,
        beam pattern or component, summation ``C``/``I``.
    component : str
        ``option[2]``, the component selector.
    n_modes : int
        The deck's ``MLimit``, the cap on the modes summed.
    profile_ranges : ndarray
        The profiles' ranges, m.
    source_depths : ndarray
        Source depths, m.
    receiver_depths : ndarray
        Receiver depths, m.
    receiver_ranges : ndarray
        Receiver ranges, m.
    receiver_range_offsets : ndarray
        The receiver range offsets, m (array tilt), one per receiver depth.

    See Also
    --------
    uacpy.io.read_flp : Reads the deck into this record.

    Examples
    --------
    >>> import dataclasses
    >>> from uacpy.io import FlpFile
    >>> [f.name for f in dataclasses.fields(FlpFile)][:4]
    ['title', 'option', 'component', 'n_modes']
    """

    title: str
    option: str
    component: str
    n_modes: int
    profile_ranges: np.ndarray
    source_depths: np.ndarray
    receiver_depths: np.ndarray
    receiver_ranges: np.ndarray
    receiver_range_offsets: np.ndarray

    _REPR_FIELDS = ('title', 'option', 'n_modes', 'profile_ranges',
                    'source_depths', 'receiver_depths', 'receiver_ranges')
    _REPR_UNITS = {'profile_ranges': 'm', 'source_depths': 'm',
                   'receiver_depths': 'm', 'receiver_ranges': 'm'}

    _ARRAY_FIELDS = ('profile_ranges', 'source_depths', 'receiver_depths',
                     'receiver_ranges', 'receiver_range_offsets')


def _is_fields_exe_flp(second_record: str) -> bool:
    """Whether a ``.flp`` is in SCOOTER's ``fields.exe`` layout, told by
    its second record: there an integer, the receiver range count
    (``Scooter/fields.f90:61-97``: option, then the ranges); in KRAKEN's
    ``field.exe`` layout the option word, quoted or not
    (``KrakenField/field.f90:66`` reads it list-directed)."""
    tokens = split_fortran_tokens(_strip_fortran_comment(second_record))
    return bool(tokens) and re.fullmatch(r'[+-]?\d+', tokens[0]) is not None


@typed_format_error
def read_flp(filepath: Union[str, Path]) -> FlpFile:
    """Read a KRAKEN ``field.exe`` field-parameter deck (``.flp``).

    Parameters
    ----------
    filepath : str or Path
        The ``.flp`` file, or its root: ``.flp`` is appended only to a path with no suffix.

    Returns
    -------
    FlpFile
        The title, the four-letter option, the mode limit, the profile ranges
        and every position in m; ``write_fieldflp(path, **dataclasses.asdict(flp))`` writes it back.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        Scooter's ``fields.exe`` layout (:func:`~uacpy.io.read_env` reads it), or a malformed deck.

    See Also
    --------
    uacpy.io.write_fieldflp : Writes the deck.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import read_flp, write_fieldflp
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'field.flp')
    ...     write_fieldflp(path, 'RA C', source_depths=[50.0],
    ...                    receiver_depths=[10.0, 50.0], receiver_ranges=[1000.0, 2000.0])
    ...     flp = read_flp(path)
    >>> flp.option, flp.receiver_ranges.tolist()
    ('RA C', [1000.0, 2000.0])
    """
    filepath = path_with_default_suffix(filepath, '.flp')
    require_user_input(filepath, 'read_flp')

    # The title record holds bytes the engine cut to width, so undecodable
    # bytes are replaced.
    with open(filepath, "r", encoding='utf-8', errors='replace') as f:
        title = _strip_fortran_quotes(f.readline())
        option_record = f.readline()
        # field.exe's .flp carries its option on the second record
        # (KrakenField/field.f90:64-152); Scooter's fields.exe .flp opens
        # with the option and follows it with a range count
        # (Scooter/fields.f90:61-97).
        if _is_fields_exe_flp(option_record):
            raise FileFormatError(
                f"read_flp: {filepath} is in the Scooter fields.exe layout "
                f"(option, then the receiver ranges in km; Scooter/"
                f"fields.f90:61-97), not the field.exe layout this reads "
                f"(title, quoted option, MLimit, profiles, receivers).",
                remediation="read_env reads it beside its Scooter .env, and "
                            "a Scooter run's ranges are applied by "
                            "GreensFunction.to_field.")
        opt = _strip_fortran_quotes(option_record)

        # Fill missing option columns as field.exe reads them blank:
        # positions 2-3 (coupling override, elastic component) stay ' ' and
        # position 4 becomes 'C' (coherent), the reading of a blank column 4
        # (KrakenField/field.f90:92-93, CASE ( 'C', ' ' )). Pad to three
        # columns FIRST so a one-letter option never lands the 'C' in the
        # component column (padding in two steps instead turns 'R' into
        # 'R C', i.e. comp = 'C').
        opt = opt.ljust(3)
        if len(opt) <= 3:
            opt += "C"

        # Component selector lives in option column 3 (AT
        # ReadModes.f90:315-324). If the file didn't specify one, return
        # it verbatim rather than inventing a "P" default that wasn't in
        # the file — downstream code can distinguish ' ' vs 'P'.
        comp = opt[2]
        M_limit = list_directed_int(f.readline())
        # ReadVector Sorts every vector it returns
        # (misc/SourceReceiverPositions.f90); rProf included (field.f90:106).
        # Each vector is named as field.f90's ReadVector call names it.
        r_prof, _ = _read_vector(f, 'profile ranges')
        r_prof = np.sort(r_prof)

        # Receiver ranges pass through Sort in the Fortran
        # (misc/SourceReceiverPositions.f90:268).
        r_rcv, _ = _read_vector(f, 'receiver ranges')
        r_rcv = np.sort(km_to_m(r_rcv))
        pos_temp = _read_sz_rz(f)
        # Rro is read by AT with Units='m' (KrakenField/field.f90:147), so the
        # column is already metres on disk — no conversion.
        # Rro passes through the same Sort (field.f90:147).
        r_offsets, _ = _read_vector(f, 'receiver range offsets')
        r_offsets = np.sort(r_offsets)

    return FlpFile(title=title, option=opt, component=comp, n_modes=M_limit,
                   profile_ranges=km_to_m(r_prof),
                   source_depths=pos_temp["sz"],
                   receiver_depths=pos_temp["rz"], receiver_ranges=r_rcv,
                   receiver_range_offsets=r_offsets)


def _read_sz_rz(fid) -> Dict[str, np.ndarray]:
    """
    Read source and receiver depths.

    Helper function for read_flp.
    """
    # SubTab is followed by Sort in the Fortran
    # (misc/SourceReceiverPositions.f90:224,268), so the solver computes on
    # ascending depth axes whatever order the deck listed them in.
    sz, _ = _read_vector(fid, 'source depths')
    rz, _ = _read_vector(fid, 'receiver depths')

    return {"sz": np.sort(sz), "rz": np.sort(rz)}


@dataclass(frozen=True, eq=False)
class Flp3dFile(ExportRecord):
    """A FIELD3D field-parameter deck as :func:`~uacpy.io.read_flp3d` reads it; every axis in m or degrees.

    Parameters
    ----------
    title : str
        The title, unquoted.
    option : str
        The option word, unquoted and verbatim.
    method : str
        Option columns 1-3, the evaluator: ``'STD'``, ``'PAR'`` or ``'GBT'``.
    tesselation_check : bool
        Option column 4 is ``'T'``.
    sbp_flag : str
        Option column 7, the source-beam-pattern flag.
    n_modes : int
        The mode-count cap; FIELD3D's option has no component column.
    source_x : ndarray
        Source x positions, m.
    source_y : ndarray
        Source y positions, m.
    source_depths : ndarray
        Source depths, m.
    receiver_depths : ndarray
        Receiver depths, m.
    receiver_ranges : ndarray
        Receiver ranges, m.
    bearings_deg : ndarray
        Receiver bearings, degrees.
    node_x : ndarray
        The triangulation's node x coordinates, m.
    node_y : ndarray
        The triangulation's node y coordinates, m.
    node_mode_files : tuple of str
        Each node's mode file.
    elements : ndarray
        Integer ``(n_elements, 3)``: each triangle's node indices, **1-based** as the file holds them.

    See Also
    --------
    uacpy.io.read_flp3d : Reads the deck into this record.

    Examples
    --------
    >>> import dataclasses
    >>> from uacpy.io import Flp3dFile
    >>> [f.name for f in dataclasses.fields(Flp3dFile)][:3]
    ['title', 'option', 'method']
    """

    title: str
    option: str
    method: str
    tesselation_check: bool
    sbp_flag: str
    n_modes: int
    source_x: np.ndarray
    source_y: np.ndarray
    source_depths: np.ndarray
    receiver_depths: np.ndarray
    receiver_ranges: np.ndarray
    bearings_deg: np.ndarray
    node_x: np.ndarray
    node_y: np.ndarray
    node_mode_files: Tuple[str, ...]
    elements: np.ndarray

    _REPR_FIELDS = ('title', 'option', 'n_modes', 'source_depths',
                    'receiver_depths', 'receiver_ranges', 'bearings_deg')
    _REPR_UNITS = {'source_depths': 'm', 'receiver_depths': 'm',
                   'receiver_ranges': 'm', 'bearings_deg': '°'}

    _ARRAY_FIELDS = ('source_x', 'source_y', 'source_depths',
                     'receiver_depths', 'receiver_ranges', 'bearings_deg',
                     'node_x', 'node_y', 'elements')


@typed_format_error
def read_flp3d(filepath: Union[str, Path]) -> Flp3dFile:
    """Read a FIELD3D field-parameter deck (``.flp``).

    Kept for planned 3-D support: no uacpy model runs ``field3d``. The axes are
    sorted as the solver sorts them; a full 360° bearing sweep keeps its last
    bearing and depths are not clamped, unlike FIELD3D.

    Parameters
    ----------
    filepath : str or Path
        The ``.flp`` file, or its root: ``.flp`` is appended only to a path with no suffix.

    Returns
    -------
    Flp3dFile
        The title and option, the option's columns, the mode limit, positions
        in m, bearings in degrees, the node table and the **1-based** element table.

    Raises
    ------
    MissingFileError
        The file is absent.
    FileFormatError
        A declared count not positive, a deck ending inside the node or element table.

    See Also
    --------
    uacpy.io.write_field3dflp : Writes the deck.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import read_flp3d, write_field3dflp
    >>> bathy = {'X': np.array([0.0, 1000.0]), 'Y': np.array([0.0, 1000.0]),
    ...          'depth': np.full((2, 2), 100.0)}
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'field3d.flp')
    ...     write_field3dflp(path, 'STDFM', source_x=[0.0], source_y=[0.0],
    ...                      source_depths=[50.0], receiver_depths=[50.0],
    ...                      receiver_ranges=[1000.0], bearings_deg=[0.0],
    ...                      bathy=bathy)
    ...     deck = read_flp3d(path)
    >>> deck.method, deck.elements.shape
    ('STD', (2, 3))
    """
    filepath = path_with_default_suffix(filepath, '.flp')
    require_user_input(filepath, 'read_flp3d')

    def _sorted_vector(fid, label):
        # read_vector refuses a non-positive count, as ReadVector does.
        values, n = _read_vector(fid, label)
        return np.sort(values), n

    # The title record holds bytes the engine cut to width, so undecodable
    # bytes are replaced.
    with open(filepath, "r", encoding='utf-8', errors='replace') as f:
        title = _strip_fortran_quotes(f.readline())
        opt = _strip_fortran_quotes(f.readline())
        # Fortran blank-pads the record into CHARACTER(LEN=7)
        # (field3d.f90:152), so a short option word reads as blanks in the
        # columns it omits rather than shifting the later ones.
        opt_padded = opt.ljust(7)
        M_limit = list_directed_int(f.readline())

        s_x, _ = _sorted_vector(f, "source x-coordinates")
        s_y, _ = _sorted_vector(f, "source y-coordinates")
        pos_temp = _read_sz_rz(f)
        r_rcv, _ = _sorted_vector(f, "receiver ranges")
        theta, _ = _sorted_vector(f, "receiver bearings")

        n_nodes = list_directed_int(f.readline())
        if n_nodes <= 0:
            raise FileFormatError(
                f"read_flp3d: {filepath} declares {n_nodes} nodes; the "
                f"triangulation needs at least one (field3d.f90:184-186).",
                remediation="Check the node count line above the node table.",
            )
        node_x, node_y, mode_files = [], [], []
        for i in range(n_nodes):
            # ``READ x( I ), y( I ), ModeFileName( I )`` (field3d.f90:192) is
            # list-directed, so it keeps consuming records until three values
            # are read and then discards the rest of the final one — which is
            # what lets the shipped decks carry trailing annotations.
            # ModeFileName is a CHARACTER item, and a list-directed READ
            # takes a whole delimited literal as ONE value: splitting the
            # record on whitespace broke ``'my modes'`` in two and left the
            # node pointing at a mode file called ``my``.
            tokens: list = []
            while len(tokens) < 3:
                line = f.readline()
                if line == '':
                    raise FileFormatError(
                        f"read_flp3d: {filepath} ended inside the node table "
                        f"— node {i + 1} of {n_nodes} is incomplete.",
                        remediation="The deck is truncated; verify it was "
                                    "written completely.",
                    )
                tokens.extend(
                    expand_repeat_counts(split_fortran_tokens(line)))
            node_x.append(fortran_float(tokens[0]))
            node_y.append(fortran_float(tokens[1]))
            # Undelimit, honouring the doubled-quote escape; an unquoted
            # name such as the writer's DUMMY passes through as itself.
            mode_files.append(_strip_fortran_quotes(tokens[2]))

        n_elts = list_directed_int(f.readline())
        if n_elts <= 0:
            raise FileFormatError(
                f"read_flp3d: {filepath} declares {n_elts} elements; the "
                f"triangulation needs at least one (field3d.f90:199-201).",
                remediation="Check the element count line above the element "
                            "table.",
            )
        elements = np.array([
            read_list_directed_values(
                f, 3, f"element {i + 1} of {n_elts} (3 node indices)",
                filepath)
            for i in range(n_elts)
        ], dtype=int)

    # Sx/Sy are 'km' vectors (field3d.f90:174-175) and Rr is a 'km' vector
    # (SourceReceiverPositions.f90:156); ReadVector scales each by 1000
    # (:233-235). Sz/Rz are 'm' and theta 'degrees', so neither is
    # converted. field3d.f90:195-196 converts the node coordinates km -> m
    # too.
    return Flp3dFile(
        title=title, option=opt, method=opt_padded[:3],
        tesselation_check=opt_padded[3] == 'T', sbp_flag=opt_padded[6],
        n_modes=M_limit, source_x=km_to_m(s_x), source_y=km_to_m(s_y),
        source_depths=pos_temp["sz"], receiver_depths=pos_temp["rz"],
        receiver_ranges=km_to_m(r_rcv), bearings_deg=theta,
        node_x=km_to_m(np.array(node_x)), node_y=km_to_m(np.array(node_y)),
        node_mode_files=tuple(mode_files), elements=elements)




def _read_time_series_stream(filepath: Path, who: str):
    """The parser of the SPARC ``.rts`` layout behind
    :func:`read_rts_file`.

    The title record (``Scooter/sparc.f90:331``/``:335``), then a free token stream
    in which line breaks carry no meaning (the rows are ``12G15.6`` writes
    that wrap every 12 values, and ``read_ts.m`` reads them with
    ``fscanf``): the position count, the positions, then
    ``1 + n``-value blocks ``t, p(1), …, p(n)`` (``:294``/``:299``). A
    trailing partial block — a run killed mid-write — is dropped with an
    ``IOWarning`` naming the values dropped and the time steps kept. The
    title holds bytes the engine cut to width, so undecodable bytes are
    replaced.

    Returns ``(title_line, positions, time, values)``, ``values`` of shape
    ``(nt, n)``; the title record is returned as read.
    """
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        title_line = f.readline()
        tokens = list(expand_repeat_counts(f.read().split()))
    if not tokens:
        raise FileFormatError(
            f"{who}: {filepath} carries no data after the title line.")
    n = int(fortran_float(tokens[0]))
    if n <= 0:
        raise FileFormatError(
            f"{who}: {filepath} declares {n} range/depth positions.")
    pos_tokens, cursor = take_tokens(
        tokens, 1, n, f"{n} range/depth positions", filepath)
    positions = np.array([fortran_float(t) for t in pos_tokens])
    rest = tokens[cursor:]
    block = 1 + n
    nt = len(rest) // block
    if len(rest) - nt * block:
        warnings.warn(
            f"{who}: {filepath} ends {len(rest) - nt * block} value(s) into "
            f"a time step of {block} values, which are not a complete step "
            f"and were dropped; {nt} time step(s) read. The run was cut "
            f"short while writing.",
            IOWarning, skip_file_prefixes=USER_FRAME_SKIP)
    data = np.array([fortran_float(t) for t in rest[:nt * block]],
                    dtype=float).reshape(nt, block)
    return (title_line, positions, np.ascontiguousarray(data[:, 0]),
            np.ascontiguousarray(data[:, 1:]))


@dataclass(frozen=True, eq=False)
class RtsFile(ExportRecord):
    """A SPARC ``.rts`` time-series file as :func:`~uacpy.io.read_rts_file` reads it.

    Parameters
    ----------
    title : str
        The title line, its quotes stripped.
    positions : ndarray
        The receiver axis, m: ranges for SPARC's ``'R'`` output, depths for ``'D'``.
    times : ndarray
        The output times, s, ``(nt,)``.
    pressure : ndarray
        ``(nt, n_positions)``: ``pressure[it, i]`` at ``times[it]`` and ``positions[i]``.

    See Also
    --------
    uacpy.io.read_rts_file : Reads the file into this record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.io import RtsFile
    >>> rts = RtsFile('demo', np.array([1000.0]), np.array([0.0, 0.1]),
    ...               np.zeros((2, 1)))
    >>> rts.pressure.shape
    (2, 1)
    """

    title: str
    positions: np.ndarray
    times: np.ndarray
    pressure: np.ndarray

    _REPR_UNITS = {'times': 's'}

    _ARRAY_FIELDS = ('positions', 'times', 'pressure')
    _XARRAY_FIELDS = {'pressure': 'pressure', 'time': 'times',
                      'position': 'positions'}

    def _payload(self):
        return {'pressure': (self.pressure, ('time', 'position'), '')}

    def _coords(self):
        return {'time': (self.times, 's'), 'position': (self.positions, 'm')}


@typed_format_error
def read_rts_file(filepath: Union[str, Path]) -> RtsFile:
    r"""Read a SPARC time-series file (``.rts``).

    The file stores no analysis frequency: a caller transforming the series
    to a pressure passes its own.

    Parameters
    ----------
    filepath : str or Path
        The file to read.

    Returns
    -------
    RtsFile
        The title, the receiver ``positions`` (ranges or depths, m), the
        ``times`` (s) and ``pressure`` ``(nt, n_positions)``.

    Raises
    ------
    MissingFileError
        No file at the path.
    FileFormatError
        No data after the title, or a position count not positive.

    Warns
    -----
    IOWarning
        Values past the last whole time step, dropped.

    See Also
    --------
    uacpy.SPARC : The model that writes and reads the file.

    Examples
    --------
    >>> from uacpy.io import read_rts_file
    >>> with open('run.rts', 'w') as f:
    ...     _ = f.write("'demo'\n2\n1000.0 2000.0\n0.0 1.0 2.0\n0.1 3.0 4.0\n")
    >>> rts = read_rts_file('run.rts')
    >>> rts.positions.tolist(), rts.times.tolist(), rts.pressure.tolist()
    ([1000.0, 2000.0], [0.0, 0.1], [[1.0, 2.0], [3.0, 4.0]])
    """
    filepath = path_with_default_suffix(filepath, '.rts')
    require_model_output(filepath, 'read_rts_file')
    title_line, ranges, time, p = _read_time_series_stream(
        filepath, 'read_rts_file')
    return RtsFile(title=_strip_fortran_quotes(title_line), positions=ranges,
                   times=time, pressure=p)
