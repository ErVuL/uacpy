"""
Writer for ``star.in``, the binary deck of the STAR solver
(``uacpy/native/star``, whose ``main`` reads it).

The file is a plain stream with no record markers: the 8 characters
``STAR0002``, twelve 4-byte integers, then 8-byte reals and 4-byte integers in
the order :func:`write_star_input` writes them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np

from uacpy.core.engine_defaults import STAR_TOLERANCE
from uacpy.core.exceptions import ConfigurationError

#: What a slab holds in one row of the mesh.
ROW_VOID, ROW_RIGID, ROW_FLUID, ROW_SOLID = 0, 1, 2, 3

#: The floor of the mesh, by the ``acoustic_type`` of the half-space.
_FLOORS = {'half-space': 2, 'rigid': 1, 'vacuum': 0}


def write_star_input(
    filepath: Union[str, Path],
    *,
    frequency: float,
    order: int,
    ranges,
    depths,
    kinds,
    materials,
    media: Sequence[dict],
    n_absorber: int,
    floor: str,
    near_slabs: int,
    source_depths,
    receiver_depths,
    receiver_ranges,
    source_weights=None,
    open_slabs: int = 0,
    tolerance: float = STAR_TOLERANCE,
    memory_gb: float = 4.0,
) -> None:
    """Write the ``star.in`` deck of one STAR run.

    Parameters
    ----------
    filepath : str or Path
        Output path; the binary opens ``star.in`` in its directory.
    frequency : float
        Frequency, Hz.
    order : int
        Polynomial order of the elements.
    ranges : array_like
        Ranges of the ``J + 1`` slab faces, m, from 0, increasing.
    depths : array_like
        Depths of the ``E + 1`` element edges on each face, m, positive
        downward, shape ``(J + 1, E + 1)``.
    kinds : array_like of int
        What fills each row of each slab, shape ``(J, E)``: 0 void, 1 rigid,
        2 fluid, 3 solid.
    materials : array_like of int
        Index in ``media`` of each row of each slab, shape ``(J, E)``.
    media : list of dict
        ``density`` (g/cm³), ``sound_speed`` (m/s), ``attenuation`` (dB/λ),
        ``shear_speed`` and ``shear_attenuation``; a medium with ``profile``,
        ``(ranges, depths, sound speeds, attenuations)`` with the last two of
        shape ``(n_ranges, n_depths)``, reads those, linear between them.
    n_absorber : int
        Rows at the bottom of the mesh that hold the absorbing layer.
    floor : {'half-space', 'rigid', 'vacuum'}
        What closes the mesh below.
    near_slabs : int
        Slabs next to the axis solved in cylindrical form, eliminated together.
    source_depths : array_like
        Depths of the point sources on the axis, m.
    receiver_depths : array_like
        Receiver depths, m.
    receiver_ranges : array_like
        Receiver ranges, m.
    source_weights : array_like of complex, optional
        Amplitude of each source. Default is None: 1.
    open_slabs : int, optional
        Slabs next to the source, fewer than ``near_slabs``, where an echo is a
        wave of its own that leaves behind the source. Default is 0: none, the
        echo passes through the axis and comes out again.
    tolerance : float, optional
        Relative residual of the equations the solver stops at. Default is
        1e-5.
    memory_gb : float, optional
        Memory the solver may fill, GB: past it factorised slabs are recomputed
        and the range is solved in sections. Default is 4.0.

    Raises
    ------
    ConfigurationError
        ``mesh.shape_mismatch``: arrays whose shapes disagree.
        ``choice.unknown``: a ``floor`` outside its set.

    See Also
    --------
    uacpy.io.read_star_output : Reads the field the run writes.
    uacpy.STAR : The model that writes the deck.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from uacpy.io import write_star_input
    >>> faces = np.arange(0.0, 501.0, 15.0)
    >>> depths = np.tile([0.0, 15.0, 30.0], (faces.size, 1))
    >>> rows = np.full((faces.size - 1, 2), 2)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'star.in')
    ...     write_star_input(
    ...         path, frequency=100.0, order=8, ranges=faces, depths=depths,
    ...         kinds=rows, materials=0 * rows,
    ...         media=[dict(density=1.0, sound_speed=1500.0)], n_absorber=0,
    ...         floor='rigid', near_slabs=16, source_depths=[10.0],
    ...         receiver_depths=[20.0], receiver_ranges=[400.0])
    ...     print(open(path, 'rb').read(8).decode())
    STAR0002
    """
    ranges = np.asarray(ranges, dtype=float)
    depths = np.asarray(depths, dtype=float)
    kinds, materials = np.asarray(kinds), np.asarray(materials)
    slabs = (ranges.size - 1, depths.shape[-1] - 1)
    if (depths.shape != (slabs[0] + 1, slabs[1] + 1)
            or kinds.shape != slabs or materials.shape != slabs):
        raise ConfigurationError(
            f"write_star_input: {ranges.size} faces need depths of shape "
            f"(faces, edges) and kinds and materials of shape (faces - 1, "
            f"edges - 1); got {depths.shape}, {kinds.shape} and "
            f"{materials.shape}.",
            code='mesh.shape_mismatch', parameter='depths')
    if floor not in _FLOORS:
        raise ConfigurationError(
            f"write_star_input: floor must be one of {sorted(_FLOORS)}; got "
            f"{floor!r}.",
            code='choice.unknown', parameter='floor')
    axes = [np.atleast_1d(np.asarray(axis, dtype=float)) for axis in
            (source_depths, receiver_ranges, receiver_depths)]
    weights = np.broadcast_to(np.asarray(
        1.0 if source_weights is None else source_weights,
        dtype=complex), axes[0].shape)
    profiles = [medium['profile'] for medium in media if 'profile' in medium]
    rows, numbers = [], []
    for medium in media:
        numbers.append(sum(n >= 0 for n in numbers)
                       if 'profile' in medium else -1)
        rows.append([float(medium.get(name) or 0.0) for name in (
            'density', 'sound_speed', 'attenuation', 'shear_speed',
            'shear_attenuation')])

    def real(values):
        return np.ascontiguousarray(values, dtype='=f8').tobytes()

    def whole(values):
        return np.ascontiguousarray(values, dtype='=i4').tobytes()

    parts = [
        b'STAR0002',
        whole([order, *slabs, n_absorber, len(media), len(profiles),
               near_slabs, _FLOORS[floor], *(axis.size for axis in axes),
               open_slabs]),
        real([frequency, tolerance, memory_gb]),
        real(ranges), real(depths), whole(kinds), whole(materials),
        real(rows), whole(numbers)]
    for r, z, speed, attenuation in profiles:
        parts += [whole([len(r), len(z)]), real(r), real(z),
                  real(np.stack([np.reshape(speed, (len(r), len(z))),
                                 np.reshape(attenuation, (len(r), len(z)))],
                                axis=-1))]
    parts += [real(axes[0]), real(np.column_stack([weights.real, weights.imag])),
              real(axes[1]), real(axes[2])]
    Path(filepath).write_bytes(b''.join(parts))
