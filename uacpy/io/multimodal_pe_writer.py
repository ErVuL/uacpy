"""
Writer for the ``multimodal_pe.in`` text deck of the multimodal PE solver
(``uacpy/native/multimodal_pe``, whose source gives the format).

Every record is a list-directed read, so numbers are written at full
precision and a long axis may take one line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.io._fortran_records import deck_title


def write_multimodal_pe_input(
    filepath: Union[str, Path],
    *,
    frequency: float,
    c0: float,
    source_depth: float,
    absorber_top: float,
    absorber_width: float,
    absorber_strength: float,
    n_basis: int,
    n_pade: int,
    numerator_degree: int,
    xi_band: Tuple[float, float],
    receiver_depths,
    receiver_ranges,
    media: Sequence[Tuple[float, int, Sequence[dict]]],
    beam_pattern: Optional[np.ndarray] = None,
    title: str = 'uacpy multimodal_pe.in',
) -> None:
    """Write the ``multimodal_pe.in`` deck of one multimodal PE run.

    Parameters
    ----------
    filepath : str or Path
        Output path; the binary opens ``multimodal_pe.in`` in its directory.
    frequency : float
        Frequency, Hz.
    c0 : float
        Reference sound speed, m/s.
    source_depth : float
        Source depth, m.
    absorber_top : float
        Depth the absorbing layer starts at, m.
    absorber_width : float
        Thickness of the absorbing layer, m.
    absorber_strength : float
        ``σ`` of its complex stretching ``1 + iσx²``, ``x`` from 0 to 1 over
        the layer.
    n_basis : int
        Number of sine functions the pressure is expanded on.
    n_pade : int
        Number of Padé terms.
    numerator_degree : int
        Degree of the Padé numerator, ``n_pade`` or one less.
    xi_band : (float, float)
        Band of ``ξ = (k_r/k0)² − 1`` a step cut at a receiver is fitted on.
    receiver_depths : array_like
        Receiver depths, m.
    receiver_ranges : array_like
        Receiver ranges, m, ascending, within the media.
    media : list of (float, int, list of dict)
        Range step (m), number of steps and layers of each medium, in order
        from range 0. A layer has the keys
        ``top``, ``bottom`` (m), ``density`` (g/cm³) and ``profile``, rows of
        ``(depth, sound speed, attenuation in dB/λ)``, linear between them.
    beam_pattern : ndarray, optional
        ``(N, 2)`` rows of angle (deg, positive downward) and linear
        amplitude. Default is None: omnidirectional.
    title : str, optional
        First line, free text. Default is ``'uacpy multimodal_pe.in'``.

    Raises
    ------
    ConfigurationError
        Without a code: no medium, or one without a layer, a range step or a
        positive step length.

    See Also
    --------
    uacpy.io.read_multimodal_pe_output : Reads the field the run writes.
    uacpy.MultimodalPE : The model that writes the deck.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_multimodal_pe_input
    >>> water = dict(top=0.0, bottom=100.0, density=1.0,
    ...              profile=[(0.0, 1500.0, 0.0)])
    >>> sand = dict(top=100.0, bottom=118.0, density=1.8,
    ...             profile=[(100.0, 1700.0, 0.5)])
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'multimodal_pe.in')
    ...     write_multimodal_pe_input(
    ...         path, frequency=100.0, c0=1600.0, source_depth=50.0,
    ...         absorber_top=118.0, absorber_width=34.0, absorber_strength=30.0,
    ...         n_basis=60, n_pade=8, numerator_degree=7, xi_band=(-0.6, 0.1),
    ...         receiver_depths=[50.0], receiver_ranges=[5000.0],
    ...         media=[(5000.0, 1, [water, sand])])
    ...     print(open(path).readline().strip())
    uacpy multimodal_pe.in
    """
    if not media or not all(
            dr > 0 and n_steps >= 1 and layers
            for dr, n_steps, layers in media):
        raise ConfigurationError(
            "write_multimodal_pe_input: media must hold at least one medium, "
            "each with a positive step length, a range step and a layer.")
    rows = np.empty((0, 2)) if beam_pattern is None else np.asarray(
        beam_pattern, dtype=float)

    def line(*values) -> str:
        return ' '.join(repr(v) if isinstance(v, int) else repr(float(v))
                        for v in values)

    deck = [
        deck_title(title),
        line(frequency, c0),
        line(source_depth),
        line(absorber_top, absorber_width, absorber_strength),
        line(int(n_basis), int(n_pade), int(numerator_degree)),
        line(*xi_band),
        line(len(rows)),
        *(line(*row) for row in rows),
    ]
    for axis in (receiver_depths, receiver_ranges):
        axis = np.atleast_1d(np.asarray(axis, dtype=float))
        deck += [line(axis.size), *(line(v) for v in axis)]
    deck.append(line(len(media)))
    for dr, n_steps, layers in media:
        deck.append(line(dr, int(n_steps), len(layers)))
        for layer in layers:
            deck.append(line(layer['top'], layer['bottom'], layer['density'])
                        + f" {len(layer['profile'])}")
            deck += [line(*row) for row in layer['profile']]
    Path(filepath).write_text('\n'.join(deck) + '\n', encoding='utf-8')
