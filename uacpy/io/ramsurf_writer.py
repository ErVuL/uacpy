"""
Writer for the Collins-style ``ram.in`` text input shared by the RAM family
binaries uacpy dispatches to:

- ``ramgeo``      — fluid PE, flat surface, range-dependent layered bottom
- ``ramsurf1.5``  — fluid PE, *variable* surface (rough surface / beach)
- ``rams0.5``     — *elastic* PE (RAMS), flat surface, layered elastic bottom

Format reference: ``third_party/ramsurf/readme.orig`` and the upstream
``setup`` subroutines. RAMS swaps row-5's ``ns, rs`` fields for ``irot,
theta`` and adds two profile blocks per range (shear speed + shear
attenuation). RAMSurf inserts a surface ``(range, depth)`` block right
after row 5; ``ramgeo`` uses the base layout.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import ConfigurationError, FallbackWarning


#: Block terminator. Every RAM-family block reader stops on a negative first
#: column and never on a count: ``zread`` loops until ``zi.lt.0.0``
#: (``ramsurf/ramsurf1.5.f:205-206``) and the surface / bathymetry loops until
#: ``rsrf(i).lt.0.0`` / ``rb(i).lt.0.0`` (``:83-84``, ``:91-92``). The second
#: column is read but discarded on that row.
_TERM = "-1 -1\n"


def _write_block(
    fh,
    pairs: Sequence[Tuple[float, float]],
) -> None:
    """Write a ``(depth, value)`` block followed by the ``-1 -1`` terminator.

    ``zread`` pins each pair to the grid node ``i = int(1.5 + z/dz)`` and
    linearly interpolates between pinned nodes (``ramsurf1.5.f:202-219``), so
    the block is a control-point list on a ``dz`` grid, not a sampled curve.
    Two pairs closer together than ``dz`` collide on one node; ``:208`` pushes
    the second down a node rather than merging them, which shifts it by up to
    ``dz``. Keep the pairs at least ``dz`` apart to place them exactly.
    """
    # len(), not truthiness: `pairs` may arrive as an ndarray, where
    # `not pairs` raises numpy's "truth value of an array is ambiguous"
    # ValueError instead of this module's typed error.
    if len(pairs) == 0:
        raise ConfigurationError(
            "Cannot write empty profile block: RAM reads each block until "
            "its terminator, so a block needs at least one (depth, value) "
            "pair. Supply the profile, or drop the block from the deck.")
    for d, v in pairs:
        fh.write(f"{float(d):.12g} {float(v):.12g}\n")
    fh.write(_TERM)


def _notice_unread_blocks(kind: str, surface, range_segments) -> None:
    """Say which of the given profiles the ``kind`` deck does not carry:
    only ``ramsurf`` reads a surface block (``ramsurf1.5.f:83``), and only
    ``rams`` the shear speed and shear attenuation blocks
    (``rams0.5.f:193``, ``:196``)."""
    unread = []
    if kind != 'ramsurf' and surface is not None and len(surface) > 0:
        unread.append("surface (only kind='ramsurf' reads a surface block, "
                      "ramsurf1.5.f:83)")
    shear = sorted({key for seg in range_segments
                    for key in ('bottom_cs', 'bottom_attns') if key in seg})
    if kind != 'rams' and shear:
        unread.append(f"the range segments' {', '.join(shear)} (only "
                      f"kind='rams' reads shear blocks, rams0.5.f:193, :196)")
    if unread:
        warnings.warn(
            f"write_ram_in(kind={kind!r}) does not write "
            f"{'; '.join(unread)}.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


def write_ram_in(
    filepath: Union[str, Path],
    *,
    kind: str,
    frequency: float,
    zs: float,
    zr_line: float,
    rmax_march: float,
    dr: float,
    range_decimation: int,
    zmax: float,
    dz: float,
    depth_decimation: int,
    zmplt: float,
    c0: float,
    n_pade: int,
    bathymetry: Sequence[Tuple[float, float]],
    range_segments: Sequence[dict],
    surface: Optional[Sequence[Tuple[float, float]]] = None,
    n_stability: int = 1,
    stability_range: float = 0.0,
    rams_rotation: int = 1,
    rams_rotation_angle_deg: float = 45.0,
    title: str = "uacpy ram.in",
) -> None:
    """Write a Collins-style ``ram.in`` deck for rams0.5, ramsurf1.5 or ramgeo1.5.

    Parameters
    ----------
    filepath : str or Path
        Output path: ``ram.in``, ``ramgeo.in`` or ``rams.in``, as the binary
        opens it.
    kind : {'rams', 'ramsurf', 'ramgeo'}
        Target binary: ``'ramsurf'`` adds the surface block, ``'rams'`` the shear blocks.
    frequency : float
        The frequency the deck marches, Hz.
    zs : float
        Source depth, m.
    zr_line : float
        Depth of the ``tl.line`` output, m.
    rmax_march : float
        Range the march reaches, m.
    dr : float
        Range step, m.
    range_decimation : int
        Output range stride, the deck's ``ndr``.
    zmax : float
        Depth of the computational grid, m.
    dz : float
        Depth step, m.
    depth_decimation : int
        Output depth stride, the deck's ``ndz``.
    zmplt : float
        Maximum output depth, m.
    c0 : float
        Reference sound speed, m/s.
    n_pade : int
        Number of Padé coefficients.
    bathymetry : list of (float, float)
        Seafloor ``(range, depth)`` pairs, m; the binary holds the last depth beyond them.
    range_segments : list of dict
        One profile set per range section: keys ``range`` (ignored on the
        first), ``water_ssp``, ``bottom_c``, ``bottom_rho``, ``bottom_attn``,
        ``bottom_cs`` and ``bottom_attns`` (rams), optional ``water_attn``
        (dB/λ), each a list of ``(depth, value)``.
    surface : list of (float, float), optional
        Surface ``(range, depth)`` pairs, m, depth ≥ 0; for ``'ramsurf'``.
        Default is None.
    n_stability : int, optional
        Row-5 ``ns`` of ramgeo and ramsurf. Default is 1.
    stability_range : float, optional
        Row-5 ``rs`` of ramgeo and ramsurf, m. Default is 0.0.
    rams_rotation : int, optional
        Row-5 ``irot`` of rams: 1 turns the Padé rotation on. Default is 1.
    rams_rotation_angle_deg : float, optional
        Row-5 ``theta`` of rams, degrees, in (0, 90). Default is 45.0.
    title : str, optional
        Row 1, free text. Default is ``'uacpy ram.in'``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``kind``, ``'ramsurf'`` without ``surface``,
        ``'rams'`` without the shear blocks in every segment, ``water_attn`` in
        some segments only, an empty profile block.

    Warns
    -----
    FallbackWarning
        A ``surface`` or shear block given to a ``kind`` that does not write it.

    See Also
    --------
    uacpy.io.read_tl_grid : Reads the grid the run writes.
    uacpy.RAM : The model that writes the deck.

    Examples
    --------
    >>> import os, tempfile
    >>> from uacpy.io import write_ram_in
    >>> segment = {'water_ssp': [(0.0, 1500.0), (100.0, 1500.0)],
    ...            'bottom_c': [(100.0, 1700.0)], 'bottom_rho': [(100.0, 1.5)],
    ...            'bottom_attn': [(100.0, 0.5), (300.0, 10.0)]}
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = os.path.join(d, 'ramgeo.in')
    ...     write_ram_in(path, kind='ramgeo', frequency=100.0, zs=50.0,
    ...                  zr_line=50.0, rmax_march=5000.0, dr=10.0,
    ...                  range_decimation=1, zmax=300.0, dz=1.0,
    ...                  depth_decimation=1, zmplt=150.0, c0=1500.0, n_pade=8,
    ...                  bathymetry=[(0.0, 100.0)], range_segments=[segment])
    ...     print(open(path).readline().strip())
    uacpy ram.in
    """
    kind = kind.lower()
    if kind not in ('rams', 'ramsurf', 'ramgeo'):
        raise ConfigurationError(
            f"kind must be 'rams', 'ramsurf' or 'ramgeo'; got {kind!r}."
        )
    # Same reason as the profile-block guard: `surface` may be an ndarray.
    if kind == 'ramsurf' and (surface is None or len(surface) == 0):
        raise ConfigurationError("kind='ramsurf' requires a surface profile.")
    if kind == 'rams':
        for seg in range_segments:
            if 'bottom_cs' not in seg or 'bottom_attns' not in seg:
                raise ConfigurationError(
                    "kind='rams' requires bottom_cs and bottom_attns "
                    "in every range segment."
                )
    with_water_attn = [seg.get('water_attn') is not None
                       for seg in range_segments]
    if any(with_water_attn) and not all(with_water_attn):
        raise ConfigurationError(
            "write_ram_in: water_attn must be given in every range segment "
            "or in none. The binary reads a fifth block per section only "
            "when row 5 announces it, so a mixed deck would misread the "
            "next section's range line as a profile block.")
    iattw = 1 if all(with_water_attn) and with_water_attn else 0
    _notice_unread_blocks(kind, surface, range_segments)

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as fh:
        # Rows 1-5 go to ``setup``: title, (freq zs zr), (rmax dr ndr),
        # (zmax dz ndz zmplt), then row 5 — (c0 np ns rs) for the fluid
        # codes (``ramsurf1.5.f:76-80``, ``ramgeo1.5.f:104-108``) or
        # (c0 np irot theta) for RAMS (``rams0.5.f:105-109``).
        #
        # Every float is written at 12 significant digits (list-directed
        # Fortran reads take any real spelling). ``dz`` is the critical one:
        # the binaries place the seafloor at ``iz = int(1 + zb/dz)``
        # (``ramgeo1.5.f:133``, ``ramsurf1.5.f:118``) or ``iz = int(zb/dz)``
        # (``rams0.5.f:135``), a truncation with a cliff exactly at integer
        # ``zb/dz`` either way — a deck value rounded above ``h/n`` moves the
        # seafloor node a whole cell up.
        fh.write(f"{title}\n")
        fh.write(f"{float(frequency):.12g} {float(zs):.12g} {float(zr_line):.12g}\n")
        fh.write(f"{float(rmax_march):.12g} {float(dr):.12g} {int(range_decimation)}\n")
        fh.write(
            f"{float(zmax):.12g} {float(dz):.12g} {int(depth_decimation)} {float(zmplt):.12g}\n"
        )
        # A fifth number announces the water-attenuation block: the patched
        # readers take row 5 as a string and try five items, falling back
        # to four (``uacpyh`` in each source). Stock decks stay four
        # numbers so the row is unchanged when no block follows.
        tail = ' 1' if iattw else ''
        if kind == 'rams':
            fh.write(
                f"{float(c0):.12g} {int(n_pade)} {int(rams_rotation)} {float(rams_rotation_angle_deg):.12g}{tail}\n"
            )
        else:
            fh.write(
                f"{float(c0):.12g} {int(n_pade)} {int(n_stability)} {float(stability_range):.12g}{tail}\n"
            )

        if kind == 'ramsurf':
            _write_block(fh, surface)

        _write_block(fh, bathymetry)

        # ``profl`` reads a segment's profile blocks first and only then the
        # range at which the *next* segment starts (``rams0.5.f:198``,
        # ``ramsurf1.5.f:180``), defaulting it to ``2*rmax`` at EOF. On disk
        # that puts each range line between the blocks it separates, which is
        # what writing it ahead of every segment but the first produces.
        for i, seg in enumerate(range_segments):
            if i > 0:
                fh.write(f"{float(seg['range']):.12g}\n")
            _write_block(fh, seg['water_ssp'])
            _write_block(fh, seg['bottom_c'])
            if kind == 'rams':
                _write_block(fh, seg['bottom_cs'])
            _write_block(fh, seg['bottom_rho'])
            _write_block(fh, seg['bottom_attn'])
            if kind == 'rams':
                _write_block(fh, seg['bottom_attns'])
            # Last in the section, before the next range line: ``profl``
            # reads it right after the sediment blocks when iattw is set.
            if iattw:
                _write_block(fh, seg['water_attn'])
