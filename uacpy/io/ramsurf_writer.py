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
    """
    Write a Collins-style ``ram.in``-format file.

    Parameters
    ----------
    filepath : str or Path
        Destination file path. The filename is fixed per binary — each
        hardcodes its own OPEN: ``ramsurf1.5`` reads ``ram.in``
        (``ramsurf1.5.f:31``), ``ramgeo`` reads ``ramgeo.in``
        (``ramgeo1.5.f:62``) and ``rams0.5`` reads ``rams.in`` — so the
        caller must pass the name its target binary opens, in that
        binary's working directory.
    kind : {'rams', 'ramsurf', 'ramgeo'}
        Which binary the file is targeted at. ``'ramsurf'`` adds a
        surface block right after row 5; ``'rams'`` swaps row-5 from
        ``(ns, rs)`` to ``(irot, theta)`` and emits two extra profile
        blocks per range (shear speed + shear attenuation). ``'ramgeo'``
        is the fluid, flat-surface form — row-5 ``(ns, rs)``, no surface
        block, no shear blocks (i.e. ``'ramsurf'`` without the surface).
    frequency, zs, zr_line : float
        Frequency (Hz) of the run (the one the deck marches), source depth
        (m), receiver depth (m) at which ``tl.line`` is written.
    rmax_march, dr, range_decimation : float, float, int
        Domain range (m), range step (m), output stride (every
        ``range_decimation`` steps; the deck's ``ndr``).
    zmax, dz, depth_decimation, zmplt : float, float, int, float
        Computational depth (m), depth step (m), output stride (the deck's
        ``ndz``), plot depth (m).
    c0, n_pade : float, int
        Reference sound speed (m/s) and number of Padé coefficients.
    bathymetry : list of (range, depth)
        Seafloor profile vs range, in metres. Linearly interpolated by the
        binary, which self-extends past the last point by repeating its
        depth out to ``2*rmax`` (``ramsurf1.5.f:95-96``,
        ``ramgeo1.5.f:115-116``) or ``rmax + 2*dr`` (``rams0.5.f:116-117``),
        so the profile need not reach ``rmax_march``.
    range_segments : list of dict
        One entry per range section, in order. The first entry's
        ``range`` is ignored (initial profile); subsequent entries write
        their ``range`` on its own line before the profile blocks. Keys:

        - ``range`` (float, ignored on the first entry)
        - ``water_ssp`` : list of (depth, c)
        - ``bottom_c``  : list of (depth, c) — compressional speed
        - ``bottom_rho``: list of (depth, rho)
        - ``bottom_attn``: list of (depth, attn) — compressional attenuation
        - ``bottom_cs``  (RAMS only): list of (depth, shear speed)
        - ``bottom_attns`` (RAMS only): list of (depth, shear attenuation)
        - ``water_attn`` (optional): list of (depth, attn) — water-column
          volume attenuation in dB/wavelength, absolute depth. Either
          every segment carries it or none does. When present, row 5
          gets a fifth number ``1`` and the block is written last in each
          segment; the uacpy-patched binaries read both
          (``third_party/MODIFICATIONS.md``, *water-column attenuation*).
          A deck without it carries the stock four-number row 5 and no
          block, so a stock binary reads it.
    surface : list of (range, depth), optional
        Surface profile (only used / required when ``kind='ramsurf'``;
        given with another kind it is not written, and a ``FallbackWarning``
        says so, as for ``bottom_cs``/``bottom_attns`` outside ``'rams'``).
        ``depth`` ≥ 0 means how far below z=0 the pressure-release
        surface sits at that range. Self-extends to ``2*rmax`` like the
        bathymetry (``ramsurf1.5.f:87-88``).
    n_stability, stability_range : int, float
        Row-5 stability fields (``ramgeo`` and ``ramsurf``; ``rams`` takes
        ``irot, theta`` in their place). Default ``ns = 1``, Collins' "ns =
        1 or 2 is effective for most problems" (ram.pdf p.3), and ``rs =
        0``, "for radius of stability constraint, leave at 0"
        (``ramsurf/readme.orig:93``).
    rams_rotation, rams_rotation_angle_deg : int, float
        Row-5 elastic stability fields (``rams`` only). ``rams_rotation_angle_deg`` is the
        Padé rotation angle in degrees (0 < theta < 90). Default rotation
        on at 45°, uacpy guidance: the values :class:`~uacpy.models.RAM`
        (``backend='rams'``) writes when they are unset (no source gives
        an angle; ``ramsurf/readme.orig:168-176`` says to raise theta until
        the output stops showing NaN).
    title : str
        Header line (row 1). Free text, ignored by the binary.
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
