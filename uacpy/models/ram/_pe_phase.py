"""Per-backend phase-convention conversion for parabolic-equation outputs.

Every uacpy PE backend writes a slightly different quantity to disk
(carrier baked in vs bare envelope vs an extra ``exp(-iπ/4) / (4π)``
factor). Downstream broadband synthesis (``Field.synthesize_time_series``
and ``Field.to_time_trace``) expects a single canonical form: the
**engineering travelling-wave** pressure

    p̄(r, z, f)  ∝  ψ̄(r, z, f) · exp(-i k₀ r) · exp(-iπ/4) / √r

where ψ is the slow PE envelope, k₀ = ω/c₀ is the reference wavenumber,
and the bar denotes complex conjugation (the conjugate flips the
mpiramS / Collins ``exp(+i k₀ r)`` carrier, the physics ``exp(-iωt)``
convention, to the ``exp(+iωt)`` engineering sign uacpy uses everywhere
else). ``exp(-iπ/4)`` is the conjugate of the point source's far-field
phase: in the physics sign a unit point source radiates
``(i/4)·H₀⁽¹⁾(k₀r)`` per mode, and with
``H₀⁽¹⁾(k₀r) ≈ √(2/(π k₀ r))·exp(+i(k₀r - π/4))`` the prefactor
``i = exp(+iπ/2)`` lifts the Hankel ``-π/4`` to
``exp(+i(k₀r + π/4))/√(8π k₀ r)`` (JKPS §5.2, eq. (5.14), whose prefactor
is ``i·e^{-iπ/4}``); conjugated, that is ``exp(-i k₀ r)·exp(-iπ/4)``.
mpiramS bakes the ``+π/4`` into what it
writes; the Collins codes factor out only ``exp(+i k₀ r)``
(``ramgeo1.5.f:436``, ``ramsurf1.5.f:445``, ``rams0.5.f:270``), so their
branches apply it here.

Three convention strings cover the four vendored binaries (ramgeo writes
the bare envelope, so it reuses ``'ramsurf'``):

============  ========================================================  =======================================
convention    What the backend writes                                    Fortran source
============  ========================================================  =======================================
``'mpirams'`` ``psif = ψ · exp(+i(k₀ r + π/4)) / (4π)``                  ``third_party/mpiramS/`` patched output
``'rams'``    ``ψ · exp(+i k₀ (dr + (r-dr) rot₀)) / √r`` (g₀ per step)    ``rams0.5.f:848-851`` (g₀ at ``:889``),
                                                                        ``/√r`` at ``:270``
``'ramsurf'`` ``ψ / √r``             (bare envelope, no carrier)         ``ramsurf1.5.f:445`` (ramgeo ``:436``);
                                                                        no ``g0`` anywhere
============  ========================================================  =======================================

The patched Collins dumps (``rams``, ``ramsurf``, ``ramgeo``) write
``ur/sqrt(r+eps)``: their fields are already divided by ``√r``, so their
callers pass ``apply_radial=False``; mpiramS's ``psif`` is not, and its
callers keep the default ``apply_radial=True``. A new backend applies
``1/√r`` exactly once — in its dump or here, never both.

The rams carrier is ``exp(+i k₀ r rot₀)`` up to a constant: the
self-starter's last solve (``rams0.5.f:378``) runs ``epade`` with
``irot=0``, which stamps one unrotated ``exp(+i k₀ dr)`` before ``rpade``
takes over at ``:889``, so the baked phase at ``r = n·dr`` is
``k₀·dr·(1 + (n-1)·rot₀)``, a fixed ``k₀·dr·(1-rot₀)`` offset (a few
degrees at uacpy's ``dr ≤ λ/25``) that no per-range correction removes.

A new backend's phase convention is one new branch here plus the mapping
of its kind to the convention name in ``_domain.deck_convention``; the
backend itself also needs its binary row, dispatch, writer and reader,
array limits and depth conventions elsewhere in ``models/ram/``.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field, PhaseReference
from uacpy.io.mpirams_reader import PsifFile
from uacpy.io.ramsurf_reader import PeGrid


# Canonical convention names — keep these in sync with the table in the
# module docstring. The values double as the strings the reader output
# carries.
MPIRAMS = 'mpirams'
RAMS = 'rams'
RAMSURF = 'ramsurf'

_VALID_CONVENTIONS = frozenset({MPIRAMS, RAMS, RAMSURF})


def _broadcast_shape(
    psi_shape: tuple,
    range_axis: int,
    freq_axis: Optional[int],
    ranges: np.ndarray,
    k0: Optional[np.ndarray],
) -> tuple:
    """Return broadcast-compatible shapes for ``ranges`` and ``k0``
    against ``psi_shape``, both with singleton dims elsewhere."""
    ndim = len(psi_shape)
    rng_shape = [1] * ndim
    rng_shape[range_axis] = ranges.size
    out = (tuple(rng_shape),)
    if k0 is not None and freq_axis is not None:
        k0_shape = [1] * ndim
        k0_shape[freq_axis] = k0.size
        out = out + (tuple(k0_shape),)
    return out


def psi_to_travelling_wave(
    psi: np.ndarray,
    *,
    convention: str,
    ranges: np.ndarray,
    range_axis: int,
    k0: Optional[Union[float, np.ndarray]] = None,
    freq_axis: Optional[int] = None,
    apply_radial: bool = True,
) -> np.ndarray:
    """Convert a PE backend's raw output to engineering travelling-wave
    pressure ``p̄ ∝ ψ̄ · exp(-i k₀ r) · exp(-iπ/4) / √r``.

    Parameters
    ----------
    psi : ndarray
        The complex envelope (or carrier-baked variant) read off disk.
        Any rank; ``range_axis`` and (optionally) ``freq_axis`` index
        into its shape.
    convention : str
        One of ``'mpirams'``, ``'rams'``, ``'ramsurf'``. See the module
        docstring for what each backend writes.
    ranges : ndarray
        1-D array of receiver ranges in metres. Length matches
        ``psi.shape[range_axis]``. Values must be strictly positive
        when ``apply_radial=True`` or ``convention='ramsurf'``; the
        caller is responsible for clipping non-positive ranges.
    range_axis : int
        Axis of ``psi`` corresponding to ``ranges``.
    k0 : float or 1-D ndarray, optional
        Reference wavenumber ``ω/c₀``. Scalar for narrowband, 1-D
        ``(n_f,)`` for broadband. Required for ``'ramsurf'`` (the
        carrier the binary did not write) and ignored otherwise.
    freq_axis : int, optional
        Axis of ``psi`` corresponding to ``k0`` (broadband only).
    apply_radial : bool, optional
        When True (default), multiply by ``1/√r``. Pass False for a
        backend whose output already carries it (the patched Collins dumps
        write ``ur/sqrt(r+eps)``, see the module table), or when the caller
        applies it after its own interpolation / reshaping.

    Returns
    -------
    ndarray, same shape as ``psi``, complex.
    """
    if convention not in _VALID_CONVENTIONS:
        raise ConfigurationError(
            f"unknown PE convention: {convention!r}; valid: "
            f"{sorted(_VALID_CONVENTIONS)}."
        )

    psi_bar = np.conj(psi)
    ranges = np.asarray(ranges, dtype=np.float64)

    rng_shape_only = _broadcast_shape(
        psi.shape, range_axis, None, ranges, None,
    )[0]

    # The point source's far-field phase exp(+iπ/4) — the i of (i/4)·H₀⁽¹⁾
    # times the Hankel exp(-iπ/4), JKPS eq. (5.14) — under the conjugated
    # carrier (see the module docstring). mpiramS bakes it into psif; the
    # Collins codes do not write it, so the RAMS / RAMSURF branches apply it.
    point_source_phase = np.exp(-1j * np.pi / 4.0)

    if convention == MPIRAMS:
        # peramx already applies the full 3-D / Hankel-asymptotic output scaling
        # scl = exp(+i(ω/c₀·r + π/4))/(4π) (peramx.f90:429); the Collins PE
        # self-starter is itself a far-field Hankel approximation (Collins 1993;
        # JKPS), so the +π/4 is the point source's far-field phase (JKPS
        # eq. (5.14)), already baked in.
        # The wrapper must therefore ONLY conjugate (peramx marches the conjugate
        # time convention) and restore the 4π — applying any extra exp(±iπ/4)
        # here would double-count that phase. Verified: conj(psif)·4π matches
        # the exact wavenumber-integration field (Scooter) to ~2° over 1–3 km.
        # |TL| is unaffected.
        out = psi_bar * (4.0 * np.pi)
    elif convention == RAMS:
        # rams0.5 marches its own carrier in, one g₀ = exp(+i k₀ Δr rot₀) per
        # range step (``rams0.5.f:849-850``), so conj recovers the carrier —
        # but the code writes no point-source π/4 (the dump at ``rams0.5.f:270``
        # divides by ``sqrt(r+eps)`` only), so it is applied here. ``rot₀`` is the
        # rotated-Padé scalar (``rams0.5.f:865-888``; exactly 1 when the
        # rotation is off, ``:909``) and is left in — it belongs to the
        # operator, not to the phase convention.
        out = psi_bar * point_source_phase
    else:  # RAMSURF — needs explicit carrier
        if k0 is None or freq_axis is None:
            # Narrowband ramsurf: a scalar k0 with no freq_axis is OK.
            if k0 is None:
                raise ConfigurationError(
                    "convention='ramsurf' requires k0= for the carrier."
                )
            if np.size(k0) != 1:
                raise ConfigurationError(
                    f"convention='ramsurf' with {np.size(k0)} k0 values "
                    f"needs freq_axis= naming the frequency axis they run "
                    f"along.")
            carrier = np.exp(-1j * float(k0) * ranges).reshape(rng_shape_only)
        else:
            k0_arr = np.atleast_1d(np.asarray(k0, dtype=np.float64))
            rng_shape, k0_shape = _broadcast_shape(
                psi.shape, range_axis, freq_axis, ranges, k0_arr,
            )
            carrier = np.exp(
                -1j * k0_arr.reshape(k0_shape) * ranges.reshape(rng_shape)
            )
        # ramsurf1.5 / ramgeo write the bare envelope: the carrier at :445 /
        # :436 carries no π/4, so the point-source phase is applied here as
        # well.
        out = psi_bar * carrier * point_source_phase

    if apply_radial:
        radial = (1.0 / np.sqrt(ranges)).reshape(rng_shape_only)
        out = out * radial

    return out


def envelope_to_pressure(grid: Union[PeGrid, PsifFile], *,
                         backend: Optional[str] = None,
                         frequency: Optional[float] = None,
                         c0: Optional[float] = None) -> Field:
    """A RAM binary's complex output file, as :mod:`uacpy.io` reads it, as
    the travelling-wave pressure a RAM run takes onto its receivers, on the
    file's own grid: :func:`psi_to_travelling_wave`, the conversion the run
    applies (the module table).

    - an mpiramS ``psif.dat`` (:func:`uacpy.io.read_psif`):
      ``conj(ψ)·4π/√r``, the carrier and the point-source phase being in
      the file (``peramx.f90:429``); a depth x range x frequency Field.
    - a ramgeo or ramsurf ``pcomplex.bin``
      (:func:`uacpy.io.read_pcomplex_grid`, a ``PeGrid`` of quantity
      ``'pe_envelope'``), ``backend=`` naming which:
      ``conj(ψ)·e^{-ik0 r}·e^{-iπ/4}``, ``k0 = 2π·frequency/c0`` with the
      deck's ``freq`` and reference speed ``c0`` (``ramsurf1.5.f:110``,
      ``k0=omega/c0``; a RAM run's ``run_settings.engine.c0``), the
      ``1/√r`` being in the file; a depth x range Field.

    rams0.5's ``pcomplex.bin`` is refused: it holds the dilatation, the
    pressure over ``λ(z)`` (``rams0.5.f:251,263,270``), which a RAM run
    rescales by ``λ(z, r)/λ(z_s, 0)`` from the profile sections of its
    deck (``_collins.rams_pressure_from_dilatation``); a grid alone carries
    no sections. A sample at range 0 has no ``1/√r`` (mpiramS) and comes
    back NaN.

    Parameters
    ----------
    grid : PeGrid or PsifFile
        The file as read.
    backend : {'ramgeo', 'ramsurf'}, optional
        The Collins binary that wrote a ``pcomplex.bin``; not used for a
        ``psif.dat``.
    frequency, c0 : float, optional
        The deck's frequency (Hz) and reference speed (m/s), for a
        ``pcomplex.bin``.

    Returns
    -------
    Field
        The pressure (``phase_reference='travelling_wave'``), complex128.

    Raises
    ------
    ConfigurationError
        For a transmission-loss grid, a rams0.5 or unnamed backend, or a
        ``pcomplex.bin`` without ``frequency`` and ``c0``.
    """
    if isinstance(grid, PsifFile):
        ranges = np.asarray(grid.ranges, dtype=np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            pressure = psi_to_travelling_wave(
                np.asarray(grid.pe_field), convention=MPIRAMS,
                ranges=np.where(ranges > 0.0, ranges, np.nan), range_axis=2)
        return Field(
            data=np.moveaxis(pressure, 1, 2).astype(np.complex128),
            coords={'depth': np.asarray(grid.depths, dtype=float),
                    'range': ranges,
                    'frequency': np.asarray(grid.frequencies, dtype=float)},
            model='RAM', backend='mpirams',
            frequencies=np.asarray(grid.frequencies, dtype=float),
            phase_reference=PhaseReference.TRAVELLING_WAVE.value)
    if not (isinstance(grid, PeGrid) and grid.quantity == 'pe_envelope'):
        raise ConfigurationError(
            f"envelope_to_pressure: needs a pcomplex.bin envelope "
            f"(read_pcomplex_grid) or a psif.dat (read_psif); got "
            f"{getattr(grid, 'quantity', type(grid).__name__)!r}.",
            remediation="A tl.line / tl.grid already holds transmission "
                        "loss; read the complex file instead.")
    if backend == RAMS:
        raise ConfigurationError(
            "envelope_to_pressure: rams0.5's pcomplex.bin holds the "
            "dilatation, the pressure over lambda(z) (rams0.5.f:251,263,270), "
            "which a RAM run rescales by lambda(z, r)/lambda(z_s, 0) from the "
            "profile sections of its deck; the grid carries no sections.",
            remediation="Use the RAM run's own Field (RAM(backend='rams')"
                        ".run(...)), which applies the rescaling.")
    if backend not in ('ramgeo', 'ramsurf'):
        raise ConfigurationError(
            f"envelope_to_pressure: backend={backend!r}; name the Collins "
            f"binary that wrote the pcomplex.bin, 'ramgeo' or 'ramsurf'.",
            remediation="A RAM run's run_settings.engine.backend names it.")
    if frequency is None or c0 is None:
        raise ConfigurationError(
            "envelope_to_pressure: a pcomplex.bin envelope carries no "
            "carrier, so frequency= and c0= (the deck's freq and reference "
            "speed) are needed for k0 = 2*pi*frequency/c0.",
            remediation="A RAM run's run_settings.engine.c0 is its c0.")
    pressure = psi_to_travelling_wave(
        np.asarray(grid.data), convention=RAMSURF,
        ranges=np.asarray(grid.ranges, dtype=np.float64), range_axis=1,
        k0=2.0 * np.pi * float(frequency) / float(c0), apply_radial=False)
    return Field(
        data=pressure.astype(np.complex128),
        coords={'depth': np.asarray(grid.depths, dtype=float),
                'range': np.asarray(grid.ranges, dtype=float)},
        model='RAM', backend=backend, frequencies=float(frequency),
        phase_reference=PhaseReference.TRAVELLING_WAVE.value)
