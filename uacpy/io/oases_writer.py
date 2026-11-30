"""
OASES Input File Writers

This module provides functions for writing input files for OASES models:
- OAST: Transmission loss module (wavenumber integration)
- OASN: Noise covariance / replica computation (oasn.tex:1)
- OASR: Plane-wave reflection-coefficient module
- OASP: Pulse / broadband transfer-function module
- OASS: Reverberation / scattered-field statistics from rough interfaces
- OASSP: Broadband realizations of the scattered field

OASES (Ocean Acoustic and Seismic Exploration Synthetics, per the source
banner at ``src/oasgun21.f:4``) was developed by Henrik Schmidt at MIT.

References:
    Schmidt, H. OASES User Guide and Reference Manual, bundled under
    ``third_party/oases/doc``; its title page reads Version 3.1
    (``doc/oases.tex:53``) while the vendored source distribution is 2.1
    (``third_party/oases/README:2``).
"""

import contextlib
import warnings
from io import StringIO
from pathlib import Path
from dataclasses import dataclass
from typing import (Callable, List, Mapping, NamedTuple, Optional, TextIO,
                    Tuple, Union)
import numpy as np

from uacpy.core.deck_limits import DECK_DEPTH_FMT, DECK_DEPTH_RESOLUTION
from uacpy.core.absorption import (_BAND_ABSORPTION_CHECK_DEPTHS,
                                   _absorption_law, minimax_anchor_frequency)
from uacpy.core.environment import BoundaryProperties, Environment
from uacpy.core.source import Source
from uacpy.core._repr import FieldsRepr
from uacpy.core.receiver import Receiver
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
    UnsupportedFeatureError,
)
from uacpy.core._export import CarrierExport
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (
    equally_spaced, real_scalar_or_none, rounded_up, steps_are_uniform,
)
from uacpy.io.input_checks import _collapsed_pair_index
from uacpy.core.units import m_to_km
from uacpy.io.oalib_writer import writable_layers
from uacpy.io._fortran_records import deck_title
from uacpy.core.engine_defaults import (
    default_c_low,
    OASES_PRESSURE_LETTER,
    OASN_INTEGRATION_OFFSET,
    OASP_FREQ_MIN,
    OASP_INTEGRATION_OFFSET,
    OASP_INTEGRAND_PLOT_STEP,
    OASP_N_TIME_SAMPLES,
    OASR_ANGLE_TYPE,
    OASR_REFLECTION_TYPE,
    OASSP_INTEGRATION_OFFSET,
    OASSP_REALIZATION,
    OASSP_SPECTRAL_EXPONENT,
    OAST_INTEGRATION_OFFSET,
    OAST_RANGE_MIN,
    OAST_VREC,
)


#: The roughness power-spectrum exponent ``M`` must exceed this, or
#: the spectrum is not integrable (oassp.tex:356-362).
MIN_SPECTRAL_EXPONENT = 1.5

#: OASR's default grazing-angle grid as ``(first, last, count)`` in
#: degrees: 0 to 90 in 0.5° steps, the grid of the manual's worked OASR
#: deck (``0 90 181 0``, oasr.tex:373). A tuple, so no caller can edit
#: the default through an array it was handed.
OASR_DEFAULT_ANGLES_DEG = (0.0, 90.0, 181)
#: OASS Block VII ``NW`` of the manual's worked deck (``2048 1 2048 #
#: dummy``, oass.tex:425); under REVERB the binary recomputes it from the
#: ``.rhs`` (unoass21.f:197-215).
OASS_N_WAVENUMBERS = 2048
#: dB — OASN reads a noise source level smaller than this in magnitude
#: as switched off (oasnun22.f:183, :276, :324).
OASN_LEVEL_DEAD_BAND_DB = 0.01


def _oasn_reads(value) -> float:
    """``value`` as OASN holds it: NOIPAR reads the noise levels
    list-directed (oasnun22.f:179, :380) into default REALs (implicit
    typing, noiprm.f:17), and the 0.01 of its gates is a REAL literal, so
    each gate is OASN's test of single-precision values."""
    return float(np.float32(value))


#: :data:`OASN_LEVEL_DEAD_BAND_DB` as OASN's gates hold it.
_OASN_DEAD_BAND_AS_READ = _oasn_reads(OASN_LEVEL_DEAD_BAND_DB)
#: Relative spread of the water sound speeds below which a profile
#: is written as one isovelocity layer.
ISOVELOCITY_RTOL = 1e-6


# ── The compiled bounds of the OASES binaries (third_party/oases/src/compar.f) ──

# OASES' own layer limit, `parameter (NLA = 1001)` in
# third_party/oases/src/compar.f:23, enforced against NL (the deck's total
# layer count, upper halfspace + water + sediments + bottom halfspace) at
# oaseun31.f:44 with '*** TOO MANY LAYERS ***'.
_OASES_MAX_LAYERS = 1001

# OASES' wavenumber-array bound, `NPEXP = 16, NP = 2**NPEXP` in
# third_party/oases/src/compar.f:37-38. OAST stops above it
# (unoast31.f:459 '>>> TOO MANY WAVENUMBERS <<<'); OASP has no such test, so
# an overrun there corrupts the transfer function instead of aborting.
_OASES_MAX_WAVENUMBERS = 65536

# OASES' transform-length bound for the time axis: `NX = MIN0(NX, 2*NP)`
# (unoasp22.f:234, unoassp30.f:202) over the same NP, applied after NT has
# been rounded up to the next power of two. Silent — neither the clamp nor
# the resulting DLFREQ appears anywhere but stdout.
_OASES_MAX_TIME_SAMPLES = 2 * _OASES_MAX_WAVENUMBERS

# Replica-axis bound: OASN STOPs '>>> TOO MANY REPLICA POINTS <<<' when any
# of NSRCZ/NSRCX/NSRCY exceeds NSMAX = 201 (oases/src/compar.f:51,
# unoasn22.f:187-188) — a character STOP, so the binary exits 0 with no
# ``.rpo`` written.
_OASES_MAX_REPLICA_POINTS = 201

# Discrete-noise-source bound: NOIPAR dimensions ZDN/XDN/YDN/DNLEVDB to the
# same NSMAX = 201 (oases/src/noiprm.f:13-14, oases/src/compar.f:51) and OASN STOPs
# '*** TOO MANY DISCRETE NOISE SOURCES ***' above it (oasnun22.f:372-373),
# again a character STOP that exits 0.
_OASES_MAX_DISCRETE_NOISE_SOURCES = 201

# OASES' receiver-depth limit, `parameter (NRD = 501)` in
# third_party/oases/src/compar.f:35 (and the twin `NRMAX = 501` at :52).
# INREC stops on `iabs(ir).gt.nrd` (oaseun31.f:1172); OASN checks the same
# bound twice, on NRCV in INPRCV (oasnun22.f:32-35) and on IR afterwards
# (unoasn22.f:163-165). All three are hard STOPs with an empty output file.
_OASES_MAX_RECEIVER_DEPTHS = 501

#: INTGR3's range-array checks (``oasiun23.f:494-509``), reached from
#: ``unoasp22.f:716`` / ``unoassp30.f:733``: ``NPLOTS*MBMAXI <= NPHALF`` and
#: ``NOUT*IR*NPLOTS*MSUFT*ISROW <= NP3``. For the point source these decks
#: write, MSUFT = 1 so MBMAXI = MSUFT/2 + 2 = 2 (``oasiun23.f:810-811``) and
#: ISROW = 1; NPHALF = NP/2 and NP3 = NPAR*NP (``oases/src/compar.f:21,37-45``).
_OASP_MAX_RANGES = (_OASES_MAX_WAVENUMBERS // 2) // 2
_OASP_MAX_RANGE_DEPTH_OUTPUTS = 7 * _OASES_MAX_WAVENUMBERS


def oases_option_letters(options) -> set:
    """Significant option characters of an OASES option string (``None``,
    no line, has none).

    OASES's GETOPT reads the option line character by character
    (``CHARACTER*1 OPT(40)``) — whitespace is insignificant and
    ``'NJd'`` enables ``d`` exactly like ``'N J d'``. Every gate on an
    option line, in the deck writers and in the OASES models, therefore
    tests character membership through this one function, never
    whitespace-split tokens or raw substrings.
    """
    return set(str(options or '')) - set(' \t\n')


#: GETOPT reads the option record as FORMAT(40A1) in all four programs, so a
#: letter past column 40 is discarded without a diagnostic.
_OASES_OPTION_LINE_CHARS = 40


#: Title characters each binary can take. The manuals all say 80
#: (``oast.tex:25``, ``oasn.tex:23``, ``oasp.tex:76``, ``oasr.tex:27``,
#: ``oass.tex:48``) and every program reads the record as ``20A4``, so 80 is
#: right for all but one. OAST is the exception: ``unoast31.f:119`` re-emits
#: the title as ``write(ctitle,'(a,a)') atitle(1:ltit),' - '`` into a
#: ``character*80`` buffer (``:37``), so it needs ``ltit + 3 <= 80``. Measured
#: against the binary: a 77-character title runs, 78 dies with a Fortran
#: "Error termination" and exit 2, exactly where that arithmetic predicts.
#: OASP was checked at 78 and 140 characters and is unaffected.
_OASES_TITLE_CHARS = 80
_OAST_TITLE_CHARS = 77


def _write_oases_header(
    f: TextIO, env: Environment, options: str, fallback_title: str,
    *, title_chars: int = _OASES_TITLE_CHARS, warn: bool = True,
) -> None:
    """Write OASES Block I (title) + Block II (options).

    Every program reads these two first and in this order: the title as a
    whole record (unoast31.f:117, unoasn22.f:126, unoasp22.f:121,
    unoasr21.f:77), then GETOPT's ``READ(1,200) OPT`` /
    ``200 FORMAT(40A1)`` (unoast31.f:978-979, unoasn22.f:635-636,
    unoasp22.f:871-872, unoasr21.f:347-348). The option record is 40 single
    characters, so whitespace in it is insignificant — see
    :func:`oases_option_letters`; a longer line is refused before any deck is
    written (:func:`_check_options`).
    """
    title = env.name if env.name else fallback_title
    # ASCII, so the character limits below are the byte limits the
    # programs' 20A4 read and OAST's character*80 buffer impose.
    title = deck_title(str(title).replace("\n", " ").replace("\r", " "))
    if len(title) > title_chars:
        if warn:
            warnings.warn(
                f"OASES deck title is {len(title)} characters; truncated to "
                f"{title_chars}. Every program reads the record as '20A4' (80 "
                f"characters), and OAST needs three more for the ' - ' it "
                f"appends into its own character*80 buffer "
                f"(unoast31.f:37,119) — a 78-character title kills it with a "
                f"Fortran 'Error termination' and exit 2, which surfaces only "
                f"as a failed run.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
        title = title[:title_chars]
    f.write(f"{title}\n")
    f.write(f"{options}\n")


#: AC (dB/wavelength) written for lossless water. INENVI/PINIT2 replace any
#: AC <= 0 on a fluid layer with the empirical Skretting-Leroy law
#: (oaseun31.f:1516-1518, ``LAYTYP(I).LE.2.AND.V(I,4).LE.0``), so a zero is
#: not lossless; any AC > 0 is used as written (:1520). 1e-8 is the value
#: OASR itself substitutes for the same purpose (unoasr21.f:95-97).
_LOSSLESS_WATER_AC = 1e-8


def _fluid_ac_text(ac: float, shear_speed: float, sound_speed: float) -> str:
    """The AC field of a seabed or top half-space record.

    A FLUID record (CS = 0, LAYTYP 1) with AC <= 0 is the same case as
    lossless water: INENVI/PINIT2 replace it with the Skretting-Leroy
    sea-water law (oaseun31.f:1516-1518, which tests LAYTYP <= 2 on every
    layer, the half-spaces included). So it is floored to
    :data:`_LOSSLESS_WATER_AC`, and written in exponent form, since six
    decimals print it as zero. A solid (CS > 0, LAYTYP 3) and the vacuum
    row (CP = 0, LAYTYP -1) take their AC as given. Any other value keeps
    the six-decimal form every record uses.
    """
    ac = float(ac)
    if float(sound_speed) != 0.0 and float(shear_speed) == 0.0 and ac <= 0.0:
        return f"{_LOSSLESS_WATER_AC:.6e}"
    return f"{ac:.6f}"


def water_ac_anchor_frequency(env: 'Environment', freq_min: float,
                              freq_max: float) -> float:
    """The frequency (Hz) a multi-frequency OASES deck (an OAST or OASN
    sweep, OASP, OASSP) evaluates its water AC at: OASES re-applies the one
    AC per layer at every frequency as ``VI4 = FREQ*VV/(8.68588964*V(I,2))``
    (``oaseun31.f:1522``), linear in ``f``, so the deck carries
    ``α(f_a)·f/f_a`` across ``[freq_min, freq_max]``. ``f_a`` is
    :func:`~uacpy.core.absorption.minimax_anchor_frequency` of
    ``env.absorption`` over that band and the water column (the depths the
    band warning scans), the anchor whose line departs least, at its worst,
    from the law. The band centre when there is no law or the law is already
    linear in ``f``; a single frequency is its own anchor."""
    depths = np.linspace(0.0, float(env.depth), _BAND_ABSORPTION_CHECK_DEPTHS)
    return minimax_anchor_frequency(env.absorption, freq_min, freq_max,
                                    depths=depths)


def _water_ac(env: 'Environment', frequency: float, z_top: float,
              z_bottom: float, sound_speed: float) -> float:
    """AC (dB/wavelength) of one OASES water layer from ``env.absorption``.

    OASES takes AC in dB per wavelength of the layer (``VI4 =
    FREQ*VV/(8.68588964*V(I,2))`` at oaseun31.f:1522), so this is
    ``env.absorption.alpha`` in ``'dB/wavelength'`` at the layer's
    ``sound_speed``, averaged over ``[z_top, z_bottom]`` — for a
    :class:`~uacpy.core.absorption.ConstantAbsorption` exactly its value at
    any speed. That is exact at
    ``frequency``; a multi-frequency deck (OASP, OASSP, an OASN or OAST
    sweep) carries one AC per layer for the whole band, so across it the
    loss scales as ``alpha(frequency) * f / frequency`` — linear in ``f``.
    Every multi-frequency deck passes :func:`water_ac_anchor_frequency`,
    and the models warn when even that line departs from the law
    (``models/oases/_programs.py`` ``_warn_if_water_ac_extrapolates``).
    ``None`` writes :data:`_LOSSLESS_WATER_AC`, and a zero ``alpha`` (a
    ``Biological`` layer's outside) is floored to it, because a written zero
    hands the layer to Skretting-Leroy.
    """
    if env.absorption is None:
        return _LOSSLESS_WATER_AC
    z = np.linspace(float(z_top), max(float(z_bottom), float(z_top)), 33)
    per_wavelength = _absorption_law(env.absorption).table(
        [float(frequency)], depths=z, units='dB/wavelength',
        sound_speed=float(sound_speed)).data
    return max(float(np.mean(per_wavelength)), _LOSSLESS_WATER_AC)


def _warn_oasr_ignores_volume_attenuation(env: 'Environment') -> None:
    """OASR's water is a lossless upper half-space by construction —
    unoasr21.f:95-97 rewrites a zero AC on layer 1 as 1e-8 before PINIT —
    and volume absorption does not enter a plane-wave interface reflection
    coefficient, so a set ``env.absorption`` has nothing to act on there.
    Say so once per run rather than drop the choice silently."""
    if env.absorption is None:
        return
    warnings.warn(
        f"OASR ignores env.absorption ({type(env.absorption).__name__}): its "
        f"water halfspace is lossless by construction — unoasr21.f:95-97 "
        f"rewrites a zero AC as 1e-8, which suppresses the empirical "
        f"substitution at oaseun31.f:1516-1521. Volume absorption does not "
        f"enter a plane-wave interface reflection coefficient; apply it along "
        f"the path in the propagation model instead.",
        FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
    )


def _refuse_bottom_without_deck_spelling(bottom: BoundaryProperties) -> None:
    """Refuse a seabed half-space the OAS* decks cannot write: they express
    the seabed as geoacoustic layers, and only a geoacoustic half-space or a
    vacuum (the all-zero row) has a layer spelling."""
    kind = bottom.acoustic_type
    if kind not in ('vacuum', 'half-space'):
        raise UnsupportedFeatureError(
            'OASES', f"a bottom with acoustic_type={kind!r} — the OAS* decks "
            f"express the seabed as geoacoustic layers, and this type has no "
            f"layer spelling (a vacuum does: an all-zero row)",
            alternatives=['a geoacoustic half-space bottom',
                          'Scooter / Kraken / Bellhop, which take '
                          "'rigid'/'file' natively"],
            code='bottom.no_deck_spelling', parameter='env')


def refuse_boundaries_without_deck_spelling(env: Environment, *,
                                             surface: bool = True) -> None:
    """Refuse an environment whose r = 0 seabed half-space
    (:func:`_refuse_bottom_without_deck_spelling`) or, when the deck writes
    one, sea surface (:func:`_refuse_surface_without_deck_spelling`) has no
    OAS* deck spelling. The OASES models call it in their checking stage
    (``OASES._validate_engine``), so ``run_settings()`` and
    ``validate_inputs()`` refuse what ``run()`` refuses; the writers refuse
    the same boundaries when called on their own."""
    if surface:
        _refuse_surface_without_deck_spelling(env.surface)
    _refuse_bottom_without_deck_spelling(env.bottom.halfspace_at(range=0.0))


def _extract_bottom_props(bottom: BoundaryProperties) -> dict:
    """Geoacoustic values of the lower half-space row for the OAS* writers.

    Branches on ``acoustic_type`` — the placeholders a ``'vacuum'`` /
    ``'rigid'`` / ``'file'`` boundary carries must never be written as if
    they were a real sediment. A vacuum maps to OASES' own pressure-release
    half-space: INENVI flags any layer with ``|V(M,2)| < 1e-10`` as
    ``LAYTYP = -1`` (oaseun31.f:125-126), so an all-zero row is the deck's
    native spelling of it. A rigid or tabulated boundary has no OASES deck
    spelling, so those raise (:func:`_refuse_bottom_without_deck_spelling`)
    instead of silently substituting a 1600 m/s fluid.
    """
    _refuse_bottom_without_deck_spelling(bottom)
    if bottom.acoustic_type == 'vacuum':
        return dict(rho=0.0, c_p=0.0, c_s=0.0, alpha_p=0.0, alpha_s=0.0)
    return dict(
        rho=bottom.density,
        c_p=bottom.sound_speed,
        c_s=bottom.shear_speed,
        alpha_p=bottom.attenuation,
        alpha_s=bottom.shear_attenuation,
    )


#: Margin within which INENVI folds an n²-linear layer back to isovelocity:
#: ``abs(v(m,2)+v(m,3)).lt.1e-2`` at oaseun31.f:181. The test runs on the
#: numbers the deck carries, so it is applied here to the FORMATTED speed
#: tokens rather than to the caller's floats.
_OASES_ISOVELOCITY_FOLD_MS = 1e-2


def _check_water_layer_thickness(ssp_rows) -> None:
    """Reject two SSP samples that write the same depth token.

    The depth column is ``%.2f`` while ``SoundSpeedProfile`` requires
    adjacent depths to differ by only 1e-6 m
    (``DECK_DEPTH_RESOLUTION``, core/ssp.py), so a sharp thermocline
    written as 30.0 -> 30.001 m reaches the deck as two records at the same
    depth. INENVI's only sequence test is ``v(m,1).lt.v(m-1,1)``
    (oaseun31.f:58-61), which EQUAL depths pass; PINIT2 then computes
    ``THICK(I)=V(I+1,1)-V(I,1)`` = 0 (:1508) and divides by it at
    ``GRAD=(AKL2-AKU2)/THICK(I)`` (:1537). Measured on a four-sample profile
    stepping 30.0 -> 30.004 m: oast prints '**** EXECUTION TERMINATED ***
    / **** ERROR NUMBER : 1', signals IEEE_DIVIDE_BY_ZERO and leaves a
    0-byte .plt.

    Only the n²-linear records reach that division, so only they are
    rejected:

    * A pair whose FORMATTED speeds agree within
      ``_OASES_ISOVELOCITY_FOLD_MS`` is folded to LAYTYP 1 at
      oaseun31.f:181-185 before PINIT2 runs — measured, the same deck then
      finishes normally — and the fold costs nothing, the two samples being
      one sample at the deck's resolution.
    * The deepest record carries CS = 0, which fails the
      ``V(M,3).LT.0`` gate of the gradient branch (:160) and takes the
      isovelocity branch instead. Its depth is shared with the seafloor
      record below it by construction — that is the water/sediment
      interface — and that pairing is why the check stops one record short.

    The sediment column's counterpart is the sub-5 mm warning in
    :func:`_emit_bottom_layers`: those records are isovelocity, so a
    collapsed one is dropped rather than divided by.
    """
    n_rows = len(ssp_rows)
    for i in range(n_rows - 1):
        d, c = float(ssp_rows[i][0]), float(ssp_rows[i][1])
        d_next, c_next = float(ssp_rows[i + 1][0]), float(ssp_rows[i + 1][1])
        if f"{d:.2f}" != f"{d_next:.2f}":
            continue
        cc = float(f"{c:.2f}")
        cs = float(f"{-abs(c_next):.2f}")
        if abs(cc + cs) < _OASES_ISOVELOCITY_FOLD_MS:
            continue
        raise ConfigurationError(
            f"SSP samples at {d:.6g} m ({c:g} m/s) and {d_next:.6g} m "
            f"({c_next:g} m/s) both write as {d:.2f} m in the OASES layer "
            f"record, whose depth column resolves 0.01 m. OASES accepts the "
            f"equal depths (oaseun31.f:58-61 rejects only a DECREASING one) "
            f"and then computes a zero layer thickness for the sound-speed "
            f"gradient between them, ``GRAD=(AKL2-AKU2)/THICK(I)`` with "
            f"THICK = 0 (oaseun31.f:1508, :1537), which stops the run with "
            f"'ERROR NUMBER : 1' and no output.",
            remediation="Separate the two SSP depths by more than 0.01 m, or "
                        "drop one of them — at 0.01 m apart they are the same "
                        "sample to every OASES deck.",
            code='ssp.depths_merge', parameter='env')


def _emit_water_layers(
    f: TextIO, ssp_rows, *, surface_roughness: float, extra_columns: int,
    water_density: float, water_ac: Callable[[float, float, float], float],
    surface_suffix: Optional[str] = None, warn: bool = True,
) -> None:
    """Emit one OASES layer record per SSP sample, top down.

    CC > 0 with CS < 0 declares an n²-linear (Airy) layer whose speed runs
    from CC at its own top to |CS| at the top of the next layer
    (oaseun31.f:160, labelled ``n^2 linear layer (Airy)`` at :157). It is
    genuinely n² and not c: PINIT2 takes k² at the two interfaces and
    linearises between them, ``GRAD=(AKL2-AKU2)/THICK(I)``
    (oaseun31.f:1527-1537). Carrying the NEXT sample's speed in the shear
    column is therefore how a sampled profile is handed over as a
    continuous one. The deepest water layer leaves CS = 0 so the seabed
    record below it terminates the column, and a layer whose |CS| equals
    its CC is folded back to isovelocity by INENVI (oaseun31.f:181-182).

    **That deepest record is REQUIRED, not superfluous.** Its top depth
    equals the seabed record's top, so it is a zero-thickness layer and
    looks droppable; it is not. It is the *dummy isovelocity layer* that
    oaseun31.f:381-388 demands. INENVI walks every interface ``M = 2 ..
    NUML`` and, where ``ROUGH2(M) > 1e-10``, flags roughness if the
    layer above OR below is LAYTYP 2 — the n²-linear gradient type set at
    :189 — printing '*** SURFACE ROUGHNESS NOT ALLOWED BETWEEN LAYERS
    WITH SOUND SPEED GRADIENT. INSERT A DUMMY ISOVELOCITY LAYER ***'
    and carrying on (the STOP at :388 is commented out), the run then
    being, in its own words, valid for volume scattering only.
    With the CS = 0 record present, the layer above the seabed interface
    is LAYTYP 1 and the pairing is legal. Drop it and the seabed
    interface would butt straight onto the last gradient layer, so every
    rough-seafloor deck under a non-isovelocity water column would trip
    that rejection. See :func:`_warn_rough_gradient_surface` for the same
    rule at the sea surface, where uacpy has no such spare record and
    warns instead.

    AC is ``water_ac(z_top, z_bottom, c_top)`` for each record's layer — the
    ``env.absorption`` value :func:`_water_ac` builds, never 0, which would
    hand the layer to OASES' own Skretting-Leroy law (oaseun31.f:1516-1518).
    AS is 0; RO is ``water_density`` (g/cm³, the ``Environment``'s).

    ``surface_roughness`` rides on the FIRST record's RG. These records are
    layers 2..N of the deck, so the first one's RG is ROUGH(2) — the
    sea surface — under the top-of-layer rule of
    :func:`bottom_interface_roughness`. The remaining records' interfaces
    are SSP sample boundaries inside the water and carry no roughness.

    ``extra_columns`` is the inert padding past column 7 that this program's
    deck carries — see :func:`_emit_bottom_layers`.

    The depth column is validated before the first record goes out, so a
    profile OASES cannot integrate never reaches the file as a half-written
    layer block — see :func:`_check_water_layer_thickness`.
    """
    _check_water_layer_thickness(ssp_rows)
    # One record per row, as given: the rows arrive already anchored at z = 0
    # by _check_ssp_layer_count (see _anchor_ssp_at_surface), so the record
    # count here is the count the caller wrote into NL.
    ssp_rows = [tuple(r) for r in ssp_rows]
    trail = ' 0' * extra_columns
    n_rows = len(ssp_rows)
    for i in range(n_rows):
        d, c = ssp_rows[i]
        # The last row's CS = 0 makes it isovelocity (LAYTYP 1), which is
        # what keeps a rough seabed legal above a gradient column —
        # oaseun31.f:381-388, see the docstring. Do not drop this record
        # for being zero-thickness.
        cs = -abs(float(ssp_rows[i + 1][1])) if i < n_rows - 1 else 0.0
        z_next = float(ssp_rows[i + 1][0]) if i < n_rows - 1 else float(d)
        ac = water_ac(float(d), z_next, float(c))
        rg = float(surface_roughness) if i == 0 else 0.0
        if i == 0:
            _warn_rough_gradient_surface(rg, float(c), cs, warn=warn)
            if surface_suffix is not None:
                # The sea surface is the scattering interface: its record
                # carries the nine-token -|RG| CL M form instead of a bare
                # RMS, and the trailing padding column is dropped because
                # INENVI re-reads the record as nine (oaseun31.f:91-93).
                f.write(f"{d:.2f} {c:.6f} {cs:.6f} {ac:.6e} 0 "
                        f"{water_density:.6f}{surface_suffix}\n")
                continue
        f.write(f"{d:.2f} {c:.6f} {cs:.6f} {ac:.6e} 0 {water_density:.6f} "
                f"{rg:.4f}{trail}\n")


def _warn_rough_gradient_surface(rg: float, c_top: float, cs: float, *,
                                 warn: bool = True) -> None:
    """Warn when a rough sea surface caps an n²-linear first water layer.

    INENVI rejects the pairing at oaseun31.f:382-388: any interface with
    ``ROUGH2 > 1e-10`` whose layer above or below is LAYTYP 2 (the gradient
    layer set at :189) prints '*** SURFACE ROUGHNESS NOT ALLOWED BETWEEN
    LAYERS WITH SOUND SPEED GRADIENT ... THIS RUN MUST BE FOR VOLUME
    SCATTERING ONLY ***'. Its ``STOP`` is commented out at :388, so OASES
    goes on to apply the Kirchhoff perturbation anyway and the message only
    reaches the ``.prt``. Surface the caveat here instead.

    A first layer whose ``|CS|`` matches its ``CC`` within 1 cm/s is folded
    back to isovelocity at :181-182 and never reaches the test.
    """
    if abs(rg) <= 1e-5 or abs(c_top + cs) < 1e-2:
        return
    if warn:
        warnings.warn(
            f"env.surface.roughness = {rg:g} m caps a water column whose "
            f"first layer has a sound-speed gradient ({c_top:g} -> "
            f"{abs(cs):g} m/s). OASES writes '*** SURFACE ROUGHNESS NOT "
            f"ALLOWED BETWEEN LAYERS WITH SOUND SPEED GRADIENT. INSERT A "
            f"DUMMY ISOVELOCITY LAYER. THIS RUN MUST BE FOR VOLUME "
            f"SCATTERING ONLY ***' to the .prt for that pairing "
            f"(oases/src/oaseun31.f:382-388) and runs on, its STOP commented "
            f"out. Its remedy, an isovelocity layer under the surface, is a "
            f"profile whose first two samples share the top speed.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def _check_roughness_sign(label: str, rg: float) -> float:
    """Raise on a negative RG, which changes the layer record's arity.

    INENVI branches on the sign: ``rough(m).lt.-1e-10`` backspaces and re-reads
    the record as eight items with CLEN (oaseun31.f:72-75), then reads it a
    third time as ``V(1..6)`` plus three roughness-spectrum values (:91-93).
    The records this writer emits carry at most eight tokens, so that third
    read runs off the end and takes its ninth value from the record below —
    every subsequent READ in the deck is then shifted. The carriers reject a
    negative roughness at construction; this catches one assigned afterwards.
    """
    value = float(rg)
    if value >= 0.0:
        return value
    raise ConfigurationError(
        f"{label} = {value:g} m is negative, but OASES reads a negative RG as "
        f"the flag for a Goff-Jordan roughness spectrum and re-reads the layer "
        f"record as nine tokens (oases/src/oaseun31.f:72-93); this writer emits "
        f"eight, so the read would run into the record below and shift the rest "
        f"of the deck.",
        remediation="Pass an RMS roughness >= 0 m (0 is smooth).",
        code='roughness.negative', parameter='env')


def _surface_roughness(env: Environment) -> float:
    """RMS roughness (m) of the sea surface, i.e. OASES' ROUGH(2)."""
    return _check_roughness_sign(
        "env.surface.roughness",
        float(env.surface.roughness))


def _emit_bottom_layers(
    f: TextIO,
    env: Environment,
    water_depth: float,
    *,
    extra_columns: int = 0,
    suffix_fn: Optional[Callable[[int], str]] = None,
    iface_start: int = 0, warn: bool = True,
) -> None:
    """Emit sediment layers + bottom halfspace to an OASES input file.

    Writes one interface line per SedimentLayer when ``env.bottom`` is
    layered, followed by the halfspace at the correct depth. Falls back to a
    single halfspace line for a pure half-space column. The halfspace row
    carries ``_extract_bottom_props(env.bottom.halfspace_at(range=0.0))``,
    the r = 0 column every OAS* deck describes.

    OASES interface format: D CC CS AC AS RO RG (oast.tex:42-48). INENVI
    consumes exactly those seven —
    ``READ(1,*) (V(M,N),N=1,6),ROUGH(M)`` at oaseun31.f:54 — and a
    list-directed read drops whatever else the record holds, so the
    ``extra_columns`` trailing zeros are inert padding that keeps the record
    shaped like the manual's column table.

    RG < 0 is the exception, and it changes the record's arity: INENVI
    backspaces and re-reads the record as ``V(1..6), ROUGH, CLEN``, then
    backspaces again and reads it as ``V(1..6)`` plus three roughness-spectrum
    values (oaseun31.f:72-93). So a negative RG obliges the record to carry
    nine tokens — RG, the correlation length and the spectral exponent —
    which only the OASR ``suffix_fn`` produces. Every RG reaching the
    ``extra_columns`` path must be >= 0 or the third read runs past the end of
    the record and takes its ninth value from the block below.

    Parameters
    ----------
    suffix_fn : callable, optional
        Maps interface index → trailing string (e.g. OASR roughness suffix
        ``" -0.5000 100 3.5"``). When given, overrides ``extra_columns``.
        Index numbering starts at ``iface_start`` and increments per emitted
        line (sediment layer + halfspace).
    iface_start : int, optional
        Index of the first emitted interface (default 0). OASR uses
        ``iface_start=1`` because its layer-1 (water) is interface 0.
    """
    if suffix_fn is None:
        # Inert padding after RG; the manual labels the 8th column CL
        # (oast.tex:42), read only when RG < 0.
        trail = ' 0' * extra_columns
        rgs = bottom_interface_roughness(env)

        def suffix_fn(i):
            k = i - iface_start
            rg = rgs[k] if 0 <= k < len(rgs) else 0.0
            return f" {rg:.4f}{trail}"

    # ``halfspace_at(range=0.0)`` is the r = 0 column every OAS* deck
    # describes; a layered bottom is range-independent, so it is
    # ``columns[0].halfspace`` itself. ``_extract_bottom_props`` writes a
    # vacuum as the all-zero LAYTYP=-1 row and raises for a rigid or
    # tabulated boundary — never the construction placeholders (measured
    # ~10 dB of bottom loss per bounce when a placeholder was written).
    props = _extract_bottom_props(env.bottom.halfspace_at(range=0.0))
    c_p, c_s, rho = props['c_p'], props['c_s'], props['rho']
    alpha_p, alpha_s = props['alpha_p'], props['alpha_s']

    iface = iface_start
    if env.bottom.is_layered and not env.bottom.is_range_dependent:
        lb = env.bottom.columns[0]
        current_depth = water_depth
        for layer in writable_layers(lb):
            layer_as = layer.shear_attenuation
            # Speeds, attenuations and density at six decimals, like the AT
            # decks (bellhop_writer / write_bottom_section), so one
            # Environment hands every model the same seabed; INENVI reads
            # the record list-directed, so the digits are free.
            ac = _fluid_ac_text(layer.attenuation, layer.shear_speed,
                                layer.sound_speed)
            f.write(f"{current_depth:.2f} {layer.sound_speed:.6f} "
                    f"{layer.shear_speed:.6f} {ac} "
                    f"{layer_as:.6f} {layer.density:.6f}{suffix_fn(iface)}\n")
            # The depth column is "%.2f", so a layer thinner than 5 mm puts
            # the next record at the SAME formatted depth. INENVI rejects only
            # a decreasing depth (oaseun31.f:58-61), so equal depths pass and
            # THICK(I) comes out 0 (:1508) — the layer is silently dropped.
            # Nothing measurable is lost at that thickness (it is far below
            # lambda/100 in any usable band); the warning exists because the
            # request vanishes without trace.
            if f"{current_depth:.2f}" == f"{current_depth + layer.thickness:.2f}":
                if warn:
                    warnings.warn(
                        f"OASES layer record: a sediment layer "
                        f"{layer.thickness:g} m thick is below the 0.01 m "
                        f"resolution of the deck's depth column, so it is "
                        f"written at the same depth as the layer below and "
                        f"OASES computes THICK=0 (oaseun31.f:1508) — the "
                        f"layer is dropped.",
                        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
                    )
            current_depth += layer.thickness
            iface += 1
        # Deepest halfspace below all sediment layers.
        f.write(f"{current_depth:.2f} {c_p:.6f} {c_s:.6f} "
                f"{_fluid_ac_text(alpha_p, c_s, c_p)} {alpha_s:.6f} "
                f"{rho:.6f}{suffix_fn(iface)}\n")
    else:
        f.write(f"{water_depth:.2f} {c_p:.6f} {c_s:.6f} "
                f"{_fluid_ac_text(alpha_p, c_s, c_p)} {alpha_s:.6f} "
                f"{rho:.6f}{suffix_fn(iface)}\n")


def _write_environment_block(
    f: TextIO, env: Environment, ssp_rows, *,
    water_ac: Callable[[float, float, float], float],
    extra_columns: int = 0,
    fold_isovelocity: bool = False,
    surface_suffix: Optional[str] = None,
    bottom_suffix_fn: Optional[Callable[[int], str]] = None, warn: bool = True,
) -> None:
    """Block IV: ``NL``, then the ``NL`` layer records INENVI reads
    (``oaseun31.f:43``, ``:54``) — the upper half-space, the water column and
    the seabed stack.

    ``ssp_rows`` is the water column's ``(depth, c)`` rows, already reduced to
    what fits OASES' layer bound (:func:`_check_ssp_layer_count`); one water
    layer is written per row. ``fold_isovelocity`` (OAST, OASS) writes an
    isovelocity column as a single layer instead: INENVI folds every
    ``CC = |CS|`` layer back to isovelocity anyway (``oaseun31.f:181-182``),
    so the general form would spend one of OASES' layer slots per SSP sample
    to say the same thing — its one record at the first row's depth, where
    INENVI places the surface (``oaseun31.f:56-57``), as the general form's
    first record does for a profile starting above 0 m.
    ``water_ac(z_top, z_bot, c)`` gives each water
    layer's attenuation; ``extra_columns`` inert trailing tokens pad every
    record without a roughness spectrum. ``surface_suffix`` replaces the
    first water record's roughness column, and ``bottom_suffix_fn`` gives
    each bottom interface's (from index 1) — the ``… -|RG| CL M`` forms a
    scattering program must read at its named interface.
    """
    c_values = np.asarray(ssp_rows, dtype=float)[:, 1]
    fold = fold_isovelocity and bool(
        np.allclose(c_values, c_values[0], rtol=ISOVELOCITY_RTOL))
    # NL = upper halfspace + water + sediments + bottom halfspace.
    n_water_layers = 1 if fold else len(ssp_rows)
    f.write(f"{1 + n_water_layers + _count_bottom_layers(env) + 1}\n")
    f.write(f"{_format_upper_halfspace(env)}\n")
    if fold:
        z_top = float(np.asarray(ssp_rows, dtype=float)[0, 0])
        ac = water_ac(z_top, env.depth, c_values[0])
        tail = (surface_suffix if surface_suffix is not None
                else f" {_surface_roughness(env):.4f}" + " 0" * extra_columns)
        f.write(f"{z_top:.2f} {c_values[0]:.6f} 0 {ac:.6e} 0 "
                f"{env.water_density:.6f}{tail}\n")
    else:
        _emit_water_layers(
            f, ssp_rows,
            surface_roughness=_surface_roughness(env),
            water_density=env.water_density,
            water_ac=water_ac,
            extra_columns=extra_columns,
            surface_suffix=surface_suffix, warn=warn)
    if bottom_suffix_fn is None:
        _emit_bottom_layers(f, env, env.depth, extra_columns=extra_columns,
                            warn=warn)
    else:
        _emit_bottom_layers(f, env, env.depth, suffix_fn=bottom_suffix_fn,
                            iface_start=1, warn=warn)


def bottom_interface_roughness(env: Environment) -> List[float]:
    """RMS roughness of each interface :func:`_emit_bottom_layers` writes, in order.

    An OASES layer record opens with the depth of its own upper interface
    (``doc/oast.tex:42``) and carries that interface's roughness in column 7
    (``doc/oast.tex:48``, read at ``src/oaseun31.f:54``). So a record's RG is
    the roughness at the TOP of its layer: the first sediment layer's is the
    seafloor, and the half-space's is the base of the stack. A column with no
    layers has one record, and its RG is the seafloor.
    """
    if not (env.bottom.is_layered and not env.bottom.is_range_dependent):
        hs = env.bottom.halfspace_at(range=0.0)
        return [_check_roughness_sign("env.bottom halfspace roughness",
                                      hs.roughness)]
    column = env.bottom.columns[0]
    rgs = [_check_roughness_sign(f"env.bottom layer {i} roughness",
                                 layer.roughness)
           for i, layer in enumerate(writable_layers(column))]
    hs = getattr(column, 'halfspace', None)
    rgs.append(_check_roughness_sign("env.bottom halfspace roughness",
                                     getattr(hs, 'roughness', 0.0) or 0.0))
    return rgs


#: Smallest |RG| the OASES layer record can carry. The record formats RG with
#: "%.4f", so anything below this renders as "-0.0000" and fails INENVI's
#: ``rough(m).lt.-1e-10`` test (oaseun31.f:72) — the negative-RG flag is lost
#: and the interface silently becomes smooth.
_MIN_REPRESENTABLE_RG = 5e-5


def roughness_entry_parts(spec) -> Tuple[float, Optional[float],
                                          Optional[float]]:
    """``(RG, CL, M)`` of one ``interface_roughness`` entry, ``None`` for a
    part it does not give: a scalar is the RMS roughness alone, a tuple or
    list reads ``(RG, CL, M)`` positionally, a dict ``RG``/``CL``/``M`` (or
    ``roughness``/``correlation_length``/``spectral_exponent``)."""
    if isinstance(spec, (int, float, np.integer, np.floating)):
        return float(spec), None, None
    if isinstance(spec, Mapping):
        return (spec.get('RG', spec.get('roughness', 0.0)),
                spec.get('CL', spec.get('correlation_length', None)),
                spec.get('M', spec.get('spectral_exponent', None)))
    return (spec[0] if len(spec) > 0 else 0.0,
            spec[1] if len(spec) > 1 else None,
            spec[2] if len(spec) > 2 else None)


def _make_roughness_tail(
    env: Environment,
    interface_roughness=None,
) -> Callable[[int], str]:
    """Build the ``suffix_fn`` :func:`_emit_bottom_layers` appends to each
    layer record — the interface-roughness tail.

    ``_check_roughness_sign`` rejects a negative RG for the writers that can
    only express an RMS value, which is right for them and wrong for the
    scattering modules: OASES flags "a correlation length and spectral
    exponent follow" precisely *by* making RG negative
    (``oaseun31.f:72-75``, ``:91-93``), so a rough interface with a finite
    correlation length is the nine-token form
    ``D CC CS AC AS RO -|RG| CL M``. Every writer that needs that arity gets
    it from here rather than reimplementing the split.

    ``interface_roughness`` is the per-interface override, indexed the way
    ``_emit_bottom_layers`` indexes interfaces; ``None`` entries and indices
    past its end fall back to the environment's own roughness so the deck
    describes the same interfaces the other writers would emit. Only the
    override can reach the CL / M form.

    Each entry may be a scalar (RMS only), an ``(RG, CL)`` or ``(RG, CL, M)``
    tuple, or a dict keyed ``RG``/``CL``/``M`` (or the spelled-out
    ``roughness``/``correlation_length``/``spectral_exponent``)
    (:func:`roughness_entry_parts`). An entry with a CL but no M writes
    :data:`~uacpy.core.engine_defaults.OASSP_SPECTRAL_EXPONENT`, 2.5, OASES'
    own Goff-Jordan exponent (the M INENVI gives an RMS-only record under
    ``goff``, ``oaseun31.f:103-104``): the record must carry a value even
    where the spectrum does not read it
    ("Insignificant for Gaussian spectrum (option g not specified) but a
    value must be given", ``oasr.tex:213-215``).
    """
    if interface_roughness is None:
        interface_roughness = []
    env_rg = [0.0] + bottom_interface_roughness(env)

    is_mapping = isinstance(interface_roughness, Mapping)

    def _roughness_tail(i: int) -> str:
        def _from_env():
            return f" {env_rg[i]:.4f}" if 0 <= i < len(env_rg) else " 0"

        # A mapping is sparse — only the interfaces it names are overridden —
        # so membership decides, not length. Testing length on a mapping
        # silently drops every entry whose key is >= the number of entries,
        # which is the usual case when one deep interface is overridden.
        if is_mapping:
            if i not in interface_roughness:
                return _from_env()
        elif i < 0 or i >= len(interface_roughness):
            return _from_env()
        spec = interface_roughness[i]
        if spec is None:
            return _from_env()
        rg, cl, m = roughness_entry_parts(spec)
        if cl is None:
            return f" {float(rg):.4f}"
        if m is None:
            # The nine-token record carries M whatever the spectrum reads.
            m = OASSP_SPECTRAL_EXPONENT
        # Negative RG is the flag that CL and M follow on the same record —
        # but only if it SURVIVES formatting. INENVI gates the extended
        # re-read on ``rough(m).lt.-1e-10`` (oaseun31.f:72), and "%.4f"
        # renders every |RG| < 5e-5 m as "-0.0000", which fails that test.
        # The deck still carries nine tokens so nothing shifts; INENVI simply
        # takes the seven-token read, sets clen(m)=0 (:102) and promotes it to
        # CLEN=1E6 (:111-114) — an infinite correlation length. Downstream
        # RG2 is 0 (oaseun31.f:379), the integration constant FF is
        # identically zero (oassun26.f:697), and the run exits 0 having
        # produced a flat clipped level. Refuse the value the format cannot
        # carry rather than emit a deck that means the opposite of the
        # request.
        if abs(float(rg)) < _MIN_REPRESENTABLE_RG:
            raise ConfigurationError(
                f"interface roughness |RG| = {abs(float(rg)):.3g} m is below "
                f"{_MIN_REPRESENTABLE_RG:g} m, the smallest magnitude the "
                f"OASES layer record's %.4f field can carry. It would be "
                f"written as -0.0000, which INENVI reads as a SMOOTH "
                f"interface with an infinite correlation length "
                f"(oaseun31.f:72, :111-114) — the scattering integral is then "
                f"identically zero and the run returns a flat level with no "
                f"error.",
                remediation=("Use a roughness of at least 1e-4 m, or model a "
                             "smooth interface by not requesting a roughness "
                             "spectrum at all."),
                code='roughness.below_resolution', parameter='env')
        # CL rides the SAME "%.4f" as RG, and its failure is worse than a
        # lost flag: INENVI reads 0.0 and then promotes it to an INFINITE
        # correlation length (oaseun31.f:111-113 `IF (CLEN(M).EQ.0.0) …
        # CLEN(M)=1E6`). Measured, a CL=1e-5 deck produces a .rco
        # bit-identical to a hand-written CL=1e6 deck — 11 orders of
        # magnitude, exit 0, no warning; > 6.2 dB of reflection loss by
        # extrapolation from the 0.01 m case.
        if abs(float(cl)) < _MIN_REPRESENTABLE_RG:
            raise ConfigurationError(
                f"correlation_length = {float(cl):.3g} m is below "
                f"{_MIN_REPRESENTABLE_RG:g} m, the smallest magnitude the "
                f"OASES layer record's %.4f field can carry. It would be "
                f"written as 0.0000, which INENVI promotes to an INFINITE "
                f"correlation length of 1e6 m (oaseun31.f:111-113) — the "
                f"opposite of the request, with no error.",
                remediation="Use a correlation length of at least 1e-4 m.",
                code='correlation_length.below_resolution',
                parameter='correlation_length')
        # A NEGATIVE CL selects INENVI's twelve-token VOLUME-scattering read
        # (oaseun31.f:77-79) from a record that carries nine. The
        # list-directed read runs on into the following record and the whole
        # deck shifts: measured, the source line is consumed and the binary
        # dies naming a frequency the user never set. This is the same class
        # _check_roughness_sign refuses for RG on the eight-token writers.
        if float(cl) < 0.0:
            raise ConfigurationError(
                f"correlation_length = {float(cl):.3g} m is negative. OASES "
                f"reads a negative CL as the flag for a twelve-token "
                f"volume-scattering record (oaseun31.f:77-79), so the "
                f"nine-token record written here would be over-read and the "
                f"rest of the deck consumed with it.",
                remediation="Pass a positive correlation length.",
                code='correlation_length.negative',
                parameter='correlation_length')
        return f" {-abs(float(rg)):.4f} {float(cl):.4f} {float(m):.4f}"

    return _roughness_tail


def oases_frequency_sweep(
    freqs, who: str, *, log_spaced: bool = False,
    argument: str = 'source.frequencies',
) -> Tuple[float, float, int]:
    """The ``(freq_min, freq_max, N)`` triple an OASES deck carries for the
    frequency vector ``freqs``, refusing a vector it cannot carry.

    Every OASES deck holds a sweep as its edges and a count — OAST/OASN
    Block III ``FREQ1 FREQ2 NFREQ``, walked as ``FREQ1 + (JJ-1)*DLFREQ``
    (unoast31.f:395), OASR's ``FREQ1 FREQ2 NFREQ`` (unoasr21.f:116), OASP's
    Block VIII ``NX FR1 FR2 DT`` (unoasp22.f:176) — so it runs an
    equispaced axis (logarithmic under OASR option ``'C'``,
    ``log_spaced``) and no other vector: the run would happen at a
    different set of frequencies than the one asked for, and nothing on
    disk would say so. The test is against the step the deck realises,
    ``(freq_max - freq_min) / (N - 1)`` (:func:`steps_are_uniform`). A single
    frequency is ``(f, f, 1)``. ``who`` names the caller (a model or a
    writer) and ``argument`` where the vector came from, in the messages.

    Raises
    ------
    ConfigurationError
        For a vector that is not equispaced (not log-spaced when
        ``log_spaced``), and when ``log_spaced`` is set and the vector's
        lowest frequency is not strictly positive: the OASR kernel takes
        ``LOG(FREQ1)``.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    freq_min = float(freqs.min())
    freq_max = float(freqs.max())
    n = int(freqs.size)
    if n > 1 and log_spaced:
        # OASR option 'C' makes the kernel sweep LOGARITHMIC
        # (unoasr21.f:123-125, :243) — it is not a plot option. The
        # equispacing test below is then exactly inverted: a linear request
        # is the one being silently regridded, and a log request is correct.
        # A log sweep has no grid to sit on unless every frequency is
        # positive: the kernel takes F1LOG = LOG(FREQ1) (unoasr21.f:123) and
        # the binary aborts a zero bound one line earlier
        # (:116-118, "FREQUENCIES MUST BE NON-ZERO") while a negative one
        # reaches LOG unchecked. Refused here so the deck is never written.
        # NaN-closed: nan fails `> 0` both ways.
        if not (freq_min > 0):
            raise ConfigurationError(
                f"{who}: option 'C' makes the frequency sweep "
                f"logarithmic (unoasr21.f:123-125), which needs every "
                f"frequency strictly positive; the {argument} vector "
                f"starts at {freq_min}. Raise the lower bound above 0 Hz, or "
                f"drop 'C' for a linear sweep.",
                code='frequencies.log_sweep_not_positive',
                parameter='frequencies')
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = freqs[1:] / freqs[:-1]
        target = (freq_max / freq_min) ** (1.0 / (n - 1))
        if not steps_are_uniform(ratios, target):
            raise ConfigurationError(
                f"{who}: option 'C' makes the frequency sweep "
                f"logarithmic (unoasr21.f:123-125 computes the coefficients "
                f"at exp-spaced frequencies from FREQ1 FREQ2 NFREQ), but the "
                f"{argument} vector is not log-spaced, so the deck cannot "
                f"carry it.",
                remediation=(
                    f"Pass np.geomspace({freq_min:g}, {freq_max:g}, {n}), "
                    f"or drop 'C' for a linear sweep."),
                code='frequencies.not_log_spaced', parameter='frequencies')
        return freq_min, freq_max, n
    if n > 1:
        target = (freq_max - freq_min) / (n - 1)
        if not steps_are_uniform(np.diff(freqs), target):
            realised = freq_min + np.arange(n) * target
            raise ConfigurationError(
                f"{who}: the {argument} vector is not equispaced, and the "
                f"OASES deck runs a uniform frequency sweep from its edges "
                f"and a count (FREQ1 + i*DLFREQ, unoast31.f:395; OASR FREQ1 "
                f"FREQ2 NFREQ, unoasr21.f:116; OASP NX FR1 FR2 DT, "
                f"unoasp22.f:176), so the run would happen at "
                f"{np.array2string(realised, precision=4)} Hz.",
                remediation=(
                    f"Pass an equispaced vector, e.g. "
                    f"np.linspace({freq_min:g}, {freq_max:g}, {n}), or run "
                    f"the bins one at a time."),
                code='frequencies.not_equispaced', parameter='frequencies')
    return freq_min, freq_max, n


def _emit_oases_freq_line(
    f: TextIO,
    freq_min: float,
    freq_max: float,
    nfreq: int,
    *,
    integration_offset: float,
    doppler: bool = False,
    vrec: Optional[float] = None,
) -> None:
    """Write the OASES Block-III frequency-sweep line for OAST and OASN.

    Layout: ``FREQ1 FREQ2 NFREQ COFF [VREC]``. The 5-token form, with the
    source/receiver velocity VREC, is written only when the lowercase
    ``'d'`` option is enabled — source and receiver moving at the same
    speed, so there is no Doppler shift (oast.tex:215-222) — which is
    OAST's alone: its ``doppler`` flag reads VREC (unoast31.f:125-126);
    OASN reads no VREC.

    COFF is read only when the complex contour is on — ``ICNTIN > 0`` from
    'J', or CFRFL from 'O' in OAST (unoast31.f:128-133, unoasn22.f:141-146).
    Writing it unconditionally is safe: the read is list-directed, so a
    program that wants three values takes three and discards the rest of the
    record. It does mean ``integration_offset`` reaches nothing without 'J',
    both programs zeroing OFFDB themselves in that branch.
    """
    if doppler:
        vrec_val = vrec if vrec is not None else 0.0
        f.write(
            f"{freq_min:.9f} {freq_max:.9f} {nfreq} "
            f"{integration_offset} {vrec_val}\n"
        )
    else:
        f.write(
            f"{freq_min:.9f} {freq_max:.9f} {nfreq} {integration_offset}\n"
        )


#: m/s, the "no upper limit" CMAX an OASES deck carries when ``c_high`` is
#: unset: the manual's worked OAST decks (oast.tex:487, :568) and the value
#: OASES substitutes itself when CMIN/CMAX signs conflict (unoast31.f:226,
#: unoasp22.f:169).
_OASES_NO_UPPER_SPEED = 1.0e8


def oases_wavenumber_bounds(
    env: Environment,
    *,
    cmax: float = _OASES_NO_UPPER_SPEED,
) -> Tuple[float, float]:
    """Return the (cmin, cmax) wavenumber-integration bounds an OASES deck
    carries when ``c_low`` / ``c_high`` are unpinned.

    The pair truncates the horizontal-wavenumber axis at
    ``k_max = 2*pi*f/cmin`` and ``k_min = 2*pi*f/cmax`` (oast.tex:505-515),
    so ``cmin`` must sit below the slowest phase speed in the problem for the
    steep and evanescent part of the spectrum to be sampled at all. OASES
    states no rule for it, and its worked decks pin CMIN by hand (1300 m/s
    under 1480 m/s water, oast.tex:568); ``cmin`` is the rule every
    wavenumber-integration engine of uacpy shares,
    :func:`~uacpy.core.engine_defaults.default_c_low`: 0.90 × the slowest
    wave of ``env`` — every medium's speed, shear speeds included, and every
    Scholte wave a liquid carries against a solid (Brekhovskikh
    & Lysanov §3.4.2, eq. 3.4.29) — the margin of ``scooter.f90:258``
    ("some 10% below"; Jensen et al. call ``k_max ≈ 1.1·ω/c_min`` "in
    general, conservative").

    ``cmax`` is the "no upper limit" value, :data:`_OASES_NO_UPPER_SPEED`.
    """
    return float(default_c_low(env)[0]), float(cmax)


def _exact_real(value) -> str:
    """``value`` as the shortest text that reads back as the same double.

    Every OASES record carrying a phase speed or a noise level is read
    list-directed (CMIN CMAX: unoast31.f:213, unoasp22.f:159,
    unoassp30.f:168, unoass21.f:188; CPHASE: unoass21.f:151; OASN:
    oasnun22.f:179, :277, :326, :380, :420, unoasn22.f:226), so no width is
    imposed and a given value reaches the binary unrounded. CMAX sets the
    LOWER edge of the wavenumber integration, ``WK0 = 2*pi*f/CMAX``, and
    with a pinned NW it also moves DLWVNO and hence the FFT range step."""
    return repr(float(value))


def _count_bottom_layers(env: Environment) -> int:
    """Number of sediment layers (not counting halfspace) when env.bottom is layered.

    Sub-resolution layers are excluded — see ``writable_layers`` — so the count
    matches what the writer actually emits."""
    if env.bottom.is_layered and not env.bottom.is_range_dependent:
        return len(writable_layers(env.bottom))
    return 0


def _check_receiver_depth_count(n_depths: int) -> None:
    """Raise when a receiver array overruns OASES' NRD arrays."""
    if n_depths <= _OASES_MAX_RECEIVER_DEPTHS:
        return
    raise ConfigurationError(
        f"receiver.depths has {n_depths} entries but OASES resolves at most "
        f"{_OASES_MAX_RECEIVER_DEPTHS} receiver depths "
        f"(oases/src/compar.f:35 `parameter (NRD = "
        f"{_OASES_MAX_RECEIVER_DEPTHS})`); INREC stops with "
        f"'>>> Too many receiver depths <<<' (oaseun31.f:1172) and writes no "
        f"output.",
        remediation=(f"Decimate receiver.depths to at most "
                     f"{_OASES_MAX_RECEIVER_DEPTHS} entries, or split the "
                     f"array across several runs."),
        code='receiver.too_many_depths', parameter='receiver')


#: The format of every receiver-depth column these decks write: the
#: package's deck resolution, as on the Acoustics-Toolbox decks. OASES reads
#: the columns list-directed (``oaseun31.f:1165``, ``:1186``), so any number
#: of digits reaches it, and a depth is computed where it is labelled rather
#: than on a coarser token (a 0.01 m token, half a centimetre off a lambda/50
#: stencil's depths, cost 0.57 dB on a vertical velocity at 400 Hz).
_OASES_RECEIVER_DEPTH_FMT = DECK_DEPTH_FMT

#: INPRCV, which reads the OASN and OASS array records, computes two element
#: depths no more than this far apart (m, in single precision) as one depth:
#: ``ABS(DEP(J)-DEP(I)).LE.1E-6`` sets ``IDEP(I)=IDEP(J)``
#: (oasnun22.f:67-68), and the covariance takes each element's field from
#: ``IDEP`` (oasnun22.f:1130). INREC, which reads the OAST, OASP and OASSP
#: receiver block, has no such test (oaseun31.f:1186).
_INPRCV_DEPTH_MERGE = float(np.float32(1e-6))


def _oases_receiver_depth(token: str) -> float:
    """The depth (m) OASES holds for a written ``token``: INREC's ``RDC``
    and INPRCV's ``DEP`` are default, single-precision REALs
    (``comnrd.f:13``, ``recarr.f:1``)."""
    return float(np.float32(float(token)))


def _oases_rebuilt_depths(low: str, high: str, n: int) -> np.ndarray:
    """The ``n`` depths (m) INREC computes from a compact record's end
    tokens ``low`` and ``high``, in single precision as it does:
    ``RDSTEP=(RDLOW-RD)/FLOAT(IR-1)`` and ``(JJ-1)*RDSTEP+RD``
    (oaseun31.f:1168, :1178). The zero tilt uacpy writes leaves them
    unchanged (:1179)."""
    rd, rdlow = (np.float32(float(t)) for t in (low, high))
    step = np.float32((rdlow - rd) / np.float32(n - 1))
    return (np.arange(n, dtype=np.float32) * step + rd).astype(float)


def _depth_separation(deepest: float, *, merge: float = 0.0,
                      rebuilt: bool = False) -> float:
    """A spacing (m) every pair of receiver depths near ``deepest`` m keeps
    apart through the deck and OASES's single precision, rounded up for
    printing: the remedy each refusal below names.

    Each written token is within half the column resolution of its depth
    (one resolution for a pair), and each value OASES holds within half a
    single-precision step of its token (one step for a pair). A compact
    axis's rebuilt interior adds two steps of its own (the product and the
    sum of ``(JJ-1)*RDSTEP+RD``) and RDSTEP carries the ends' rounding,
    so ``rebuilt`` allows four. The step is taken at twice the depth, the
    most it reaches when the deeper depth is moved down across a power of
    two. INPRCV must further find the two held values more than ``merge``
    apart."""
    step = float(np.spacing(np.float32(2.0 * deepest)))
    need = DECK_DEPTH_RESOLUTION + merge + (4.0 if rebuilt else 1.0) * step
    return rounded_up(need, 2)


def _receiver_depth_tokens(depths, *, what: str,
                           merge: float = 0.0) -> List[str]:
    """The tokens an explicit receiver-depth list is written as, refused
    when two depths reach OASES as one.

    ``Receiver.depths`` need only be ``DECK_DEPTH_RESOLUTION`` = 1e-6 m
    apart (core/receiver.py), and a pair can still meet in the file: on one
    token of the 1e-6 m column, or, at more than about 8 m, on one value of
    the single precision OASES holds a depth in
    (:func:`_oases_receiver_depth`). INREC reads the explicit list with a
    single ``READ(1,*) (RDC(JJ),jj=1,ir)`` and applies no duplicate test
    (oaseun31.f:1186); INPRCV's array records are read the same way
    (oasnun22.f:36) and then merged within ``merge``
    (:data:`_INPRCV_DEPTH_MERGE`, which its callers pass). OASES then
    evaluates the field at one depth several times over while
    ``read_oasp_trf`` / ``read_oasn_*`` hand the caller back the distinct
    depths it asked for, so the axis and the field stop describing the
    same array.

    The tokens are formed here, at the one format the decks write, and the
    test is on the values OASES holds for them rather than on the
    carrier's floats, for the reason ``oalib_writer.write_receiver_ranges``
    gives for the AT decks: OASES reads the file, not the array.
    """
    tokens = [f"{z:{_OASES_RECEIVER_DEPTH_FMT}}" for z in depths]
    held = np.array([_oases_receiver_depth(t) for t in tokens])
    bad = (_collapsed_pair_index(held, min_step=np.nextafter(merge, np.inf))
           if merge > 0.0 else _collapsed_pair_index(held))
    if bad is None:
        return tokens
    reader = (f"INPRCV computes element depths no more than {merge:.2g} m "
              f"apart as one (oasnun22.f:67-68)" if merge > 0.0 else
              "INREC reads the depth list with no duplicate test "
              "(oaseun31.f:1186)")
    raise ConfigurationError(
        f"{what} {float(depths[bad]):.12g} m and "
        f"{float(depths[bad + 1]):.12g} m reach OASES as one depth: "
        f"{_held_as(tokens, held, bad, merge=merge)}, and {reader}, so it "
        f"would compute one depth twice while uacpy's readers return the two "
        f"distinct depths that were asked for.",
        remediation=(f"Separate the receiver depths by more than "
                     f"{_depth_separation(held[bad + 1], merge=merge):g} m "
                     f"there."),
        code='receiver.depths_merge', parameter='receiver')


def _held_as(tokens, held, i: int, *, merge: float = 0.0) -> str:
    """How depths ``i`` and ``i + 1`` reach OASES: on one written token, on
    one single-precision value, or (INPRCV, ``merge`` > 0) on two values no
    more than ``merge`` apart."""
    low, high = tokens[i], tokens[i + 1]
    if low == high:
        return (f"both write as {low} m at the deck's "
                f"{DECK_DEPTH_RESOLUTION:g} m resolution")
    where = "recarr.f:1" if merge > 0.0 else "comnrd.f:13"
    if held[i] == held[i + 1]:
        return (f"they write as {low} m and {high} m, which OASES holds as "
                f"one single-precision value, {held[i]:.9g} m ({where})")
    return (f"they write as {low} m and {high} m, which OASES holds in "
            f"single precision as {held[i]:.9g} m and {held[i + 1]:.9g} m "
            f"({where})")


#: NWSC NWSD NWSE, the surface-noise block's (Block VII) continuous / discrete /
#: evanescent counts when ``n_wavenumbers`` is not pinned. uacpy guidance,
#: measured: the manual gives no rule beyond its worked deck's 400 400 100
#: (oasn.tex:480). OASES adds an artificial attenuation of
#: 60 c (1/CMN - 1/CMX) / NWSD dB/wavelength to the discrete band
#: (unoasn22.f:288-289), which lowers the level as 1/NWSD, so that band takes
#: every sample left under NP (the three sum to exactly NP, oasnun22.f:312,
#: :319). Measured on a 100 m Pekeris column (50/100/400 Hz) and a 2000 m
#: sound-channel column (25/50/100 Hz); each band's count against a
#: 16384 / 40960 / 8192 deck:
#:
#:   continuous  1600 samples       <= 0.09 dB
#:   evanescent   100 samples       0.00 dB (50 already)
#:   discrete    within 0.5 dB from 6400 (100 m, 50 Hz), 12800 (100 Hz),
#:               25600 (400 Hz; 2000 m, 25 Hz), about 32768 (2000 m,
#:               50/100 Hz)
#:
#: Against the integral taken on the real axis (integration_offset 1e-9),
#: this deck reads 0.05-0.47 dB low on the 100 m column and 1.2-3.5 dB low on
#: the 2000 m one, where the lossless channel modes keep that integral from
#: converging within NP; the worked deck's 400 400 100 reads 2.9-5.4 dB and
#: 8.4-10.2 dB low. Cost per frequency: 0.11 s (100 m) and 0.8-1.5 s
#: (2000 m), against 0.01-0.05 s for 400 400 100.
_OASN_SURFACE_NOISE_SAMPLES = (1600, 63836, 100)

#: NWDC NWDD NWDE, the deep-noise block's (Block VIII) counts when
#: ``n_wavenumbers`` is not pinned: the manual's worked-deck counts
#: (oasn.tex:480), Block VIII taking Block VII's format (oasn.tex:335-336).
#: OASES spans the deep block's discrete band from 1/CMX to 1/CMX
#: (oasnun22.f:349, where Block VII has 1/CMN at :299), so NWDD samples a band
#: of zero width that NOISE weights by DLWVNO = 0 (oasnun22.f:1012); the trapped
#: modes fall in the NWDE band.
_OASN_DEEP_NOISE_SAMPLES = (400, 400, 100)


def _noise_cmin(c_low, env) -> float:
    """Slow phase-speed edge for an OASN noise, discrete-source or replica
    block: the model's ``c_low`` when pinned, else the shared rule on
    ``env`` (:func:`oases_wavenumber_bounds`,
    :func:`~uacpy.core.engine_defaults.default_c_low`). OASES states no rule
    for it ("CMINS should be chosen small enough to include all important
    evanescent components", oasn.tex:286-287); the manual's worked deck just
    pins CMINS = 1400 m/s under a 1431 m/s water column (oasn.tex:441,
    :479)."""
    if c_low is not None:
        return float(c_low)
    return oases_wavenumber_bounds(env)[0]


def _noise_cmax(c_high) -> float:
    """Fast phase-speed edge: the model's ``c_high`` when pinned, else the
    manual's 1E8 ("no upper limit", :data:`_OASES_NO_UPPER_SPEED`)."""
    return _OASES_NO_UPPER_SPEED if c_high is None else float(c_high)


#: A pinned discrete-band count below this is written as given with a
#: notice (uacpy guidance: OASES sets no minimum); see :func:`_noise_nw`.
_OASN_FEW_DISCRETE_SAMPLES = 10


def _noise_nw(nw, unpinned) -> str:
    """``NW*C NW*D NW*E`` wavenumber-sample counts for a noise block.

    Unlike the replica and discrete-source blocks, the surface- and deep-noise
    blocks have no automatic-sampling branch: NOIPAR reads three explicit counts
    and sums them into ``NWVNON``/``NWVNOP`` (oasnun22.f:312, :358). A negative
    count would make that total negative and the block would contribute nothing,
    so ``n_wavenumbers`` None or ``<= 0`` writes the block's own ``unpinned``
    counts (:data:`_OASN_SURFACE_NOISE_SAMPLES`,
    :data:`_OASN_DEEP_NOISE_SAMPLES`). A pinned ``n`` writes ``n``, ``n``
    and ``max(1, n // 4)`` to the continuous, discrete and evanescent bands
    of either block.

    The three-band total is bounded by OASES' wavenumber array: NOIPAR
    STOPs with '*** TOO MANY SAMPLING POINTS ***' when it exceeds NP
    (oasnun22.f:319, :366) — no clamp, no output — so the 2.25x total this
    writer derives from a pinned ``n_wavenumbers`` is refused first
    (:func:`_check_noise_wavenumber_total`).

    OASES sets no minimum on the DISCRETE band count. The manual reads
    ``NWSD`` as a format selector — ``NWSD < 10`` the SAFARI
    total/first/last format, ``NWSD >= 10`` one count per band
    (oasn.tex:289-327) — while the vendored source switches at
    ``IF (NWS(2).GT.1)`` (oasnun22.f:282) and collapses to one equidistant
    band of ``NWS(1)`` samples at ``NWS(2) <= 1`` (:305-310); the source is
    what runs. A count below :data:`_OASN_FEW_DISCRETE_SAMPLES` (uacpy
    guidance) is written as given with a ``NumericsWarning``: the count
    divides the default complex-contour offset OASN takes when the deck asks
    for one without a value, ``OFFDB = 60*V*(SLS(3)-SLS(2))/NWS(2)``
    (unoasn22.f:283-289; ``NWD(2)`` for deep noise, :291), the discrete
    band's slowness span over its count, so a count of 1 sets the offset at
    the scale of the whole band. JKPS §4.5.5 (eq. 4.115) sizes the offset as
    the integration span over the sample count and warns that an offset
    "chosen too large" lets "the contributions from the two vertical parts
    of the contour ... become significant".
    """
    if nw and int(nw) > 0:
        n = int(nw)
        if n < _OASN_FEW_DISCRETE_SAMPLES:
            collapse = (
                " At a count of 1 OASN runs the block as one equidistant "
                "band (oasnun22.f:305-310)." if n <= 1 else "")
            warnings.warn(
                f"write_oasn_input: n_wavenumbers={n} puts {n} sample(s) in "
                f"the noise block's discrete spectral band, written as given; "
                f"fewer than {_OASN_FEW_DISCRETE_SAMPLES} is coarse (uacpy "
                f"guidance). Under 'J' with no contour offset given, the band "
                f"count divides OASN's default offset (unoasn22.f:283-291), "
                f"so a small count widens the offset towards the scale of the "
                f"band itself, which JKPS §4.5.5 warns against.{collapse}",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
        _check_noise_wavenumber_total(n)
        return " ".join(str(v) for v in _pinned_noise_counts(n))
    return " ".join(str(v) for v in unpinned)


def _pinned_noise_counts(n: int) -> tuple:
    """The continuous / discrete / evanescent counts a pinned
    ``n_wavenumbers`` writes to a noise block (:func:`_noise_nw`)."""
    return (n, n, max(1, n // 4))


def _check_noise_wavenumber_total(nw) -> None:
    """Refuse a pinned ``n_wavenumbers`` whose three-band noise-block total
    (:func:`_pinned_noise_counts`) exceeds OASES' wavenumber array bound NP:
    NOIPAR STOPs with '*** TOO MANY SAMPLING POINTS ***' (oasnun22.f:319,
    :366), no clamp, no output. ``None`` or ``<= 0`` (the block's own
    counts) passes."""
    if not (nw and int(nw) > 0):
        return
    n = int(nw)
    counts = _pinned_noise_counts(n)
    total = sum(counts)
    if total > _OASES_MAX_WAVENUMBERS:
        raise ConfigurationError(
            f"write_oasn_input: n_wavenumbers={n} makes the noise block's "
            f"three-band total {counts[0]}+{counts[1]}+{counts[2]} = "
            f"{total} wavenumber samples, above OASES' array bound "
            f"NP = {_OASES_MAX_WAVENUMBERS} (oases/src/compar.f:37-38); "
            f"NOIPAR stops with '*** TOO MANY SAMPLING POINTS ***' "
            f"(oasnun22.f:319) and writes no output.",
            remediation=(f"Pass n_wavenumbers <= "
                         f"{int(_OASES_MAX_WAVENUMBERS / 2.25)} so the "
                         f"2.25x band total stays within NP, or leave it "
                         f"unset for each noise block's default counts."),
            code='wavenumbers.above_bound', parameter='n_wavenumbers')


def _emit_receiver_array(
    f: TextIO,
    receiver: Receiver,
    *,
    receiver_types=None,
    receiver_gains_dB=None,
    writer: str = 'write_oases_input',
) -> None:
    """Emit the ``NRCV`` count and the ``Z X Y ITYP GAIN`` array records.

    ``INPRCV`` (``oasnun22.f:30``, ``:36``) is shared by OASN and OASS, so
    both decks carry this block verbatim: a count, then one record per
    element consumed by a **single** list-directed read of ``5·NRCV`` values.
    Line breaks inside it are therefore free, and one element per line is the
    readable choice.

    Coordinates are metres (``oasn.tex:47-49``); uacpy places its array on
    the z axis, so ``X = Y = 0``. ``ITYP`` indexes ``CRTYP`` = HYDROP /
    X-GEOP / Y-GEOP / Z-GEOP (``oasnun22.f:18``), so 1 is a hydrophone.

    In OASS this column does double duty: there is no field-parameter option
    letter, and ``oasnun22.f:97-118`` derives ``IOUT``/``NOUT`` from these
    types instead. Mixing them then trips ``unoass21.f:165-169``
    ``STOP '*** INTEGRATION ONLY ALLOWED FOR ONE FIELD PARAMETER ***'`` — a
    hard stop with no output and no diagnostic uacpy could attribute — so a
    mixed array is refused before the deck is written
    (:func:`_receiver_array_records`).
    """
    depth_tokens, types, gains = _receiver_array_records(
        receiver, receiver_types=receiver_types,
        receiver_gains_dB=receiver_gains_dB, writer=writer)
    f.write(f"{len(depth_tokens)}\n")
    for z_tok, t, g in zip(depth_tokens, types, gains):
        f.write(f"{z_tok} 0 0 {t} {g:g}\n")


def _receiver_array_records(receiver: Receiver, *, receiver_types=None,
                            receiver_gains_dB=None,
                            writer: str = 'write_oases_input'):
    """The depth tokens, ``ITYP`` and ``GAIN`` columns of
    :func:`_emit_receiver_array`'s records, one entry per element, refused
    when the array overruns NRD, two depths reach INPRCV as one
    (:func:`_receiver_depth_tokens`), or the types or gains do not fit the
    array (see :func:`_emit_receiver_array`)."""
    depths = np.atleast_1d(np.asarray(receiver.depths, dtype=float))
    n = len(depths)
    _check_receiver_depth_count(n)
    depth_tokens = _receiver_depth_tokens(
        depths, what=f"{writer}: receiver depths", merge=_INPRCV_DEPTH_MERGE)

    if receiver_types is None:
        types = [1] * n
    else:
        types = [int(t) for t in np.atleast_1d(receiver_types)]
        if len(types) == 1:
            types = types * n
        if len(types) != n:
            raise ConfigurationError(
                f"{writer}: receiver_types has {len(types)} entries but the "
                f"array has {n} elements; pass one per element or a single "
                f"value for all.",
                code='receiver_types.wrong_count', parameter='receiver_types')
    unknown = sorted({t for t in types if t not in (1, 2, 3, 4)})
    if unknown:
        raise ConfigurationError(
            f"{writer}: receiver_types {unknown} are not OASES receiver "
            f"types; valid are 1 (hydrophone), 2 (x-geophone), "
            f"3 (y-geophone), 4 (z-geophone) — oasnun22.f:18.",
            code='receiver_types.unknown', parameter='receiver_types')
    if len(set(types)) > 1:
        raise ConfigurationError(
            f"{writer}: receiver_types mixes {sorted(set(types))}, but the "
            f"array must be all one type — the receiver type selects the "
            f"field parameter (oasnun22.f:97-118) and a mixed array trips "
            f"'INTEGRATION ONLY ALLOWED FOR ONE FIELD PARAMETER' "
            f"(unoass21.f:165-169), which stops the binary with no output.",
            code='receiver_types.mixed', parameter='receiver_types')

    if receiver_gains_dB is None:
        gains = [0.0] * n
    else:
        gains = [float(g) for g in np.atleast_1d(receiver_gains_dB)]
        if len(gains) == 1:
            gains = gains * n
        if len(gains) != n:
            raise ConfigurationError(
                f"{writer}: receiver_gains_dB has {len(gains)} entries but the "
                f"array has {n} elements; pass one per element or a single "
                f"value for all.",
                code='receiver_gains.wrong_count',
                parameter='receiver_gains_dB')
    return depth_tokens, types, gains


def _oases_nw_line(n_wavenumbers, icut2_auto: int, window=None) -> str:
    """``NW ICUT1 ICUT2`` wavenumber-sampling line.

    ``NW < 0`` selects OASES's automatic sampling — AUTSMN then recomputes
    ICUT1/ICUT2 (unoasn22.f:240-241, oasnun22.f:432) so the trailing values
    are inert. Exactly ``-1`` is emitted, never a more negative value: OAST
    reads ``NW < -1`` as a request for the Padé approximation with
    ``NPADE = -NW`` and IC1/IC2 as its parameters (unoast31.f:419-423).
    A pinned ``NW`` is clamped by ``ICW2=MIN0(NWVNO,ICW2)``
    (unoast31.f:436; the manual's constraint IC2 <= NW, oast.tex:75), so emit
    ``ICUT2 = NW`` to keep the whole spectrum. A given ``window``
    (:func:`refuse_unusable_integration_window`) is written as the pair.
    """
    nw = int(n_wavenumbers) if n_wavenumbers else -1
    if window is not None:
        return f"{nw if nw > 0 else -1} {int(window[0])} {int(window[1])}"
    if nw <= 0:
        return f"-1 1 {icut2_auto}"
    return f"{nw} 1 {nw}"


def refuse_unusable_integration_window(who: str, window, n_wavenumbers):
    """``window``, the wavenumber line's ``(IC1, IC2)``, as two ints, or
    ``None``; refused unless two whole numbers with ``1 <= IC1 <= IC2`` and,
    under a pinned ``NW``, ``IC2 <= NW`` — the manuals' bounds (oast.tex:74-75,
    oasp.tex:123-124, oasn.tex:104-105), which the programs otherwise clamp
    without a word (unoast31.f:436-437, unoasn22.f:246-247,
    oasnun22.f:439-440). Samples outside the window are zeroed and the edge
    smoothed (oast.tex:528-538, oasp.tex:652-660). ``who`` names the call."""
    if window is None:
        return None
    try:
        pair = tuple(window)
    except TypeError:
        pair = ()
    ok = (len(pair) == 2
          and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                  for v in pair))
    nw = int(n_wavenumbers) if n_wavenumbers else -1
    if ok:
        ic1, ic2 = int(pair[0]), int(pair[1])
        ok = 1 <= ic1 <= ic2 and (nw <= 0 or ic2 <= nw)
    if ok:
        return ic1, ic2
    bound = f" and IC2 <= n_wavenumbers={nw}" if nw > 0 else ""
    raise ConfigurationError(
        f"{who}(integration_window={window!r}) must be two whole numbers "
        f"(IC1, IC2) with 1 <= IC1 <= IC2{bound}, the first and last "
        f"wavenumber samples integrated (oast.tex:74-75, oasn.tex:104-105); "
        f"OASES would clamp anything else without a word "
        f"(unoast31.f:436-437).",
        remediation="Pass sample numbers inside the wavenumber count, or "
                    "None for the whole window.",
        code='integration_window.out_of_bounds',
        parameter='integration_window')


#: Keys a ``discrete_sources`` entry may carry — the four fields NOIPAR reads
#: (oasnun22.f:380 ``READ(1,*) ZDN(I),XDN(I),YDN(I),DNLEVDB(I)``).
_OASN_DISCRETE_SOURCE_KEYS = frozenset({'depth', 'x', 'y', 'level_dB'})

#: The keys a ``discrete_sources`` entry must carry: a source position and
#: level have no meaningful default. ``'y'`` may be left out and is then 0,
#: the source on the array's x axis (uacpy guidance).
_OASN_DISCRETE_SOURCE_REQUIRED_KEYS = ('depth', 'x', 'level_dB')


def _check_oasn_noise_level(name: str, level, *, dead_band: float = 0.0,
                            who: str = 'write_oasn_input') -> None:
    """Raise on a source level OASN would read as a spectrum-file unit number,
    naming ``name`` as ``who`` spells it (the writer's record field, or the
    OASN knob).

    NOIPAR overloads the sign: ``>= 0`` is a level in dB, a negative value is
    minus the Fortran unit number of a source-spectrum file it opens with
    OPFILR and stops on if absent (oasnun22.f:383-390 for a discrete source,
    oasnun22.f:191-193 for the surface). This writer emits no such file, so
    such a level can only abort the run.

    ``dead_band`` is the surface level's extra step: ``abs(SNLEVDB).LT.0.01``
    switches the source off before the sign test runs (oasnun22.f:183), so a
    tiny negative value is simply "off". The discrete-source level has no
    such band (oasnun22.f:381). Both tests run on the single-precision
    values OASN holds (:func:`_oasn_reads`).
    """
    value = _oasn_reads(level)
    if value >= 0.0 or abs(value) < _oasn_reads(dead_band):
        return
    raise ConfigurationError(
        f"{who}: {name}={value:g} is negative, which OASN "
        f"reads as minus the unit number of a source-spectrum file "
        f"(oasnun22.f:383-385) rather than a level in dB; it stops with "
        f"'>>>> ERROR: NO FILE NO. …' because this writer emits no such file.",
        remediation="Pass a non-negative level in dB (0 disables the source).",
        code='noise_level.negative', parameter=name.partition('[')[0])


def _check_oasn_discrete_sources(discrete_sources, *,
                                 who: str = 'write_oasn_input') -> None:
    """Raise on a ``discrete_sources`` list OASN cannot read: more sources
    than its compiled bound, a key NOIPAR never reads, a missing
    ``'depth'``, ``'x'`` or ``'level_dB'`` (:data:`_OASN_DISCRETE_SOURCE_REQUIRED_KEYS`),
    or a negative level (:func:`_check_oasn_noise_level`); ``who`` names
    the caller."""
    n_discrete = len(discrete_sources)
    if n_discrete > _OASES_MAX_DISCRETE_NOISE_SOURCES:
        raise ConfigurationError(
            f"{who}: discrete_sources carries {n_discrete} "
            f"sources, above OASN's compiled bound NSMAX = "
            f"{_OASES_MAX_DISCRETE_NOISE_SOURCES} (oases/src/compar.f:51, "
            f"noiprm.f:13-14); the binary would STOP with '*** TOO MANY "
            f"DISCRETE NOISE SOURCES ***' (oasnun22.f:372-373) and EXIT "
            f"CODE 0, leaving no .xsm.",
            remediation=f"Pass at most "
                        f"{_OASES_MAX_DISCRETE_NOISE_SOURCES} discrete "
                        f"sources, or run the field in batches.",
            code='discrete_sources.too_many', parameter='discrete_sources')
    for i, ds in enumerate(discrete_sources):
        unknown = sorted(set(ds) - _OASN_DISCRETE_SOURCE_KEYS)
        if unknown:
            raise ConfigurationError(
                f"{who}: discrete_sources[{i}] carries key(s) "
                f"{unknown} that OASES never reads — NOIPAR reads exactly "
                f"ZDN, XDN, YDN, DNLEVDB (oasnun22.f:380).",
                remediation=f"Drop them; the accepted keys are "
                            f"{sorted(_OASN_DISCRETE_SOURCE_KEYS)}.",
                code='discrete_sources.unknown_key',
                parameter='discrete_sources')
        missing = [key for key in _OASN_DISCRETE_SOURCE_REQUIRED_KEYS
                   if key not in ds]
        if missing:
            raise ConfigurationError(
                f"{who}: discrete_sources[{i}] has no {missing}; NOIPAR reads "
                f"a depth, x, y and level for every source (oasnun22.f:380), "
                f"and a source position and level have no default.",
                remediation=f"Give each source 'depth' (m), 'x' (m) and "
                            f"'level_dB' (dB); 'y' (m) is 0 when left out, "
                            f"e.g. {{'depth': 40.0, 'x': 3000.0, "
                            f"'level_dB': 100.0}}.",
                code='discrete_sources.missing_key',
                parameter='discrete_sources')
        _check_oasn_noise_level(f"discrete_sources[{i}]['level_dB']",
                                ds['level_dB'], who=who)


def _check_oasn_replica_counts(counts, *, who: str = 'write_oasn_input',
                               label: str = '{axis} count {n}',
                               parameter: str = 'replica') -> None:
    """Raise when a replica-grid axis count (``counts``: axis -> count, in
    z, x, y order; ``None`` is a count left to the default) passes OASN's
    compiled bound NSMAX; ``label`` spells each offending axis as ``who``
    names it, and ``parameter`` (formatted with the first such axis) names
    the argument the refusal carries."""
    over = {axis: int(n) for axis, n in counts.items()
            if n is not None and int(n) > _OASES_MAX_REPLICA_POINTS}
    if over:
        raise ConfigurationError(
            f"{who}: replica grid "
            f"{', '.join(label.format(axis=k, n=v) for k, v in over.items())} "
            f"exceeds OASN's compiled bound NSMAX = "
            f"{_OASES_MAX_REPLICA_POINTS} points per axis "
            f"(oases/src/compar.f:51); the binary would STOP with "
            f"'>>> TOO MANY REPLICA POINTS <<<' and EXIT CODE 0, "
            f"leaving no .rpo.",
            remediation="Coarsen the replica grid to at most "
                        f"{_OASES_MAX_REPLICA_POINTS} points per "
                        f"axis.",
            code='replica_grid.too_many_points',
            parameter=parameter.format(axis=next(iter(over))))


#: Option letters each ``GETOPT`` actually tests. Extracted from the
#: ``opt(i).eq.'x'`` comparisons, which are written in BOTH cases in these
#: files — a case-sensitive read of the ladder misses ``'4'`` (dip-slip
#: source, ``unoast31.f:1117``) and every other lowercase-tested letter.
#:
#: What an unrecognised letter costs differs per binary, so the rows of
#: :data:`_OASES_PROGRAMS` say different things:
#:   * OASP's ladder ends with a bare ``ELSE`` (``unoasp22.f:1051-1052``) and
#:     OASN's with a bare ``END IF`` (``unoasn22.f:727``) — the letter is
#:     dropped in silence and the run proceeds mis-configured.
#:   * OAST is NOT silent: ``:1166-1168`` prints '>>>> UNKNOWN OPTION: x <<<<'
#:     to unit 6. uacpy captures stdout rather than surfacing it, so the
#:     notice never reaches the caller and the letter is dropped just the same.
#: OASN additionally reads digits 1-9 as the source-directionality order MFAC
#: through an ``ICHAR`` range test (``:719-725``), not as named letters, so
#: they belong in its set even though no ``opt(i).eq.'1'`` appears.
_OAST_OPTIONS = frozenset('2345aAbcCdDEfFghHiIJKlLmNoOpPQrRsStTvVXZ')
_OASN_OPTIONS = frozenset('123456789bcCdDfFiIjJkKnNpPqQrRtTzZ')
_OASP_OPTIONS = frozenset('23458ABCdEfFgGhHJKlLmNOPQRsStTUvVxXZ')

#: Option letters ``GETOPT`` tests at ``unoassp30.f:887-1046``. Its closing
#: ``ELSE`` is EMPTY (``:1050-1051``) — unlike OASS (``unoass21.f:688-690``)
#: and OAST (``unoast31.f:1166-1168``), which print
#: ``>>>> UNKNOWN OPTION <<<<`` — so a typo'd or wrong-case letter is discarded
#: with no diagnostic anywhere. The wrapper therefore validates the string
#: itself.
_OASSP_OPTIONS = frozenset('BANVHRKSGLlvPZJFfOX2m3CUTQtdsgprb')

#: Option letters OASR's GETOPT tests (``unoasr21.f:349-423``). Its ladder
#: ends by printing ``>>> UNKNOWN OPTION: x <<<`` to unit 6 (``:423-425``)
#: and carrying on; uacpy forwards only stdout lines that say "warning", so
#: the letter would be dropped where the caller cannot see it.
_OASR_OPTIONS = frozenset('NSBtPCZsLQTp')

#: Option letters ``GETOPT`` tests in ``unoass21.f:557-698``. Anything else
#: prints ``>>>> UNKNOWN OPTION: <c> <<<<`` (``:688-690``) and is ignored, so
#: the wrapper validates rather than let a typo vanish.
_OASS_OPTIONS = frozenset('CDGgIPRSacprdkZQ')


class _OptionGrammar(NamedTuple):
    """The option letters one OASES program's ``GETOPT`` tests, where, and
    what the binary does with a letter it does not test."""

    letters: frozenset
    getopt: str
    unknown_letter: str
    #: What to do beyond dropping the letters, as a sentence after it.
    note: str = ''


#: Each writer's program grammar, read by :func:`_check_options`.
_OASES_PROGRAMS = {
    'write_oast_input': _OptionGrammar(
        _OAST_OPTIONS, 'unoast31.f:935-1162',
        "Its ladder prints '>>>> UNKNOWN OPTION' to unit 6 (:1166-1168), "
        "which uacpy captures rather than surfaces, so the letter is dropped "
        "where the caller cannot see it."),
    'write_oasn_input': _OptionGrammar(
        _OASN_OPTIONS, 'unoasn22.f:571-727',
        "Its ladder ends with a bare END IF (:727), so the binary discards "
        "them in silence and runs a different configuration than asked for."),
    'write_oasp_input': _OptionGrammar(
        _OASP_OPTIONS, 'unoasp22.f:827-1053',
        "Its ladder ends with a bare ELSE (:1051-1052), so the binary "
        "discards them in silence and runs a different configuration than "
        "asked for."),
    'write_oassp_input': _OptionGrammar(
        _OASSP_OPTIONS, 'unoassp30.f:887-1046',
        "Its closing ELSE is empty (:1050-1051), so the binary would discard "
        "them in silence and run a different configuration than asked for."),
    'write_oasr_input': _OptionGrammar(
        _OASR_OPTIONS, 'unoasr21.f:349-423',
        "Its ladder prints '>>> UNKNOWN OPTION: x <<<' to unit 6 (:423-425) "
        "and carries on, which uacpy captures rather than surfaces, so the "
        "letter is dropped where the caller cannot see it."),
    'write_oass_input': _OptionGrammar(
        _OASS_OPTIONS, 'unoass21.f:557-698',
        "It prints '>>>> UNKNOWN OPTION <<<<' (:688-690) and ignores it.",
        note=(
            " 'N' and 'J' in particular are OAST/OASP habits that OASS "
            "does not share: the field parameter comes from the receiver "
            "type (oasnun22.f:97-118) and the complex contour is "
            "inherited from the .rhs (unoass21.f:213).")),
}


def _refuse_range_dependent(writer: str, env: Environment) -> None:
    """Refuse a range-dependent environment in a public OASES writer.

    An OASES deck describes one horizontally stratified medium: one sound
    speed profile, one water depth and one layer stack (OASES models
    "horizontally stratified waveguides", oases_intro.tex:4). Handed a
    range-dependent :class:`Environment`, the writers would take the r = 0
    profile, the
    deepest depth and the r = 0 half-space, and a layered seabed would lose
    its layers. The OASES models collapse the environment before writing
    (``collapse=``), saying how.
    """
    if env.is_range_dependent:
        raise ConfigurationError(
            f"{writer}: the environment is range-dependent (its bathymetry, "
            f"sound speed profile, seabed or surface varies with range), "
            f"but an OASES deck describes one range-independent waveguide.",
            remediation="Build a range-independent Environment (a scalar "
                        "bathymetry, one profile, one seabed column), or run "
                        "an OASES model, which collapses the environment "
                        "before writing and reports how (collapse=).",
            code='environment.range_dependent', parameter='env')


def _check_options(writer: str, options: str) -> None:
    """Refuse an option string ``writer``'s program cannot run as asked:
    a line longer than the 40 characters ``GETOPT`` reads, a letter
    demanding input the writer does not produce
    (:func:`_reject_unwritten_option_blocks`), then a letter its ``GETOPT``
    does not test (:data:`_OASES_PROGRAMS`)."""
    if len(str(options)) > _OASES_OPTION_LINE_CHARS:
        raise ConfigurationError(
            f"{writer}: the OASES option line is {len(str(options))} "
            f"characters, over the {_OASES_OPTION_LINE_CHARS} GETOPT reads: "
            f"its 'READ(1,200) OPT / 200 FORMAT(40A1)' takes exactly 40 "
            f"single characters and discards the rest of the record, so "
            f"{str(options)[_OASES_OPTION_LINE_CHARS:]!r} would never reach "
            f"the option scan — and unlike an unknown letter it produces no "
            f"'UNKNOWN OPTION' diagnostic.",
            remediation="Drop options, or remove the spaces between letters "
                        "(the record is 40 single characters, so whitespace "
                        "in it is insignificant).",
            code='options.too_long', parameter='options')
    _reject_unwritten_option_blocks(writer, options)
    grammar = _OASES_PROGRAMS[writer]
    unknown = sorted(oases_option_letters(options) - grammar.letters)
    if unknown:
        raise ConfigurationError(
            f"{writer}: {unknown} are not option letters this binary tests "
            f"— GETOPT ({grammar.getopt}) recognises only "
            f"{''.join(sorted(grammar.letters))}. {grammar.unknown_letter}.",
            remediation=f"Drop the letter(s) from options=.{grammar.note}",
            code='options.unknown_letter', parameter='options')


#: Option letters whose GETOPT flag makes the program read input none of these
#: writers produces — a whole deck block, extra tokens on a record the writer
#: does emit, or a separate auxiliary file. The read then runs off the end of
#: the deck, eats the block after it, or aborts on a missing unit, so the
#: failure surfaces as a bare Fortran error with no indication of which letter
#: caused it. Keyed by writer; each entry maps the letter to what the program
#: demands and the Fortran line that demands it. An empty entry records that
#: the program's option-gated reads are all covered.
_UNWRITTEN_OPTION_BLOCKS = {
    'write_oass_input': {
        'Z': ('two profile-axis records — VPLEFT VPRIGHT VPLEN VPINC then '
              'DPUP DPLO DPLEN DPINC (read when IPROF > 0)',
              'unoass21.f:318-320, :668-671'),
    },
    'write_oast_input': {
        'E': ('patch-scattering parameters (PCENTER INPATCH NFFT_X NFFT_Y '
              'SPLEN_X SPLEN_Y)', 'unoast31.f:299'),
        'l': ('an external source-array file on unit 2 — LS, then LS rows of '
              'depth/delay/strength', 'oaseun31.f:1074-1087'),
        'v': ('a source transfer-function file through RDSTRF',
              'unoast31.f:182'),
        't': ('a tabulated surface reflection coefficient on unit 23 (.trc)',
              'oaseun31.f:3727-3728'),
        'b': ('a tabulated bottom reflection coefficient on unit 23 (.trc)',
              'oaseun31.f:3757-3758'),
    },
    'write_oasp_input': {
        'd': ("the Doppler frequency line's ISTYP VSOU VREC tokens",
              'unoasp22.f:127'),
        'G': ('a dispersion-curve block (NMODES, then two axis rows)',
              'unoasp22.f:387-390'),
        'T': ('two extra receiver-line tokens ZREF and ANGLE for the tilted '
              'array', 'oaseun31.f:1157-1158'),
        'Z': ('two velocity-profile plot-axis rows', 'unoasp22.f:466-467'),
        'E': ('patch-scattering parameters (PCENTER INPATCH NFFT_X NFFT_Y '
              'SPLEN_X SPLEN_Y)', 'unoasp22.f:479'),
        'l': ('an external source-array file on unit 2 — LS, then LS rows of '
              'depth/delay/strength', 'oaseun31.f:1074-1087'),
        'v': ('a source transfer-function file through RDSTRF',
              'unoasp22.f:261'),
    },
    'write_oasn_input': {
        'Z': ('two velocity-profile plot-axis rows', 'unoasn22.f:322-323'),
        'z': ('two velocity-profile plot-axis rows', 'unoasn22.f:322-323'),
        't': ('a tabulated surface reflection coefficient on unit 23 (.trc)',
              'oaseun31.f:3727-3728'),
        'b': ('a tabulated bottom reflection coefficient on unit 23 (.trc)',
              'oaseun31.f:3757-3758'),
    },
    'write_oasr_input': {},
    'write_oassp_input': {
        'd': ("the Doppler frequency line's ISTYP VSOU VREC tokens",
              'unoassp30.f:136'),
        'G': ('a dispersion-curve block (NMODES, then two axis rows)',
              'unoassp30.f:397-400'),
        'T': ('two extra receiver-line tokens ZREF and ANGLE for the tilted '
              'array', 'oaseun31.f:1157-1158'),
        'Z': ('two velocity-profile plot-axis rows', 'unoassp30.f:469-470'),
        'l': ('an external source-array file on unit 2 — LS, then LS rows of '
              'depth/delay/strength', 'oaseun31.f:1074-1087'),
        'v': ('a source transfer-function file through RDSTRF',
              'unoassp30.f:253'),
        'b': ('a third input file of bistatic data on unit 47',
              'unoassp30.f:129'),
    },
}


def _reject_unwritten_option_blocks(writer: str, options: str) -> None:
    """Raise on an option letter demanding input this writer never produces."""
    demanded = _UNWRITTEN_OPTION_BLOCKS[writer]
    used = sorted(oases_option_letters(options) & set(demanded))
    if not used:
        return
    detail = '; '.join(f"{c!r} makes it read {demanded[c][0]} "
                       f"({demanded[c][1]})" for c in used)
    # The letters are valid OASES; what is missing is a block this writer
    # emits, so the refusal is a capability of uacpy's deck writer rather
    # than an illegal argument. The alternative is the same option string
    # with the unsupported letters dropped — GETOPT reads the record
    # character by character, so removing the characters is the whole edit.
    raise UnsupportedFeatureError(
        writer,
        f"option letter(s) {used} — {detail}, and this writer produces no "
        f"such input. The deck would fail inside Fortran instead of here.",
        alternatives=[repr(''.join(c for c in str(options)
                                   if c not in used).strip())],
        alternatives_label='option strings',
        code='options.unwritten_block', parameter='options')


def _check_frequency_contours(writer: str, options: str, letter: str,
                              nfreq: int) -> None:
    """Raise on a frequency-contour option with a single-frequency sweep.

    ``unoast31.f:138-140`` (``FRCONT``, OAST option ``'o'``) and
    ``unoasr21.f:119-121`` (``CONTUR``, OASR option ``'C'``) both end at
    ``STOP '*** CONTOURS REQUIRE NRFR>1 … ***'`` when ``NFREQ <= 1`` — a
    character stop, so the binary exits 0 with no ``.prt`` to consult.
    """
    if letter not in oases_option_letters(options) or int(nfreq) > 1:
        return
    raise ConfigurationError(
        f"{writer}: option {letter!r} plots contours against frequency, which "
        f"needs more than one frequency; the deck carries {int(nfreq)}. "
        f"The binary would stop with '*** CONTOURS REQUIRE NRFR>1 … ***'.",
        remediation=f"Give the Source a frequency array, or drop {letter!r} "
                    f"from options=.",
        code='options.contours_need_band', parameter='options')


def _reject_log_marched_frequencies(options: str, nfreq: int) -> None:
    """Raise on OAST option ``'o'`` with a multi-frequency sweep.

    ``unoast31.f:393`` runs the NFREQ-point sweep LOG-spaced under
    ``FRCONT`` (option ``'o'``). :func:`~uacpy.io.oases_reader.read_oast_tl`
    reads each curve's frequency from its ``Freq:`` label, so a log ladder
    is recoverable in principle — but the label is written ``F7.1``, and a
    log sweep crowds its low end, so two rungs can print the same value.
    Colliding labels drop the reader onto its positional walk, which
    assumes the deck's linear grid and would mislabel every curve. The
    deck is refused rather than left to depend on how close the rungs
    round. (OASR's ``'C'`` twin is fine: the OASR model relabels its own
    log sweep.)
    """
    if 'o' not in oases_option_letters(options) or int(nfreq) <= 1:
        return
    raise ConfigurationError(
        f"write_oast_input: option 'o' makes the binary run its "
        f"{int(nfreq)}-frequency sweep log-spaced (unoast31.f:393), and the "
        f".plp records each frequency only to one decimal, so two rungs of "
        f"a log ladder can print the same label and the reader falls back "
        f"to the deck's linear grid — a mislabeled frequency axis.",
        remediation="Drop 'o' from options=, or run one frequency per deck.",
        code='options.log_frequency_labels', parameter='options')


# OAST Block VIII trailing pair. XAXIS is the plot axis length in cm, consumed
# only by OASES's own plotters. XINC is the TL-vs-depth range increment
# (unoast31.f:255, :705) — expressed as a curve count so it tracks the run's
# range span instead of a fixed 1 km.
_OAST_PLOT_AXIS_CM = 20
_OAST_TLDEP_CURVES = 20

#: OAST option letters that select an output parameter, i.e. set an ``IOUT``
#: entry in GETOPT (unoast31.f:981-1015). Their count drives how many times
#: OAST re-reads Blocks IX and XI.
_OAST_OUTPUT_PARAM_CHARS = frozenset('NVHRKS')


def _anchor_ssp_at_surface(ssp_data) -> np.ndarray:
    """``ssp_data`` as ``(N, 2)`` rows starting at z = 0.

    When the shallowest sample lies below the surface, a ``(0, c_first)`` row
    is prepended; otherwise the rows are returned unchanged.

    Each OASES water record carries its own layer's TOP depth
    (oaseun31.f:54), and INENVI places the vacuum upper half-space at the
    FIRST water record's depth — ``if (m.le.2) then / v(1,1)=v(2,1)``
    (oaseun31.f:56-57). Without the anchor, a profile whose shallowest sample
    is at 10 m moves the pressure-release surface down to 10 m and models a
    90 m waveguide instead of the 100 m ``env.depth`` describes, and a source
    shallower than that sample lands inside the vacuum.
    ``oalib_writer.write_ssp_section`` anchors the AT decks the same way,
    and the isovelocity
    branches of OAST and OASS write ``0.00`` directly.

    The anchor must be in place BEFORE the rows are counted: INENVI reads
    exactly NL layer records (oaseun31.f:43, :53-54), so a row added after NL
    was written shifts every later record of the deck by one.
    """
    rows = np.asarray(ssp_data, dtype=float).reshape(-1, 2)
    if rows.shape[0] and rows[0, 0] > 0.0:
        rows = np.vstack([[0.0, rows[0, 1]], rows])
    return rows


def _check_ssp_layer_count(
    ssp_data: np.ndarray, n_other_layers: int, *, warn: bool = True,
) -> np.ndarray:
    """The water-column rows a deck writes: the SSP anchored at z = 0
    (:func:`_anchor_ssp_at_surface`), decimated only if it would overrun
    OASES' arrays.

    Every writer counts NL from the rows returned here and hands the same
    rows to :func:`_emit_water_layers`, so the count and the records agree.

    OASES bounds NL — the deck's *total* layer count — so the SSP budget is
    ``_OASES_MAX_LAYERS - n_other_layers``, where ``n_other_layers`` counts
    every non-SSP layer the deck emits (upper halfspace + sediment layers +
    bottom halfspace). It is required: a caller that omitted it would bound
    the SSP alone and hand OASES a deck one halfspace too deep.

    Below the budget nothing is touched — thinning a measured profile changes
    the ocean being modelled (a 201-point duct profile cut to 15 rows moved TL
    by 4.1 dB median against Kraken). Above it, decimate evenly and say so:
    the alternative is a deck OASES rejects outright.

    ``warn=False`` decimates silently, for callers that only need the row
    count the deck will end up with and whose caller hears about the
    decimation from the writing call itself. It suppresses this one warning
    where a ``warnings.catch_warnings()`` window around the call would mute
    the whole process — filter state is global, so such a window also
    swallows warnings raised on other threads while it is open.
    """
    ssp_data = _anchor_ssp_at_surface(ssp_data)
    max_rows = _OASES_MAX_LAYERS - int(n_other_layers)
    if max_rows < 1:
        raise ConfigurationError(
            f"The seabed stack alone needs {n_other_layers} of OASES' "
            f"{_OASES_MAX_LAYERS} layers (oases/src/compar.f:23 "
            f"`parameter (NLA = {_OASES_MAX_LAYERS})`), leaving no room for "
            f"the water column.",
            remediation="Merge sediment layers so the seabed stack fits.",
            code='seabed.too_many_layers', parameter='env')

    n_rows = len(ssp_data)
    if n_rows <= max_rows:
        return ssp_data

    # Keep the first and last rows so the layer interfaces still pin to the
    # surface and env.depth; thin the interior evenly.
    keep = np.unique(np.linspace(0, n_rows - 1, max_rows).astype(int))
    if warn:
        warnings.warn(
            f"env.ssp has {n_rows} samples but this deck can spend at most "
            f"{max_rows} of OASES' {_OASES_MAX_LAYERS} layers on the water "
            f"column (oases/src/compar.f:23 `parameter (NLA = "
            f"{_OASES_MAX_LAYERS})`, {n_other_layers} taken by the halfspaces "
            f"and sediment stack); decimated to {keep.size} evenly-spaced "
            f"samples. Decimate env.ssp yourself if you want to choose which "
            f"features survive.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    return ssp_data[keep, :]


#: Column 7 of the layer-1 record. INENVI overwrites ROUGH(1) with ROUGH(2)
#: (oaseun31.f:377), so nothing written here reaches OASES; the field is kept
#: in the ``%.4f`` shape of every other RG so the record's column table holds.
_OASES_DUMMY_RG = '0.0000'


def _refuse_surface_without_deck_spelling(surface) -> None:
    """Refuse a sea surface OASES cannot write: OASES spells a top boundary
    only as vacuum (pressure release, the all-zero row INENVI reads as
    ``LAYTYP = -1``, oaseun31.f:125-126) or as an explicit fluid/elastic
    half-space; it has no rigid boundary (none in its manuals or source)
    and reads no reflection table on top.

    The placeholder a ``BoundaryProperties`` carries for a rigid or a
    tabulated surface is cp = 1600 m/s, rho = 1.5, alpha = 0.5, which INENVI
    would read as an ordinary fluid half-space (oaseun31.f:129-131).
    Measured against a vacuum surface on a 100 m isovelocity guide at 100 Hz
    with a 1700 m/s bottom: median 4.36 dB, max 31.01 dB over 1121 ranges,
    at exit 0 with no warning. :func:`_extract_bottom_props` refuses the same
    boundaries for the seabed.
    """
    acoustic_type = surface.acoustic_type
    atype = str(acoustic_type).lower()
    if not ('rigid' in atype or 'file' in atype or 'precalc' in atype):
        return
    rigid = 'rigid' in atype
    raise UnsupportedFeatureError(
        'OASES',
        f"a {acoustic_type!r} sea surface — OASES spells a top boundary "
        f"only as vacuum (pressure release) or as an explicit fluid/elastic "
        f"half-space"
        + (", and has no rigid boundary" if rigid else
           ", and the placeholder properties such a surface carries would be "
           "written as a 1600 m/s fluid"),
        ['surface=None or a vacuum surface (pressure release)',
         "a BoundaryProperties(acoustic_type='half-space', ...) surface "
         'carrying the properties you want written',
         ('Kraken, Scooter or Bellhop, which take a rigid boundary' if rigid
          else 'Bellhop or Kraken, which read a tabulated top reflection '
               'coefficient')],
        alternatives_label='surfaces',
        code='surface.no_deck_spelling', parameter='env')


def _upper_halfspace_sound_speed(env: Environment) -> float:
    """Compressional speed OASES reads as ``V(1,2)`` for the upper halfspace,
    so gates that depend on the layer-1 speed can be evaluated up front; a
    surface OASES cannot write is refused here as in
    :func:`_format_upper_halfspace`."""
    surface = env.surface
    _refuse_surface_without_deck_spelling(surface)
    if 'vacuum' in str(surface.acoustic_type).lower():
        return 0.0
    return float(surface.sound_speed)


def _format_upper_halfspace(env: Environment) -> str:
    """Format the OASES upper halfspace line from env.surface properties.

    OASES layer format: D CC CS AC AS RO RG [CL] (oast.tex:42; CL is read
    only when RG < 0)
    For vacuum: all zeros.
    For a fluid or elastic half-space (air, ice): sound_speed, shear_speed,
    attenuation, density. A rigid, tabulated or precomputed surface has no
    OASES spelling and is refused (:func:`_refuse_surface_without_deck_spelling`).

    Column 7 (RG) is the dummy ``_OASES_DUMMY_RG``: the manual calls RG(1)
    dummy (oast.tex:344) and INENVI overwrites it with ROUGH(2) at
    oaseun31.f:377, immediately after the layer-read loop closes. ROUGH(M) is
    the roughness of the interface at the TOP of layer M — ``DO 1111
    M=2,NUML`` compares ``LAYTYP(M-1)`` against ``LAYTYP(M)``
    (oaseun31.f:381-383) — so the sea surface is carried by the first water
    layer's RG (:func:`_emit_water_layers`).
    """
    surface = env.surface
    _refuse_surface_without_deck_spelling(surface)
    if 'vacuum' in str(surface.acoustic_type).lower():
        return f"0 0 0 0 0 0 {_OASES_DUMMY_RG} 0"

    c_p = surface.sound_speed
    c_s = surface.shear_speed
    alpha_p = surface.attenuation
    alpha_s = surface.shear_attenuation
    rho = surface.density
    return (f"0 {c_p:.6f} {c_s:.6f} {_fluid_ac_text(alpha_p, c_s, c_p)} "
            f"{alpha_s:.6f} {rho:.6f} {_OASES_DUMMY_RG} 0")


def _receiver_block_lines(
    receiver: Receiver,
    *,
    trailing: str = '',
) -> list:
    """Emit OASES receiver-block text lines.

    OASES supports non-equidistant receiver depths via NR<0: a negative
    receiver count on the first line followed by the explicit depth list on
    the next line(s). See oast.tex:464-493 and oasp.tex:559-585.

    Returns
    -------
    list[str]
        Lines to write, each WITHOUT a trailing newline. Caller adds '\\n'.

    Parameters
    ----------
    receiver : Receiver
        Receiver object providing `.depths`.
    trailing : str
        Extra whitespace-separated tokens to append to the header line.
        INREC picks the record shape from the program name, not the option
        line: only OAST reads a 4th token, ``IDINC`` (oaseun31.f:1156, taken
        under ``PROGNM(1:5).EQ.'OASTL'``); every other program reads the
        3-token form at :1165. IDINC arrives in OAST as ``INTF`` and gates
        integrand plots per receiver, ``MOD(NREC-1,INTF)`` at
        unoast31.f:591 — the manual names it IR, "plot output increment"
        (oast.tex:67). An empty string matches OASP/OASR.
    """
    depths = np.asarray(receiver.depths, dtype=float)
    n = len(depths)
    _check_receiver_depth_count(n)
    z_min = float(depths.min())
    z_max = float(depths.max())

    fmt = _OASES_RECEIVER_DEPTH_FMT
    if n <= 1:
        return [f"{z_min:{fmt}} {z_max:{fmt}} {n}{trailing}"]

    # The compact (z_min, z_max, n) form makes OASES build its own equidistant
    # grid, discarding the requested depths, so it may only be used for an axis
    # that really is equidistant. Use the Acoustics-Toolbox's own test — a
    # verbatim port of ``Matlab/ReadWrite/equally_spaced.m``, which the .flp
    # writer uses for the same decision — rather than a local tolerance:
    # it measures against the ideal uniform grid, so a deviation cannot
    # accumulate with the receiver count the way a per-interval comparison does.
    if equally_spaced(depths):
        # Only the ends reach the file in this form, and INREC rebuilds the
        # interior from them in single precision
        # (:func:`_oases_rebuilt_depths`), so it is the rebuilt axis that has
        # to stay distinct: two ends OASES holds as one depth give RDSTEP = 0
        # and put all n receivers at it, and an interior step under about one
        # single-precision step puts neighbours on one value.
        low, high = (f"{z:{fmt}}" for z in (z_min, z_max))
        rebuilt = _oases_rebuilt_depths(low, high, n)
        bad = _collapsed_pair_index(rebuilt)
        if bad is not None:
            ends = _oases_rebuilt_depths(low, high, 2)
            if ends[0] == ends[1]:
                why = (f"whose ends reach OASES as one depth: "
                       f"{_held_as([low, high], ends, 0)}. OASES builds the "
                       f"array from the two ends, RDSTEP=(RDLOW-RD)/(IR-1) "
                       f"(oaseun31.f:1167-1168), so it would place every "
                       f"receiver at that one depth")
            else:
                why = (f"of which receivers {bad + 1} and {bad + 2}, "
                       f"{float(depths[bad]):.12g} m and "
                       f"{float(depths[bad + 1]):.12g} m, reach OASES as one "
                       f"depth, {rebuilt[bad]:.9g} m: the deck sends only the "
                       f"ends, {low} m and {high} m, and INREC rebuilds the "
                       f"interior in single precision, (JJ-1)*RDSTEP+RD with "
                       f"RDSTEP=(RDLOW-RD)/FLOAT(IR-1) (oaseun31.f:1168, "
                       f":1178), so it would compute one depth twice")
            apart = _depth_separation(rebuilt[-1], rebuilt=True)
            raise ConfigurationError(
                f"the {n} equally spaced receiver depths span "
                f"{z_min:.12g} m to {z_max:.12g} m, {why}, while uacpy's "
                f"readers return the {n} distinct depths that were asked "
                f"for.",
                remediation=(f"Space the receiver depths more than "
                             f"{apart:g} m apart."),
                code='receiver.depths_merge', parameter='receiver')
        return [f"{low} {high} {n}{trailing}"]

    # Non-uniform: emit NR = -n, then individual depths on the next line.
    tokens = _receiver_depth_tokens(depths, what="receiver depths")
    header = f"{z_min:{fmt}} {z_max:{fmt}} {-n}{trailing}"
    return [header, ' '.join(tokens)]


def _source_block_line(
    src_depth: float,
    *,
    dip_angle_deg: Optional[float] = None,
) -> str:
    """OASES Block-V source record for one source at ``src_depth``.

    INSRC picks the record shape from LINA and dip_sou, not from the manual's
    column table: ``SD DA`` with dip_sou (oaseun31.f:1114), plain ``SD``
    otherwise (oaseun31.f:1119; the trailing tokens are not read). The
    LINA=1 array record (oaseun31.f:1089-1091) is never written: the 'L'
    letter that selects it is refused (:func:`_resolve_source_record`).

    Shared by the OAST/OASP writers so the source-block format lives in one
    place, like ``_receiver_block_lines``.
    """
    if dip_angle_deg is not None:
        return f"{src_depth:.2f} {dip_angle_deg:g}"
    return f"{src_depth:.2f} 1 0 0 1 0 0"


#: Option letters that put INSRC on a source-record shape other than the
#: plain ``SD`` form: '4' selects the dip-slip moment source (dip_sou,
#: unoast31.f:1117-1122 / unoasp22.f:993-995) and 'L' the internal vertical
#: array (LINA=1, unoast31.f:1051-1054 / unoasp22.f:929-932 /
#: unoassp30.f:942-945). 'L' is refused: its array fields have no knob. 'l'
#: and 'v' also set LINA and are rejected too — they need a source file this
#: writer does not produce.
_OASES_DIP_SOURCE_CHAR = '4'
_OASES_LINEAR_ARRAY_CHAR = 'L'


def _resolve_source_record(
    writer: str, options: str, dip_angle_deg: Optional[float],
) -> dict:
    """Keyword arguments for :func:`_source_block_line` given the options."""
    opt_chars = oases_option_letters(options)
    if _OASES_LINEAR_ARRAY_CHAR in opt_chars:
        raise UnsupportedFeatureError(
            writer,
            f"option letter {_OASES_LINEAR_ARRAY_CHAR!r}, the internal vertical "
            f"source array. With it INSRC reads the array from the source "
            f"record as SD, LS, DELTA, THETA, LTYP, FOCDEP (number of "
            f"elements, spacing, steering angle, array type, focal depth; "
            f"oaseun31.f:1089-1112), and no uacpy knob carries those fields, "
            f"so the deck could only hold a one-element array (LS = 1) in "
            f"place of the array asked for.",
            alternatives=[
                repr(''.join(c for c in str(options)
                             if c != _OASES_LINEAR_ARRAY_CHAR).strip())
                + " (one source)",
                "OASP(run_mode=COHERENT_TL) with Source(depths=[...], "
                "weights=[1/n]*n), then Field.superpose(): one deck "
                "per element, summed coherently; OASES's in-phase array "
                "(LTYP=1, THETA=0) divides each element by LS "
                "(oaseun31.f:1776-1777). OAST returns dB only and cannot be "
                "summed coherently. No steering (THETA) or LTYP shading",
            ],
            alternatives_label='option strings or sources',
            code='options.source_array', parameter='options')
    dip_on = _OASES_DIP_SOURCE_CHAR in opt_chars
    if dip_angle_deg is not None and not dip_on:
        raise ConfigurationError(
            f"{writer}: dip_angle_deg={dip_angle_deg} is only read when the option "
            f"string selects the dip-slip source; OASES takes it from the "
            f"source record solely under dip_sou (oaseun31.f:1089, :1114).",
            remediation=f"Add {_OASES_DIP_SOURCE_CHAR!r} to options=, or drop "
                        f"dip_angle_deg.",
            code='dip_angle.without_dip_source', parameter='dip_angle_deg')
    if not dip_on:
        return {}
    return {'dip_angle_deg': 0.0 if dip_angle_deg is None else float(dip_angle_deg)}


def _check_n_wavenumbers(writer: str, n_wavenumbers, *, power_of_two: bool):
    """Validate a pinned wavenumber-sample count against OASES' NP array bound
    and, for OAST (``power_of_two``), against its power-of-two rule.

    A pinned ``NW`` above NP is silently clamped by ``NWVNO=MIN0(NWVNO,NP)``
    (unoast31.f:435, unoasp22.f:174), which changes the wavenumber step — and
    hence the range at which the FFT wraps — from what was asked for, so it
    is refused. OAST requires ``NW = 2^M`` (oast.tex:73): it takes its
    integration cut from the count in the deck (``icut1=1, icut2=nwvno``,
    unoast31.f:441-442) and only then rounds NWVNO up to a power of two
    (:447-458), computing DLWVNO from the rounded count (:475). The kernel is
    zeroed above ICUT2 (oasfun22.f:264-265), so a deck NW that is not a power
    of two is a cut partway up a wider grid and the integral stops short of
    CMIN: on a 100 m Pekeris guide at 100 Hz a deck NW = 3000 returns TL
    78.8 dB away from the NW = 4096 answer, at exit 0. Such a count is
    refused, naming the two neighbouring powers.
    """
    if n_wavenumbers is None:
        return n_wavenumbers
    nw = int(n_wavenumbers)
    if nw < 1:
        raise ConfigurationError(
            f"{writer}: n_wavenumbers={nw} is not a wavenumber count; pin a "
            f"whole number >= 1.",
            remediation="Pass n_wavenumbers=None for OASES' automatic "
                        "sampling.",
            code='wavenumbers.not_a_count', parameter='n_wavenumbers')
    if nw > _OASES_MAX_WAVENUMBERS:
        raise ConfigurationError(
            f"{writer}: n_wavenumbers={nw} exceeds OASES' wavenumber array bound "
            f"NP = {_OASES_MAX_WAVENUMBERS} (oases/src/compar.f:37-38 "
            f"`NPEXP = 16, NP = 2**NPEXP`); OASES would clamp it to "
            f"{_OASES_MAX_WAVENUMBERS} and integrate on a coarser wavenumber "
            f"grid than requested.",
            remediation=(f"Pass n_wavenumbers <= {_OASES_MAX_WAVENUMBERS}, or "
                         f"None for OASES' automatic sampling."),
            code='wavenumbers.above_bound', parameter='n_wavenumbers')
    if power_of_two:
        refuse_non_power_of_two_wavenumbers(writer, nw)
    return n_wavenumbers


def refuse_non_power_of_two_wavenumbers(who: str, n_wavenumbers) -> None:
    """Refuse an OAST wavenumber count that is not a power of two
    (oast.tex:73 ``NW = 2^M``; see :func:`_check_n_wavenumbers` for what the
    binary does with another count), naming the two neighbouring powers.
    ``who`` names the call in the message (a writer, or ``'OAST'``)."""
    nw = int(n_wavenumbers)
    if nw >= 1 and nw & (nw - 1):
        up = 1 << (nw - 1).bit_length()
        raise ConfigurationError(
            f"{who}: n_wavenumbers={nw} is not a power of two: oast.tex:73 "
            f"states NW = 2^M, and OAST takes its integration cut from the "
            f"deck's count (unoast31.f:441-442) before rounding the grid up "
            f"to {up} (:447-458), so it would integrate only the first {nw} "
            f"of {up} wavenumbers and stop short of c_low.",
            remediation=f"Pass n_wavenumbers={up} or {up // 2}.",
            code='wavenumbers.not_power_of_two', parameter='n_wavenumbers')


def refuse_unusable_correlation_length(who: str, correlation_length) -> None:
    """Refuse a roughness correlation length (m) no OASS/OASSP deck can
    carry. ``who`` names the call in the message (a writer, ``'OASS'`` or
    ``'OASSP'``); the models call it at construction, before a mean field
    runs, and the writers at write time.

    A negative length is OASES' switch to the twelve-token volume-scattering
    layer record ``D CC CS AC AS RO RG CL SKW M RMS GAM``
    (``oaseun31.f:76-90``), whose last four fields have no field on any
    uacpy carrier (:class:`UnsupportedFeatureError`). Zero, NaN, infinity
    and anything that is not one real number are no length
    (:class:`ConfigurationError`): OASSP forms ``r_l = |CLEN(INTFCE)|`` and
    hands it to PV (``unoassp30.f:606-614``), so zero gives a degenerate
    roughness power spectrum and a non-finite value reaches the layer record
    as ``nan``/``inf``."""
    value = real_scalar_or_none(correlation_length)
    if value is not None and value < 0.0:
        raise UnsupportedFeatureError(
            who,
            "volume scattering (correlation_length < 0 is OASES' switch to "
            "the twelve-token layer record D CC CS AC AS RO RG CL SKW M RMS "
            "GAM, oaseun31.f:76-90). SKW (correlation-ellipse skew, deg), M "
            "(spectral exponent), RMS (dc/c) and GAM (density-to-speed "
            "ratio) have no field on any uacpy carrier",
            alternatives=["interface roughness scattering "
                          "(correlation_length > 0)"],
            alternatives_label='configurations',
            code='correlation_length.volume_scattering',
            parameter='correlation_length')
    if value is None or not np.isfinite(value) or value == 0.0:
        raise ConfigurationError(
            f"{who}(correlation_length={correlation_length!r}) must be a "
            f"positive length in metres: OASSP forms r_l = |CLEN(INTFCE)| "
            f"and hands it to PV (unoassp30.f:606-614), so zero is a "
            f"degenerate roughness power spectrum and a non-finite value "
            f"would reach the deck as nan or inf.",
            remediation="Pass correlation_length > 0 (metres).",
            code='correlation_length.not_positive',
            parameter='correlation_length')


def _refuse_oast_pade(n_wavenumbers) -> None:
    """Refuse an OAST ``n_wavenumbers`` below -1, which OAST reads as a Pade run.

    ``NW < -1`` selects the Pade approximation with ``NPADE = -NW`` and takes
    the line's next two tokens, ``ICW1``/``ICW2``, as its parameters
    (unoast31.f:418-423). uacpy writes those two slots as the integration
    window and has no knob for the Pade parameters, so the request cannot be
    written as asked; folding it to -1 would run automatic sampling instead.
    """
    if n_wavenumbers is None or int(n_wavenumbers) >= -1:
        return
    raise UnsupportedFeatureError(
        'write_oast_input',
        f"n_wavenumbers={int(n_wavenumbers)}: OAST reads NW < -1 as a Pade "
        f"approximation of order {-int(n_wavenumbers)}, with the line's next two "
        f"tokens as its parameters (unoast31.f:418-423), and uacpy has no "
        f"knob for them.",
        alternatives=['n_wavenumbers=None (OASES automatic sampling)',
                      'n_wavenumbers=<n> > 0 (a pinned count, written as a power '
                      'of two)'],
        alternatives_label='settings',
        code='wavenumbers.pade_order', parameter='n_wavenumbers')


def _single_source_depth(writer: str, source: Source) -> float:
    """The one source depth an OASES Block-V record can carry.

    INSRC reads a single ``SD`` (oaseun31.f:1089, :1114, :1119) and the
    programs place exactly one source at it, so a Source carrying several
    depths cannot be written — taking ``depths[0]`` would answer for a
    different array than the one that was asked for.
    """
    depths = np.atleast_1d(np.asarray(source.depths, dtype=float))
    if depths.size != 1:
        raise ConfigurationError(
            f"{writer}: source.depths carries {depths.size} depths "
            f"({np.array2string(depths, precision=2)} m), but the OASES "
            f"Block-V source record holds one SD (oaseun31.f:1089-1119).",
            remediation="Pass a single-depth Source, or write one deck per "
                        "source depth.",
            code='source.multiple_depths', parameter='source')
    return float(depths[0])


def _write_oast_environment(f: TextIO, env: Environment, *,
                            water_ac: Callable[[float, float, float], float],
                            warn: bool = True) -> None:
    """Block IV of an OAST deck: the SSP rows that fit OASES' layer bound
    (:func:`_check_ssp_layer_count`), an isovelocity column folded to one
    layer, one inert padding column (:func:`_write_environment_block`)."""
    ssp_subset = _check_ssp_layer_count(
        env.ssp.extend_to(env.depth).to_pairs(),
        2 + _count_bottom_layers(env), warn=warn)
    _write_environment_block(f, env, ssp_subset, water_ac=water_ac,
                             extra_columns=1, fold_isovelocity=True,
                             warn=warn)


def oases_layer_records(env: Environment) -> List[Tuple[float, float]]:
    """``(top depth m, CC m/s)`` of every Block IV record, upper half-space
    first, as :func:`write_oast_input` writes them
    (:func:`_write_oast_environment`), read back from the written text.
    The OASP-family decks write the same SSP rows and seabed records
    unfolded, so their layers start at the same depths with the same
    speeds; OAST only merges an isovelocity column into one record."""
    block = StringIO()
    _write_oast_environment(block, env, water_ac=lambda zt, zb, c: 0.0,
                            warn=False)
    return [(float(rec[0]), float(rec[1])) for rec in
            (line.split() for line in block.getvalue().splitlines()[1:])]


def oases_source_layer_speed(env: Environment, source_depth: float) -> float:
    """The compressional speed (m/s) of the deck layer that holds a source
    at ``source_depth`` (m): ``V(LAYS, 2)``, the ``CREFA`` OAST's automatic
    sampling sizes its wavenumber step with (``unoast31.f:1203``) and the
    speed OASP's AUTSAM takes one wavelength of (``unoasp22.f:1109``).

    SOURCE places a source in the deepest layer, from layer 2 on, whose top
    depth is at or above it (``oaseun31.f:1233-1245``), on the records of
    :func:`oases_layer_records`.
    """
    records = oases_layer_records(env)
    layer = len(records) - 1
    for i in range(1, len(records)):
        if records[i][0] > float(source_depth):
            layer = i - 1
            break
    return records[layer][1]


def _check_n_time_samples(writer: str, n_time) -> None:
    """Refuse a pinned FFT length OASP/OASSP would not take as given.

    ``NT`` is not taken as given: both binaries round it up to the next power
    of two and then clamp it with ``NX = MIN0( NX, 2*NP )`` — 131072
    (unoasp22.f:222-234, unoassp30.f:190-202, oases/src/compar.f:37-38). The
    round-up is announced on stdout only, and the clamp not at all, while
    ``DLFREQ = 1/(DT*NX)`` (unoasp22.f:237) moves with it — so either would
    silently relabel every bin of the ``.trf``; both are refused, and
    ``OASP`` / ``OASSP`` refuse both before the deck is written
    (:func:`~uacpy.models.oases._sampling.check_power_of_two_time_samples`).
    """
    if n_time is None:
        return
    nt = int(n_time)
    if nt < 1:
        raise ConfigurationError(
            f"{writer}: n_time_samples={nt} is not a positive FFT length; "
            f"OASP reads NT = 0 through its power-of-two walk as NX = 2 "
            f"(unoasp22.f:222-227) and a negative NT as its automatic time "
            f"sampling (unoasp22.f:204-219), which this writer does not "
            f"take.",
            remediation="Pass a positive power of two (NT = 2^M, oasp.tex "
                        "Block VIII).",
            code='time_samples.not_positive', parameter='n_time_samples')
    if nt > _OASES_MAX_TIME_SAMPLES:
        raise ConfigurationError(
            f"{writer}: n_time_samples={nt} exceeds OASES' transform bound "
            f"2*NP = {_OASES_MAX_TIME_SAMPLES} (oases/src/compar.f:37-38); "
            f"the binary clamps NX to {_OASES_MAX_TIME_SAMPLES} silently "
            f"(unoasp22.f:234) and every .trf bin then sits at "
            f"DLFREQ = 1/(DT*{_OASES_MAX_TIME_SAMPLES}), not the spacing "
            f"{nt} implies.",
            remediation=(f"Pass n_time_samples <= {_OASES_MAX_TIME_SAMPLES}, "
                         f"or lengthen time_step to cover the same duration."),
            code='time_samples.above_bound', parameter='n_time_samples')
    if nt & (nt - 1):
        rounded = 1 << (nt - 1).bit_length()
        raise ConfigurationError(
            f"{writer}: n_time_samples={nt} is not a power of two: oasp.tex:129 "
            f"states NT = 2^M, and OASES rounds any other count up to "
            f"{rounded} (unoasp22.f:222-232), so the .trf bin spacing "
            f"DLFREQ = 1/(DT*{rounded}) would not be the one {nt} implies.",
            remediation=f"Pass n_time_samples={rounded} or {rounded // 2}.",
            code='time_samples.not_power_of_two', parameter='n_time_samples')


def check_oast_deck_inputs(options: str, receiver: Receiver, *,
                           n_frequencies: int,
                           dip_angle_deg: Optional[float] = None) -> None:
    """Raise what :func:`write_oast_input` raises on its option line, its
    frequency count, its source record and its receiver depths, without
    writing: the option letters (:func:`_check_options`), the source-record
    letters (:func:`_resolve_source_record`), the frequency-contour letter
    ``'o'`` (:func:`_check_frequency_contours`,
    :func:`_reject_log_marched_frequencies`) and the receiver block
    (:func:`_receiver_block_lines`). The writer calls it before writing, and
    the OAST model in stage 3 on the inputs it hands the writer, so
    ``run_settings()`` and ``validate_inputs()`` refuse what ``run()``
    refuses. The environment block's refusals come from
    :func:`oases_layer_records`, which the model's stage 3 calls too."""
    _check_options('write_oast_input', options)
    _resolve_source_record('write_oast_input', options, dip_angle_deg)
    _check_frequency_contours('write_oast_input', options, 'o',
                              n_frequencies)
    _reject_log_marched_frequencies(options, n_frequencies)
    _receiver_block_lines(receiver, trailing=' 1')


def write_oast_input(
    filepath: Union[str, Path],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: Optional[str] = None,
    *,
    integration_offset: Optional[float] = None,
    n_wavenumbers: Optional[int] = None,
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
    vrec: Optional[float] = None,
    dip_angle_deg: Optional[float] = None,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
    integration_window: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Write OAST (OASES Transmission Loss) input file

    OAST uses wavenumber integration with Direct Global Matrix solution.
    Supports elastic layers and seismo-acoustic propagation.

    Parameters
    ----------
    filepath : str or Path
        Output file path (typically .dat extension)
    env : Environment
        Ocean environment, range-independent (a range-dependent one is
        refused, :func:`_refuse_range_dependent`)
    source : Source
        Acoustic source specification
    receiver : Receiver
        Receiver array specification
    options : str, optional
        OAST option string. If None, uses default 'K J T'
        Common options:
        - K: Bulk pressure (the acoustic pressure in a fluid;
          :data:`~uacpy.core.engine_defaults.OASES_PRESSURE_LETTER`)
        - N: Normal stress sigma_zz (-p in a fluid)
        - J: Complex integration contour
        - T: Transmission loss vs range plot
        - C: Range-depth contour plot
        - I: Integrands plot (for debugging)
        - Z: Sound speed profile plot
    integration_offset : float
        Integration contour offset in dB/wavelength. Default 0, which under the
        'J' option of the default option line is not "no offset": OASES takes
        any value below 1e-10 as a request for its own default, 60*c/(f*R_max)
        dB/wavelength with R_max the FFT range (unoast31.f:499-501). A value
        above 1e-10 is used as given.
    n_wavenumbers : int or None
        Number of wavenumber samples (default: None, automatic). A value
        below -1, OAST's Pade request, is refused.
    range_min : float
        First range (**metres**) of OAST's native TL grid (default 0): the
        ``XLEFT`` OAST takes ``R0`` and the point count from
        (``unoast31.f:482-490``), so it decides which ranges the returned
        TL holds, not only a plot window. OAST floors it at one range step.
    range_max : float
        Last range (**metres**) of that grid, ``XRIGHT`` (default: the
        farthest receiver range); a short value drops the far ranges.
    dip_angle_deg : float
        Fault dip angle in degrees for the ``'4'`` dip-slip moment
        source (default 0). Only read when ``'4'`` is in ``options``.
    vrec : float
        Block III ``V``, the source/receiver velocity
        (``doc/oast.tex:37``); written only with the lowercase ``'d'``
        moving source/receiver option (``unoast31.f:126``; no Doppler shift,
        ``oast.tex:215-222``). Default 0.
    c_low, c_high : float
        Block VII phase-speed window ``CMIN CMAX`` (m/s), written as given.
        Unset, ``c_low`` is 0.90 × the slowest wave of the problem, shear
        speeds and Scholte waves included
        (:func:`~uacpy.core.engine_defaults.default_c_low`), and ``c_high``
        is 1E8 (:func:`oases_wavenumber_bounds`).
    integration_window : (int, int), optional
        ``(IC1, IC2)``, the first and last wavenumber samples integrated
        (oast.tex:528-538): samples outside are zeroed and the edge smoothed. Applies
        with a pinned ``n_wavenumbers``; under automatic sampling OASES
        recomputes the pair, which then has no effect (the models say so).
        ``None`` (default) writes the whole window, ``1 NW``.

    Notes
    -----
    A source with a frequency sweep writes ``NFREQ > 1`` on Block III; the
    run then emits one TL curve per receiver per frequency, which
    :func:`~uacpy.io.oases_reader.read_oast_tl` returns as a list of TL
    Fields, one per frequency.

    OAST input file has 12 blocks:
    I.   Title
    II.  Options (output control)
    III. Frequencies
    IV.  Environment (layers)
    V.   Sources
    VI.  Receivers
    VII. Wavenumber sampling
    VIII. Range axes (for plots)
    IX.  Transmission loss axes
    X.   Depth axes
    XI.  Contour levels
    XII. SVP axes (sound velocity profile)

    Examples
    --------
    >>> import tempfile, os
    >>> env = Environment(bathymetry=100, ssp=1500)
    >>> source = Source(depths=50, frequencies=100)
    >>> receiver = Receiver(depths=np.linspace(10,90,40),
    ...                     ranges=np.linspace(100,10000,100))
    >>> with tempfile.TemporaryDirectory() as d:
    ...     write_oast_input(os.path.join(d, 'test.dat'),
    ...                      env, source, receiver)
    """
    _refuse_range_dependent('write_oast_input', env)
    integration_offset = OAST_INTEGRATION_OFFSET if integration_offset is None else integration_offset
    range_min = OAST_RANGE_MIN if range_min is None else range_min
    vrec = OAST_VREC if vrec is None else vrec
    filepath = Path(filepath)

    # Extract parameters
    freq = float(source.frequencies[0])
    depth = env.depth

    # Sound speed profile — align to env.depth so the deepest sample sits
    # exactly at the seabed interface (OASES expects monotone depth + the
    # last entry to terminate the water column).
    ssp_data = env.ssp.extend_to(depth).to_pairs()

    # Source and receiver parameters (``_receiver_block_lines`` writes the
    # receiver depths, equidistant or explicit).
    src_depth = _single_source_depth('write_oast_input', source)
    r_max = float(receiver.ranges.max())

    if range_max is None:
        range_max = r_max                               # metres (public API)

    # Get reference sound speed for plot axes
    c_ref = float(ssp_data[0, 1])  # Sound speed at surface

    # Options string
    if options is None:
        # Bulk pressure, complex contour, TL vs range.
        options = f"{OASES_PRESSURE_LETTER} J T"
    freq_min, freq_max, nfreq = oases_frequency_sweep(
        source.frequencies, 'write_oast_input')
    check_oast_deck_inputs(options, receiver, n_frequencies=nfreq,
                           dip_angle_deg=dip_angle_deg)
    _refuse_oast_pade(n_wavenumbers)
    n_wavenumbers = _check_n_wavenumbers(
        'write_oast_input', n_wavenumbers, power_of_two=True)
    integration_window = refuse_unusable_integration_window(
        'write_oast_input', integration_window, n_wavenumbers)
    source_record = _resolve_source_record(
        'write_oast_input', options, dip_angle_deg)
    anchor = water_ac_anchor_frequency(env, freq_min, freq_max)

    with open(filepath, 'w') as f:
        _write_oases_header(f, env, options, "OAST Simulation via UACPY",
                            title_chars=_OAST_TITLE_CHARS)

        # Block III: Frequencies — FREQ1 FREQ2 NFREQ COFF [VREC].
        # unoast31.f:125-133: lowercase 'd' (moving source/receiver, no
        # Doppler shift: oast.tex:215-222) demands the 5th VREC token. Uppercase 'D' is TL-vs-depth (TLDEP,
        # unoast31.f:1086-1090) and stays in the 4-token form.
        doppler_on = 'd' in oases_option_letters(options)
        _emit_oases_freq_line(
            f, freq_min, freq_max, nfreq,
            integration_offset=integration_offset,
            doppler=doppler_on,
            vrec=vrec,
        )

        # Block IV: Environment, read by INENVI from unoast31.f:171.
        _write_oast_environment(
            f, env,
            water_ac=lambda zt, zb, c: _water_ac(env, anchor, zt, zb, c))

        # Block V: Sources — one source at src_depth, in the record shape
        # INSRC's LINA / dip_sou branch expects (called from
        # unoast31.f:175).
        f.write(_source_block_line(src_depth, **source_record) + '\n')

        # Block VI: Receivers — RD1 RD2 NR IR, read by INREC
        # (unoast31.f:208 → oaseun31.f:1156). NR<0 signals an explicit depth
        # list on the following record (oast.tex:464-493).
        for line in _receiver_block_lines(receiver, trailing=' 1'):
            f.write(line + '\n')

        # Block VII: Wavenumber sampling — CMIN CMAX (unoast31.f:213). The
        # derived CMIN is below the slowest speed of every medium, so an
        # elastic seabed's shear and interface branches enter the integral;
        # c_low= and c_high= pin either edge.
        cmin, cmax = oases_wavenumber_bounds(env)
        if c_low is not None:
            cmin = float(c_low)
        if c_high is not None:
            cmax = float(c_high)
        f.write(f"{_exact_real(cmin)} {_exact_real(cmax)}\n")

        # NW IC1 IC2 (unoast31.f:230) — automatic sampling (NW=-1) ignores
        # IC1/IC2 per oast.tex:541-550 and forces the complex contour even
        # without 'J' (unoast31.f:426). When NW>0 the constraint IC2 ≤ NW
        # (oast.tex:73-75) must hold: the line carries ICUT2 = NW, or the
        # given window, which refuse_unusable_integration_window has refused
        # past NW.
        f.write(f"{_oases_nw_line(n_wavenumbers, 1, integration_window)}\n")

        # Block VIII (unoast31.f:234): XLEFT XRIGHT XAXIS XINC, all km except
        # XAXIS. XLEFT/XRIGHT set the FFT output grid, not merely a plot window
        # — unoast31.f:482 takes R0 = XLEFT and :490 the point count
        # LF = INT((XRIGHT-XLEFT)/RSTEP+1.5), and PLTWRI echoes that
        # N/XOFF/DX triple into the .plp (oasgun21.f:653-655) as the axis
        # uacpy reads the .plt against. So %.1f km = 100 m resolution would
        # snap the native grid — and any run shorter than ~50 m would write
        # XRIGHT = 0.0 and return an all-NaN field with no exception. %.9f is
        # sub-micron; the read is list-directed. In cylindrical geometry the
        # first range is floored at one step, R0 = MAX(R0, RSTEP)
        # (unoast31.f:483-485), so range_min = 0 comes back as RSTEP.
        #
        # XAXIS is the plot axis length in cm, used only by OASES's own
        # plotters (PLTLOS/PLDAV/CONDRW) — inert here, uacpy reads the numeric
        # output. XINC is *not* inert: unoast31.f:255 sets
        # NTLDEP = INT(|XRIGHT-XLEFT|/XINC)+1 and :705 places the TL-vs-depth
        # curves at XLEFT + (L-1)*XINC, so a hardcoded 1 km collapses to a
        # single curve on any run shorter than that. Scale it to the span.
        rmin_km = float(m_to_km(range_min))
        rmax_km = float(m_to_km(range_max))
        span_km = abs(rmax_km - rmin_km)
        xinc_km = (span_km / _OAST_TLDEP_CURVES) if span_km > 0 else 1.0
        f.write(f"{rmin_km:.9f} {rmax_km:.9f} "
                f"{_OAST_PLOT_AXIS_CM} {xinc_km:.9f}\n")

        # Block gating. GETOPT (unoast31.f:1016-1090) sets the flags the
        # READs are guarded by:
        #   DEPTAV='A'  DRCONT='C'  FRCONT='o'  ICONTU='c'
        #   PLTL='T'    PLKERN='I'  ANSPEC='a'  TLDEP='D'  IPROF='Z'
        # Blocks IX and XI are read once per selected output parameter
        # (`DO 980` :240-244 / `DO 990` :260-263, both skipping IOUT(i)==0);
        # blocks X and XII are read once.
        opt_chars = oases_option_letters(options)

        def has(*codes):
            return any(code in opt_chars for code in codes)

        # IOUT entries GETOPT sets: N→1 V→2 H→3 R→5 K→6 S→7. With none of
        # them OASES falls back to IOUT(1)=1, NOUT=1 (unoast31.f:1175-1177).
        n_out = max(1, len(opt_chars & _OAST_OUTPUT_PARAM_CHARS))

        # Blocks IX-XII are plot axes: OAST passes them straight to its own
        # plotters, which put them in the .plp header via PLPWRI and write
        # the curve unclipped to the .plt (PLTLOS, oasfun22.f:361-365). They
        # cannot alter a number uacpy reads back, but each one OASES asks for
        # must be present or the next READ eats the wrong record — hence the
        # literal axis windows below, in the units of whatever they bound.
        if (has('A') and not has('o')) or has('T', 'I', 'a', 'D'):
            # Block IX — YUP YDOWN YAXIS YINC (unoast31.f:242): 20-100 dB
            # loss axis, 12 cm long, 10 dB ticks.
            f.write("20 100 12 10\n" * n_out)

        if has('C', 'D', 'c'):
            # Block X — RDUP RDDOWN CYAXIS RDINC (unoast31.f:250): the whole
            # water column over a 12 cm axis, ten ticks.
            f.write(f"0 {depth:.1f} 12 {depth/10:.1f}\n")

        if has('C', 'o'):
            # Block XI — ZMIN ZMAX ZSTEP contour levels (unoast31.f:262):
            # 40-100 dB loss contoured every 10 dB.
            f.write("40 100 10\n" * n_out)

        if has('Z'):
            # Block XII — VLEF VRIG VLEN VINC + DVUP DVLO DVLN DVIN
            # (unoast31.f:286-287), the speed and depth axes of the profile
            # plot. c_range falls back to a tenth of the surface speed on a
            # near-isovelocity profile so the axis does not collapse.
            c_min = float(ssp_data[:, 1].min())
            c_max = float(ssp_data[:, 1].max())
            c_range = c_max - c_min
            if c_range < 1.0:
                c_range = c_ref * 0.1
            c_plot_min = c_min - c_range * 0.05
            c_plot_max = c_max + c_range * 0.05
            c_inc = max(10, c_range / 10)
            f.write(f"{c_plot_min:.1f} {c_plot_max:.1f} 12 {c_inc:.1f}\n")
            f.write(f"0 {depth:.1f} 12 {depth/10:.1f}\n")


@dataclass(frozen=True)
class OasnNoise(FieldsRepr, CarrierExport):
    """The noise field of an OASN deck: Blocks VI-IX, read by NOIPAR.

    Parameters
    ----------
    surface_noise_level_dB : float
        Surface noise source strength in dB (default: 0, disabled). OASN
        disables the source when ``abs(SNLEVDB) < 0.01`` (oasnun22.f:183) and
        gates Block VII on the complementary test ``abs(SNLEVDB) >= 0.01``
        (oasnun22.f:276). A negative level is *not* "off": it names the
        Fortran unit number of a source-spectrum file (oasnun22.f:191), which
        the writer does not produce, so negative values are rejected.
    white_noise_level_dB : float or None
        White noise level in dB, added to every covariance-matrix diagonal
        element. OASES has **no off switch for this field**: NOIPAR forms
        ``WNLEV = 10.0**(WNLEVDB/10.0)`` (oasnun22.f:228) and WNOISE adds it to
        the diagonal unconditionally (oasnun22.f:670, :1154-1157), so ``0.0``
        means a literal 0 dB — unit linear power — on each sensor, not
        "disabled". The manual (oasn.tex:269) describes it as a plain sensor
        level. Default ``None`` writes -200 dB, whose linear power of 1e-20 is
        numerically nil against any noise field.
    deep_noise_level_dB : float
        Deep broad-area source strength in dB (default: 0, disabled). The two
        OASN tests are *not* complementary: the source is computed only for
        ``DPLEVDB > 0.01`` (oasnun22.f:233 skips it on ``.LE.0.01``) while
        Block VIII is read for ``DPLEVDB >= 0.01`` (oasnun22.f:324), so exactly
        0.01 reads the block and radiates nothing. Unlike the surface level
        the deep source has no spectrum-file form, so a negative level simply
        disables it. OASES computes the sheet with two defects in its deep
        loop, which the deck keeps; see :class:`~uacpy.models.OASN`'s
        ``deep_noise_level_dB``.
    deep_source_depth : float, optional
        Depth (m) of the deep source sheet (default: half the water depth,
        uacpy guidance; the manual names DPSD only as "the depth of the deep
        noise source sheet", oasn.tex:334-335).
    discrete_sources : sequence of dict
        Discrete sources, each carrying 'depth' (m), 'x', 'y' (m, converted to
        the km the deck holds) and 'level_dB' (dB) — the four fields NOIPAR reads
        (oasnun22.f:380). No other key is accepted; OASES has no per-source
        phase. 'depth', 'x' and 'level_dB' are required (a source position and
        level have no default); a missing 'y' is 0, the source on the
        array's x axis (uacpy guidance). As for the surface level, a negative ``'level_dB'`` names a
        spectrum-file unit number (oasnun22.f:383-385) rather than a level in
        dB, and is rejected. The deck lists the sources farthest first
        (:func:`_oasn_discrete_sources_farthest_first`): OASN's automatic
        sampling reads only the first one's range.
    c_low, c_high : float, optional
        Phase-speed bounds (m/s) of the surface- and deep-noise integrations
        (Blocks VII, VIII); default 0.90 × the slowest wave of the problem,
        shear speeds and Scholte waves included
        (:func:`~uacpy.core.engine_defaults.default_c_low`), and 1E8.
    c_low_discrete, c_high_discrete : float, optional
        Phase-speed bounds of the discrete-source integration (Block IX);
        the same defaults.

    On the export protocol: ``to_dict`` / ``from_dict`` through the
    constructor, ``to_xarray`` / ``to_netcdf`` with the fields as JSON.
    """

    surface_noise_level_dB: float = 0.0
    white_noise_level_dB: Optional[float] = None
    deep_noise_level_dB: float = 0.0
    deep_source_depth: Optional[float] = None
    discrete_sources: Tuple[Mapping, ...] = ()
    c_low: Optional[float] = None
    c_high: Optional[float] = None
    c_low_discrete: Optional[float] = None
    c_high_discrete: Optional[float] = None

    _REPR_UNITS = {'surface_noise_level_dB': 'dB', 'white_noise_level_dB': 'dB',
                   'deep_noise_level_dB': 'dB', 'deep_source_depth': 'm',
                   'c_low': 'm/s', 'c_high': 'm/s', 'c_low_discrete': 'm/s',
                   'c_high_discrete': 'm/s'}

    def __post_init__(self):
        object.__setattr__(self, 'discrete_sources',
                           tuple(dict(ds) for ds in self.discrete_sources))

    def deck_levels(self) -> Tuple[float, float, float]:
        """``(SSLEV, WNLEV, DSLEV)`` as the deck carries them. The deck
        writes each level as given; the surface and deep levels are returned
        as OASN holds them, a single-precision REAL (:func:`_oasn_reads`),
        because every gate on them is OASN's own test of that value. WNLEV
        has no dead band — WNOISE adds 10**(WNLEVDB/10) to every covariance
        diagonal unconditionally (oasnun22.f:228, :670, :1157) — so
        "disabled" is written as -200 dB (1e-20 linear); an explicit 0.0 is a
        literal 0 dB.
        """
        white = -200.0 if self.white_noise_level_dB is None else float(self.white_noise_level_dB)
        return (_oasn_reads(self.surface_noise_level_dB), white,
                _oasn_reads(self.deep_noise_level_dB))


@dataclass(frozen=True)
class OasnReplicaGrid(FieldsRepr, CarrierExport):
    """The candidate source positions an OASN replica run is computed for:
    Block X, read under IPARES (unoasn22.f:180-227).

    Each axis is ``(min, max, count)``, metres (the x/y ends are written in
    the km the deck holds). A ``None`` end takes the default: depths a 10 m
    stand-off inside the water column (a tenth of the column where the water
    is 20 m or shallower), x 100 m to 10 km, y 0 (:func:`oasn_replica_ends`),
    and 20 / 50 / 1 points — uacpy guidance: OASN reads the whole grid from
    the deck and has no default of its own (unoasn22.f:184-186). ``c_low`` /
    ``c_high`` bound the replica integration's phase speeds (m/s); default
    0.90 × the slowest wave of the problem, shear speeds and Scholte waves
    included
    (:func:`~uacpy.core.engine_defaults.default_c_low`), and 1E8.

    On the export protocol: ``to_dict`` / ``from_dict`` through the
    constructor, ``to_xarray`` / ``to_netcdf`` with the fields as JSON.
    """

    z: Tuple[Optional[float], Optional[float], int] = (None, None, 20)
    x: Tuple[Optional[float], Optional[float], int] = (None, None, 50)
    y: Tuple[Optional[float], Optional[float], int] = (None, None, 1)
    c_low: Optional[float] = None
    c_high: Optional[float] = None

    _REPR_UNITS = {'c_low': 'm/s', 'c_high': 'm/s'}


def oasn_replica_ends(depth: float, z, x, y, *, who: str):
    """The replica grid's ends (m) Block X carries, for a ``depth`` m water
    column: ``z``, ``x`` and ``y`` are ``(min, max)`` pairs whose ``None``
    ends take :class:`OasnReplicaGrid`'s defaults. Returns the three
    resolved pairs and, when a derived depth end was scaled to a thin
    column, the sentence that says so (``who`` names the call), else
    ``None``; the writer warns it, :class:`~uacpy.models.OASN` records it
    as a notice of the run."""
    (zmin, zmax), (xmin, xmax), (ymin, ymax) = z, x, y
    # The default axis brackets the water column with a 10 m stand-off
    # off each boundary, which is an open-ocean number: it needs 20 m
    # of water to describe an axis at all. At exactly 20 m the two ends
    # meet; below that they cross, and by 5 m the axis runs 10.00 →
    # -5.00, putting 4 of its 5 points above the sea surface. Nothing
    # downstream refuses it — OASN runs the deck and returns a
    # covariance built on a search grid that is partly not in the
    # ocean — so the stand-off falls back to a tenth of the column on
    # exactly the depths where a flat 10 m leaves no axis. Anything
    # deeper keeps the flat number: at 50 m, 10-40 m is a perfectly good
    # search grid.
    stand_off = 10.0 if depth > 20.0 else 0.1 * depth
    scaled = depth <= 20.0 and (zmin is None or zmax is None)
    zmin = stand_off if zmin is None else zmin
    zmax = depth - stand_off if zmax is None else zmax
    text = None
    if scaled:
        text = (f"{who}: {depth:.3g} m of water is too thin for the "
                f"default 10 m replica stand-off, which needs more than "
                f"20 m to leave an axis at all; the derived end(s) were "
                f"scaled to the column instead, giving a replica depth "
                f"axis of {zmin:.2f}-{zmax:.2f} m. Pass "
                f"replica_zmin=/replica_zmax= (OASN) or "
                f"OasnReplicaGrid(z=(zmin, zmax, n)) to choose the search "
                f"depths yourself.")
    return ((zmin, zmax),
            (100.0 if xmin is None else xmin,
             10000.0 if xmax is None else xmax),
            (0.0 if ymin is None else ymin, 0.0 if ymax is None else ymax),
            text)


def oasn_deep_source_depth(depth: float, deep_source_depth=None) -> float:
    """Block VIII's ``DPSD`` (m), the deep noise sheet's depth:
    ``deep_source_depth`` when given, else half the ``depth`` m water
    column (uacpy guidance; the manual names DPSD only as "the depth of the
    deep noise source sheet", oasn.tex:334-335)."""
    return (0.5 * float(depth) if deep_source_depth is None
            else float(deep_source_depth))


def refuse_unintegrable_spectral_exponent(who: str,
                                          spectral_exponent) -> None:
    """Refuse a roughness power-spectrum exponent ``M`` no scattering deck
    can carry: ``M <= 1.5`` leaves the spectrum unintegrable
    (``oassp.tex:356-362``; the exponent reaches ``amod(m) = fac(3+…)`` at
    ``oaseun31.f:99``), and a non-finite or non-numeric value is no
    exponent. ``who`` names the call in the message (a writer, ``'OASS'``
    or ``'OASSP'``); the models call it at construction, before a mean field
    runs, and the writers at write time."""
    value = real_scalar_or_none(spectral_exponent)
    if (value is not None and np.isfinite(value)
            and value > MIN_SPECTRAL_EXPONENT):
        return
    raise ConfigurationError(
        f"{who}(spectral_exponent={spectral_exponent!r}) must be a finite "
        f"number above {MIN_SPECTRAL_EXPONENT:g}, or the roughness power "
        f"spectrum is not integrable (oassp.tex:356-362; the exponent "
        f"reaches amod(m)=fac(3+…) at oaseun31.f:99).",
        remediation=f"Pass spectral_exponent > {MIN_SPECTRAL_EXPONENT:g}; "
                    f"OASES' own Goff-Jordan exponent is "
                    f"{OASSP_SPECTRAL_EXPONENT:g} (oaseun31.f:103-104).",
        code='spectral_exponent.not_integrable',
        parameter='spectral_exponent')


def _oasn_discrete_sources_farthest_first(discrete_sources) -> list:
    """``discrete_sources`` in the order Block IX lists them: by horizontal
    range ``sqrt(x² + y²)`` from the array origin, farthest first, sources
    at one range in the caller's order.

    Under automatic sampling OASN sizes the discrete-source wavenumber step
    from the FIRST record only: its loop over the sources reads
    ``xdn(1)``/``ydn(1)`` for every ``i`` (``oasnun22.f:426-428``), and
    AUTSMN takes ``DK = 2π/(3·RMAX)`` from it (``:1693``, capped at
    ``2πf/(1500·256)``, ``:1695``, so the period below is at least
    ``1500·256/f``). The discrete wavenumber sum is periodic in range with
    period ``R = 2π/Δk`` and wraps the field from beyond ``R`` back into
    the window (JKPS §4.5.3, eqs. 4.103-4.104), so a source listed after a
    nearer one can lie past ``R``. DNCORR adds each source's own covariance
    to the total with no cross term (``oasnun22.f:1291``, ``:1294``), and
    every per-source field — depth, position, level — moves with its
    record, so listing the farthest first sizes the step for every source.
    The first record also sets ``RMIN``, a tenth of its range (``:428``),
    and with it ``WM = 2π/DR`` (``:1697-1698``), which can carry the top
    wavenumber past ``1.1·(WN2 − WN1) + WN1`` (``:1702``) but never under
    it: the ``c_low``..``c_high`` window stays integrated whatever the
    order."""
    return sorted(discrete_sources,
                  key=lambda ds: -float(np.hypot(float(ds['x']),
                                                 float(ds.get('y', 0.0)))))


def _write_oasn_noise_blocks(f: TextIO, noise: OasnNoise, *, env, depth,
                             n_wavenumbers, integration_window=None) -> None:
    """Blocks VI-IX: NOIPAR's noise sources, written only under
    ``IF (CALNSE.or.trfout)`` (unoasn22.f:173-174)."""
    surface_noise_level_dB, white_noise_level_dB, deep_noise_level_dB = noise.deck_levels()
    n_discrete = len(noise.discrete_sources)
    # Block VI: Sources — SSLEV WNLEV DSLEV NDNS (oasnun22.f:179).
    # These four values are what gates Blocks VII, VIII and IX below.
    f.write(f"{_exact_real(noise.surface_noise_level_dB)} {_exact_real(white_noise_level_dB)} "
            f"{_exact_real(noise.deep_noise_level_dB)} {n_discrete}\n")

    # Block VII: surface-noise wavenumber parameters. NOIPAR reads
    # them only when `abs(SNLEVDB).GE.0.01` (oasnun22.f:276).
    if abs(surface_noise_level_dB) >= _OASN_DEAD_BAND_AS_READ:
        # CMINS CMAXS (oasnun22.f:277) — the given c_low/c_high, else the
        # slow edge below every medium and 1E8 for "no upper limit",
        # which oasn.tex:284-287 requires here because the continuous
        # spectrum always matters for surface noise.
        f.write(f"{_exact_real(_noise_cmin(noise.c_low, env))} "
                f"{_exact_real(_noise_cmax(noise.c_high))}\n")
        # NWSC NWSD NWSE, samples in the continuous / discrete /
        # evanescent bands (oasnun22.f:278). NWSD > 1 splits the
        # slowness axis into those three bands (:282); NWSD <= 1
        # collapses them into one equidistant band (:305-310).
        f.write(f"{_noise_nw(n_wavenumbers, _OASN_SURFACE_NOISE_SAMPLES)}\n")

    # Block VIII: deep-noise parameters. NOIPAR reads them only when
    # `DPLEVDB.GE.0.01` (oasnun22.f:324) — deliberately asymmetric
    # with the surface gate above: a negative deep level just disables
    # the source, so emitting these lines would desynchronise every
    # later READ.
    if deep_noise_level_dB >= _OASN_DEAD_BAND_AS_READ:
        # DPSD, depth of the deep source sheet (oasnun22.f:325).
        f.write(f"{oasn_deep_source_depth(depth, noise.deep_source_depth):.2f}"
                f"\n")
        # CMIND CMAXD (oasnun22.f:326), then NWDC NWDD NWDE (:327) —
        # the same three-band split as Block VII.
        f.write(f"{_exact_real(_noise_cmin(noise.c_low, env))} "
                f"{_exact_real(_noise_cmax(noise.c_high))}\n")
        f.write(f"{_noise_nw(n_wavenumbers, _OASN_DEEP_NOISE_SAMPLES)}\n")

    # Block IX: Discrete sources, gated on NDNS > 0 (oasnun22.f:371),
    # farthest first (_oasn_discrete_sources_farthest_first).
    if n_discrete > 0:
        for ds in _oasn_discrete_sources_farthest_first(
                noise.discrete_sources):
            # ZDN XDN YDN DNLEV (oasnun22.f:380): depth in m, x/y in km
            # — unlike the Block V array coordinates, which are metres
            # (oasn.tex:341-344) — and level in dB.
            z_ds = ds['depth']
            x_ds = float(m_to_km(ds['x']))
            y_ds = float(m_to_km(ds.get('y', 0.0)))
            level_ds = ds['level_dB']
            # x/y are KILOMETRES on disk (oasnun22.f:416-417 multiplies by
            # 1e3) while the API takes metres, so %.3f would quantise the
            # source position onto a 1 m lattice. At 1 kHz that is 0.67
            # wavelengths: x = 1.0000 km and x = 1.0004 km print the same
            # %.3f token and give byte-identical .xsm files, while the 1 m
            # step that %.3f can represent moves covariance element 22 by 85%
            # (7.99e11 -> 1.48e12, about 2.7 dB). The replica grid below
            # already carries %.9f for this reason. NOIPAR reads the record
            # list-directed (oasnun22.f:380), so the width is free.
            #
            # This write MUST stay inside the loop: oasnun22.f:371,:380
            # reads exactly NDNS records (`DO 105 I=1,NDNS`), and Block VI
            # above declares NDNS, so writing one record leaves the reader
            # consuming the CMIN/CMAX and NW records as source 2 and dying
            # at :380 with "End of file", exit 2 (with N = 1 both placements
            # write the same deck).
            f.write(f"{z_ds:.2f} {x_ds:.9f} {y_ds:.9f} "
                    f"{_exact_real(level_ds)}\n")

        # CMINDIN CMAXDIN (oasnun22.f:420). 1E8 keeps the whole
        # spectrum, as in Block VII; the caller can pin it for
        # fast-bottom critical-angle work.
        cmins = _noise_cmin(noise.c_low_discrete, env)
        cmaxs = _noise_cmax(noise.c_high_discrete)
        f.write(f"{_exact_real(cmins)} {_exact_real(cmaxs)}\n")
        # NWDIN ICUT1D ICUT2D (oasnun22.f:421).
        f.write(f"{_oases_nw_line(n_wavenumbers, 2000, integration_window)}\n")


def _write_oasn_replica_block(f: TextIO, replica: OasnReplicaGrid, *,
                              env, depth, n_wavenumbers,
                              integration_window=None) -> None:
    """Block X: the replica grid and its integration, read under IPARES
    (unoasn22.f:180)."""
    nz, nx, ny = replica.z[2], replica.x[2], replica.y[2]
    (zmin, zmax), (xmin, xmax), (ymin, ymax), thin = oasn_replica_ends(
        depth, replica.z[:2], replica.x[:2], replica.y[:2],
        who='write_oasn_input')
    if thin is not None:
        warnings.warn(thin, FallbackWarning,
                      skip_file_prefixes=USER_FRAME_SKIP)
    # Metres in, km on disk (unoasn22.f:185-186).
    xmin, xmax, ymin, ymax = (float(m_to_km(v))
                              for v in (xmin, xmax, ymin, ymax))

    _check_oasn_replica_counts({'z': nz, 'x': nx, 'y': ny})

    # ZSMIN ZSMAX NSRCZ / XSMIN XSMAX NSRCX / YSMIN YSMAX NSRCY
    # (unoasn22.f:184-186) — the candidate source positions the
    # replicas are generated for. OASN builds each axis itself by
    # linear interpolation over the count (:197-222), and stops with
    # '>>> TOO MANY REPLICA POINTS <<<' if any count exceeds
    # NSMAX = 201 (unoasn22.f:187-188, oases/src/compar.f:51).
    #
    # The x/y endpoints are in km and OASN interpolates the whole axis
    # from them (:210-222), so the written precision is the grid's
    # own resolution: %.3f km quantises every replica position onto a
    # 1 m lattice, which is coarser than half a wavelength above
    # ~750 Hz and so moves the replica's phase. The reads are
    # list-directed, so match the range axis's %.9f. The z endpoints
    # are already in metres, where %.2f is a centimetre.
    f.write(f"{zmin:.2f} {zmax:.2f} {int(nz)}\n")
    f.write(f"{xmin:.9f} {xmax:.9f} {int(nx)}\n")
    f.write(f"{ymin:.9f} {ymax:.9f} {int(ny)}\n")

    # CMINSIN CMAXSIN (unoasn22.f:226). Same 1E8 upper bound as the
    # discrete-source block — overridable by the caller.
    cmins = _noise_cmin(replica.c_low, env)
    cmaxs = _noise_cmax(replica.c_high)
    f.write(f"{_exact_real(cmins)} {_exact_real(cmaxs)}\n")
    # NWSIN ICUT1S ICUT2S (unoasn22.f:227).
    f.write(f"{_oases_nw_line(n_wavenumbers, 2000, integration_window)}\n")


def _oasn_reads_noise_block(options: str) -> bool:
    """Whether OASN reads the noise-source blocks (VI-IX): only under
    ``IF (CALNSE.or.trfout)`` (unoasn22.f:173-174), CALNSE from ``'N'`` /
    ``'n'`` and TRFOUT from uppercase ``'T'``."""
    return bool(oases_option_letters(options) & {'N', 'n', 'T'})


def check_oasn_deck_inputs(options: str, env: Environment,
                           receiver: Receiver, *, noise: OasnNoise,
                           n_wavenumbers=None,
                           receiver_gains_dB=None) -> None:
    """Raise what :func:`write_oasn_input` raises on its option line, its
    noise sources, its environment block and its receiver array, without
    writing: the option letters (:func:`_check_options`), the noise levels
    and discrete sources (:func:`_check_oasn_noise_level`,
    :func:`_check_oasn_discrete_sources`), surface noise over an upper
    half-space that is neither vacuum nor air, noise sources on a line that
    does not read the noise block, a pinned ``n_wavenumbers`` whose
    three-band noise total overruns NP (:func:`_check_noise_wavenumber_total`),
    the layer records (:func:`_write_environment_block`, written to a
    discarded buffer) and the receiver array (:func:`_receiver_array_records`).
    The writer calls it before writing, and the OASN model in stage 3 on the
    inputs it hands the writer, so ``run_settings()`` and
    ``validate_inputs()`` refuse what ``run()`` refuses."""
    _check_options('write_oasn_input', options)
    surface_noise_level_dB, _white, deep_noise_level_dB = noise.deck_levels()
    _check_oasn_noise_level('surface_noise_level_dB', surface_noise_level_dB,
                            dead_band=OASN_LEVEL_DEAD_BAND_DB)
    _check_oasn_discrete_sources(noise.discrete_sources)

    # OASN aborts inside NOIPAR when surface noise is switched on over a
    # non-air upper halfspace: oasnun22.f:187 `IF (V(1,2).GT.500) STOP
    # '*** UPPER HALFSPACE MUST BE VACUUM OR AIR ***'`, reached whenever
    # SNLEVDB >= 0.01. Name the surface here rather than let the binary die.
    surface_c_p = _upper_halfspace_sound_speed(env)
    if surface_noise_level_dB >= _OASN_DEAD_BAND_AS_READ and surface_c_p > 500.0:
        surface_kind = env.surface.acoustic_type
        raise ConfigurationError(
            f"OASN surface noise requires a vacuum or air upper halfspace, "
            f"but env.surface (acoustic_type={surface_kind!r}) writes "
            f"c_p = {surface_c_p:g} m/s; OASES stops with "
            f"'*** UPPER HALFSPACE MUST BE VACUUM OR AIR ***' "
            f"(oasnun22.f:187).",
            remediation=("Use a vacuum or air surface (c_p <= 500 m/s) for "
                         "surface-generated noise, or drop the surface "
                         "level and drive the array with discrete sources "
                         "or deep noise instead (surface_noise_level_dB, "
                         "discrete_sources, deep_noise_level_dB, on OASN "
                         "and OasnNoise alike)."),
            code='surface_noise.needs_vacuum_or_air', parameter='env')

    # Written without the noise block's letter, Block VI would be consumed by
    # whatever READ comes next — the replica grid under 'R' — and every
    # record below it shifts by one.
    if not _oasn_reads_noise_block(options):
        # Truthiness deliberately lets white_noise_level_dB=0.0 pass unflagged: a
        # deck without the noise block writes no Block VI at all, so a 0 dB
        # request loses nothing there.
        supplied = sorted(
            name for name in ('surface_noise_level_dB', 'white_noise_level_dB', 'deep_noise_level_dB',
                              'discrete_sources')
            if getattr(noise, name))
        if supplied:
            raise ConfigurationError(
                f"write_oasn_input: {supplied} describe the noise field, but "
                f"OASN reads that block only when the option string carries "
                f"'N', 'n' or 'T' (unoasn22.f:173-174); options={options!r} "
                f"carries none of them.",
                remediation="Add 'N' to options=, or drop noise=.",
                code='noise.without_noise_option', parameter='noise')
    elif (abs(surface_noise_level_dB) >= _OASN_DEAD_BAND_AS_READ
          or deep_noise_level_dB >= _OASN_DEAD_BAND_AS_READ):
        # The gates of Blocks VII and VIII (_write_oasn_noise_blocks).
        _check_noise_wavenumber_total(n_wavenumbers)

    _write_environment_block(
        StringIO(), env,
        _check_ssp_layer_count(env.ssp.extend_to(env.depth).to_pairs(),
                               2 + _count_bottom_layers(env), warn=False),
        water_ac=lambda zt, zb, c: 0.0, extra_columns=1, warn=False)
    _receiver_array_records(receiver, receiver_gains_dB=receiver_gains_dB,
                            writer='write_oasn_input')


def write_oasn_input(
    filepath: Union[str, Path],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: Optional[str] = None,
    *,
    noise: Optional[OasnNoise] = None,
    replica: Optional[OasnReplicaGrid] = None,
    integration_offset: Optional[float] = None,
    n_wavenumbers: Optional[int] = None,
    receiver_gains_dB=None,
    integration_window: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Write OASN (OASES Noise, Covariance Matrices and Signal Replicas) input file.

    Per oasn.tex:1, OASN produces:
    - Noise-field covariance matrices for ambient noise characterisation.
    - Array-response covariance matrices from discrete or continuous sources.
    - Signal replicas on a depth/range grid for matched-field processing.

    Parameters
    ----------
    filepath : str or Path
        Output file path (typically .dat extension)
    env : Environment
        Ocean environment, range-independent (a range-dependent one is
        refused, :func:`_refuse_range_dependent`)
    source : Source
        Source specification (frequency used for mode computation)
    receiver : Receiver
        Receiver array specification (for covariance matrices)
    options : str, optional
        OASN option string. If None, uses 'N J' (noise covariance matrices on
        a complex integration contour)
        Common options:
        - N: Output covariance matrices to .xsm file
        - R: Output replicas to .rpo file
        - J: Complex integration contour
        - F: Noise level vs frequency plot
        - P: Noise intensity vs receiver plot
    noise : OasnNoise, optional
        The noise field, Blocks VI-IX (default: no noise source). Read only
        when ``options`` carries 'N', 'n' or 'T'.
    replica : OasnReplicaGrid, optional
        The replica grid, Block X (default: :class:`OasnReplicaGrid`'s). Read
        only when ``options`` carries 'R' or 'r'.
    integration_offset : float
        Wavenumber-integration contour offset in dB/wavelength, the frequency
        line's OFFDBIN. Default 0, which under the 'J' option of the default
        option line is not "no offset": OASES takes any value below 1e-10 as a
        request for its own default, 60*c*(1/c_min - 1/c_max)/N_k dB/wavelength
        (unoasn22.f:283-293). A value above 1e-10 is used as given.
    n_wavenumbers : int or None
        Number of wavenumber samples for every integration block. ``None``
        (the default) selects OASES's automatic sampling for the replica and
        discrete-source blocks and writes each noise block's default counts,
        which have no automatic form: 1600 / 63836 / 100 continuous /
        discrete / evanescent samples for surface noise
        (:data:`_OASN_SURFACE_NOISE_SAMPLES`), 400 / 400 / 100 for deep noise
        (:data:`_OASN_DEEP_NOISE_SAMPLES`). A pinned ``n`` writes ``n``,
        ``n`` and ``max(1, n // 4)`` to those three bands of either noise
        block, with a notice below 10 discrete samples (uacpy guidance, see
        :func:`_noise_nw`); in the deep block the middle band has zero width
        (oasnun22.f:349) and the trapped modes take the ``n // 4``.
    receiver_gains_dB : float or array_like, optional
        Per-element gain (dB), the array records' ``GAIN`` column
        (oasnun22.f:36): one value for all or one per element; default 0
        dB. OASN applies it to the signal and the ambient noise, not to the
        white noise (oasn.tex:242-244).
    integration_window : (int, int), optional
        ``(IC1, IC2)``, the first and last wavenumber samples integrated
        (oasn.tex:103-105): samples outside are zeroed and the edge smoothed. Applies
        with a pinned ``n_wavenumbers``; under automatic sampling OASES
        recomputes the pair, which then has no effect (the models say so).
        ``None`` (default) writes the whole window, ``1 NW``. On OASN it
        applies to the discrete-source (Block IX) and replica (Block X)
        integrations; the noise blocks read band counts instead.

    Notes
    -----
    OASN input file has up to 10 blocks:
    I.   Title
    II.  Options
    III. Frequencies
    IV.  Environment
    V.   Receiver Array
    VI.  Sources (noise and discrete)
    VII. Surface noise parameters (if abs(SSLEV) >= 0.01)
    VIII. Deep noise parameters (if DSLEV >= 0.01)
    IX.  Discrete source parameters (if NDNS > 0)
    X.   Replica parameters (if option R)

    For the noise covariance matrices, set options='N J' and ensure the
    receiver array is specified properly.

    Examples
    --------
    >>> import tempfile, os
    >>> env = Environment(bathymetry=100, ssp=1500)
    >>> source = Source(depths=50, frequencies=100)
    >>> receiver = Receiver(depths=[30, 50, 70], ranges=[0])
    >>> with tempfile.TemporaryDirectory() as d:
    ...     write_oasn_input(os.path.join(d, 'test.dat'), env, source,
    ...                      receiver, options='N J',
    ...                      noise=OasnNoise(surface_noise_level_dB=70))
    """
    _refuse_range_dependent('write_oasn_input', env)
    integration_offset = OASN_INTEGRATION_OFFSET if integration_offset is None else integration_offset
    filepath = Path(filepath)

    # Extract parameters
    freq = float(source.frequencies[0])
    depth = env.depth

    # Sound speed profile — align to env.depth (see OAST writer for rationale).
    ssp_data = env.ssp.extend_to(depth).to_pairs()

    noise = OasnNoise() if noise is None else noise
    replica = OasnReplicaGrid() if replica is None else replica

    # Options string
    if options is None:
        options = 'N J'  # Covariance output, complex contour
    check_oasn_deck_inputs(options, env, receiver, noise=noise,
                           n_wavenumbers=n_wavenumbers,
                           receiver_gains_dB=receiver_gains_dB)
    integration_window = refuse_unusable_integration_window(
        'write_oasn_input', integration_window, n_wavenumbers)
    noise_block = _oasn_reads_noise_block(options)

    freq_min_b, freq_max_b, nfreq = oases_frequency_sweep(
        source.frequencies, 'write_oasn_input')
    anchor = water_ac_anchor_frequency(env, freq_min_b, freq_max_b)

    with open(filepath, 'w') as f:
        _write_oases_header(f, env, options, "OASN Simulation via UACPY")

        # Block III: Frequencies — FREQ1 FREQ2 NFREQ COFF
        # (unoasn22.f:142 READ(1,*) FREQ1,FREQ2,NFREQ,OFFDBIN).
        _emit_oases_freq_line(
            f, freq_min_b, freq_max_b, nfreq,
            integration_offset=integration_offset,
        )

        # Block IV: Environment, read by INENVI from unoasn22.f:156.
        ssp_subset = _check_ssp_layer_count(
            ssp_data, 2 + _count_bottom_layers(env))
        _write_environment_block(
            f, env, ssp_subset,
            water_ac=lambda zt, zb, c: _water_ac(env, anchor, zt, zb, c),
            extra_columns=1)

        # Block V: Receiver Array — NRCV (oasnun22.f:30), then one
        # Z X Y ITYP GAIN record per element, all consumed by INPRCV's single
        # list-directed read at oasnun22.f:36. Unlike the discrete sources of
        # Block IX, the array coordinates are in metres (oasn.tex:47-49);
        # OASN places uacpy's array on the z axis, so X = Y = 0. ITYP indexes
        # CRTYP = HYDROP / X-GEOP / Y-GEOP / Z-GEOP (oasnun22.f:18), so 1 is
        # a hydrophone, and GAIN is per-element gain in dB.
        _emit_receiver_array(f, receiver,
                             receiver_gains_dB=receiver_gains_dB,
                             writer='write_oasn_input')

        # Blocks VI-IX are NOIPAR's, called only under
        # `IF (CALNSE.or.trfout)` (unoasn22.f:173-174).
        if noise_block:
            _write_oasn_noise_blocks(f, noise, env=env, depth=depth,
                                     n_wavenumbers=n_wavenumbers,
                                     integration_window=integration_window)

        # Block X: Replica parameters, gated on IPARES (unoasn22.f:180),
        # which GETOPT sets from 'R' or 'r' alike (unoasn22.f:679-681).
        if oases_option_letters(options) & {'R', 'r'}:
            _write_oasn_replica_block(f, replica, env=env,
                                      depth=depth, n_wavenumbers=n_wavenumbers,
                                      integration_window=integration_window)


#: The default upper band edge FR2 of an OASP deck, per unit of the centre
#: frequency: band headroom above the carrier, so the pulse's upper sidelobes
#: fall inside FR2 rather than being truncated. OASES ties FR2 to nothing but
#: FR1 (oasp.tex:131); 2.5 is the ratio of the manual's worked OASP deck (FRC
#: 5 Hz at oasp.tex:572, FR2 12.5 Hz at oasp.tex:583), not a model constraint.
OASP_FREQ_MAX_PER_CENTER = 2.5


def oasp_centre_frequency(frequencies) -> float:
    """Block III's ``FRC`` when unpinned: the midpoint of the band the run
    sweeps (Hz), the one rule the OASP / OASSP engines and their deck
    writers share — a single frequency is its own centre. The manual's FRC
    is the "Center frequency of source" (oasp.tex:84)."""
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    return float(0.5 * (f.min() + f.max()))


def write_oasp_input(
    filepath: Union[str, Path],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: Optional[str] = None,
    *,
    fc: Optional[float] = None,
    n_time_samples: Optional[int] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    time_step: Optional[float] = None,
    range_step: Optional[float] = None,
    integrand_plot_step: Optional[int] = None,
    integration_offset: Optional[float] = None,
    n_wavenumbers: Optional[int] = None,
    dip_angle_deg: Optional[float] = None,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
    integration_window: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Write OASP (OASES pulse) input file.

    OASP computes broadband transfer functions via wavenumber
    integration (range-independent), for postprocessing with the PP
    module or uacpy's time-series synthesis.

    Parameters
    ----------
    filepath : str or Path
        Output file path (typically .dat extension)
    env : Environment
        Ocean environment, range-independent (a range-dependent one is
        refused, :func:`_refuse_range_dependent`)
    source : Source
        Acoustic source specification
    receiver : Receiver
        Receiver array specification
    options : str, optional
        OASP option string. If None, uses default 'K J' (a second output
        letter raises NOUT and the .trf holds two components)
        Common options:
        - K: Bulk pressure (the acoustic pressure in a fluid;
          :data:`~uacpy.core.engine_defaults.OASES_PRESSURE_LETTER`)
        - N: Normal stress sigma_zz (-p in a fluid)
        - V: Vertical velocity
        - H: Horizontal velocity
        - J: Complex wavenumber contour
        - O: Complex frequency contour (for time-domain damping)
        - C: Omega-k contour plot
        - Z: Sound speed profile plot
        - f: Full Hankel transform for near field
    fc : float
        Center frequency in Hz (default: the midpoint of
        ``source.frequencies``, :func:`oasp_centre_frequency`)
    integration_offset : float
        Integration contour offset in dB/wavelength. Default 0, which under the
        'J' option of the default option line is not "no offset": OASES takes
        any value below 1e-10 as a request for its own default, 60*c*(1/c_min -
        1/c_max)/N_k dB/wavelength (unoasp22.f:354-361; 40 in place of 60 for
        Bessel integration). A value above 1e-10 is used as given.
    n_time_samples : int
        Number of time samples, a power of two (oasp.tex:129, NT = 2^M; any
        other count is refused) (default: 4096)
    freq_min : float
        Lower frequency limit in Hz (default: 0)
    freq_max : float
        Upper frequency limit in Hz (default: fc*2.5)
    time_step : float
        Time sampling increment in seconds; ``None`` → ``1/(2·freq_max)``,
        the Nyquist step of the band's top (uacpy guidance: the manual's
        worked deck pins DT = 0.006 s against FR2 = 12.5 Hz, oasp.tex:583).
    range_step : float, optional
        Range increment in **metres** across the receiver's span: the deck
        evaluates ``r_min + i*range_step`` up to the receiver's farthest
        range, so the step must divide that span and the field holds
        ``span/range_step + 1`` ranges. Default ``None``: the receiver's own
        ranges, which must then be uniformly spaced.
    n_wavenumbers : int or None
        Number of wavenumber samples (default: None, automatic)
    dip_angle_deg : float
        Fault dip angle in degrees for the ``'4'`` dip-slip moment
        source (default 0). Only read when ``'4'`` is in ``options``.
    integrand_plot_step : int, optional
        Block VII's ``INTF``: how often OASP plots the wavenumber integrand
        (``unoasp22.f:591``). It does not decimate the ``.trf`` frequency
        axis. ``None`` writes 0, the manual's worked deck (oasp.tex:582,
        :data:`~uacpy.core.engine_defaults.OASP_INTEGRAND_PLOT_STEP`): no
        integrand plots and no plot files.
    c_low, c_high : float, optional
        ``CMIN``/``CMAX`` (m/s), Block VII's phase-speed window, written as
        given. Unset, ``c_low`` is 0.90 × the slowest wave of the problem,
        shear speeds and Scholte waves included
        (:func:`~uacpy.core.engine_defaults.default_c_low`), and ``c_high``
        is 1E8 (:func:`oases_wavenumber_bounds`).
    integration_window : (int, int), optional
        ``(IC1, IC2)``, the first and last wavenumber samples integrated
        (oasp.tex:652-660): samples outside are zeroed and the edge smoothed. Applies
        with a pinned ``n_wavenumbers``; under automatic sampling OASES
        recomputes the pair, which then has no effect (the models say so).
        ``None`` (default) writes the whole window, ``1 NW``.

    Notes
    -----
    OASP input file has 8 blocks:
    I.   Title
    II.  Options
    III. Source frequency and integration offset
    IV.  Environment (layers)
    V.   Sources
    VI.  Receiver depths
    VII. Wavenumber sampling
    VIII. Frequency and range sampling

    OASP outputs .trf files (transfer functions) for postprocessing.

    Examples
    --------
    >>> import tempfile, os
    >>> env = Environment(bathymetry=100, ssp=1500)
    >>> source = Source(depths=80, frequencies=30)
    >>> receiver = Receiver(depths=np.linspace(20,100,5),
    ...                     ranges=np.linspace(1000,5000,5))
    >>> with tempfile.TemporaryDirectory() as d:
    ...     write_oasp_input(os.path.join(d, 'pulse.dat'),
    ...                      env, source, receiver)
    """
    _refuse_range_dependent('write_oasp_input', env)
    integration_offset = OASP_INTEGRATION_OFFSET if integration_offset is None else integration_offset
    freq_min = OASP_FREQ_MIN if freq_min is None else freq_min
    n_time_samples = OASP_N_TIME_SAMPLES if n_time_samples is None else n_time_samples
    fc = oasp_centre_frequency(source.frequencies) if fc is None else fc
    n_time = n_time_samples
    if freq_max is None:
        freq_max = fc * OASP_FREQ_MAX_PER_CENTER

    # DT fixes both the bin spacing DLFREQ = 1/(DT*NX) and the highest bin
    # index MX = FR2/DLFREQ + 2 (unoasp22.f:237-238); the default is the
    # Nyquist step against FR2 (uacpy guidance). OASP halves whatever it is
    # given until
    # ``DT <= 2.5/FR2`` (unoasp22.f:194-199), doubling NX with it, so a
    # coarser ``time_step`` does not stay coarse.
    dt = 1.0 / (2.0 * freq_max) if time_step is None else time_step

    # Options string. Default is single-component (the bulk pressure) plus
    # the complex-contour integration flag — the manual's OASP TL deck
    # ``N J`` (oasp.tex:764) with the bulk pressure 'K' in place of the
    # normal stress, 'J' keeping real frequencies under automatic sampling
    # (oasp.tex:45-46). A second output letter such as ``V`` raises NOUT
    # and adds a component to every .trf record, so the default asks for one.
    if options is None:
        options = f"{OASES_PRESSURE_LETTER} J"
    check_oasp_deck_inputs('write_oasp_input', options, receiver,
                           dip_angle_deg=dip_angle_deg, range_step=range_step)
    _check_n_wavenumbers('write_oasp_input', n_wavenumbers, power_of_two=False)
    integration_window = refuse_unusable_integration_window(
        'write_oasp_input', integration_window, n_wavenumbers)
    _check_n_time_samples('write_oasp_input', n_time)

    # INTF gates integrand *plots* (unoasp22.f:591
    # `IF (MOD(JJ-LXP1,INTF).EQ.0) KPLOT=1`, consumed at :678) and, when > 0,
    # also turns on the .plp/.plt plot files (:173); the .trf carries every bin
    # LXP1..MX either way. The manual requires INTF >= 0, with 0 disabling the
    # plots (oasp.tex:125, :663-664); its worked deck writes 0 (:582).

    _write_oasp_family_deck(
        filepath, env, source, receiver, options,
        writer='write_oasp_input',
        title="OASP Simulation via UACPY",
        fc=fc,
        integration_offset=integration_offset,
        dip_angle_deg=dip_angle_deg,
        n_wavenumbers=n_wavenumbers,
        block_vii_token4=(OASP_INTEGRAND_PLOT_STEP
                          if integrand_plot_step is None
                          else int(integrand_plot_step)),
        n_time=n_time, freq_min=freq_min, freq_max=freq_max, dt=dt,
        range_step=range_step,
        c_low=c_low,
        c_high=c_high,
        integration_window=integration_window,
    )


#: Output-parameter letters OASP/OASSP's GETOPT counts into NOUT
#: (``unoasp22.f:884-918``, ``unoassp30.f:897-931``); none of them gives the
#: default ``NOUT = 1`` (``unoasp22.f:1063-1065``).
_OASP_OUTPUT_LETTERS = frozenset('NVHRKS')


def _check_oasp_range_arrays(writer: str, options: str, n_ranges: int,
                             n_depths: int) -> None:
    """Refuse a range axis INTGR3's arrays cannot hold.

    Past either bound the binary writes the ``.trf`` header and then stops
    inside the first frequency with ``STOP '>>> INTGR3: NP TOO SMALL <<<'``
    (measured with 20000 ranges).
    """
    n_out = max(1, len(oases_option_letters(options) & _OASP_OUTPUT_LETTERS))
    if n_ranges > _OASP_MAX_RANGES:
        raise ConfigurationError(
            f"{writer}: {n_ranges} receiver ranges, but OASP's range "
            f"integration holds at most {_OASP_MAX_RANGES} (oasiun23.f:503 "
            f"NPLOTS*MBMAXI <= NPHALF, oases/src/compar.f:45).",
            remediation=("Decimate receiver.ranges, or split the range span "
                         "across several runs."),
            code='receiver.too_many_ranges', parameter='receiver')
    total = n_out * n_depths * n_ranges
    if total > _OASP_MAX_RANGE_DEPTH_OUTPUTS:
        raise ConfigurationError(
            f"{writer}: {n_out} output component(s) x {n_depths} receiver "
            f"depths x {n_ranges} ranges = {total} values per frequency, but "
            f"OASP's range integration holds at most "
            f"{_OASP_MAX_RANGE_DEPTH_OUTPUTS} (oasiun23.f:507 "
            f"NOUT*IR*NPLOTS <= NP3, oases/src/compar.f:41).",
            remediation=("Use fewer receiver depths or ranges per run, or "
                         "one output letter."),
            code='receiver.too_many_outputs', parameter='receiver')


def _oasp_range_axis(writer: str, receiver: Receiver,
                     range_step) -> Tuple[float, float, int]:
    """``R0``, ``RSPACE`` (km) and ``NPLOTS`` of Block VIII. ``R0`` is the
    first receiver range: the Receiver is the one place a run's ranges come
    from.

    OASP and OASSP both evaluate ``r = R0 + i*RSPACE`` and read nothing else
    about the range axis (``unoasp22.f:176``, ``unoassp30.f:179``), so a
    non-uniform request cannot be honoured — it would silently return a
    different set of ranges than asked for. OAST warns and interpolates;
    neither of these has that option. A ``range_step`` spaces the axis
    across the receiver's span and must tile it.
    """
    ranges = np.asarray(receiver.ranges, dtype=float)
    r_min_m, r_max_m = float(ranges.min()), float(ranges.max())
    r1_km = float(m_to_km(r_min_m))

    if range_step is not None:
        # The Receiver sets the span and range_step its spacing, so the
        # step has to tile the span: NPLOTS is read off it, never the
        # receiver's own count.
        step = float(range_step)
        if not (np.isfinite(step) and step > 0.0):
            raise ConfigurationError(
                f"{writer}: range_step must be a positive finite step (m); "
                f"got {range_step!r}.",
                code='range_step.not_positive', parameter='range_step')
        span = r_max_m - r_min_m
        n_steps = int(round(span / step))
        if not np.isclose(n_steps * step, span, rtol=1e-6, atol=1e-6):
            raise ConfigurationError(
                f"{writer}: range_step={step:g} m does not tile the "
                f"receiver's span {r_min_m:g}-{r_max_m:g} m ({span / step:.6g} "
                f"steps); the deck's axis r0 + i*range_step would miss "
                f"{r_max_m:g} m.",
                remediation="Pass a range_step that divides the span, or "
                            "give the Receiver the ranges themselves "
                            "(np.linspace) and leave range_step=None.",
                code='range_step.does_not_tile', parameter='range_step')
        return r1_km, float(m_to_km(step)), n_steps + 1

    n_ranges = len(ranges)
    if n_ranges <= 1:
        return r1_km, 1.0, n_ranges
    steps = np.diff(ranges)
    if not steps_are_uniform(steps, steps[0]):
        raise ConfigurationError(
            f"{writer}: the deck evaluates a uniform range axis (r0 + i*dr) "
            f"but receiver.ranges is not uniformly spaced (steps "
            f"{steps.min():.4g}-{steps.max():.4g} m).",
            remediation=(
                "Pass uniformly spaced ranges (np.linspace), or run "
                "on a uniform grid and interpolate the Field "
                "afterwards."),
            code='receiver.ranges_not_uniform', parameter='receiver')
    return r1_km, float(m_to_km((r_max_m - r_min_m) / (n_ranges - 1))), n_ranges


def check_oasp_deck_inputs(writer: str, options: str, receiver: Receiver, *,
                           dip_angle_deg: Optional[float] = None,
                           range_step=None) -> None:
    """Raise what an OASP-family deck (:func:`write_oasp_input`,
    :func:`write_oassp_input`, named by ``writer``) raises on its option
    line, its range axis, its source record and its receiver depths,
    without writing: the option letters (:func:`_check_options`), the
    uniform range axis (:func:`_oasp_range_axis`) and the arrays it fills
    (:func:`_check_oasp_range_arrays`), the source-record letters
    (:func:`_resolve_source_record`) and the receiver block
    (:func:`_receiver_block_lines`). Both writers call it before writing,
    and the OASP model in stage 3 on the inputs it hands the writer, so
    ``run_settings()`` and ``validate_inputs()`` refuse what ``run()``
    refuses. The environment block's refusals come from
    :func:`oases_layer_records`, which the model's stage 3 calls too."""
    _check_options(writer, options)
    _, _, n_ranges = _oasp_range_axis(writer, receiver, range_step)
    _check_oasp_range_arrays(
        writer, options, n_ranges,
        int(np.atleast_1d(np.asarray(receiver.depths)).size))
    _resolve_source_record(writer, options, dip_angle_deg)
    _receiver_block_lines(receiver)


def _write_oasp_family_deck(
    filepath: Union[str, Path, TextIO],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: str,
    *,
    writer: str,
    title: str,
    fc: float,
    integration_offset,
    dip_angle_deg: Optional[float],
    n_wavenumbers,
    block_vii_token4: int,
    n_time: int,
    freq_min: float,
    freq_max: float,
    dt: float,
    range_step=None,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
    integration_window: Optional[Tuple[int, int]] = None,
    roughness_tail: Optional[Callable[[int], str]] = None, warn: bool = True,
) -> None:
    """Write the eight-block deck OASP and OASSP share.

    ``grep -n 'READ(1,\\*)' unoasp22.f unoassp30.f`` gives the same record
    sequence with the same arities — OASSP is OASP's deck token for token. The
    two differences are parameters here rather than a second copy of the body:

    * **Block VII token 4.** OASP's ``INTF`` gates integrand plots
      (``unoasp22.f:160``, ``:591``). OASSP reads the same column into
      ``msft_0`` and derives the realization seed ``ISEED = -123 - msft_0``
      from it (``unoassp30.f:170``, ``:535``), having disabled kernel plotting
      unconditionally at ``:172``.
    * **Block IV's roughness column.** OASSP's scattering interface must carry
      the nine-token ``… -|RG| CL M`` form, which only a ``suffix_fn`` can
      emit; OASP's records stop at the seven INENVI reads plus inert padding.

    Everything else — Block III's two tokens, the layer stack, the single
    ``SD`` source record, the three-token receiver record OASSP shares with
    OASP by virtue of ``PROGNM`` (``oaseun31.f:1165``), and Block VIII's seven
    fields — is identical, so it lives here once.
    """
    # Source parameter (receiver depth bookkeeping handled by
    # ``_receiver_block_lines`` which emits equidistant/explicit as needed).
    src_depth = _single_source_depth(writer, source)

    # The writers have refused what this deck cannot carry
    # (check_oasp_deck_inputs); the range axis is read here for its values.
    r1_km, dr_km, nr = _oasp_range_axis(writer, receiver, range_step)

    # An unpinned CMAX is OASP's own "no upper limit", 1E8 (unoasp22.f:169
    # CMAXIN=1E8; every worked OASP deck, oasp.tex:581, :695, :771), which
    # cylindrical OASSP replaces with 1e12 (unoassp30.f:205-217).
    cmin, cmax = oases_wavenumber_bounds(env)
    if c_low is not None:
        cmin = float(c_low)
    if c_high is not None:
        cmax = float(c_high)

    source_record = _resolve_source_record(writer, options, dip_angle_deg)

    # A text stream receives the deck as the file would (OASSP's stage 3
    # predicts its wavenumber count from it without writing a file).
    target = (contextlib.nullcontext(filepath) if hasattr(filepath, 'write')
              else open(Path(filepath), 'w'))
    with target as f:
        _write_oases_header(f, env, options, title, warn=warn)

        # Block III: FREQS OFFDBIN — the pulse centre frequency and the
        # contour offset (unoasp22.f:129, unoassp30.f:138). OFFDBIN is only
        # read under ICNTIN > 0, i.e. option 'J'; without it the binary
        # zeroes the offset itself and the second token is discarded by the
        # list-directed read (unoasp22.f:131-132, unoassp30.f:140-142).
        # Option 'd' would demand a 5-token Doppler form and is rejected by
        # the callers.
        f.write(f"{fc:.9f} {integration_offset}\n")

        # Block IV: Environment, read by INENVI from unoasp22.f:144 /
        # unoassp30.f:153. OASSP's scattering interface carries its roughness
        # spectrum; OASP's records end in two inert columns.
        geom = _oasp_layer_geometry(env, warn=warn)
        anchor = water_ac_anchor_frequency(env, freq_min, freq_max)
        _write_environment_block(
            f, env, geom['ssp_array'],
            water_ac=lambda zt, zb, c: _water_ac(env, anchor, zt, zb, c),
            extra_columns=2, bottom_suffix_fn=roughness_tail, warn=warn)

        # Block V: Sources — one source at src_depth, in the record shape
        # INSRC's LINA / dip_sou branch expects (called from unoasp22.f:148,
        # unoassp30.f:157).
        f.write(_source_block_line(src_depth, **source_record) + '\n')

        # Block VI: Receiver depths — RD RDLOW IR, read by INREC
        # (unoasp22.f:149 / unoassp30.f:158 → oaseun31.f:1165; three tokens,
        # not OAST's four, because neither PROGNM is 'OASTL'). NRD<0 signals
        # an explicit depth list on the following record (oasp.tex:559-585).
        for line in _receiver_block_lines(receiver):
            f.write(line + '\n')

        # Block VII: Wavenumber sampling — CMIN CMAX (unoasp22.f:159,
        # unoassp30.f:168).
        f.write(f"{_exact_real(cmin)} {_exact_real(cmax)}\n")

        # NWVNO ICW1 ICW2 <token4> (unoasp22.f:160, unoassp30.f:169). Anything
        # below 1 selects automatic sampling (``AUSAMP=(NWVNO.LT.1)``), which
        # recomputes ICW1/ICW2 from AUTSAM and overwrites ICUT1/ICUT2
        # (unoasp22.f:341-342), so the pair is inert there — oasp.tex:677 says
        # as much. A pinned NW needs ICW2 = NW or the Hankel transform is
        # Hanning-windowed away over ICW2+1..NW before integration
        # (oasp.tex:657-660).
        if integration_window is not None:
            ic1, ic2 = integration_window
        elif n_wavenumbers is None or n_wavenumbers <= 0:
            ic1, ic2 = 1, 1
        else:
            ic1, ic2 = 1, int(n_wavenumbers)
        # n_wavenumbers=None means automatic sampling, the -1 the binaries read.
        f.write(f"{int(n_wavenumbers if n_wavenumbers is not None else -1)} "
                f"{int(ic1)} {int(ic2)} {block_vii_token4}\n")

        # Block VIII: NX FR1 FR2 DT R0 RSPACE NPLOTS (unoasp22.f:176,
        # unoassp30.f:179) — the FFT length, band edges, time step and the
        # uniform range axis r = R0 + i*RSPACE the .trf is written on.
        # R0/RSPACE are km, so %.3f would be 1 m resolution: sub-metre receiver
        # spacing rounds to zero (every receiver onto one range) and metre-scale
        # spacing accumulates drift over the axis. %.9f is sub-micron.
        # The read is list-directed, so the extra digits are free.
        # DT at full precision: %.6f is 1 us resolution, which writes 0.0 at
        # freq_max = 1 MHz (the binary then substitutes dt = 2.5/fr2,
        # unoasp22.f:194-201, silently shrinking the band by 5x).
        f.write(f"{int(n_time)} {freq_min:.9f} {freq_max:.9f} {dt:.12g} "
                f"{r1_km:.9f} {dr_km:.9f} {nr}\n")


def _oasp_layer_geometry(env: Environment, *, warn: bool = True) -> dict:
    """Block IV's layer counts, resolved once so callers can key on them.
    ``warn=False`` silences the SSP-decimation warning, which the deck
    writer itself emits.

    ``write_oassp_input`` needs ``n_water_layers`` *before* the deck is
    written, because the OASES interface index its roughness override is keyed
    on counts deck layers from 1 while ``_emit_bottom_layers``' ``suffix_fn``
    counts from its own first record.

    The OASP-family deck emits one water layer per SSP row and never
    collapses an isovelocity column, unlike OAST/OASS (whose index space
    :func:`oass_bottom_interfaces` mirrors); for the same isovelocity
    environment the first bottom record is deck layer
    ``2 + n_water_layers`` here versus 3 there. Interface indices are
    per-deck and must not be carried between the two families.
    """
    n_sed_layers = _count_bottom_layers(env)
    ssp_data = env.ssp.extend_to(env.depth).to_pairs()
    ssp_array = np.asarray(
        _check_ssp_layer_count(ssp_data, 2 + n_sed_layers, warn=warn),
        dtype=float,
    ).reshape(-1, 2)
    n_water_layers = len(ssp_array)
    return {
        'ssp_array': ssp_array,
        'n_water_layers': n_water_layers,
        'n_sed_layers': n_sed_layers,
        'n_layers': 1 + n_water_layers + n_sed_layers + 1,
    }


def write_oassp_input(
    filepath: Union[str, Path, TextIO],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: Optional[str] = None,
    *,
    interface: int,
    correlation_length: float,
    n_time_samples: int,
    freq_min: float,
    freq_max: float,
    time_step: float,
    spectral_exponent: Optional[float] = None,
    rms_roughness: Optional[float] = None,
    realization: Optional[int] = None,
    fc: Optional[float] = None,
    integration_offset: Optional[float] = None,
    n_wavenumbers: Optional[int] = None,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
    integration_window: Optional[Tuple[int, int]] = None,
    range_step: Optional[float] = None, warn: bool = True,
) -> None:
    """Write an OASSP (OASES scattered-field realization) input deck.

    OASSP is the *consumer* half of a two-binary chain: it reads the mean field
    an OASP run with option ``'s'`` left in the ``.rhs`` (and its ``.vol``
    sibling) and generates one **realization** of the field scattered from a
    rough interface. Its output is an OASP ``.trf``, written by the same
    ``TRFHEAD`` path (``oasiun23.f:842-845``), so the deck below is
    OASP's token for token — :func:`_write_oasp_family_deck` writes both.

    Parameters
    ----------
    filepath, env, source, receiver
        As for the sibling writers; ``filepath`` may also be a text stream,
        which receives the deck.
    options : str, optional
        OASSP option letters, validated against ``GETOPT``. ``None`` writes
        ``'K J s'``: bulk pressure, complex wavenumber contour, scattered
        field only. See Notes for why every letter of that default is
        load-bearing. Any letter ``GETOPT`` reads and this writer has the
        input for is written; the OASSP model refuses those whose ``.trf``
        uacpy cannot read back (another output parameter, ``'O'``, ``'t'``).
    interface : int
        ``INTFCE``, the 1-based OASES layer index whose roughness scatters.
        This is **not** a deck token — OASSP reads it out of the ``.rhs``
        (``unoassp30.f:548-549``) — but the deck's own layer record for that
        index must carry the nine-token ``… -|RG| CL M`` form, because
        ``:601-607`` takes ``RG2 = ROUGH(INTFCE)**2`` and
        ``r_l = |CLEN(INTFCE)|`` from INENVI's arrays. Pass the index the
        ``.rhs`` names (:func:`~uacpy.io.oases_reader.read_oases_rhs_header`).
    correlation_length, spectral_exponent
        ``CL`` and ``M`` of the roughness power spectrum, in metres and
        dimensionless. A **negative** ``CL`` is OASES' switch to the 12-token
        volume-scattering record and is refused — see Notes; zero, NaN and
        infinity are refused as no length
        (:func:`refuse_unusable_correlation_length`).
    rms_roughness : float, optional
        ``|RG|`` at ``interface`` (m). Defaults to the environment's own value
        for that interface.
    realization : int
        Block VII's fourth token. See Notes.
    n_time_samples, freq_min, freq_max, time_step
        Block VIII's ``NT``, ``FR1``, ``FR2``, ``DT``. **Required, and they
        must be the mean field's own** — OASSP overwrites all four from the
        ``.rhs`` at ``unoassp30.f:181-188`` but its mismatch test covers only
        ``NT`` and ``DT``, so a band that differs from the mean field's is
        replaced with no message at all.
    fc : float, optional
        Block III's ``FRC``. Defaults to the midpoint of
        ``source.frequencies`` (:func:`oasp_centre_frequency`).
    integration_offset, n_wavenumbers, c_low, c_high, integration_window, \
range_step
        As for :func:`write_oasp_input`. The range axis starts at the first
        receiver range. Without option ``'P'`` OASSP replaces ``CMAX`` by
        1e12 (``unoassp30.f:205-217``), so a given ``c_high`` — the 1e8 "no
        upper limit" an unset one writes included — is warned as unused.
    warn : bool, optional
        ``False`` writes the deck without the writer's warnings; the OASSP
        model passes it for the deck it writes only to count wavenumbers.
        Default True.

    Notes
    -----
    **Block VII's fourth token is not a plot increment.** ``unoassp30.f:170``
    assigns ``msft_0 = intf`` and ``:172`` then zeroes ``intf``, so kernel
    plotting is unconditionally off and the manual's description
    (``oassp.tex:503-504``) does not describe this binary. What the token does
    reach is the random-number seed, ``ISEED = -123 - msft_0`` (``:535``) —
    which hands uacpy a reproducible ensemble — and, through
    ``mbf_0 = msft_0/2`` (``:171``), the tapered full-Bessel tabulation window
    ``brk_0``/``bfrmax`` in cylindrical geometry (``:639-640``). OASP pins
    ``mbf_0 = 0`` (``unoasp22.f:568``), so that second effect is OASSP's alone:
    successive realizations are not a *pure* statistical ensemble under
    cylindrical geometry, they also widen the Bessel table by ``k/2`` in ``kr``.

    **The default option string.** ``'K'``, the bulk pressure
    (:data:`~uacpy.core.engine_defaults.OASES_PRESSURE_LETTER`), is the single
    output component, read as the pressure; ``'J'`` holds ``ICNTIN = 1`` so automatic wavenumber
    sampling takes the complex *wavenumber* contour rather than the complex
    *frequency* contour ``OMEGIM = -ln(50)·Δf`` (``unoassp30.f:281-289``,
    ``:382-385``), which uacpy's time-series synthesis does not undo; ``'s'``
    sets ``SCTOUT``, which zeroes the source arrays (``:628-635``) so the
    ``.trf`` holds the scattered field alone rather than scattered + direct.
    ``'s'`` cannot overwrite the input ``.rhs`` here: the write at
    ``oaseun31.f:1899`` is inside ``CALINT``, and OASSP integrates through
    ``CALSRC``/``CALSRP`` in ``oasvun31.f`` instead (``unoassp30.f:684-687``).

    **Volume scattering is not supported.** OASES selects it with a negative
    ``CL`` on the layer record, which makes INENVI read twelve tokens
    ``D CC CS AC AS RO RG CL SKW M RMS GAM`` (``oaseun31.f:76-90``). The last
    four — skew, spectral exponent, Δc/c and the density-to-speed ratio γ —
    have no home on any uacpy carrier, so a negative ``correlation_length``
    raises rather than writing three of the twelve columns as zeros.
    """
    _refuse_range_dependent('write_oassp_input', env)
    spectral_exponent = OASSP_SPECTRAL_EXPONENT if spectral_exponent is None else spectral_exponent
    realization = OASSP_REALIZATION if realization is None else realization
    integration_offset = OASSP_INTEGRATION_OFFSET if integration_offset is None else integration_offset
    if options is None:
        options = f"{OASES_PRESSURE_LETTER} J s"
    chars = oases_option_letters(options)

    check_oasp_deck_inputs('write_oassp_input', options, receiver,
                           range_step=range_step)

    refuse_unusable_correlation_length('write_oassp_input',
                                       correlation_length)
    refuse_unintegrable_spectral_exponent('write_oassp_input',
                                          spectral_exponent)
    if int(realization) < 0:
        raise ConfigurationError(
            f"write_oassp_input: realization must be >= 0; it is written as "
            f"Block VII's fourth token and OASSP forms ISEED = -123 - "
            f"realization from it (unoassp30.f:170, :535), so a negative "
            f"value walks the seed towards 0. Got {realization}.",
            code='realization.negative', parameter='realization')
    _check_n_wavenumbers('write_oassp_input', n_wavenumbers, power_of_two=False)
    integration_window = refuse_unusable_integration_window(
        'write_oassp_input', integration_window, n_wavenumbers)
    _check_n_time_samples('write_oassp_input', n_time_samples)

    if c_high is not None and 'P' not in chars:
        # unoassp30.f:205-217: without 'P' the run is cylindrical, and CMAXIN
        # is then forced to 1e12 with inttyp driven to full Bessel. The deck
        # still carries the given value; the binary throws it away, so any
        # given c_high is unused — the "no upper limit" 1e8 an unset one
        # writes included. The OASSP model passes None for a c_high its
        # caller did not set.
        if warn:
            warnings.warn(
                f"write_oassp_input: c_high={c_high:g} m/s has no effect "
                f"without option 'P'. In cylindrical geometry OASSP forces "
                f"CMAX = 1e12 and a full Hankel transform "
                f"(unoassp30.f:205-217), printing '>>> Full Hankel transform "
                f"forced <<<'. Add 'P' for plane geometry (OASSP writes it "
                f"for Source(source_type='line')), or drop c_high.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )

    # INTFC counts deck layers from 1 (the upper halfspace), but the suffix_fn
    # _emit_bottom_layers calls is indexed from its own first bottom record.
    # Bottom records begin at deck layer ``1 + n_water_layers + 1``, so that
    # record is suffix index 1 — hence the offset below. Keying the override
    # off INTFC directly lands on the wrong record, and the failure is SILENT:
    # the named interface then carries a non-negative RG, INENVI leaves
    # CLEN = 0 (oaseun31.f:102), and unoassp30.f:606-615 calls PV with a zero
    # correlation length, from a run that exits 0. The deck write below
    # computes the same geometry and is the one that announces a decimated SSP.
    geom = _oasp_layer_geometry(env, warn=False)
    first_bottom_layer = 1 + geom['n_water_layers'] + 1
    suffix_index = int(interface) - (first_bottom_layer - 1)
    if not 1 <= suffix_index <= geom['n_sed_layers'] + 1:
        raise ConfigurationError(
            f"write_oassp_input: interface={interface} is not a bottom "
            f"interface of this deck. It has {geom['n_water_layers']} water "
            f"layer(s), so the scattering interfaces are deck layers "
            f"{first_bottom_layer}.."
            f"{first_bottom_layer + geom['n_sed_layers']}.",
            remediation=("The roughness spectrum can only be attached to a "
                         "bottom layer record; a water interface has no RG "
                         "column INENVI would re-read as CL and M."),
            code='interface.not_bottom', parameter='interface')

    env_rgs = bottom_interface_roughness(env)
    if rms_roughness is None:
        rg = env_rgs[min(suffix_index - 1, len(env_rgs) - 1)]
    else:
        rg = abs(float(rms_roughness))
    if abs(rg) <= 1e-5:
        raise ConfigurationError(
            f"write_oassp_input: interface {interface} has rms roughness "
            f"{rg:g} m, so there is nothing to scatter from. OASSP takes "
            f"pow = |ROUGH(INTFCE)| straight from this deck "
            f"(unoassp30.f:601, :613) and the scattered field would be "
            f"identically zero; the mean-field run is worse off still, since "
            f"SCTRHS skips every interface with ROUGH2 < 1e-10 "
            f"(oaseun31.f:2310, :379) and would write an empty .rhs.",
            remediation=("Set the roughness on the environment "
                         "(BoundaryProperties(roughness=…) or the sediment "
                         "layer), or pass rms_roughness=."),
            code='interface.smooth', parameter='interface')

    _write_oasp_family_deck(
        filepath, env, source, receiver, options,
        writer='write_oassp_input',
        title="OASSP Simulation via UACPY",
        fc=(oasp_centre_frequency(source.frequencies)
            if fc is None else float(fc)),
        integration_offset=integration_offset,
        dip_angle_deg=None,
        n_wavenumbers=n_wavenumbers,
        block_vii_token4=int(realization),
        n_time=int(n_time_samples), freq_min=float(freq_min),
        freq_max=float(freq_max), dt=float(time_step),
        range_step=range_step,
        c_low=c_low, c_high=c_high,
        integration_window=integration_window,
        roughness_tail=_make_roughness_tail(
            env,
            {suffix_index: (rg, float(correlation_length),
                            float(spectral_exponent))},
        ), warn=warn
    )


REFL_TYPE_TO_OPTION = {
    'P-P': 'N',          # default — P-wave to P-wave reflection
    'P-SV': 'S',         # P-wave to vertical shear
    'P-Slow': 'B',       # P-wave to Biot slow wave
    'transmission': 't',  # P-P transmission instead of reflection
    # P-wave to vertical-shear transmission: 'S' sets IPARM = 2 and 't'
    # TRANSMIT (unoasr21.f:357-363, :373-377), so oasjun21.f:80-84 writes
    # trcoef(2).
    'P-SV transmission': 'S t',
}

#: The OASR option letters that raise ``NOUT`` — ``N`` sets ``IOUT(1)``,
#: ``S`` ``IOUT(2)``, ``B`` ``IOUT(3)`` (unoasr21.f:350-372). ``'t'`` is not
#: among them: it flips ``transmit`` and leaves ``NOUT`` alone (:374-376), which
#: is why ``'N t'`` is a legal pair.
_OASR_FIELD_PARAMETER_OPTIONS = frozenset('NSB')


def check_oasr_reflection_type(reflection_type, *, refused=()) -> None:
    """Refuse a ``reflection_type`` that names no entry of
    :data:`REFL_TYPE_TO_OPTION`, listing the entries the caller takes: every
    one but those in ``refused``, which the caller refuses with its own
    reason."""
    if reflection_type not in REFL_TYPE_TO_OPTION:
        taken = [name for name in REFL_TYPE_TO_OPTION if name not in refused]
        raise ConfigurationError(
            f"OASR: reflection_type must be one of {taken}, "
            f"got {reflection_type!r}.",
            code='choice.unknown', parameter='reflection_type')


def check_oasr_angle_type(angle_type) -> None:
    """Refuse an OASR ``angle_type`` other than ``'grazing'`` /
    ``'incidence'``, the two axes :func:`_oasr_angle_axis` writes Block V
    from."""
    if angle_type not in ('grazing', 'incidence'):
        raise ConfigurationError(
            f"OASR: angle_type must be 'grazing' or 'incidence', got "
            f"{angle_type!r}.",
            code='choice.unknown', parameter='angle_type')


def _oasr_angle_axis(angles_deg, angle_type, angle_min_deg, angle_max_deg,
                     n_angles) -> Tuple[float, float, int]:
    """Block V's ``ANGLE1 ANGLE2 NANG`` in grazing degrees: from
    ``angles_deg`` when given, else from the bounds and count; an
    ``'incidence'`` axis is converted by ``grazing = 90 - incidence``.

    OASR evaluates ``ANGLE1 + (i-1)*DLANGLE`` (unoasr21.f:173-177) and the
    deck carries only ``(ANGLE1, ANGLE2, NANG)``, so a non-uniform
    ``angles_deg`` cannot be honoured — it would return a different angle
    grid than asked for — and is refused, the same rule as OASP's uniform
    range axis; so is an ``angle_type`` other than ``'grazing'`` /
    ``'incidence'``."""
    check_oasr_angle_type(angle_type)
    if angles_deg is not None:
        angles_arr = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        if angles_arr.size > 1:
            steps = np.diff(angles_arr)
            if not steps_are_uniform(steps, steps[0]):
                raise ConfigurationError(
                    f"OASR evaluates a uniform angle axis "
                    f"(angle_min_deg + i*d_angle) but ``angles_deg`` is not "
                    f"uniformly spaced (steps {steps.min():.4g}-{steps.max():.4g} deg).",
                    remediation=(
                        "Pass uniformly spaced angles (np.linspace), or run "
                        "on a uniform grid and interpolate the "
                        "ReflectionCoefficient afterwards."),
                    code='angles.not_uniform', parameter='angles_deg')
        if angle_type == 'incidence':
            angles_arr = 90.0 - angles_arr
        return (float(angles_arr.min()), float(angles_arr.max()),
                int(len(angles_arr)))
    if angle_type == 'incidence':
        # Convert scalar bounds as well so the user-facing axis is honored.
        angle_min_deg, angle_max_deg = 90.0 - angle_max_deg, 90.0 - angle_min_deg
    return angle_min_deg, angle_max_deg, n_angles


def check_oasr_deck_inputs(options: str, env: Environment, *,
                           n_frequencies: int, angles_deg=None,
                           angle_type: str = OASR_ANGLE_TYPE,
                           interface_roughness=None) -> None:
    """Raise what :func:`write_oasr_input` raises on its option line, its
    angle axis and its layer records, without writing: the option letters
    (:func:`_check_options`), a line without ``'T'`` (OASR writes its
    reflection-coefficient tables, units 22/23, only under that letter,
    unoasr21.f:201-205, :415-418) or with more than one field parameter
    (OASR STOPs with '*** ONLY ONE FIELD PARAMETER ALLOWED***',
    unoasr21.f:429), the frequency-contour letter ``'C'``
    (:func:`_check_frequency_contours`), the angle axis
    (:func:`_oasr_angle_axis`) and the per-interface roughness records
    (:func:`_make_roughness_tail`, the layer records written to a
    discarded buffer). The writer calls it before writing, and the OASR
    model in stage 3 on the inputs it hands the writer, so
    ``run_settings()`` and ``validate_inputs()`` refuse what ``run()``
    refuses."""
    _check_options('write_oasr_input', options)
    if 'T' not in oases_option_letters(options):
        raise ConfigurationError(
            f"write_oasr_input: options={options!r} has no 'T', and OASR "
            f"writes its reflection-coefficient tables (units 22/23, .rco "
            f"and .trc) only under that letter (unoasr21.f:201-205, "
            f":415-418); the run would leave nothing to read back.",
            remediation="Add 'T' to options=.",
            code='options.no_table_letter', parameter='options')
    field_params = sorted(
        oases_option_letters(options) & _OASR_FIELD_PARAMETER_OPTIONS)
    if len(field_params) > 1:
        raise ConfigurationError(
            f"write_oasr_input: options={options!r} names {field_params} — "
            f"{len(field_params)} field parameters. OASR computes one "
            f"coefficient per run and STOPs with '*** ONLY ONE FIELD "
            f"PARAMETER ALLOWED***' (unoasr21.f:429), a character STOP that "
            f"exits 0 with no .rco written.",
            remediation="Keep one of 'N' (P-P), 'S' (P-SV) or 'B' (P-Slow) "
                        "and run a second deck for the other, or pass "
                        "reflection_type= and let the writer choose the "
                        "letter.",
            code='options.several_field_parameters', parameter='options')
    _check_frequency_contours('write_oasr_input', options, 'C', n_frequencies)
    _oasr_angle_axis(angles_deg, angle_type, *OASR_DEFAULT_ANGLES_DEG)
    roughness_tail = _make_roughness_tail(env, interface_roughness)
    roughness_tail(0)
    _emit_bottom_layers(StringIO(), env, env.depth, suffix_fn=roughness_tail,
                        iface_start=1, warn=False)


def write_oasr_input(
    filepath: Union[str, Path],
    env: Environment,
    source: Source,
    receiver: Optional[Receiver],
    options: Optional[str] = None,
    *,
    interface_roughness: Optional[list] = None,
    angles_deg: Optional[np.ndarray] = None,
    angle_type: Optional[str] = None,
    reflection_type: Optional[str] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    n_frequencies: Optional[int] = None,
    plot_frequency_step: Optional[int] = None,
    angle_min_deg: Optional[float] = None,
    angle_max_deg: Optional[float] = None,
    n_angles: Optional[int] = None,
    plot_angle_step: Optional[int] = None,
) -> None:
    """
    Write OASR (OASES Reflection coefficient) input file

    OASR computes reflection/transmission coefficients as a function of
    frequency and grazing angle (or horizontal slowness). These coefficients
    can be used as input for other OASES modules or for analysis of
    seismo-acoustic interface properties.

    Parameters
    ----------
    filepath : str or Path
        Output file path (typically .dat extension)
    env : Environment
        Ocean environment, range-independent (a range-dependent one is
        refused, :func:`_refuse_range_dependent`)
    source : Source
        Source specification (frequency used for computation)
    receiver : Receiver or None
        Not read: the OASR deck has no receiver block (a plane-wave
        reflection coefficient has no receiver geometry), so ``None`` is
        taken.
    options : str, optional
        OASR option string. If None, uses default 'N T'
        Common options:
        - N: Default P-P reflection coefficient
        - T: Generate table of reflection coefficients (.rco/.trc files)
        - L: Loss in dB in addition to linear magnitude
        - P: Phase angle in addition to magnitude
        - S: P-SV reflection coefficient (replaces P-P)
        - C: Loss contours in frequency and angle
        - Z: Plot velocity profiles
        - p: Use slowness sampling instead of angle
        - t: Transmission coefficients instead of reflection
    interface_roughness : list, optional
        Per-interface RMS roughness in metres, one entry per layer record,
        ordered top → bottom. Entry 0 is the layer-1 (water half-space)
        record, whose RG INENVI discards (``oaseun31.f:377``); entry 1 is the
        reflecting water/seabed interface. A float is an RMS roughness; an
        ``(RG, CL)`` or ``(RG, CL, M)`` tuple or ``{'RG', 'CL', 'M'}`` dict
        gives the interface a finite correlation length CL and is the only
        route to OASES' negative-RG form; a ``{index: entry}`` mapping
        overrides only the interfaces it names. OASR's roughness spectrum is
        OASES' Gaussian, which reads CL alone (``oaseun31.f:3689-3692``):
        OASR never sets the Goff-Jordan switch (``goff = .false.``,
        ``unoasr21.f:69``; its GETOPT has no ``'g'``), so M is written — the
        record must carry one, ``oasr.tex:213-215`` — and not read; an entry
        without M writes 2.5, OASES' own Goff-Jordan exponent
        (:func:`_make_roughness_tail`). Unset entries
        fall back to the environment's own roughness.
    angles_deg : ndarray, optional
        Angles (degrees), which must be uniformly spaced — OASR's deck holds
        only ``(ANGLE1, ANGLE2, NANG)`` and generates the grid itself
        (unoasr21.f:173-177). If provided, overrides
        angle_min_deg/angle_max_deg/n_angles. Interpreted per
        ``angle_type`` (see below).
    angle_type : str, optional
        'grazing' (default) or 'incidence'. OASES expects grazing angles;
        when ``angle_type='incidence'``, angles are converted via
        ``grazing = 90 - incidence`` before being written.
    reflection_type : {'P-P', 'P-SV', 'P-Slow', 'transmission', 'P-SV transmission'}, optional
        The coefficient to compute, written as its option letter(s)
        (:data:`REFL_TYPE_TO_OPTION`) when ``options`` is ``None``; a given
        ``options`` string decides instead.
    angle_min_deg : float, optional
        Minimum grazing angle in degrees (``None``: 0)
    angle_max_deg : float, optional
        Maximum grazing angle in degrees (``None``: 90)
    n_angles : int, optional
        Number of angles (``None``: 181). The three defaults are
        :data:`OASR_DEFAULT_ANGLES_DEG`, the manual's worked deck
        (oasr.tex:373).
    freq_min : float
        Minimum frequency in Hz (default: source.frequencies)
    freq_max : float
        Maximum frequency in Hz (default: source.frequencies)
    n_frequencies : int, optional
        Number of frequencies of the ``freq_min`` .. ``freq_max`` sweep
        (``None``: 1); read only with ``freq_min`` — without it the sweep
        is ``source.frequencies``', and a given ``n_frequencies`` or
        ``freq_max`` is said to be unused (``FallbackWarning``)
    plot_frequency_step : int
        Block IV ``IOUTF`` (the manual's NFOU), the output/plot
        increment along frequency; 0 skips the vs-frequency plot
        (default: ``max(1, n_frequencies // 10)``).
    plot_angle_step : int
        Block V ``IOUTA`` (NAOU), the same along angle; 0 skips the
        vs-angle plot (default: ``max(1, n_angles // 10)``).

    Notes
    -----
    OASR input file has 9 blocks (some conditional on options):
    I.   Title
    II.  Options
    III. Environment (layers)
    IV.  Frequency sampling
    V.   Angle/Slowness sampling
    VI.  Angle/Slowness axes (for plots, if output requested)
    VII. Loss/Frequency axes (for plots)
    VIII. Loss contour plots (option C)
    IX.  SVP axes (option Z)

    OASR outputs:
    - .rco: Reflection coefficient vs slowness
    - .trc: Reflection coefficient vs angle
    - .plp, .plt: Plot files
    - .cdr, .bdr: Contour plot files

    Examples
    --------
    >>> import tempfile, os
    >>> env = Environment(bathymetry=100, ssp=1500)
    >>> env.bottom.sound_speed = 1600
    >>> env.bottom.shear_speed = 400
    >>> source = Source(depths=50, frequencies=100)
    >>> receiver = Receiver(depths=[50], ranges=[1000])
    >>> with tempfile.TemporaryDirectory() as d:
    ...     write_oasr_input(os.path.join(d, 'test.dat'), env, source,
    ...                      receiver, angle_min_deg=0, angle_max_deg=90, n_angles=91)
    """
    _refuse_range_dependent('write_oasr_input', env)
    angle_type = OASR_ANGLE_TYPE if angle_type is None else angle_type
    reflection_type = OASR_REFLECTION_TYPE if reflection_type is None else reflection_type
    filepath = Path(filepath)

    # Extract parameters
    freq = float(source.frequencies[0])
    depth = env.depth

    # Block IX's speed axis brackets the half-space c_p; the layer rows
    # themselves come from _emit_bottom_layers.
    c_p = _extract_bottom_props(env.bottom.halfspace_at(range=0.0))['c_p']

    # Sound speed profile - for OASR we only need a single representative
    # water sound speed: OASR is a *local* interface reflection solver, the
    # source is placed 1 mm above the top of layer 2 (unoasr21.f:89), and
    # layer 1 is treated as the upper halfspace carrying the incident wave.
    # A full stratified water column has no meaning here — OASR only sees the
    # (homogeneous) medium immediately above the reflecting interface.
    # Sound speed right above the seabed interface.
    c_water = float(env.ssp.extend_to(depth).to_pairs()[-1, 1])

    # Multi-frequency support — OASR sweep parameters. An explicit
    # freq_min/freq_max/n_frequencies (``OASR.run`` passes its resolved
    # ``engine.frequency_sweep`` on every run) takes precedence over
    # ``source.frequencies``; otherwise the source's own frequency vector
    # drives the sweep.
    if freq_min is not None:
        freq_min = float(freq_min)
        freq_max = float(freq_min if freq_max is None else freq_max)
        n_frequencies = 1 if n_frequencies is None else int(n_frequencies)
    else:
        unused = [f"{name}={value!r}" for name, value in
                  (('freq_max', freq_max), ('n_frequencies', n_frequencies))
                  if value is not None]
        if unused:
            warnings.warn(
                f"write_oasr_input({', '.join(unused)}) is not used: without "
                f"freq_min the sweep is source.frequencies'.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        freq_min, freq_max, n_frequencies = oases_frequency_sweep(
            source.frequencies, 'write_oasr_input',
            log_spaced='C' in oases_option_letters(options or ''))
    freq_out_inc = (max(1, n_frequencies // 10)
                    if plot_frequency_step is None
                    else plot_frequency_step)

    # Options string. The wrapper translates ``reflection_type`` to the
    # corresponding OASR letter; the ASCII ``T`` table is always added so
    # the Python reader has something to parse.
    check_oasr_reflection_type(reflection_type)
    if options is None:
        opt_letter = REFL_TYPE_TO_OPTION[reflection_type]
        options = f"{opt_letter} T"
    check_oasr_deck_inputs(options, env, n_frequencies=n_frequencies,
                           angles_deg=angles_deg, angle_type=angle_type,
                           interface_roughness=interface_roughness)
    first, last, count = OASR_DEFAULT_ANGLES_DEG
    angle_min_deg, angle_max_deg, n_angles = _oasr_angle_axis(
        angles_deg, angle_type,
        first if angle_min_deg is None else angle_min_deg,
        last if angle_max_deg is None else angle_max_deg,
        count if n_angles is None else n_angles)
    angle_out_inc = (max(1, n_angles // 10) if plot_angle_step is None
                     else plot_angle_step)

    _warn_oasr_ignores_volume_attenuation(env)

    # Interface roughness (RG / CL / M) per interface. Index 0 is OASR's
    # layer-1 record, whose RG is the dummy INENVI overwrites with ROUGH(2)
    # (oaseun31.f:377); 1.. are the bottom interfaces _emit_bottom_layers
    # writes, index 1 being the reflecting water/seabed interface. OASR has
    # no sea surface — layer 1 IS the water halfspace — so env.surface's
    # roughness has nothing to attach to here and the default is 0.
    _roughness_tail = _make_roughness_tail(env, interface_roughness)

    with open(filepath, 'w') as f:
        _write_oases_header(f, env, options, "OASR Simulation via UACPY")

        # Block III: Environment — NL then NL layer records, read by INENVI
        # from unoasr21.f:85.
        # OASR convention: layer 1 IS the upper halfspace in which the source
        # sits — ``SD=V(2,1)-1.0E-3``, 1 mm above layer 2's top
        # (unoasr21.f:89). Reflection is computed at the
        # interface between layer 1 and layer 2. We therefore emit the water
        # column as the upper halfspace — NOT a separate vacuum layer above a
        # water layer, which would place the source in the vacuum and make the
        # solver compute a vacuum/water reflection (empty .rco output).
        #
        # Reference: oasr.tex section "Output Files" (saffipr1.dat example) —
        # NL = 3 with `0 1500 0 0 0 1 0` as layer 1 (water), followed by
        # sediment + halfspace.
        n_sed_layers = _count_bottom_layers(env)
        n_layers = 1 + n_sed_layers + 1  # water-halfspace + sediment + bottom
        f.write(f"{n_layers}\n")

        # Layer 1: water as upper halfspace (D is dummy for layer 1, and so
        # is its RG — "RG(1) is dummy", oast.tex:344-345, because INENVI
        # replaces ROUGH(1) with ROUGH(2) at oaseun31.f:377).
        # AC=0 with CS=0 makes OASR overwrite V(1,4) with 1e-8
        # (unoasr21.f:95-97), which defeats the `V(I,4).LE.0` test in PINIT2
        # (oaseun31.f:1516-1521) and so suppresses the empirical
        # Skretting-Leroy substitution — a lossless upper halfspace, which is
        # what a plane-wave reflection coefficient wants.
        f.write(f"0.00 {c_water:.6f} 0 0.0 0 {env.water_density:.6f}"
                f"{_roughness_tail(0)}\n")

        # Sediment stack + bottom halfspace via the shared helper, with
        # OASR's per-interface roughness suffix; iface_start=1 because
        # interface 0 was the water/sediment-top line above.
        _emit_bottom_layers(
            f, env, depth,
            suffix_fn=_roughness_tail,
            iface_start=1,
        )

        # Block IV: FREQ1 FREQ2 NFREQ IOUTF (unoasr21.f:116). IOUTF is the
        # manual's NFOU, the output/plot increment along frequency.
        f.write(f"{freq_min:.9f} {freq_max:.9f} {n_frequencies} {freq_out_inc}\n")

        # Block V: ANGLE1 ANGLE2 NANG IOUTA (unoasr21.f:128). OASR builds the
        # grid itself as ANGLE1 + (i-1)*DLANGLE (:173-177, evaluated at :284),
        # which is why ``angles_deg`` must be uniformly spaced. IOUTA is NAOU.
        f.write(f"{angle_min_deg:.6f} {angle_max_deg:.6f} {int(n_angles)} "
                f"{angle_out_inc}\n")

        # Blocks VI and VII are plot axes, and their gates are crossed over:
        # the angle axes here ride on NIPLOT, which is non-zero iff IOUTF > 0
        # (unoasr21.f:160-161), and the frequency axes below ride on NAPLOT,
        # non-zero iff IOUTA > 0 (:167-168). Both counts are formed by integer
        # division and cannot be zero once their increment is positive, so
        # testing the increment is the same test.

        # Block VI: ALEF ARIG ALEN AINC / RALO RAUP RALN RAIN
        # (unoasr21.f:162-163) — the angle axis over a 12 cm plot, then the
        # reflection-coefficient magnitude over its full 0-1 range.
        if freq_out_inc > 0:
            f.write(f"{angle_min_deg:.6f} {angle_max_deg:.6f} 12 {max(10, (angle_max_deg-angle_min_deg)/10):.1f}\n")
            f.write("0 1 12 0.2\n")

        # Block VII: FLEF FRIG FLEN FINC / RFLO RFUP RFLN RFIN
        # (unoasr21.f:169-170) — the frequency axis, then a 0-30 dB
        # reflection-loss axis. f_range floors the tick spacing at a tenth of
        # FREQ1 so a single-frequency deck does not ask for a zero increment.
        if angle_out_inc > 0:
            f_range = max(freq_max - freq_min, freq_min * 0.1)
            f.write(f"{freq_min:.9f} {freq_max:.9f} 12 {f_range/10:.9f}\n")
            f.write("0 30 12 5\n")

        # Block VIII: Loss contours in angle and frequency — three rows read
        # under CONTUR (unoasr21.f:178-181). OASR's GETOPT (:386-388) sets
        # CONTUR from uppercase 'C' only — it defines no lowercase 'c', so
        # matching one would emit a block OASR never reads and shift the 'Z'
        # block below onto it.
        if 'C' in oases_option_letters(options):
            # ALEF ARIG ALEN AINC / FRLO FRUP OCLN NTKM / ZMIN ZMAX ZINC.
            # The contour plot's frequency axis is logarithmic — OASR steps
            # it in LOG(FREQ) (unoasr21.f:123-125) — so OCLN is the length of
            # ONE octave in cm and NTKM the tickmarks per octave
            # (oasr.tex:101-102), not a whole-axis length.
            f.write(f"{angle_min_deg:.6f} {angle_max_deg:.6f} 12 "
                    f"{(angle_max_deg-angle_min_deg)/10:.1f}\n")
            octave_range = np.log2(freq_max / freq_min) if freq_max > freq_min else 1.0
            f.write(f"{freq_min:.9f} {freq_max:.9f} {octave_range*2:.9f} 5\n")
            f.write("0 20 2\n")  # Contour levels 0-20 dB in 2 dB increments

        # Block IX: velocity-profile plot axes — two rows read under IPROF
        # (unoasr21.f:214-216), which GETOPT sets from uppercase 'Z' only
        # (:392-394).
        if 'Z' in oases_option_letters(options):
            # VLEF VRIG VLEN VINC / DVUP DVLO DVLN DVIN: a speed axis spanning
            # the water and sediment speeds with 5% headroom, then the water
            # column over a 12 cm axis.
            c_min = min(c_water, c_p) * 0.95
            c_max = max(c_water, c_p) * 1.05
            f.write(f"{c_min:.1f} {c_max:.1f} 12 100\n")
            f.write(f"0 {depth:.1f} 12 {depth/10:.1f}\n")


#: Letters that set ``REVERB`` on the way in — ``C`` (:626), ``D`` (:635),
#: ``R`` (:616), ``a`` (:646), ``r`` (:607). Their presence is what makes
#: Block VIII a required record.
_OASS_REVERB_OPTIONS = frozenset('CDRar')

#: Integrand/spectrum plot letters. ``unoass21.f`` computes them in the
#: ``IF (.not.REVERB)`` branch only (``:342-344``), so pairing one with a
#: reverberation letter silently produces no plot.
_OASS_KERNEL_OPTIONS = frozenset('ISc')

#: The scattered-field *products*, one per run. ``oassun26.f:683-688`` versus
#: ``:899-904``: asking for the covariance alongside a reverberation curve
#: returns a silently ZERO covariance.
_OASS_PRODUCT_OPTIONS = frozenset('arCD')


def oass_bottom_interfaces(env: Environment):
    """``(deck index of the first bottom interface, RMS roughness per bottom
    interface)``, in the order the deck emits them.

    Mirrors the layer block :func:`write_oass_input` writes — one record for
    an isovelocity water column, one per SSP row otherwise, on top of the
    upper half-space — because ``INTFC`` indexes *deck layers*, and uacpy has
    to name one without making the caller count records. Kept in this module
    so a change to the layer emission sits next to the numbering it implies.

    This is the **OASS/OAST** index space. The OASP/OASSP decks never
    collapse an isovelocity column (:func:`_oasp_layer_geometry` counts one
    water layer per SSP row), so for the same isovelocity environment the
    seafloor is deck layer 3 here but layer ``2 + n_ssp_rows`` in an OASSP
    deck — each helper is verified against its own written deck, and the
    two must not be mixed.
    """
    ssp_data = env.ssp.extend_to(float(env.depth)).to_pairs()
    # The writer emits the SSP-decimation warning where it matters, so this
    # count-only call asks that one warning for silence. A
    # ``warnings.catch_warnings()`` window here would mute every warning
    # process-wide for its duration, other threads' included.
    ssp_subset = _check_ssp_layer_count(
        ssp_data, 2 + _count_bottom_layers(env), warn=False)
    c_values = ssp_subset[:, 1]
    n_water = (1 if np.allclose(c_values, c_values[0], rtol=ISOVELOCITY_RTOL)
               else len(ssp_subset))
    return 2 + n_water, bottom_interface_roughness(env)


def oassp_bottom_interfaces(env: Environment):
    """``(deck index of the first bottom interface, RMS roughness per bottom
    interface)``, in the order the deck emits them — in the **OASP/OASSP**
    index space (:func:`_oasp_layer_geometry`: one water layer per SSP row),
    the index a mean field's ``.rhs`` names and :func:`write_oassp_input`
    keys its roughness record on. :func:`oass_bottom_interfaces` is the
    OAST/OASS one; the two must not be mixed."""
    geom = _oasp_layer_geometry(env, warn=False)
    return 1 + geom['n_water_layers'] + 1, bottom_interface_roughness(env)


def _check_oass_range_count(nr: int) -> None:
    """Refuse a Block VIII range count below two: OASS forms
    ``RSTEP=(RMAX-RMIN)/(LF-1)`` with ``LF=NR`` (``unoass21.f:269``). Called
    by :func:`write_oass_input` and, before the mean field is run, by
    :meth:`uacpy.models.oases.OASS._validate_engine`."""
    if nr < 2:
        raise ConfigurationError(
            f"write_oass_input: n_ranges must be >= 2 — OASS forms "
            f"RSTEP=(RMAX-RMIN)/(LF-1) with LF=NR (unoass21.f:269), so "
            f"NR=1 divides by zero; got {nr}.",
            code='receiver.too_few_ranges', parameter='receiver')


def refuse_non_equispaced_oass_ranges(who: str, ranges) -> None:
    """Refuse receiver ranges that are not one equispaced axis: OASS's
    Block VIII is ``RMIN RMAX NR``, rebuilt as ``R0 + (i-1)*RSTEP``
    (unoass21.f:262-271), so OASS evaluates exactly that axis and no other
    range. Called by :func:`write_oass_input` when it takes the axis from
    the receiver and, before the mean field is run, by
    :meth:`uacpy.models.oases.OASS._validate_engine`."""
    r = np.atleast_1d(np.asarray(ranges, dtype=float))
    if r.size <= 2:
        return
    steps = np.diff(r)
    if not steps_are_uniform(steps, steps[0]):
        raise ConfigurationError(
            f"{who}: OASS evaluates the equispaced range axis its deck "
            f"names (Block VIII RMIN RMAX NR, rebuilt as R0+(i-1)*RSTEP at "
            f"unoass21.f:262-271), but receiver.ranges is not uniformly "
            f"spaced (steps {steps.min():.4g}-{steps.max():.4g} m).",
            remediation=(
                "Pass uniformly spaced ranges (np.linspace), or run on a "
                "uniform grid and interpolate the Field afterwards."),
            code='receiver.ranges_not_uniform', parameter='receiver')


class _OassDeckLayout(NamedTuple):
    """What :func:`_oass_deck_layout` resolves for an OASS deck."""
    chars: set
    needs_range_block: bool
    r_min: Optional[float]
    r_max: Optional[float]
    nr: Optional[int]
    ssp_subset: np.ndarray
    roughness_tail: Callable[[int], str]
    surface_suffix: Optional[str]


def _oass_deck_layout(env: Environment, receiver: Receiver, options: str, *,
                      interface: int, correlation_length: float,
                      spectral_exponent: float,
                      rms_roughness: Optional[float], phase_speed: float,
                      range_min: Optional[float], range_max: Optional[float],
                      n_ranges: Optional[int],
                      warn: bool = True) -> _OassDeckLayout:
    """The option letters, Block VIII's range axis, the water rows and the
    roughness records of an OASS deck (:func:`write_oass_input`), with every
    refusal the writer makes before writing a line. ``warn=False`` thins an
    over-long SSP without the decimation warning
    (:func:`_check_ssp_layer_count`)."""
    chars = oases_option_letters(options)
    # 'k' is a real GETOPT letter (:664), so it is in _OASS_OPTIONS and would
    # pass the unknown-letter test; it is refused for its own reason.
    if 'k' in chars:
        raise ConfigurationError(
            "write_oass_input: option 'k' (PLPOWER) is passed into GETOPT "
            "but never initialised there (unoass21.f:577-590), leaving an "
            "uninitialised LOGICAL in the main program (:35).",
            remediation="Drop 'k'; the roughness power spectrum is not "
                        "readable through uacpy.",
            code='options.uninitialised_letter', parameter='options')
    _check_options('write_oass_input', options)
    # oass.tex:141, :151, :160 each state that I, S and c "cannot be applied
    # together with the reverb options C,D,R,a,r", and :146 that R "cancels
    # options I, S, c". The mechanism is unoass21.f:342-344 gating CALSIN on
    # IF (.not.REVERB): with any reverb letter present the kernel is never
    # computed, so the requested plot simply never appears.
    kernels = sorted(chars & _OASS_KERNEL_OPTIONS)
    reverb = sorted(chars & _OASS_REVERB_OPTIONS)
    if kernels and reverb:
        raise ConfigurationError(
            f"write_oass_input: options {kernels} (Hankel/angular/depth "
            f"integrand plots) cannot be combined with {reverb} — CALSIN is "
            f"gated on IF (.not.REVERB) (unoass21.f:342-344), so with a "
            f"reverberation letter present the kernel is never computed and "
            f"the plot never appears.",
            remediation=("Run the kernel plots and the reverberation product "
                         "as separate runs (oass.tex:141, :146, :151, :160)."),
            code='options.kernel_with_reverberation', parameter='options')

    products = sorted(chars & _OASS_PRODUCT_OPTIONS)
    if len(products) > 1:
        raise ConfigurationError(
            f"write_oass_input: options {products} request more than one "
            f"scattered-field product. OASS computes one per run — asking "
            f"for the covariance ('a') alongside a reverberation curve "
            f"returns a SILENTLY ZERO covariance (oassun26.f:683-688 vs "
            f":899-904).",
            remediation="Run once per product.",
            code='options.several_products', parameter='options')

    if int(interface) < 2:
        raise ConfigurationError(
            f"write_oass_input: interface must be >= 2 (INTFC indexes the "
            f"scattering interface, unoass21.f:151); got {interface}.",
            code='interface.out_of_range', parameter='interface')
    refuse_unintegrable_spectral_exponent('write_oass_input',
                                          spectral_exponent)
    refuse_unusable_correlation_length('write_oass_input',
                                       correlation_length)

    ssp_data = env.ssp.extend_to(float(env.depth)).to_pairs()

    # Block VIII is read whenever any REVERB letter is present — including
    # 'a', whose GETOPT branch sets REVERB on the way in (unoass21.f:646-653)
    # even though oass.tex:254-257 says the range offset "does not apply to
    # option a". Omitting it for a covariance run makes the binary consume
    # the *next* record as RMIN RMAX NR and shifts the whole deck.
    needs_range_block = bool(chars & _OASS_REVERB_OPTIONS)
    r_min = r_max = nr = None
    if not needs_range_block and float(phase_speed) <= 0.0:
        raise ConfigurationError(
            f"write_oass_input: phase_speed must be positive on a deck with "
            f"no reverberation letter. unoass21.f:342-344 takes the "
            f"`IF (.not.REVERB)` branch and forms ETA=DSQ/CPHASE, so "
            f"CPH={float(phase_speed):g} divides by zero — gfortran does not "
            f"trap it, and CALSIN then runs on Inf.",
            remediation=("Set phase_speed to the trace speed the kernel is "
                         "wanted at (oass.tex:194-197), or request a "
                         "reverberation product instead."),
            code='phase_speed.not_positive', parameter='phase_speed')
    if needs_range_block:
        r = np.atleast_1d(np.asarray(receiver.ranges, dtype=float))
        if range_min is None and range_max is None and n_ranges is None:
            refuse_non_equispaced_oass_ranges('write_oass_input', r)
        r_min = float(r.min()) if range_min is None else float(range_min)
        r_max = float(r.max()) if range_max is None else float(range_max)
        nr = int(len(r)) if n_ranges is None else int(n_ranges)
        _check_oass_range_count(nr)

    # The environment block, resolved here because the roughness override has
    # to be keyed against it.
    n_sed_layers = _count_bottom_layers(env)
    ssp_subset = _check_ssp_layer_count(ssp_data, 2 + n_sed_layers,
                                        warn=warn)
    c_values = ssp_subset[:, 1]
    isovelocity = bool(np.allclose(c_values, c_values[0],
                                   rtol=ISOVELOCITY_RTOL))
    n_water_layers = 1 if isovelocity else len(ssp_subset)

    # INTFC counts deck layers from 1 (upper halfspace), but the suffix_fn
    # _emit_bottom_layers calls is indexed from its own first bottom record.
    # Bottom records begin at deck layer ``1 + n_water_layers + 1``, so that
    # record is suffix index 1 — hence the offset below. Keying the override
    # off INTFC directly lands on the wrong record, and the failure is
    # SILENT: the interface then carries a positive RG, which OASES reads as
    # an infinite correlation length (oassp.tex:344-348), making P(k) a delta
    # at k=0 — no back-scatter at all, from a run that exits 0.
    first_bottom_layer = 1 + n_water_layers + 1
    # Deck layer 2 is the first water record, whose RG is the SEA SURFACE:
    # ROUGH(M) is the roughness of the interface at the top of layer M
    # (oaseun31.f:381-383) and ROUGH(1)=ROUGH(2) at :377. OASS scatters from
    # it as readily as from the seabed — an ice keel or a wind-roughened
    # surface is the usual case — so it is a legal INTFC, not an error.
    surface_is_target = int(interface) == 2
    suffix_index = int(interface) - (first_bottom_layer - 1)
    if not surface_is_target and not 1 <= suffix_index <= n_sed_layers + 1:
        raise ConfigurationError(
            f"write_oass_input: interface={interface} names no interface this "
            f"deck carries. It has {n_water_layers} water layer(s), so the "
            f"scattering interfaces are deck layer 2 (the sea surface) and "
            f"{first_bottom_layer}..{first_bottom_layer + n_sed_layers} "
            f"(the seabed and any sediment interfaces).",
            remediation=("Interior water records carry no RG column INENVI "
                         "would re-read as CL and M; only the first water "
                         "record and the bottom records do."),
            code='interface.not_in_deck', parameter='interface')

    _roughness_tail = _make_roughness_tail(
        env,
        # The scattering interface must carry the nine-token form so INENVI
        # re-reads CL and M (oaseun31.f:72-75, :91-93). When the target is the
        # sea surface the tail goes on the water record instead, so the bottom
        # records keep their plain RMS.
        {} if surface_is_target else
        {suffix_index: (
            bottom_interface_roughness(env)[min(
                suffix_index - 1,
                len(bottom_interface_roughness(env)) - 1)]
            if rms_roughness is None else float(rms_roughness),
            float(correlation_length),
            float(spectral_exponent),
        )},
    )

    # A surface target gets the same nine-token tail the bottom override
    # would have produced, routed to the water record instead. Built through
    # _make_roughness_tail so the |RG| representability guard applies equally.
    surface_suffix = None
    if surface_is_target:
        surface_rg = (_surface_roughness(env) if rms_roughness is None
                      else float(rms_roughness))
        surface_suffix = _make_roughness_tail(
            env, {0: (surface_rg, float(correlation_length),
                      float(spectral_exponent))})(0)

    return _OassDeckLayout(chars, needs_range_block, r_min, r_max, nr,
                           ssp_subset, _roughness_tail, surface_suffix)


def check_oass_deck_inputs(options: str, env: Environment, receiver: Receiver,
                           *, interface: int, correlation_length: float,
                           spectral_exponent: float,
                           rms_roughness: Optional[float] = None,
                           phase_speed: float = 0.0,
                           range_min: Optional[float] = None,
                           range_max: Optional[float] = None,
                           n_ranges: Optional[int] = None,
                           receiver_types=None,
                           receiver_gains_dB=None) -> None:
    """Raise what :func:`write_oass_input` raises, without writing: the
    option letters, the interface, the roughness spectrum and Block VIII's
    range axis (:func:`_oass_deck_layout`), the layer records
    (:func:`_write_environment_block`, written to a discarded buffer) and
    the receiver array (:func:`_receiver_array_records`). The OASS model
    calls it in stage 3 on the inputs it hands the writer, so
    ``run_settings()`` and ``validate_inputs()`` refuse what ``run()``
    refuses, before the mean field runs."""
    layout = _oass_deck_layout(
        env, receiver, options, interface=interface,
        correlation_length=correlation_length,
        spectral_exponent=spectral_exponent, rms_roughness=rms_roughness,
        phase_speed=phase_speed, range_min=range_min, range_max=range_max,
        n_ranges=n_ranges, warn=False)
    _write_environment_block(
        StringIO(), env, layout.ssp_subset, water_ac=lambda zt, zb, c: 0.0,
        fold_isovelocity=True, surface_suffix=layout.surface_suffix,
        bottom_suffix_fn=layout.roughness_tail, warn=False)
    _receiver_array_records(receiver, receiver_types=receiver_types,
                            receiver_gains_dB=receiver_gains_dB,
                            writer='write_oass_input')


def write_oass_input(
    filepath: Union[str, Path],
    env: Environment,
    source: Source,
    receiver: Receiver,
    options: str,
    *,
    interface: int,
    correlation_length: float,
    spectral_exponent: float,
    rms_roughness: Optional[float] = None,
    phase_speed: float = 0.0,
    c_low: Optional[float] = None,
    c_high: Optional[float] = None,
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
    n_ranges: Optional[int] = None,
    receiver_gains_dB=None,
    receiver_types=None,
    n_wavenumbers: Optional[int] = None,
) -> None:
    """Write an OASS (OASES reverberation / scattered-field) input deck.

    OASS is the *consumer* half of a two-binary chain: it reads the mean
    field a producer run left in the ``.rhs`` file and integrates the
    scattered field over it. The deck below is only the consumer's; the
    producer deck is the caller's business (see :class:`~uacpy.OASS`).

    Record order follows the reads in ``unoass21.f``; block numbers are the
    manual's (``oass.tex:40-106``).

    Parameters
    ----------
    filepath, env, source, receiver
        As for the sibling writers.
    options : str
        OASS option letters. **Required and validated** — there is no safe
        default, because the letter chooses the product (see Notes). ``'C'``
        is refused: its Block IX ``DR NDR`` has no knob here and its contour
        goes to units 28/29, which no uacpy reader takes.
    interface : int
        ``INTFC``, the 1-based interface index the scattering is computed at
        (``unoass21.f:151``); must be >= 2.
    correlation_length, spectral_exponent
        ``CL`` and ``M`` of the roughness power spectrum. OASS *requires*
        them — ``oass.tex:182-183``: "the interface rms roughness,
        correlation and spectral exponent **must** be specified. These are
        not adopted from OASR or OAST." ``CL`` must be a positive finite
        length (:func:`refuse_unusable_correlation_length`).
    rms_roughness : float, optional
        ``|RG|`` at ``interface``. Defaults to the environment's own value
        for that interface.
    phase_speed : float
        ``CPH`` (m/s), a dummy unless one of ``I``/``S``/``c`` is requested.
    c_low, c_high : float, optional
        ``CMIN``/``CMAX``. ``c_low`` is physically significant, not a tuning
        knob — see Notes.
    range_min, range_max : float, optional
        Block VIII range bounds in **metres** (converted to km on the way
        out). Default to the receiver's own range span; with all three of
        ``range_min``, ``range_max``, ``n_ranges`` unset the axis is
        ``receiver.ranges``, which must then be equispaced
        (:func:`refuse_non_equispaced_oass_ranges`).
    n_ranges : int, optional
        ``NR``; must be >= 2.
    receiver_gains_dB, receiver_types
        Passed to :func:`_emit_receiver_array`. ``receiver_types`` selects
        the field parameter and may not be mixed.
    n_wavenumbers : int, optional
        The Block VII ``NW`` record (``None``: :data:`OASS_N_WAVENUMBERS`,
        2048, the manual's worked OASS deck ``2048 1 2048 # dummy``,
        oass.tex:425). Under REVERB the binary recomputes it from the
        ``.rhs`` file (``unoass21.f:197-215``), so it matters only on a
        plots-only deck.

    Notes
    -----
    **There is no field-parameter option letter in OASS.** ``GETOPT`` never
    assigns ``IOUT``/``NOUT``; it ends ``IF (NOUT.NE.0) RETURN / IOUT(1)=1 /
    NOUT=1`` (``unoass21.f:694-696``), and the parameter comes from the
    receiver ``ITYP`` column instead (``oasnun22.f:97-118``). So the ``'N'``
    prefix the OAST/OASP writers use is *not* an OASS option — the manual's
    own worked example ``oass.tex:305`` (``P N I S``) makes the binary print
    ``>>>> UNKNOWN OPTION: N <<<<``.

    **``R`` means "reverberant field", not "radial stress".** In
    OAST/OASP/OASSP it selects σ_rr; here it is the master reverberation
    switch (``unoass21.f:616``). A shared option-translation table across the
    OASES family silently turns one into the other.

    **``c_low`` moves the answer.** Measured on one ``.rhs``, option ``r``,
    only ``CMIN`` changed: lowering it below the mean field's is inert
    (1e-4 dB), raising it truncates the scattering integral by **30 dB**.
    ``REVINT``/``REVCOV`` bound their own buffer reads
    (``oassun26.f:744-748``, ``:958-962``), so it should default to the mean
    field's ``c_low`` rather than to a constant.
    """
    _refuse_range_dependent('write_oass_input', env)
    (chars, needs_range_block, r_min, r_max, nr, ssp_subset, _roughness_tail,
     surface_suffix) = _oass_deck_layout(
        env, receiver, options, interface=interface,
        correlation_length=correlation_length,
        spectral_exponent=spectral_exponent, rms_roughness=rms_roughness,
        phase_speed=phase_speed, range_min=range_min, range_max=range_max,
        n_ranges=n_ranges)
    if 'C' in chars:
        raise UnsupportedFeatureError(
            'write_oass_input',
            "option 'C' (horizontal-correlation contours): its Block IX "
            "record DR NDR (unoass21.f:264-265) has no knob here, and the "
            "contour goes to the CONDRW/CONDRB pair on units 28/29 "
            "(unoass21.f:277-278), which uacpy has no reader for",
            alternatives=["an OASS option line without 'C'"],
            alternatives_label='decks',
            code='options.contours', parameter='options')

    frequency = float(np.atleast_1d(source.frequencies)[0])

    cmin, cmax = oases_wavenumber_bounds(env)
    n_wavenumbers = (OASS_N_WAVENUMBERS if n_wavenumbers is None
                     else int(n_wavenumbers))
    if c_low is not None:
        cmin = float(c_low)
    if c_high is not None:
        cmax = float(c_high)

    with open(filepath, 'w') as f:
        _write_oases_header(f, env, options, "OASS Simulation via UACPY")

        # Block III: FREQ. ICNTIN is initialised to 0 (unoass21.f:596) and
        # GETOPT never sets it, so the two-token READ at :105 is unreachable
        # and a trailing COFF would be inert. One token.
        f.write(f"{frequency:.9f}\n")

        # Block IV, as the OAST writer emits it. The sea surface's roughness
        # rides on the FIRST water record: ROUGH(M) is the roughness of the
        # interface at the TOP of layer M (oaseun31.f:381-383), and
        # ROUGH(1)=ROUGH(2) at :377. It is not inert: under option 'p' OASS
        # keeps every interface's ROUGH2 (oassun26.f:685-688 zeroes the array
        # only if .not.rescat) and oaskun21.f:54-66 builds the perturbed
        # boundary operator from it.
        _write_environment_block(
            f, env, ssp_subset,
            water_ac=lambda zt, zb, c: _water_ac(env, frequency, zt, zb, c),
            fold_isovelocity=True, surface_suffix=surface_suffix,
            bottom_suffix_fn=_roughness_tail)

        # Block V: CPH INTFC (unoass21.f:151).
        f.write(f"{_exact_real(phase_speed)} {int(interface)}\n")

        # Block VI: the 3-D receiver array, which also picks the field
        # parameter.
        _emit_receiver_array(
            f, receiver,
            receiver_types=receiver_types,
            receiver_gains_dB=receiver_gains_dB,
            writer='write_oass_input',
        )

        # Block VII: CMIN CMAX, then NW IC1 IC2 — three tokens, not the four
        # OASP/OASSP carry (unoass21.f:189).
        #
        # CMIN/CMAX are live: WK0 and WKMAX are formed from them at :190-191
        # and survive. The NW record is not — under REVERB the binary
        # recomputes NWVNO from the .rhs file's own DLWVNO and forces
        # ICUT1=1, ICUT2=NWVNO (:211-215), discarding whatever the deck said.
        # That asymmetry is exactly why c_low moves the answer by tens of dB
        # while this record cannot.
        #
        # It is written explicitly rather than as the siblings' ``-1`` auto
        # sentinel, because the override only happens under REVERB: on a
        # plots-only deck (say 'I' alone) a -1 would survive into NWVNO as a
        # negative wavenumber count.
        f.write(f"{_exact_real(cmin)} {_exact_real(cmax)}\n")
        f.write(f"{n_wavenumbers} 1 {n_wavenumbers}\n")

        # Block VIII: RMIN RMAX NR, in km (unoass21.f:263).
        if needs_range_block:
            f.write(f"{m_to_km(r_min):.6f} {m_to_km(r_max):.6f} {nr}\n")

        # Block IX, DR NDR (unoass21.f:265), is read only under 'C', which
        # is refused above.
