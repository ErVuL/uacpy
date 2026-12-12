"""The refusals of a Bellhop run: constructor knobs no run could use, and
carriers whose deck the binary cannot run or would answer wrongly without a
diagnostic — a source on or outside a boundary, a ``'precalc'`` boundary, a
beam type whose influence routine lacks the run type or misindexes the
receiver grid, a ray box that cuts the receivers, a source beam pattern
narrower than the launch fan."""

import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, UnsupportedFeatureError,
)
from uacpy.core.run_settings import RunMode
from uacpy.io.bellhop_writer import (
    BELLHOP_RAY_BOX_FACTOR, CERVENY_BEAM_TYPES, cerveny_knobs,
    validate_beam_shape,
)
from uacpy.core._validate import equally_spaced, whole_count
from uacpy.models._knobs import is_real_number
from uacpy.io.at_codes import (
    BELLHOP_BEAM_TYPE_CODES, BELLHOP_GRID_TYPE_CODES, SSP_INTERP_CODES,
    option_code,
)
from uacpy.io.oalib_writer import _refuse_unknown_ssp_interp
from uacpy.io.refl_io import read_source_beam_pattern
from uacpy.io.input_checks import launch_angle_limits
from uacpy.models.bellhop._plan import _STEP_PER_DEPTH
from uacpy.models.bellhop._tables import (
    _BEAM_TYPE_REFUSED_RUN_TYPES, _BEAM_TYPE_RUN_TYPES, _INFLUENCE_ROUTINE,
    _IRREGULAR_GRID_BEAM_TYPES, _RUN_MODE_TO_INFLUENCE_LETTER,
    _UNIFORM_RANGE_BEAM_TYPES, grid_is_paired,
)


def check_knobs(*, beam_type, beam_width_type, beam_curvature, component,
                eps_multiplier, r_loop, n_image, ib_win,
                n_beams, grid_type, launch_angles_deg, ray_step, z_box, r_box,
                single_beam=None, interp_ssp=None) -> None:
    """Refuse a constructor knob no run could use: a beam type, grid type
    or component outside its words
    (:func:`~uacpy.io.at_codes.option_code`), an unknown beam shape letter,
    a Cerveny ``eps_multiplier`` / ``r_loop`` that is
    not one real number, an ``n_image`` / ``ib_win`` that is not a whole
    number >= 0, a particle-velocity ``component`` on the ray-centred
    beam (:func:`check_component`), a beam count that is not a whole
    number >= 0, an ``interp_ssp`` outside
    the deck writer's names (:data:`~uacpy.io.at_codes.SSP_INTERP_CODES`,
    any case; ``'analytic'`` with the reason), a launch fan that is not
    an ascending pair of numbers, a negative or non-finite step, a ray box
    that is not a positive number.

    Run at construction and again by every run (stage 2), since the
    attributes can be reassigned in between.
    """
    option_code('Bellhop', 'beam_type', beam_type, BELLHOP_BEAM_TYPE_CODES)
    for name, value in (('eps_multiplier', eps_multiplier),
                        ('r_loop', r_loop)):
        if value is not None and not (is_real_number(value)
                                      and np.isfinite(value)):
            raise ConfigurationError(
                f"Bellhop({name}={value!r}) must be one finite real number, "
                f"or None for its default.")
    # Bellhop reads both list-directed into INTEGERs
    # (ReadEnvironmentBell.f90:217), so a fraction is not a value it can take.
    for name, value in (('n_image', n_image), ('ib_win', ib_win)):
        if value is not None:
            whole_count(f'Bellhop: {name}', value, 0)
    shape = cerveny_knobs(beam_width_type=beam_width_type,
                          beam_curvature=beam_curvature, component=component)
    validate_beam_shape(shape['beam_width_type'], shape['beam_curvature'],
                        shape['component'], 'Bellhop')
    if beam_type == 'cerveny_raycentered':
        check_component(component=component, beam_type=beam_type)
    # The deck writer emits int(n_beams), so a fraction would truncate in
    # silence; angleMod.f90:38 auto-estimates the beam count only on an
    # exact 0, and a negative count reaches ALLOCATE unchecked.
    if n_beams is not None:
        whole_count('Bellhop: n_beams', n_beams, 0)
    # angleMod.f90:80-83 stops unless 1 <= iSingle_alpha <= Nalpha; with a
    # pinned count the bound is known before the run, with n_beams=0 the
    # binary's own count is, and its stop is the run's error.
    if single_beam is not None:
        whole_count('Bellhop: single_beam', single_beam, 1)
        if n_beams and single_beam > n_beams:
            raise ConfigurationError(
                f"Bellhop(single_beam={single_beam}) is past the fan of "
                f"n_beams={n_beams}: angleMod.f90:80-83 stops with 'Selected "
                f"beam, iSingle_alpha not in [ 1, Angles%Nalpha ]'.",
                remediation=f"Pick a beam in 1..{n_beams}, or raise n_beams.")
    option_code('Bellhop', 'grid_type', grid_type, BELLHOP_GRID_TYPE_CODES)
    _refuse_unknown_ssp_interp(
        interp_ssp, tuple(SSP_INTERP_CODES), who='Bellhop',
        none_means="'quad' over a range-dependent profile and 'linear' "
                   "otherwise")
    alpha_lo, alpha_hi = launch_angle_limits('Bellhop', launch_angles_deg)
    if not (alpha_lo < alpha_hi):
        raise ConfigurationError(
            f"Bellhop(launch_angles_deg={launch_angles_deg!r}) limits must satisfy "
            f"min_deg < max_deg: give the lower limit first. Both backends "
            f"sort the fan after sub-tabulating it (angleMod.f90:60-61; "
            f"bellhopcuda rayangles.hpp:89-90), so a reversed pair would "
            f"trace the same fan; the order is required so the settings "
            f"record states the fan as traced, and an equal pair has no "
            f"width."
        )
    if ray_step is not None and (not np.isfinite(ray_step) or ray_step < 0):
        raise ConfigurationError(
            f"Bellhop(ray_step={ray_step!r}) must be >= 0 and finite: the "
            f"deck writes it as the ray-marching step in metres, and 0 lets "
            f"BELLHOP choose (bellhop.f90:170-174, depth/10). None (the "
            f"default) is env.depth / {_STEP_PER_DEPTH:g}."
        )
    for name, value in (('z_box', z_box), ('r_box', r_box)):
        if value is None:
            continue
        if (isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer,
                                          np.floating))
                or not np.isfinite(value) or value <= 0):
            raise ConfigurationError(
                f"Bellhop({name}={value!r}) must be a positive number of "
                f"metres, or None for {BELLHOP_RAY_BOX_FACTOR:g} x the "
                f"extent the rays must cover. bellhop.f90:571-572 drops a ray once "
                f"ABS(x) exceeds the box, so a box at or below zero "
                f"drops every ray and the run returns a field of exact "
                f"zeros (a loss of +inf, no energy) at exit 0."
            )


def check_component(*, component, beam_type) -> None:
    """``component`` is a Cerveny **ray-centred** knob only.

    ``Beam%Component`` has exactly one use site in the solver:
    ``influence.f90:120-130``, inside ``InfluenceCervenyRayCen`` —
    ``beam_type='cerveny_raycentered'``. ``InfluenceCervenyCart``
    (``'cerveny'``, ``influence.f90:157-289``) never reads it, and no
    geometric routine does either: on ``'cerveny'`` the deck carries the
    letter and the ``.prt`` echoes it back, so the run looks configured and
    returns pressure; on the other beam types the deck does not carry it.

    Where the letter *is* honoured the ``.shd`` holds the vertical
    (``'vertical'``) or horizontal (``'horizontal'``) component of the
    pressure gradient (Pa/m), assembled
    beam by beam from each ray's normal and tangential derivatives
    (``influence.f90:120-130``): not the
    ``velocity_radial`` / ``velocity_vertical`` kinds a
    :class:`~uacpy.core.results.Field` carries, which are Euler's
    ``v = (i/(ωρ))·∇p`` on the range and depth axes, in m/s. Read as either
    kind, or as the pressure the run would otherwise report (the point/line
    ``_shd_phase`` correction, ``unit='Pa'``, ``.dB`` as transmission
    loss), it would be mislabelled, so that pairing is refused; the
    velocity is derived from the pressure field instead
    (:meth:`Field.particle_velocity <uacpy.core.results.Field.particle_velocity>`).
    """
    if component == 'pressure':
        return
    if beam_type != 'cerveny_raycentered':
        warnings.warn(
            f"Bellhop(component={component!r}) is ignored for "
            f"beam_type={beam_type!r}: Beam%Component is read only by "
            f"InfluenceCervenyRayCen (influence.f90:120-130), the "
            f"beam_type='cerveny_raycentered' routine, so the field "
            f"returned is pressure"
            + (" (the letter reaches the deck and the .prt echoes it)."
               if beam_type == 'cerveny' else
               " (the deck does not carry the letter for this beam type)."),
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
        return
    raise UnsupportedFeatureError(
        model_name='Bellhop',
        feature=(
            f"component={component!r} on "
            f"beam_type='cerveny_raycentered' — the .shd "
            f"would then hold the vertical or horizontal component of the "
            f"pressure gradient (Pa/m), assembled beam by beam from each "
            f"ray's normal and tangential derivatives (influence.f90:120-130), "
            f"which is neither a pressure nor the radial or vertical "
            f"particle velocity (m/s) a Field's velocity kinds hold"
        ),
        alternatives=[
            "Bellhop(component='pressure') for the pressure field",
            "Field.particle_velocity(env) on that pressure field for v_r "
            "and v_z",
        ],
    )


def warn_on_ignored_cerveny_knobs(*, beam_type, beam_width_type,
                                  beam_curvature, eps_multiplier, r_loop,
                                  n_image, ib_win) -> None:
    """The Cerveny beam knobs are written only for a ``beam_type`` in
    :data:`~uacpy.io.bellhop_writer.CERVENY_BEAM_TYPES`
    (ReadEnvironmentBell.f90). Warn if any is set while a non-Cerveny beam
    is selected, since the run does not use it.

    ``component`` is narrower still — ray-centred Cerveny only — and is
    handled by :func:`check_component` on every beam type.
    """
    if beam_type in CERVENY_BEAM_TYPES:
        return
    # ``component`` is handled by check_component on every beam type.
    knobs = {'beam_width_type': beam_width_type,
             'beam_curvature': beam_curvature,
             'eps_multiplier': eps_multiplier, 'r_loop': r_loop,
             'n_image': n_image, 'ib_win': ib_win}
    ignored = [name for name, value in knobs.items() if value is not None]
    if ignored:
        warnings.warn(
            f"Bellhop: Cerveny beam knobs {', '.join(ignored)} are "
            f"ignored for beam_type={beam_type!r} (they apply only "
            f"to Cerveny beams, beam_type 'cerveny' or "
            f"'cerveny_raycentered').",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def reject_source_outside_the_medium(env, source) -> None:
    """Reject a source on or below the seabed at its own range.

    ``bellhop.f90:488-492`` (``TraceRay2D``) tests ``DistBegTop <= 0 .OR.
    DistBegBot <= 0`` and, when either holds, sets ``Beam%Nsteps = 1``,
    prints *"Terminating the ray trace because the source is on or outside
    the boundaries"* and returns — *"source must be within the medium"*.
    Every beam is then one point long, so the run exits 0 with a field of
    exact zeros (``U`` is zeroed before the beam sum, ``bellhop.f90:240-241``;
    a loss of +inf, no energy), zero arrivals and 1-point rays, and warns
    about none of it.
    The test is ``<= 0``, so **on** the boundary already counts as outside.

    Measured against the seafloor at **r = 0**, not ``env.depth``:
    ``bellhop.f90:237`` launches from ``xs = [0.0, Pos%sz(is)]``, so on a
    sloping bottom a source can be buried at its own range while sitting
    well above ``env.depth`` — a check against ``env.depth`` misses it.

    Bellhop-only. Kraken and Scooter return finite, continuous fields for a
    source at or below the seabed (measured -96.8 and -58.6 dB on the same
    environment), so this must not go on the shared funnel; RAM refuses a
    source below the seafloor at r = 0 by its own output convention.
    """
    seafloor = float(np.asarray(env.bathymetry.eval(range=0.0)).flat[0])
    zs = np.atleast_1d(np.asarray(source.depths, dtype=float))
    if np.any(zs >= seafloor):
        raise ConfigurationError(
            f"Bellhop: source depth {float(zs.max()):g} m is at or below "
            f"the seafloor at the source range (r = 0), which is "
            f"{seafloor:g} m. Bellhop terminates every ray at step 1 when "
            f"the source is on or outside a boundary "
            f"(Bellhop/bellhop.f90:488-492, 'source must be within the "
            f"medium'), so the run would return a field of exact zeros "
            f"(a loss of +inf, no energy) at exit 0.",
            remediation="Move the source above the seafloor, or use "
                        "Kraken / Scooter, which resolve a source at or "
                        "below the seabed.")


def reject_source_on_the_top_boundary(env, source) -> None:
    """Reject a source on or above the top boundary at its own range: the
    top half of the same Fortran test, ``bellhop.f90:488-492`` rejecting
    ``DistBegTop <= 0`` symmetrically with the bottom. The top boundary at
    the launch range r = 0 sits at z = 0 for a flat surface and at
    z = -height(0) with altimetry (``bellhop_writer`` writes the .ati depth
    column as -heights: env.altimetry is positive-up, the .ati
    positive-down), so a source at or above it has every ray terminated at
    step 1 and the run returns a field of exact zeros (a loss of +inf, no
    energy) at exit 0."""
    zs = np.atleast_1d(np.asarray(source.depths, dtype=float))
    top = 0.0
    if env.altimetry is not None:
        top = -float(np.asarray(env.altimetry.eval(range=0.0)).flat[0])
    if np.any(zs <= top):
        raise ConfigurationError(
            f"Bellhop: source depth {float(zs.min()):g} m is at or above "
            f"the top boundary at the source range (r = 0), which sits "
            f"at z = {top:g} m. Bellhop terminates every ray at step 1 "
            f"when the source is on or outside a boundary "
            f"(Bellhop/bellhop.f90:488-492, 'source must be within the "
            f"medium'), so the run would return a field of exact zeros "
            f"(a loss of +inf, no energy) at exit 0.",
            remediation="Move the source below the sea surface (below "
                        "the altimetry crest at r = 0, if any).")


def reject_precalc_boundary(env, *,
                            include_bottom: bool = True) -> None:
    """A ``'precalc'`` boundary has no reflection branch in BELLHOP.

    ``ReadEnvironmentBell.f90:459`` accepts the ``'P'`` option letter and
    prints "reading PRECALCULATED IRC", but ``bellhop.f90:681``'s
    ``SELECT CASE ( HS%BC )`` implements only ``'R'``, ``'V'``, ``'F'``
    and ``'A'``/``'G'`` — there is no ``'P'`` case, so the run fails with
    a bare exit code instead of naming the boundary. ``bounce/__init__.py``'s
    module docstring already records this; the guard belongs here,
    where the deck is built.
    KRAKENC and SCOOTER do read ``.irc``.

    ``include_bottom=False`` checks the surface alone, for a run whose
    seabed goes through BOUNCE (which refuses a ``'precalc'`` seabed
    itself) rather than onto the deck.
    """
    for boundary, where in ((env.bottom, 'bottom'), (env.surface, 'surface')):
        if boundary is None or (where == 'bottom' and not include_bottom):
            continue
        props = getattr(boundary, 'nodes', None) or getattr(
            boundary, 'columns', None) or []
        # A Surface entry is a BoundaryProperties; a Bottom entry is a
        # SeabedColumn whose acoustic_type lives on ``.halfspace``.
        types = {getattr(getattr(p, 'halfspace', p), 'acoustic_type', None)
                 for p in props}
        types.add(getattr(boundary, 'acoustic_type', None))
        if 'precalc' in types:
            raise UnsupportedFeatureError(
                'Bellhop',
                f"a {where} with acoustic_type='precalc' — "
                f"ReadEnvironmentBell.f90:459 accepts the 'P' option but "
                f"bellhop.f90:681 has no 'P' reflection branch, so the run "
                f"fails without naming the cause. Use acoustic_type='file' "
                f"with a .brc table instead",
                ['KrakenC', 'Scooter'])


def check_beam_type_supports_run_mode(run_mode, *, beam_type) -> None:
    """Reject ``beam_type`` × ``run_mode`` pairs the influence routine cannot
    run — see :data:`_BEAM_TYPE_RUN_TYPES` for the enumeration and its
    authority. Untrapped, the arrivals/eigenray pairs corrupt the heap
    (``bellhop.exe`` aborts with SIGABRT) and
    ``beam_type='simple_gaussian'`` with an incoherent run returns a field
    that is mostly NaN.

    Also reject the pairs :data:`_BEAM_TYPE_REFUSED_RUN_TYPES` lists: a
    Cerveny beam with INCOHERENT_TL / SEMICOHERENT_TL runs, but returns
    a level that falls with the beam count."""
    letter = _RUN_MODE_TO_INFLUENCE_LETTER.get(run_mode)
    if letter is None:
        return
    refused = _BEAM_TYPE_REFUSED_RUN_TYPES.get(beam_type, frozenset())
    if letter in refused:
        raise ConfigurationError(
            f"Bellhop(beam_type={beam_type!r}) refuses "
            f"{run_mode.name}: {_INFLUENCE_ROUTINE[beam_type]} "
            f"squares each beam's contribution (influence.f90:140 "
            f"ray-centred, :282 Cartesian), and ScalePressure takes the "
            f"root of the sum (:779) and scales it by "
            f"const = -Dalpha*SQRT(freq)/c (:772, :774), which is linear "
            f"in the beam spacing. The returned level therefore falls as "
            f"n_beams**-0.5, 4.8 dB per tripling of the beam count, so "
            f"it is no transmission loss.",
            remediation=(
                f"Use a geometric beam, beam_type='hat', 'gaussian' or "
                f"'hat_raycentered', for {run_mode.name}; keep "
                f"beam_type={beam_type!r} for COHERENT_TL."),
        )
    if letter in _BEAM_TYPE_RUN_TYPES[beam_type]:
        return
    usable = sorted(
        mode.name for mode, code in _RUN_MODE_TO_INFLUENCE_LETTER.items()
        if code in _BEAM_TYPE_RUN_TYPES[beam_type]
        and code not in refused)
    raise ConfigurationError(
        f"Bellhop(beam_type={beam_type!r}) cannot run "
        f"{run_mode.name}: {_INFLUENCE_ROUTINE[beam_type]} "
        f"(Bellhop/influence.f90) has no RunType(1:1)=='{letter}' branch, "
        f"so the run either corrupts the pressure matrix or returns NaN.",
        remediation=f"Use beam_type='hat' or 'gaussian' for "
                    f"{run_mode.name}, or keep beam_type={beam_type!r} and "
                    f"one of {usable}.",
    )


def check_beam_type_supports_receiver_grid(receiver, *, beam_type,
                                           grid_type) -> None:
    """Reject receiver grids the influence routine indexes incorrectly — see
    :data:`_IRREGULAR_GRID_BEAM_TYPES` and
    :data:`_UNIFORM_RANGE_BEAM_TYPES`. Both failures are silent and
    plausible-looking: up to 30 dB off with no NaN and no warning."""
    if (grid_is_paired(grid_type)
            and beam_type not in _IRREGULAR_GRID_BEAM_TYPES):
        raise ConfigurationError(
            f"Bellhop(grid_type='irregular', beam_type={beam_type!r}) would "
            f"evaluate every paired receiver at receiver.depths[0]: "
            f"bellhop.f90:202-204 pins NRz_per_range to 1 for an irregular "
            f"grid and {_INFLUENCE_ROUTINE[beam_type]} indexes the "
            f"depth by the depth-loop counter.",
            remediation="Use beam_type='hat' or 'gaussian' with "
                        "grid_type='irregular', or "
                        "grid_type='rectilinear' for a rectilinear grid.",
        )
    ranges = np.atleast_1d(receiver.ranges)
    if beam_type in _UNIFORM_RANGE_BEAM_TYPES and ranges.size == 1:
        raise ConfigurationError(
            f"Bellhop(beam_type={beam_type!r}) cannot use a single "
            f"receiver range: {_INFLUENCE_ROUTINE[beam_type]} clamps "
            f"the receiver index to Pos%NRr (influence.f90:339,351), so "
            f"irA == irB at every step and influence.f90:354 skips the "
            f"whole ray — the run exits 0 with a field of exact zeros "
            f"(a loss of +inf, no energy), zero eigenrays and zero "
            f"arrivals.",
            remediation="Use beam_type='hat' or 'gaussian', which walk the "
                        "range index with a bracket test, or give "
                        "receiver.ranges at least two equally spaced "
                        "entries.",
        )
    if (beam_type in _UNIFORM_RANGE_BEAM_TYPES and ranges.size > 2
            and not equally_spaced(np.asarray(ranges, dtype=float))):
        raise ConfigurationError(
            f"Bellhop(beam_type={beam_type!r}) requires equally "
            f"spaced receiver.ranges: {_INFLUENCE_ROUTINE[beam_type]} "
            f"forms the range index by dividing by Pos%Delta_r, which "
            f"SourceReceiverPositions.f90:160 sets from the last gap "
            f"alone ({float(ranges[-1] - ranges[-2]):.6g} m here against a "
            f"first gap of {float(ranges[1] - ranges[0]):.6g} m).",
            remediation="Use np.linspace for receiver.ranges, or "
                        "beam_type='hat', 'gaussian' or 'simple_gaussian', "
                        "which take an arbitrary range vector.",
        )


def reject_unequal_paired_grid(receiver, *, grid_type) -> None:
    """Refuse a paired grid (``grid_type='irregular'``) whose depth and
    range lists differ in length."""
    # Irregular receiver grid ('I' in RunType position 5) requires the
    # receiver.depths and receiver.ranges arrays to have the same
    # length (they are paired point-by-point, after BELLHOP sorts each
    # list).  Rectilinear ('R') takes the Cartesian product.  Catch the
    # mismatch here so users see a clear error instead of a confusing
    # Bellhop .prt message.
    if (
        grid_is_paired(grid_type)
        and len(receiver.depths) != len(receiver.ranges)
    ):
        raise ConfigurationError(
            f"Bellhop grid_type='irregular' requires "
            f"len(receiver.depths) == len(receiver.ranges); got "
            f"{len(receiver.depths)} depths and "
            f"{len(receiver.ranges)} ranges. BELLHOP sorts both lists "
            f"before pairing (SourceReceiverPositions.f90:224, :268), so an "
            f"irregular grid is always a monotone diagonal, shallow-near to "
            f"deep-far. Use grid_type='rectilinear' for a rectilinear "
            f"(Cartesian-product) grid — and Field.at for arbitrary "
            f"points — or rebuild the Receiver with matched arrays."
        )


def check_beam_pattern_spans_the_fan(pattern, *, launch_angles_deg) -> None:
    """Require the beam pattern to cover every launch angle in ``launch_angles_deg``.

    ``bellhop.f90:269-270`` clamps the table index but **not** the
    interpolation weight at ``:273``, so ``Amp0`` at ``:274`` extrapolates
    past both ends of the table. ``misc/beampattern.f90:59`` has already
    converted the levels to linear amplitude by then, so extrapolating a
    roll-off drives ``Amp0`` through zero and negative: the outermost beams
    are launched louder than the pattern declares and phase-inverted, and the
    field comes back partly NaN with no warning from any backend.
    ``third_party/MODIFICATIONS.md`` records that this site is deliberately
    left unclamped so the Fortran, C++ and CUDA backends stay identical,
    which makes this the only available guard.
    """
    if isinstance(pattern, (str, Path)):
        angles = read_source_beam_pattern(pattern).angles_deg
    else:
        angles = np.asarray(pattern, dtype=float)[:, 0]
    lo, hi = float(np.min(angles)), float(np.max(angles))
    fan_lo, fan_hi = float(min(launch_angles_deg)), float(max(launch_angles_deg))
    if lo > fan_lo + 1e-9 or hi < fan_hi - 1e-9:
        raise ConfigurationError(
            f"Bellhop: the source beam pattern spans "
            f"[{lo:g}, {hi:g}]° but the launch fan launch_angles_deg spans "
            f"[{fan_lo:g}, {fan_hi:g}]°. Bellhop extrapolates the pattern "
            f"past its ends on linear amplitude "
            f"(Bellhop/bellhop.f90:273), which inverts the amplitude of "
            f"the outer beams and returns a partly-NaN field with no "
            f"warning.",
            remediation=(
                f"Extend the pattern to cover [{fan_lo:g}, {fan_hi:g}]° — "
                f"repeat the edge level to hold it flat — or narrow "
                f"launch_angles_deg= to the pattern's own span."
            ),
        )


def ray_box_notice(env, receiver, mode, z_box, r_box) -> Optional[str]:
    """The notice of a pinned ray box that drops rays the receivers need,
    or ``None``.

    ``bellhop.f90:571-572`` stops a ray once ``ABS(x(2)) > Box%z`` or
    ``ABS(x(1)) > Box%r``: the box is the caller's control over how far
    rays are traced, and BELLHOP honours it. A ``z_box`` at or above the
    deepest seafloor drops every path that reflects deeper (measured on a
    100 m Pekeris at 500 Hz: ``z_box=50`` read 16-21 dB low at a 60 m
    receiver), and an ``r_box`` short of the farthest receiver leaves the
    receivers beyond it without a ray. The run goes ahead with the box as
    given; this says what it does. A RAYS run has no receiver to reach."""
    if mode == RunMode.RAYS:
        return None
    seafloor = float(env.depth)
    said = []
    if z_box <= seafloor:
        said.append(
            f"z_box={z_box:g} m does not reach below the seafloor at "
            f"{seafloor:g} m, so every path that reflects off the bottom "
            f"deeper than {z_box:g} m is dropped")
    if r_box < receiver.range_max:
        said.append(
            f"r_box={r_box:g} m stops short of the farthest receiver at "
            f"{receiver.range_max:g} m, so the receivers beyond it get no "
            f"ray (a loss of +inf, no energy)")
    if not said:
        return None
    return (f"Bellhop: BELLHOP drops a ray once it leaves the ray box "
            f"(bellhop.f90:571-572); {'; '.join(said)}. Leave z_box / r_box "
            f"None for {BELLHOP_RAY_BOX_FACTOR:g} x env.depth and "
            f"{BELLHOP_RAY_BOX_FACTOR:g} x receiver.range_max.")
