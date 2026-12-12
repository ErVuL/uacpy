"""Launching Kraken's decks and reading what field.exe reports: the decks
written per launch, field.exe's completion and fatal markers, and the
checks that a run left the output it was asked for."""

import warnings
import numpy as np
from pathlib import Path
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.receiver import Receiver
from uacpy.core.exceptions import IOWarning, ModelExecutionError
from uacpy.io.oalib_writer import (
    write_multi_profile_env, write_fieldflp, write_kraken_env_file,
)
from uacpy.io.oalib_reader import read_shd_bin
from uacpy.io.refl_io import stage_source_beam_pattern
from uacpy.models._launch import _read_prt_if_present, attach_prt_tail
from uacpy.models.kraken._settings import KrakenLaunch
from uacpy.models.kraken._segments import segments_at_ranges
from uacpy.models.kraken._extract import (
    deck_band, deck_source, evaluated_receiver)


# Cleared before each launch so a pinned work_dir cannot return an earlier
# run's output: the modes binary writes <base>.mod, field.exe writes <base>.shd.
_KRAKEN_MODES_OUTPUTS = ('.mod',)
_KRAKEN_FIELD_OUTPUTS = ('.shd',)

#: ``field.f90:44`` hard-codes its log name instead of deriving it from the
#: file root, so field.exe's diagnostics land here rather than in
#: ``<base_name>.prt`` and the shared post-run fatal scan never sees them.
_FIELD_PRT_ROOT = 'field'

#: field.exe's marker table, read off ``field.prt`` (lower-cased):
#: ``field.f90:240`` writes the completion line after ``FreqLoop`` closes
#: and after the ``.shd`` is closed and deallocated (``:237-238``), the last
#: statement before ``END PROGRAM``, so only a failure at exit follows it;
#: the fatal line is ERROUT's banner (``misc/FatalError.f90:16-24``) or
#: ``EvaluateCM``'s bare ``'Fatal Error: …'`` (``EvaluateCMMod.f90:313-317``).
_FIELD_COMPLETION_MARKER = 'field completed successfully'
_FIELD_FATAL_MARKER = 'fatal error'


# Deck roots: the modes solve of a MODES run and the modes + field pair of a
# field run.
_MODES_BASE = 'modes'
_FIELD_BASE = 'kfield'


def tolerate_field_teardown(exc, work_dir, *, model_name) -> bool:
    """Whether a failed field.exe launch is read anyway, saying so: only
    a non-zero teardown status after the field was written. A timeout
    means the run never finished, so there is no output to salvage.
    ``field.f90:240`` writes 'Field completed successfully' after the
    ``.shd`` is closed and its arrays deallocated (``:237-238``), the
    program's last statement before ``END PROGRAM``, so only a failure
    at program exit can follow it; that line
    (:func:`field_reached_completion`) is what separates a benign
    non-zero exit from a run that died mid-field; without it an abort
    would be downgraded to a warning and the truncated ``.shd`` would
    surface as a misleading "malformed file" error."""
    if exc.timed_out or not field_reached_completion(work_dir):
        return False
    warnings.warn(
        f"{model_name}: field.exe exited with non-zero "
        f"status ({exc}) after its 'Field completed successfully' line "
        "(field.f90:240, written once the .shd is closed); reading the "
        ".shd output anyway.",
        IOWarning,
        skip_file_prefixes=USER_FRAME_SKIP,
    )
    return True


def require_field_shd(work_dir, base_name, *, model_name) -> None:
    """Raise when field.exe left no usable ``.shd`` (missing or
    empty), quoting field.exe's own log — not ``<base_name>.prt``, which
    belongs to the modes binary and shows a successful mode calculation
    (``field.f90:44`` hard-codes 'field.prt')."""
    shd_file = work_dir / f'{base_name}.shd'
    if not shd_file.exists() or shd_file.stat().st_size == 0:
        exc = ModelExecutionError(
            model_name, return_code=0, stdout=None,
            stderr=(
                "field.exe produced no usable .shd file (missing or "
                "empty); check the .prt log at "
                f"{work_dir / (_FIELD_PRT_ROOT + '.prt')}"
            ),
        )
        attach_prt_tail(exc, work_dir, _FIELD_PRT_ROOT)
        raise exc


def field_reached_completion(work_dir) -> bool:
    """Whether field.exe got past its last field write.

    ``field.f90:240`` writes ``'Field completed successfully'`` after
    ``FreqLoop`` closes and after the clean-up block (``:237-238``,
    ``CLOSE(SHDFile)`` and the ``DEALLOCATE``), as the last statement
    before ``END PROGRAM``, so the line is present for a failure at
    program exit and absent for a run that died while computing. Like
    :func:`raise_on_field_fatal` this reads ``field.prt``, whose name
    ``field.f90:44`` hard-codes.
    """
    prt = _read_prt_if_present(Path(work_dir) / f'{_FIELD_PRT_ROOT}.prt')
    return bool(prt) and _FIELD_COMPLETION_MARKER in prt.lower()


def attach_field_prt_path(result, work_dir, *, cleanup) -> None:
    """Attach field.exe's diagnostic log as
    ``result.metadata['field_prt_file']``, iff the scratch survives
    (``cleanup=False``) and the file exists.

    ``field.f90:44`` hard-codes the log name ``field.prt``
    (``_FIELD_PRT_ROOT``), so
    :func:`~uacpy.models._extract.attach_output_paths` — which keys
    ``prt_file`` on ``<base_name>.prt``, here the modes binary's
    ``kfield.prt`` — never sees it, and its ``primary_files`` tuple
    cannot carry a root that differs from ``base_name``.
    """
    if cleanup:
        return
    field_prt = work_dir / f'{_FIELD_PRT_ROOT}.prt'
    if field_prt.exists():
        result.metadata['field_prt_file'] = str(field_prt)


def raise_on_field_fatal(work_dir, *, model_name) -> None:
    """Raise when field.exe reported a fatal but left a readable ``.shd``.

    ``raise_on_fortran_fatal`` cannot see either of field.exe's stop
    routes, because both write to ``field.prt`` — ``field.f90:44``
    hard-codes that name — rather than ``<base_name>.prt``:

    * every ERROUT site (11 in ``field.f90``, plus ``ReadModes.f90``,
      ``SourceReceiverPositions.f90`` and ``beampattern.f90``) writes the
      uppercase ``*** FATAL ERROR ***`` banner, the subroutine name and
      the message (``misc/FatalError.f90:16-24``), then stops with
      ``'Fatal Error: Check the print file for details'`` on stderr and an
      exit status of 0;
    * ``EvaluateCM``'s depth-grid check is a bare
      ``WRITE( *, * ) 'Fatal Error: …'`` followed by an argument-less
      ``STOP`` (``EvaluateCMMod.f90:313-317``), so it carries no banner at
      all.

    The scan is therefore case-insensitive on ``fatal error`` and covers
    both. field.exe has by then already created the ``.shd`` and written
    its header, so the file is present and non-empty but holds no field.
    Left alone it reaches the reader, whose header-count guard reports a
    size mismatch — a message that describes the stub and hides the
    diagnosis.
    """
    prt = _read_prt_if_present(Path(work_dir) / f'{_FIELD_PRT_ROOT}.prt')
    if not prt:
        return
    marker = prt.lower().rfind(_FIELD_FATAL_MARKER)
    if marker < 0:
        return
    detail = ' '.join(
        line.strip() for line in prt[marker:].splitlines() if line.strip()
    )
    exc = ModelExecutionError(
        model_name, return_code=0, stdout=None,
        stderr=f"field.exe stopped — {detail}",
    )
    attach_prt_tail(exc, work_dir, _FIELD_PRT_ROOT)
    raise exc


def require_band_axis(work_dir: Path, base: str, band, *, model_name) -> None:
    """Refuse a band's ``.shd`` whose frequency axis does not match the
    deck's ``band``: field.exe can write a ``.shd`` with a garbage (e.g.
    all-zero) frequency axis from a multi-frequency ``.mod`` it did not
    read whole. A zero-mode bin, which leaves the ``.mod`` so, never
    reaches field.exe (:meth:`Kraken._launch_band_deck` takes it out), so
    this is a failure, raised rather than returned as a zero field. The
    ``.shd`` lists the deck's frequencies in the deck's order, ascending as
    a run lists its band, so the two axes are compared as they are."""
    freqs_read = np.asarray(
        read_shd_bin(str(work_dir / f'{base}.shd')).frequencies, dtype=float)
    if (len(freqs_read) == len(band)
            and np.allclose(freqs_read, np.asarray(band, float),
                            rtol=1e-3, atol=1e-6)):
        return
    exc = ModelExecutionError(
        model_name, return_code=0, stdout=None,
        stderr=(f"field.exe returned {len(freqs_read)} frequencies where "
                f"the deck carries {len(band)}: it did not read the "
                f"multi-frequency mode file whole."))
    # The modes run's log; field.exe itself reports nothing wrong here.
    attach_prt_tail(exc, work_dir, base)
    raise exc


def write_modes_deck(deck: Path, env, source, receiver,
                      launch: KrakenLaunch, *, interp_ssp,
                      band=None) -> None:
    """Write the modes ``.env`` of ``launch`` with the io writers: the
    single-profile deck (:func:`write_kraken_env_file`), or the
    multi-profile one (:func:`write_multi_profile_env`) over the
    segments at the recorded profile ranges. The mode tabulation grid
    is the deck's receiver-depth line; with no ``receiver`` (MODES) the
    depth array is written alone, RMax being the launch's. ``band`` is the
    band whose bins the launch's frequencies are (:func:`deck_band`;
    ``None``, those frequencies)."""
    tabulation = (np.array(launch.tabulation_depths) if receiver is None
                  else Receiver(depths=np.array(launch.tabulation_depths),
                                ranges=receiver.ranges))
    if launch.profile_ranges is None:
        write_kraken_env_file(
            deck, env, source, tabulation,
            interp_ssp=interp_ssp,
            frequencies=(None if launch.marched_frequencies is None
                         else np.array(launch.marched_frequencies)),
            n_mesh=launch.n_mesh,
            rmax=launch.rmax,
            c_low=launch.c_low, c_high=launch.c_high[0],
            band=band,
        )
        return
    write_multi_profile_env(
        filepath=deck,
        segments=segments_at_ranges(env, launch.profile_ranges),
        source=source,
        receiver=tabulation,
        interp_ssp=interp_ssp,
        n_mesh=launch.n_mesh,
        c_low=launch.c_low,
        c_high=launch.c_high,
        rmax=launch.rmax,
    )


def write_decks(inputs, launch: KrakenLaunch, *, interp_ssp, log) -> Path:
    """The modes ``.env`` of ``launch`` and, on a field run, the
    field.exe ``.flp`` and the staged ``.sbp`` beam pattern. Returns the
    path of the modes deck."""
    source = deck_source(inputs, launch)
    base = _MODES_BASE if launch.field_option is None else _FIELD_BASE
    deck = inputs.work_dir / f'{base}.env'
    log(f"Writing environment file: {deck}")
    write_modes_deck(deck, inputs.env, source, inputs.receiver,
                     launch, interp_ssp=interp_ssp,
                     band=deck_band(inputs, launch))
    if launch.field_option is None:
        return deck
    receiver = evaluated_receiver(inputs)
    engine = inputs.settings.engine
    offsets = engine.knobs.get('range_offsets')
    if offsets is not None:
        # One offset per depth field.exe evaluates: the elastic sub-bottom
        # depths the run drops take theirs out; a deck of none keeps one
        # mid-water depth (``_checks.partition_elastic_subbottom``) at 0.
        offsets = np.asarray(offsets, dtype=float)
        keep = engine.receiver_keep
        if keep is not None:
            keep = np.asarray(keep, dtype=bool)
            offsets = offsets[keep] if keep.any() else np.zeros(1)
    flp_kwargs = dict(
        title=getattr(inputs.env, 'name', ''),
        profile_ranges=(None if launch.profile_ranges is None
                          else np.array(launch.profile_ranges)),
    )
    if inputs.settings.engine.n_modes is not None:
        flp_kwargs['n_modes'] = int(inputs.settings.engine.n_modes)
    write_fieldflp(inputs.work_dir / f'{base}.flp', launch.field_option,
                   source_depths=source.depths,
                   receiver_depths=receiver.depths,
                   receiver_ranges=receiver.ranges,
                   receiver_range_offsets=offsets, **flp_kwargs)
    # field.exe reads <base>.sbp when Opt(3:3)='*'. It shades modes, not
    # rays: each mode takes the pattern at its angle against a speed fixed
    # at 1500 m/s, a slower mode is put at 0°, and only the non-negative
    # half of the table is read (``KrakenField/field.f90:203-209``).
    if source.beam_pattern is not None:
        stage_source_beam_pattern(
            source.beam_pattern, inputs.work_dir / f'{base}.sbp')
    return deck
