"""The abstract base of the OASES programs."""

import dataclasses
from pathlib import Path

from uacpy.models.base import PropagationModel
from uacpy.models._launch import prt_launch, run_launch, warn_by_kind
from uacpy.core.exceptions import ConfigurationError, ModelExecutionError
from uacpy.models.oases._programs import _oases_subprocess_env
from uacpy.io.oases_writer import refuse_boundaries_without_deck_spelling
from uacpy.models._extract import stamp_result


class OASES(PropagationModel):
    """Abstract base of the OASES programs; instantiate the one that computes the run.

    OAST, OASP, OASR, OASN, OASS and OASSP subclass it, so ``isinstance(model,
    OASES)`` holds for each; the knobs and refusals below are theirs too.

    Parameters
    ----------
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'``, or ``'debug'``. Default is False:
        warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per
        run.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature the program does not read (range
        dependence, altimetry), over the package defaults. Default is None.

    Raises
    ------
    ConfigurationError
        ``knob.not_boolean``, ``value.not_a_number`` for the knobs above;
        without a code, ``OASES()`` itself, ``use_tmpfs`` beside ``work_dir``,
        a ``timeout`` not positive, an unknown ``verbose``. At a program's run,
        the deck refusals: ``options.unknown_letter``, ``options.too_long``,
        ``roughness.negative``; and, OASR aside, ``ssp.depths_merge``,
        ``seabed.too_many_layers``, ``receiver.depths_merge``,
        ``receiver.too_many_depths``.
    UnsupportedFeatureError
        At run: ``surface.no_deck_spelling``, ``bottom.no_deck_spelling`` (a
        rigid or tabulated boundary), ``options.unwritten_block`` (an option
        letter whose deck block uacpy never writes).
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails, writes no output or exceeds ``timeout``.

    Warns
    -----
    ProvenanceWarning
        The OASES licence terms (academic, not redistributable), once, at the
        first construction.
    FallbackWarning
        A feature collapsed: range dependence, altimetry.

    See Also
    --------
    OAST : Transmission loss.
    OASP : Complex pressure, transfer functions and pulses.
    uacpy.PropagationModel : The run protocol every program follows.

    Examples
    --------
    >>> import uacpy
    >>> isinstance(uacpy.OAST(), uacpy.OASES)
    True
    """

    _FOR_FILES: dict = {}
    # The option line is composed from the other knobs (a raw ``options=``
    # beside them is refused), so a re-run takes the knobs, not the line.
    _UNPINNED_FIELDS = frozenset({'options'})

    # Files this sub-model's binary writes: suffixes appended to
    # ``base_name``, plus the bare ``fort.NN`` names some OASES builds emit
    # instead. Both are cleared before launch so a pinned ``work_dir``
    # cannot return an earlier run's output as this run's answer.
    _OUTPUT_SUFFIXES: tuple = ()
    _OUTPUT_FORT_FILES: tuple = ()

    def __new__(cls, *args, **kwargs):
        if cls is OASES:
            raise ConfigurationError(
                "OASES is the abstract base of the OASES programs and runs "
                "nothing itself.",
                remediation=(
                    "Instantiate the program for the run: OAST "
                    "(COHERENT_TL), OASP (COHERENT_TL, BROADBAND, "
                    "TIME_SERIES), OASR (REFLECTION), OASN (COVARIANCE, "
                    "REPLICA), OASS (REVERBERATION, COVARIANCE) or OASSP "
                    "(the scattered field: BROADBAND, TIME_SERIES)."),
            )
        return super().__new__(cls)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: refuse a sea surface or seabed half-space the OAS* decks
        cannot spell — a rigid or tabulated boundary
        (:func:`~uacpy.io.oases_writer.refuse_boundaries_without_deck_spelling`)
        — so ``run_settings()`` and ``validate_inputs()`` refuse what
        ``run()`` refuses. A sub-model with refusals of its own calls this
        first."""
        refuse_boundaries_without_deck_spelling(env)

    def _stamp_file_result(self, result, source, *, backend: str,
                           frequencies='file', components=None, **extra):
        """Stamp a result a ``uacpy.io`` reader built from this run's output
        as the run's own: model, backend, source, ``frequencies`` (the
        reader's axis unless given), ``metadata`` reduced to
        ``n_receivers``/``title`` from the file header plus ``extra``, and
        ``components`` (the results it was built from) as its
        :attr:`~uacpy.core.results.Result.components`."""
        header = result.metadata or {}
        result.metadata = {
            key: header[key] for key in ('n_receivers', 'title')
            if key in header}
        result.metadata.update(extra)
        if components:
            result._components = {**result.components, **components}
        return stamp_result(
            self.model_name, self.model_source, result, source, backend=backend,
            frequencies=(result.frequencies
                         if isinstance(frequencies, str) else frequencies))

    def _execute(self, base_name: str, work_dir: Path, *, extra_env=None):
        """Run the OASES binary and return its ``CompletedProcess``.

        FOR005 stays as stdin per OASES docs. The completed process is
        returned rather than dropped: OASES writes no print file, so its
        stdout/stderr are the only record of what it did.

        ``extra_env`` adds FORnnn unit assignments that cannot live in
        ``_FOR_FILES``: ``_oases_subprocess_env`` derives every suffix from
        this run's ``base_name``, but the OASS/OASSP scattering
        post-processors read files named after the *mean-field* run's stem
        (an output for the producer, an input here). ``stale_outputs``
        clears this run's stem only, so the producer's files survive the
        pre-launch wipe — the two stems are distinct by construction.
        """
        env = _oases_subprocess_env(base_name, **self._FOR_FILES)
        if extra_env:
            env.update(extra_env)
        context = self._launch_context()
        launch = prt_launch(context, [str(self._exe)], work_dir, base_name,
                            env=env, stale_outputs=self._OUTPUT_SUFFIXES)
        return run_launch(context, dataclasses.replace(
            launch,
            stale_outputs=(tuple(self._OUTPUT_FORT_FILES)
                           + launch.stale_outputs),
            checks=launch.checks + (self._raise_on_stdout_fatal,
                                    self._warn_on_stdout_warnings)))

    #: Terminal lines of the OASES fatals that end in a bare ``STOP`` —
    #: exit 0, nothing on stderr — so the base class's stop-form scan cannot
    #: see them: CHKSOL (``oaseun31.f:2209-2221``), SYSADDMEM's caller
    #: (``oashun21.f:452-464``), DA_ERRMSG (``oashun21.f:716-725``), PINIT1's
    #: source/receiver order checks (``oaseun31.f:1436-1455``), MORDER
    #: (``oasiun23.f:805-806``) and oassp2's array-bound stops on the mean
    #: field's wavenumber count — ``>>> NKR too large in CALSRP<<<``
    #: (``oasvun31.f:41``), ``>>> NKMEAN too large in CALSRP<<<`` (``:62``)
    #: and the eight lines like them at ``:287``, ``:320``, ``:929-949`` and
    #: ``:1319-1352``, each a ``write(6,*)`` before a bare ``stop``, and all
    #: naming their routine as ``too large in CALS…``. Each is printed only
    #: on its fatal path.
    _STDOUT_FATAL_MARKERS = (
        'EXECUTION TERMINATED',
        '>>> FATAL',
        'out of order ***',
        'UNKNOWN SOURCE TYPE',
        'no availible logical unit',
        'too large in CALS',
    )

    def _raise_on_stdout_fatal(self, result) -> None:
        """Raise when the binary printed one of OASES' bare-STOP fatals.

        Those stops come after the output file is opened, and OASP's and
        OASR's headers are already written by then, so the file is present
        and non-empty; left alone, the reader would report it as a corrupt
        file and the diagnosis OASES printed would be lost.
        """
        text = getattr(result, 'stdout', None) or ''
        hits = [line.strip() for line in text.splitlines()
                if any(m in line for m in self._STDOUT_FATAL_MARKERS)]
        if not hits:
            return
        raise ModelExecutionError(
            self.model_name, return_code=0, stdout=text,
            stderr=(f"{self.model_name} stopped with a fatal error (exit "
                    f"status 0): " + ' | '.join(dict.fromkeys(hits))),
        )

    def _warn_on_stdout_warnings(self, result) -> None:
        """Surface the binary's own non-fatal warnings from stdout.

        The base class's pass reads ``<base_name>.prt``, which the Acoustics
        Toolbox writes and OASES does not — so without this, six model classes
        drop every diagnostic their binary emits. One of them is the only
        check of its kind anywhere in the pipeline: an elastic
        half-space with ``(cs/cp)**2 > 0.75`` makes ``oaseun31.f:204-207``
        print ``>>>>>WARNING: UNPHYSICAL SPEED RATIO``, and nothing on the
        Python side tests that ratio.

        Matched narrowly: OASES prefixes ordinary progress traces with the
        same ``>>>`` (``>>> Entering SOLDIS <<<``, ``>>> Done, CPU=``), so
        only a ``>``-prefixed line that also says *warning* is forwarded.
        These are the solver's words, passed through verbatim rather than
        reinterpreted, one warning per kind of line with its count — the
        same contract as the ``.prt`` pass
        (:func:`~uacpy.models._launch.warn_by_kind`). Fatals are
        already raised by ``raise_on_fortran_fatal`` and quoted by
        ``require_output``.
        """
        text = getattr(result, 'stdout', None)
        if not text:
            return
        lines = [line for line in map(str.strip, text.splitlines())
                 if line.startswith('>') and 'warning' in line.lower()]
        warn_by_kind(self.model_name, lines, 'on stdout')
