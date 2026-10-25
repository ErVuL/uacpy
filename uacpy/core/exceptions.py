"""
Custom exception hierarchy for UACPY

Provides structured error handling with helpful remediation messages.
"""

import signal
from typing import Optional

__all__ = [
    'UACPYError',
    'ExecutableNotFoundError',
    'ModelExecutionError',
    'InvalidDepthError',
    'UnsupportedFeatureError',
    'ConfigurationError',
    'MissingFileError',
    'DataFetchError',
    'FileFormatError',
    'OutputContractError',
    'UACPYWarning',
    'NumericsWarning',
    'ValidityWarning',
    'FallbackWarning',
    'ProvenanceWarning',
    'IOWarning',
]


def _restore(cls, state, args):
    """Rebuild a pickled exception from its type, ``__dict__`` and ``args``.

    The subclasses below override ``__init__`` with multi-positional /
    keyword-only signatures but store only the formatted message in
    ``self.args``, so the default ``BaseException.__reduce__`` would unpickle
    via ``cls(*self.args)`` and fail. Every constructor-derived attribute
    lives in ``__dict__`` and ``args`` is a ``BaseException`` slot, so both
    are restored directly and ``__init__`` is not re-run. This is what lets
    the exception round-trip through ``pickle`` — required for
    ``run_parallel`` to return real per-job errors instead of a
    ``BrokenProcessPool``.
    """
    exc = cls.__new__(cls)
    exc.__dict__.update(state)
    exc.args = args
    return exc


class UACPYError(Exception):
    """Base exception for all UACPY errors."""

    def __init__(self, message: str, remediation: Optional[str] = None):
        self.message = message
        self.remediation = remediation
        super().__init__(self.message)

    def __reduce__(self):
        return (_restore, (type(self), self.__dict__, self.args))

    def __str__(self):
        msg = self.message
        if self.remediation:
            msg += f"\n\nHow to fix:\n{self.remediation}"
        return msg


class ExecutableNotFoundError(UACPYError):
    """Raised when a compiled model executable cannot be located, or is
    there but cannot be run.

    ``reason`` distinguishes the second case — a directory, an unexpanded LFS
    pointer, a wrong-architecture build, a lost execute bit. The file is
    present, so "not found" would send the user looking for something that is
    already on disk; the remediation is the same broken-install one either
    way."""

    def __init__(self, model_name: str, executable: str,
                 search_paths: Optional[list] = None,
                 *, reason: Optional[str] = None):
        if reason:
            message = f"{model_name} executable cannot be run: {executable} ({reason})"
        else:
            message = f"{model_name} executable not found: {executable}"

        search_info = ""
        if search_paths:
            search_info = "\n\nSearched in:\n" + "\n".join(f"  • {p}" for p in search_paths)

        last_step = (f"3. Or replace {executable} with a working build{search_info}"
                     if reason else
                     f"3. Or add {executable} to your PATH{search_info}")
        remediation = (
            f"1. Run installation script:\n"
            f"   ./install.sh\n\n"
            f"2. Or compile {model_name} manually\n\n"
            f"{last_step}"
        )
        super().__init__(message, remediation)
        self.model_name = model_name
        self.executable = executable
        self.search_paths = search_paths
        self.reason = reason


class ModelExecutionError(UACPYError):
    """Raised when a model binary failed: it exited non-zero or was killed
    by a signal, exited 0 without the output it owes, timed out, or never
    launched (:attr:`NEVER_LAUNCHED`). Keeps ``stdout``, ``stderr`` and
    ``return_code``."""

    #: What uacpy itself passes as ``return_code`` when the binary never ran at
    #: all — it would not exec, the work directory was gone, the run timed out.
    #: A process really killed by SIGHUP also reports -1, but ``_run_subprocess``
    #: starts every child in its own session, so a terminal hangup cannot reach
    #: one; -1 here is always the sentinel, and is left unnamed for that reason.
    NEVER_LAUNCHED = -1
    # ``return_code`` is ``None`` when the process ran but its exit code is
    # unknown — a run_parallel worker the pool lost mid-run.

    def __init__(self, model_name: str, return_code: Optional[int],
                 stdout: Optional[str] = None,
                 stderr: Optional[str] = None, timed_out: bool = False):
        killed_by = self._killing_signal(return_code)
        if timed_out:
            message = f"{model_name} execution timed out"
        elif killed_by is not None:
            message = f"{model_name} was killed by signal {killed_by}"
        elif return_code == 0:
            # The binary exited cleanly but left no output a reader could
            # use (a Fortran STOP after an error message, an empty file).
            message = (f"{model_name} exited with code 0 but its output is "
                       f"unusable")
        else:
            message = f"{model_name} execution failed (exit code: {return_code})"

        details = []
        if stderr:
            details.append(f"Error output:\n{stderr}")
        if stdout:
            details.append(f"Standard output:\n{stdout}")

        if details:
            message += "\n\n" + "\n\n".join(details)

        # SIGKILL cannot be caught, so the binary had no chance to say
        # anything and its streams are silent — on Linux the usual sender is
        # the out-of-memory killer, which is what makes a big grid fail here.
        oom_note = (
            "SIGKILL cannot be caught, so the binary left no diagnostics. On "
            "Linux the usual sender is the out-of-memory killer: try a coarser "
            "grid, fewer frequencies, or more RAM (`dmesg` confirms it).\n\n"
            if killed_by == 'SIGKILL' else ""
        )
        remediation = (
            f"{oom_note}"
            f"Check that:\n"
            f"1. Input parameters are valid\n"
            f"2. {model_name} executable is compatible with your system\n"
            f"3. Environment configuration is correct"
        )
        super().__init__(message, remediation)
        self.model_name = model_name
        self.return_code = return_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out

    @classmethod
    def _killing_signal(cls, return_code) -> Optional[str]:
        """Name of the signal a negative ``return_code`` encodes, or ``None``.

        ``subprocess`` reports a signalled child as ``-signum``, and the bare
        number names nothing: "exit code: -9" is the shape an out-of-memory
        kill takes, and reads as an ordinary crash in the binary.
        """
        if not isinstance(return_code, int) or return_code >= 0:
            return None
        if return_code == cls.NEVER_LAUNCHED:
            return None
        try:
            return signal.Signals(-return_code).name
        except ValueError:
            return None


class InvalidDepthError(UACPYError):
    """Raised when a source or receiver depth exceeds the depth a model can
    resolve. For most models that is the water depth; for a solver that
    computes the field in the sediment (an engine whose traits set
    ``receivers_reach_sediment``: Kraken, Scooter, SPARC, RAM and the OASES
    models) it includes the sediment column, so the message says
    "resolvable depth" rather than "environment depth"."""

    def __init__(self, depth: float, depth_max: float, context: str):
        message = (f"{context} depth ({depth:g} m) exceeds resolvable depth "
                   f"({depth_max:g} m), the deepest point the model's domain "
                   f"reaches: the seafloor, or the bottom of the modelled "
                   f"sediment for a solver that computes the field in the "
                   f"sediment")
        remediation = (f"Set {context.lower()} depth to ≤ {depth_max:g} m, "
                       f"or check env.bathymetry (depths in metres).")
        super().__init__(message, remediation)
        self.depth = depth
        self.depth_max = depth_max
        self.context = context


class UnsupportedFeatureError(UACPYError):
    """Raised when a model cannot satisfy the requested feature.

    ``alternatives_label`` controls the wording of the remediation line;
    use ``'models'`` (default) when the suggestions are other model
    classes, or ``'run modes'`` when they are :class:`RunMode` values.
    """

    def __init__(
        self,
        model_name: str,
        feature: str,
        alternatives: Optional[list] = None,
        *,
        alternatives_label: str = 'models',
    ):
        message = f"{model_name} does not support: {feature}"

        remediation = None
        if alternatives:
            remediation = (
                f"Try one of these {alternatives_label} instead:\n"
                + "\n".join(f"  • {alt}" for alt in alternatives)
            )

        super().__init__(message, remediation)
        self.model_name = model_name
        self.feature = feature
        self.alternatives = alternatives
        self.alternatives_label = alternatives_label


class ConfigurationError(UACPYError):
    """Raised when user-supplied inputs to a model wrapper or core class
    fail validation (bad parameter values, illegal combinations of
    flags, missing required kwargs, malformed envs, etc.). The generic
    "bad inputs" exception across the package. Catch via
    ``except ConfigurationError`` or, more broadly, ``except UACPYError``."""
    pass


class MissingFileError(ConfigurationError, FileNotFoundError):
    """Raised by every reader handed a path that names no file: a deck or a
    recording the user wrote, or the output a model run should have left.
    The path is the argument's fault, so it is a
    :class:`ConfigurationError`; it is also a :class:`FileNotFoundError`, so
    ``except FileNotFoundError`` and ``except OSError`` written the standard
    Python way catch it too."""
    pass


class DataFetchError(UACPYError):
    """Raised when the data layer cannot supply an environment value
    (bathymetry, SSP, sediment, wind, …) for the requested location: the
    exception of ``uacpy.data`` when the answer to *can this source give a
    value here?* is no.

    That covers a remote service being unreachable or returning an error
    or malformed payload, and equally a local read that cannot answer — the
    ``*_local.py`` readers raise it without touching the network: a point
    with no coverage, a grid cell masked or over land, a cached dataset
    file that is present but cannot be read. The remedy is the same for
    each: try another source, or supply the value.

    A dataset that is not installed in the cache, or a source asked for
    without an argument it needs (``date=``), is a
    :class:`ConfigurationError` instead: the call or the install has to
    change. The split is by who can act (``docs/guide/data.md``, "Live
    sources fail; that is normal").

    Catch via ``except DataFetchError`` or, to cover both, ``except
    UACPYError``.
    """
    pass


class FileFormatError(UACPYError):
    """Raised when a file (``.shd``, ``.mod``, ``.grn``, …) is malformed,
    truncated, or otherwise cannot be parsed — for a model output, typically
    a sign the run failed or produced corrupt/unexpected output. A path that
    names no file is a :class:`MissingFileError` instead. Catch via
    ``except FileFormatError`` or, more broadly, ``except UACPYError``."""
    pass


class OutputContractError(UACPYError):
    """Raised when a model's result is not what its run settings
    declare (``settings.output``): another result class, or another
    ``kind`` / ``unit`` / ``phase_reference``. The fault is in the
    engine's wrapper (its ``_to_result``), never in the call, so it is
    a defect to report. Catch via ``except UACPYError``."""
    pass


class UACPYWarning(UserWarning):
    """Base class of every warning uacpy emits; uacpy never emits it itself,
    only one of its subclasses, each naming a cause. A ``UserWarning``
    subclass, so a filter or ``pytest.warns`` on ``UserWarning`` still catches
    every uacpy warning; ``warnings.filterwarnings('ignore',
    category=uacpy.FallbackWarning)`` silences one cause and keeps the
    others. Inside one data fetch, the notes on where its data come from —
    a value substituted from a neighbour included — travel in that fetch's
    one :class:`ProvenanceWarning` (:mod:`uacpy.data`), so they follow that
    category's filter."""


class NumericsWarning(UACPYWarning):
    """The discretisation or the numerical solution limits the answer: a grid,
    step, window, record or sample count that cannot resolve what is asked of
    it (aliasing, wrap-around, Nyquist, truncation, leakage, an under-resolved
    axis, a capacity reached), a solve that did not converge, or a run sized
    past its budget. The remedy is a finer, longer or smaller computation."""


class ValidityWarning(UACPYWarning):
    """The problem lies outside where the physics, the formula, the fit or the
    approximation holds, or the quantity is undefined there: an input outside
    a fitted range, an implausible value, a singular, evanescent or leaky
    point, an approximation outside its regime. The value is computed as
    asked; whether it means anything is the caller's call."""


class FallbackWarning(UACPYWarning):
    """uacpy uses something other than what was asked: an input ignored,
    clamped, rounded, capped or replaced; a default or the nearest available
    value taken; a feature the model cannot carry dropped or collapsed. The
    message names what was used instead."""


class ProvenanceWarning(UACPYWarning):
    """Where what was used came from: a fetched value's source, distance
    and age, a value a data fetch substituted from a neighbour (listed in
    that fetch's one summary notice); and the licence, attribution or
    calibration status of what was used: a dataset or engine with a use
    restriction, a level with no absolute calibration."""


class IOWarning(UACPYWarning):
    """A file, an engine's own log or output, or a data service delivered
    something irregular: a file cut short or in an unvalidated encoding, a
    non-fatal warning the engine reported, a partial reply."""
