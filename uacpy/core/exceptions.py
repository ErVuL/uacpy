"""
Custom exception hierarchy for UACPY

Provides structured error handling with helpful remediation messages.
"""

import os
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
    'UnavailableViewError',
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


#: How much of a captured stream a failure message quotes: this many lines,
#: and no more than this many characters of them. A binary echoes its deck
#: and every progress block, so a stream runs to megabytes.
_STREAM_QUOTE_LINES = 30
_STREAM_QUOTE_CHARS = 2000

#: How many of the quoted lines are the stream's first ones, by stream.
#: stdout opens on the deck's echo and ends on the abort reason, so it is
#: quoted by its end alone; on stderr a Fortran runtime error states its
#: reason on the first lines and a backtrace follows, so both ends are.
_STREAM_HEAD_LINES = {'stderr': 10}


def _fit(lines: list, n_lines: int, n_chars: int, *, from_end: bool) -> list:
    """The first lines of ``lines`` (the last, ``from_end``): ``n_lines`` at
    most, holding ``n_chars`` characters at most, and one line at least."""
    kept = lines[-n_lines:] if from_end else lines[:n_lines]
    while len(kept) > 1 and sum(map(len, kept)) + len(kept) > n_chars:
        del kept[0 if from_end else -1]
    return kept


def _stream_quote(text: str, attribute: str) -> str:
    """A captured stream as a failure message quotes it.

    ``text`` whole when it fits :data:`_STREAM_QUOTE_LINES` and
    :data:`_STREAM_QUOTE_CHARS`. Otherwise its last lines, under a line that
    counts the ones left out and names ``attribute``, the attribute of the
    exception that holds the whole text; for a stream
    :data:`_STREAM_HEAD_LINES` names, its first lines too, that line between
    the two. The blank lines a stream ends on are not among the lines
    quoted: a binary that prints its reason and then flushes forty empty
    lines is quoted up to the reason.
    """
    text = str(text)
    lines = text.splitlines()
    if len(lines) <= _STREAM_QUOTE_LINES and len(text) <= _STREAM_QUOTE_CHARS:
        return text
    while lines and not lines[-1].strip():
        del lines[-1]
    # One line has no head apart from its tail.
    n_head = _STREAM_HEAD_LINES.get(attribute, 0) if len(lines) > 1 else 0
    head_chars = _STREAM_QUOTE_CHARS * n_head // _STREAM_QUOTE_LINES
    tail_chars = _STREAM_QUOTE_CHARS - head_chars
    head = (_fit(lines, n_head, head_chars, from_end=False) if n_head
            else [])
    tail = _fit(lines[len(head):], _STREAM_QUOTE_LINES - n_head, tail_chars,
                from_end=True)
    omitted = len(lines) - len(head) - len(tail)
    # A line longer than the whole allowance of its end is quoted in part.
    quoted_head = [line if len(line) <= head_chars
                   else line[:head_chars] + "…" for line in head]
    quoted_tail = [line if len(line) <= tail_chars
                   else "…" + line[-tail_chars:] for line in tail]
    if not omitted and quoted_head == head and quoted_tail == tail:
        return "\n".join(lines)     # only the trailing blank lines went
    where = f"the whole text is the exception's .{attribute}"
    if head:
        left_out = (f"{omitted} line(s) omitted" if omitted
                    else "part of a line omitted")
    else:
        left_out = (f"{omitted} earlier line(s) omitted" if omitted
                    else "the start of the line omitted")
    return "\n".join(quoted_head + [f"[{left_out}; {where}]"] + quoted_tail)


class UACPYError(Exception):
    """Base class of every error uacpy raises.

    ``code`` names the refusal as ``'<subject>.<problem>'`` and stays the same
    when the message is reworded; ``parameter`` names the argument at fault.
    Each is None where the raise site gives none.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None: the
        class attribute ``code``.
    parameter : str, optional
        The argument, knob or field at fault, such as ``'dz'``. Default is None.

    See Also
    --------
    ConfigurationError : The error of an input refused.
    UACPYWarning : Base class of every warning uacpy emits.

    Examples
    --------
    >>> import uacpy
    >>> try:
    ...     uacpy.Receiver(depths=[-1.0], ranges=[100.0])
    ... except uacpy.UACPYError as exc:
    ...     print(type(exc).__name__, exc.code)
    ConfigurationError value.negative
    """

    #: A class that names one situation by its type sets its code here.
    code: Optional[str] = None
    parameter: Optional[str] = None

    def __init__(self, message: str, remediation: Optional[str] = None, *,
                 code: Optional[str] = None,
                 parameter: Optional[str] = None):
        self.message = message
        self.remediation = remediation
        if code is not None:
            self.code = code
        if parameter is not None:
            self.parameter = parameter
        super().__init__(self.message)

    def __reduce__(self):
        return (_restore, (type(self), self.__dict__, self.args))

    def __repr__(self):
        identity = ''.join(
            f', {name}={value!r}' for name, value in
            (('code', self.code), ('parameter', self.parameter))
            if value is not None)
        return f'{type(self).__name__}({self.message!r}{identity})'

    def __str__(self):
        msg = self.message
        if self.remediation:
            msg += f"\n\nHow to fix:\n{self.remediation}"
        return msg


class ExecutableNotFoundError(UACPYError):
    """A model binary is missing, or is there and cannot be run.

    Its ``code`` is ``executable.not_found``. The remediation says to install
    it, to put a bare name's directory on ``PATH``, to replace a file that
    cannot run, or to check the constructor keyword that gave a path.

    Parameters
    ----------
    model_name : str
        The engine that needs the binary.
    executable : str
        A bare name, searched in the package and on ``PATH``, or a path.
    search_paths : list of str, optional
        Directories searched, listed in the remediation. Default is None.
    reason : str, optional
        Why a file that is there cannot run: a directory, an LFS pointer,
        another architecture, no execute bit. Default is None: it is missing.

    See Also
    --------
    ModelExecutionError : A binary that ran and failed.

    Examples
    --------
    >>> import uacpy
    >>> exc = uacpy.ExecutableNotFoundError('Kraken', 'kraken.exe')
    >>> print(exc.code, isinstance(exc, uacpy.UACPYError))
    executable.not_found True
    """

    code = 'executable.not_found'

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

        if reason:
            last_step = f"\n\n3. Or replace {executable} with a working build"
        elif os.path.dirname(str(executable)):
            # A path is not searched for, so no directory on PATH finds it.
            last_step = ""
        else:
            last_step = (f"\n\n3. Or put the directory that holds "
                         f"{executable} on your PATH")
        remediation = (
            f"1. Run installation script:\n"
            f"   ./install.sh\n\n"
            f"2. Or compile {model_name} manually"
            f"{last_step}{search_info}"
        )
        super().__init__(message, remediation)
        self.model_name = model_name
        self.executable = executable
        self.search_paths = search_paths
        self.reason = reason


class ModelExecutionError(UACPYError):
    """A model binary failed, was killed, left no output, timed out or never ran.

    Its ``code`` is ``engine.failed``. The message quotes the end of stdout and
    both ends of stderr; the attributes of the same names hold them whole.

    Parameters
    ----------
    model_name : str
        The engine whose binary failed.
    return_code : int or None
        Exit status, negative for a signal; ``NEVER_LAUNCHED`` (-1) when it never
        ran or timed out; None when unknown (a lost ``run_parallel`` worker).
    stdout : str, optional
        The binary's standard output. Default is None.
    stderr : str, optional
        The binary's standard error. Default is None.
    timed_out : bool, optional
        Stopped at the engine's ``timeout`` while working. Default is False.

    See Also
    --------
    ExecutableNotFoundError : A binary that could not be started.

    Examples
    --------
    >>> import uacpy
    >>> exc = uacpy.ModelExecutionError('Kraken', -1, timed_out=True)
    >>> print(exc.code, '|', exc.message)
    engine.failed | Kraken execution timed out
    """

    #: What uacpy itself passes as ``return_code`` when the binary never ran at
    #: all — it would not exec, the work directory was gone, the run timed out.
    #: A process really killed by SIGHUP also reports -1, but ``_run_subprocess``
    #: starts every child in its own session, so a terminal hangup cannot reach
    #: one; -1 here is always the sentinel, and is left unnamed for that reason.
    NEVER_LAUNCHED = -1
    # ``return_code`` is ``None`` when the process ran but its exit code is
    # unknown — a run_parallel worker the pool lost mid-run.

    code = 'engine.failed'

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
            details.append(
                f"Error output:\n{_stream_quote(stderr, 'stderr')}")
        if stdout:
            details.append(
                f"Standard output:\n{_stream_quote(stdout, 'stdout')}")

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
        if timed_out:
            # The binary was stopped at the wall-clock guard while it was
            # working, so nothing is wrong with the inputs or the install:
            # the run is larger than the limit allows.
            remediation = (
                "The run was stopped at its time limit; the binary had not "
                "failed. Either raise the limit with the model's constructor "
                "option timeout= (seconds allowed to each binary launch; "
                "None for no limit), or make the run smaller: fewer "
                "frequencies, fewer or shorter ranges, a coarser grid."
            )
        else:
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
    """A source or receiver depth lies below the deepest point the model resolves.

    Its ``code`` is ``depth.beyond_domain``. That point is the seafloor, or the
    sediment's bottom on Kraken, Scooter, SPARC, RAM, MultimodalPE, STAR and
    OASES.

    Parameters
    ----------
    depth : float
        The depth refused, m.
    depth_max : float
        The deepest depth the model resolves, m.
    context : str
        What the depth belongs to, such as ``'Receiver'``.

    See Also
    --------
    ConfigurationError : The error of other refused inputs.

    Examples
    --------
    >>> import uacpy
    >>> exc = uacpy.InvalidDepthError(120.0, 100.0, 'Receiver')
    >>> print(exc.code, exc.depth_max)
    depth.beyond_domain 100.0
    """

    code = 'depth.beyond_domain'

    def __init__(self, depth: float, depth_max: float, context: str):
        message = (f"{context} depth ({depth:g} m) exceeds resolvable depth "
                   f"({depth_max:g} m), the deepest point the model's domain "
                   f"reaches: the seafloor, or the bottom of the modelled "
                   f"sediment for a solver that computes the field in the "
                   f"sediment.")
        remediation = (f"Set {context.lower()} depth to ≤ {depth_max:g} m, "
                       f"or check env.bathymetry (depths in metres).")
        super().__init__(message, remediation)
        self.depth = depth
        self.depth_max = depth_max
        self.context = context


class UnsupportedFeatureError(UACPYError):
    """An engine cannot satisfy a requested feature.

    Its ``code`` is ``feature.unsupported`` unless the raise site passes a
    narrower one; the remediation lists the alternatives.

    Parameters
    ----------
    model_name : str
        The engine refusing.
    feature : str
        The feature refused, as the message names it.
    alternatives : list of str, optional
        Engines or run modes that can, listed in the remediation. Default is
        None.
    alternatives_label : str, optional
        What the alternatives are, ``'models'`` or ``'run modes'``. Default is
        ``'models'``.
    code : str, optional
        A narrower code than the class's. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    uacpy.PropagationModel.supports_feature : Whether an engine reads a feature.

    Examples
    --------
    >>> import uacpy
    >>> exc = uacpy.UnsupportedFeatureError('Bounce', 'a sea surface', ['RAM'])
    >>> print(exc.code, exc.alternatives)
    feature.unsupported ['RAM']
    """

    code = 'feature.unsupported'

    def __init__(
        self,
        model_name: str,
        feature: str,
        alternatives: Optional[list] = None,
        *,
        alternatives_label: str = 'models',
        code: Optional[str] = None,
        parameter: Optional[str] = None,
    ):
        message = f"{model_name} does not support: {feature}"

        remediation = None
        if alternatives:
            remediation = (
                f"Try one of these {alternatives_label} instead:\n"
                + "\n".join(f"  • {alt}" for alt in alternatives)
            )

        super().__init__(message, remediation, code=code,
                         parameter=parameter)
        self.model_name = model_name
        self.feature = feature
        self.alternatives = alternatives
        self.alternatives_label = alternatives_label


class ConfigurationError(UACPYError):
    """An input refused: a value, a combination of arguments or an environment.

    The error of every argument a call cannot take, a missing one included,
    across the package; its ``code`` and ``parameter`` say which.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    UACPYError : The base class, which a broader ``except`` catches.

    Examples
    --------
    >>> import uacpy
    >>> try:
    ...     uacpy.Bathymetry(ranges=[0.0, 1000.0], depths=[100.0, 0.0])
    ... except uacpy.ConfigurationError as exc:
    ...     print(exc.code)
    value.not_positive
    """
    pass


class MissingFileError(ConfigurationError, FileNotFoundError):
    """A reader was handed a path that names no file, input or run output.

    Its ``code`` is ``file.missing``. A :class:`ConfigurationError` and a
    ``FileNotFoundError``: ``except FileNotFoundError`` or ``OSError`` catch it.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    FileFormatError : A file that is there and cannot be parsed.

    Examples
    --------
    >>> import uacpy
    >>> try:
    ...     uacpy.io.read_bathymetry('missing.bty')
    ... except FileNotFoundError as exc:
    ...     print(type(exc).__name__, exc.code)
    MissingFileError file.missing
    """
    code = 'file.missing'


class UnavailableViewError(ConfigurationError, AttributeError):
    """A result was asked for a view of its values that it does not have.

    The dB form of a field with none (a time trace, a kind with no level and no
    dB unit, real data in a linear unit), or ``Field.tl`` with no loss held.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    ConfigurationError : Its base: the request is the caller's to change.

    Notes
    -----
    Raised wherever the form is read: ``Field.dB``, ``Field.to_dB``,
    ``Field.view``, a plot's ``value=``. It is also an ``AttributeError``, so
    ``hasattr(field, 'dB')`` is False for a field with no dB form.

    Examples
    --------
    >>> import uacpy
    >>> print(issubclass(uacpy.UnavailableViewError, AttributeError))
    True
    """
    pass


class DataFetchError(UACPYError):
    """The data layer cannot give an environment value for the place asked.

    A service unreachable or answering an error or a malformed payload, or a
    local read with no answer: no coverage, a masked or land cell, an
    unreadable cached file. Try another source, or pass the value.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    ConfigurationError : A dataset not installed, or a source without an
        argument it needs (``date=``).
    UACPYError : Catches both.

    Examples
    --------
    >>> import uacpy
    >>> print(issubclass(uacpy.DataFetchError, uacpy.ConfigurationError))
    False
    """
    pass


class FileFormatError(UACPYError):
    r"""A file is malformed or truncated, so it cannot be parsed.

    For a model output (``.shd``, ``.mod``, ``.grn``), usually a sign the run
    failed. A path naming no file is a :class:`MissingFileError` instead.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    UACPYError : The base class, which a broader ``except`` catches.

    Examples
    --------
    >>> import uacpy
    >>> with open('broken.bty', 'w') as f:
    ...     _ = f.write('garbage\n')
    >>> try:
    ...     uacpy.io.read_bathymetry('broken.bty')
    ... except uacpy.FileFormatError as exc:
    ...     print(type(exc).__name__)
    FileFormatError
    """
    pass


class OutputContractError(UACPYError):
    """A model's result is not what its run settings declare.

    Another result class, or another ``kind``, ``unit`` or ``phase_reference``,
    than ``settings.output``. Its ``code`` is ``output.contract_broken``.

    Parameters
    ----------
    message : str
        What was refused, and why.
    remediation : str, optional
        How to fix it, printed under "How to fix:". Default is None.
    code : str, optional
        The refusal's identifier, over the class's own. Default is None.
    parameter : str, optional
        The argument at fault. Default is None.

    See Also
    --------
    UACPYError : The base class, which catches it.

    Notes
    -----
    The fault is in the engine's wrapper (its ``_to_result``), never in the
    call: a defect to report.

    Examples
    --------
    >>> import uacpy
    >>> print(uacpy.OutputContractError('Kraken: Field expected').code)
    output.contract_broken
    """
    code = 'output.contract_broken'


class UACPYWarning(UserWarning):
    """Base class of every warning uacpy emits; uacpy emits only its subclasses.

    A ``UserWarning``, so a filter on ``UserWarning`` catches every uacpy
    warning; a filter on one subclass, such as ``FallbackWarning``, one cause.

    See Also
    --------
    FallbackWarning : Something other than what was asked was used.
    ProvenanceWarning : Where what was used came from.

    Examples
    --------
    >>> import uacpy
    >>> print(issubclass(uacpy.FallbackWarning, uacpy.UACPYWarning),
    ...       issubclass(uacpy.UACPYWarning, UserWarning))
    True True
    """


class NumericsWarning(UACPYWarning):
    """The discretisation or the numerical solution limits the answer.

    A grid, step, window, record or sample count that cannot resolve what is
    asked (aliasing, wrap-around, Nyquist, truncation, leakage, a capacity
    reached), a solve that did not converge, a run past its budget.

    See Also
    --------
    ValidityWarning : The inputs are outside where the model holds.

    Notes
    -----
    The remedy is a finer, longer or smaller computation.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> import uacpy
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter('always')
    ...     eta = uacpy.generate_sea_surface(10000.0, 20.0, 64,
    ...                                      rng=np.random.default_rng(0))
    >>> print({w.category.__name__ for w in caught})
    {'NumericsWarning'}
    """


class ValidityWarning(UACPYWarning):
    """The inputs lie outside where the physics, formula, fit or approximation holds.

    An input outside a fitted range, an implausible value, a singular,
    evanescent or leaky point, a quantity undefined there. The value is
    computed as asked; whether it means anything is the caller's call.

    See Also
    --------
    NumericsWarning : The computation, not the physics, limits the answer.

    Examples
    --------
    >>> import warnings
    >>> import uacpy
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter('always')
    ...     rock = uacpy.BoundaryProperties(sound_speed=1700.0, density=1.8,
    ...                                     shear_speed=1800.0)
    >>> print({w.category.__name__ for w in caught})
    {'ValidityWarning'}
    """


class FallbackWarning(UACPYWarning):
    """Something other than what was asked was used; the message names it.

    An input ignored, clamped, rounded, capped or replaced; a default or the
    nearest available value taken; a feature the model cannot carry dropped
    or collapsed.

    See Also
    --------
    uacpy.PropagationModel : Its ``collapse`` knob picks how a feature is
        collapsed.

    Examples
    --------
    >>> import warnings
    >>> import uacpy
    >>> ssp = uacpy.SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1490.0)])
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter('always')
    ...     speed = ssp.sound_speed_at([150.0])
    >>> print(caught[0].category.__name__, float(speed[0]))
    FallbackWarning 1490.0
    """


class ProvenanceWarning(UACPYWarning):
    """Where what was used came from, and what restricts its use.

    A fetched value's source, distance and age, a value substituted from a
    neighbour; a licence, attribution or calibration status: a dataset or
    engine with a use restriction, a level with no absolute calibration.

    See Also
    --------
    IOWarning : Something irregular delivered by a file or a service.

    Notes
    -----
    One data fetch gathers its notes, the substituted values included, in one
    ProvenanceWarning, so they follow this category's filter.

    Examples
    --------
    >>> import uacpy
    >>> print(issubclass(uacpy.ProvenanceWarning, uacpy.UACPYWarning))
    True
    """


class IOWarning(UACPYWarning):
    """Something irregular from a file, an engine's log or output, or a service.

    A file cut short or in an unvalidated encoding, a non-fatal warning the
    engine reported, a partial reply.

    See Also
    --------
    FileFormatError : A file that cannot be parsed at all.

    Examples
    --------
    >>> import uacpy
    >>> print(issubclass(uacpy.IOWarning, uacpy.UACPYWarning))
    True
    """
