"""Which engine binaries this install holds: :func:`engine_status` and the
:class:`EngineStatus` table it returns."""

from dataclasses import dataclass
from typing import Tuple

from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import ExecutableNotFoundError
from uacpy.models._registry import ENGINES

__all__ = ['EngineStatus', 'engine_status']


@dataclass(frozen=True, eq=False, repr=False)
class EngineStatus(ExportRecord):
    """The binaries :func:`engine_status` found, one row per binary.

    ``print(status)`` shows the table.

    Parameters
    ----------
    engine : tuple of str
        Engine class name.
    backend : tuple of str
        ``backend=`` value that runs the binary; the engine's name for one
        binary; ``'field'`` for Kraken's ``field.exe``.
    binary : tuple of str
        File name; OASES runs through ``<name>_bash`` when installed.
    install : tuple of str
        ``'oases'`` for the separately licensed OASES, else ``'base'``.
    found : tuple of bool
        Whether an executable file is where the engine looks.
    path : tuple of str
        Where it was found, ``''`` if not.
    default : tuple of bool
        The backend a construction with no ``backend=`` resolves.

    See Also
    --------
    engine_status : Builds the table.

    Examples
    --------
    >>> from uacpy.models import engine_status
    >>> isinstance(engine_status().missing_engines(), tuple)
    True
    """

    engine: Tuple[str, ...]
    backend: Tuple[str, ...]
    binary: Tuple[str, ...]
    install: Tuple[str, ...]
    found: Tuple[bool, ...]
    path: Tuple[str, ...]
    default: Tuple[bool, ...]

    _TABLE_FIELDS = ('engine', 'backend', 'binary', 'install', 'found',
                     'path', 'default')

    def missing_engines(self, *, optional_installs: bool = False
                        ) -> Tuple[str, ...]:
        """The engines none of whose binaries was found, in table order.

        Parameters
        ----------
        optional_installs : bool, optional
            Also name the engines of an optional install not made (OASES).
            Default is False.

        Returns
        -------
        tuple of str
            Engine class names.
        """
        made = {'base'} | {install for install, found
                           in zip(self.install, self.found)
                           if found or optional_installs}
        has_binary = {}
        for engine, install, found in zip(self.engine, self.install,
                                          self.found):
            if install in made:
                has_binary[engine] = has_binary.get(engine, False) or found
        return tuple(engine for engine, ok in has_binary.items() if not ok)

    def __repr__(self) -> str:
        rows = [('engine', 'backend', 'default', 'found', 'path')]
        for engine, backend, binary, found, path, default in zip(
                self.engine, self.backend, self.binary, self.found,
                self.path, self.default):
            rows.append((engine, backend, 'yes' if default else '',
                         'yes' if found else 'no',
                         path if found else f"not found: {binary}"))
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        body = '\n'.join(
            '  ' + '  '.join(cell.ljust(width)
                             for cell, width in zip(row, widths))
            + '  ' + row[4] for row in rows)
        return f"{type(self).__name__}(\n{body}\n)"


def engine_status() -> EngineStatus:
    """Which binaries of the registered engines this install holds.

    Each is looked for where its engine looks (``uacpy/bin``,
    ``uacpy/third_party``, ``PATH``); found means executable, not run.
    ``python -m uacpy`` prints this table.

    Returns
    -------
    EngineStatus
        One row per binary an engine can launch.

    See Also
    --------
    EngineStatus.missing_engines : The engines with no binary.

    Examples
    --------
    >>> from uacpy.models import engine_status
    >>> status = engine_status()
    >>> 'Kraken' in status.engine
    True
    """
    columns = {name: [] for name in EngineStatus._TABLE_FIELDS}
    for entry in ENGINES.values():
        cls = entry.load()
        default = cls._default_backend()
        install = next((name for name in entry.requires if name != 'binary'),
                       'base')
        for backend, search in cls._BINARIES.items():
            try:
                path = str(search.find(cls.__name__))
            except ExecutableNotFoundError:
                path = ''
            for name, value in (('engine', cls.__name__),
                                ('backend', backend),
                                ('binary', search.names[-1]),
                                ('install', install), ('found', bool(path)),
                                ('path', path),
                                ('default', backend == default)):
                columns[name].append(value)
    return EngineStatus(**{name: tuple(values)
                           for name, values in columns.items()})
