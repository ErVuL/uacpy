"""The ``--style-gates`` switch of the test suite, and its BLAS thread count.

A test marked ``style`` constrains how code, tests and prose are written, not
what the package does (docs/DEV.md §8). Such tests are deselected unless
``--style-gates`` is given, and a run that deselected some says how many.

The switch is defined here, at the repository root, so pytest knows the flag
before it parses the command line whichever path the command names
(``pytest . --style-gates``). The fixtures and the other collection rules
are in ``uacpy/tests/conftest.py``.

OpenBLAS starts one thread per CPU in every process that imports NumPy, so
the ``-n logical`` workers, and the example and figure subprocesses they
spawn, each ask for every core at once. When the cores are taken, a small
``numpy.linalg.solve`` loop runs over a hundred times slower than on one
thread (measured on the two coupled-mode scattering benchmarks, one process
beside another job's load: 492 s against 3.6 s). This module sets
``OPENBLAS_NUM_THREADS=1`` before the workers start, so each inherits it;
an exported value is kept. It changes only the last bits of a large matrix
product (docs/guide/reproducibility.md), and no engine binary links BLAS.
pytest has imported NumPy before any conftest loads, so a ``-n 0`` run's
own process keeps its threads and only its subprocesses inherit the value;
export the variable for a single-process run on a busy machine.
"""
import os

import pytest

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

#: How many style gates this run deselected.
_DESELECTED = pytest.StashKey[int]()


def pytest_addoption(parser):
    parser.addoption(
        '--style-gates', action='store_true', default=False,
        help="also run the tests marked 'style': authoring-habit gates "
             "(naming, wording, punctuation, source shape)")


def pytest_collection_modifyitems(config, items):
    if config.getoption('--style-gates'):
        return
    style = [item for item in items if item.get_closest_marker('style')]
    if not style:
        return
    items[:] = [item for item in items if not item.get_closest_marker('style')]
    config.hook.pytest_deselected(items=style)
    config.stash[_DESELECTED] = len(style)
    # Under xdist the workers collect and the controller reports: a worker
    # hands its count over with the rest of its output.
    if hasattr(config, 'workeroutput'):
        config.workeroutput['style_gates_deselected'] = len(style)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """xdist: keep the count a finished worker handed over."""
    count = getattr(node, 'workeroutput', {}).get('style_gates_deselected', 0)
    node.config.stash[_DESELECTED] = max(
        count, node.config.stash.get(_DESELECTED, 0))


def pytest_terminal_summary(terminalreporter, config):
    count = config.stash.get(_DESELECTED, 0)
    if count:
        terminalreporter.write_line(
            f"{count} style gate(s) deselected; --style-gates runs them")
