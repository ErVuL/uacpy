"""The ``--style-gates`` switch of the test suite.

A test marked ``style`` constrains how code, tests and prose are written, not
what the package does (docs/DEV.md §8). Such tests are deselected unless
``--style-gates`` is given, and a run that deselected some says how many.

The switch is defined here, at the repository root, so pytest knows the flag
before it parses the command line whichever path the command names
(``pytest . --style-gates``). The fixtures and the other collection rules
are in ``uacpy/tests/conftest.py``.
"""
import pytest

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
