"""The ``--style-gates`` switch: tests marked ``style`` are deselected unless
the flag is given, and a run that deselected some says so.

Each case runs pytest in a subprocess on a three-test tree whose conftest is
a copy of the repository-root ``conftest.py``, so the hooks under test are
the suite's own.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import uacpy

_REPO_ROOT = Path(uacpy.__file__).resolve().parent.parent

_PROBE = '''\
import pytest


def test_contract():
    pass


@pytest.mark.style
def test_style():
    pass


@pytest.mark.style
class TestStyleClass:
    def test_in_class(self):
        pass
'''

_INI = ('[pytest]\n'
        'markers =\n'
        '    style: authoring-habit gates\n'
        '    slow: long-running\n')


@pytest.fixture
def run_pytest(tmp_path):
    """``run_pytest(*args) -> stdout`` of pytest run on the probe tree."""
    (tmp_path / 'test_probe.py').write_text(_PROBE, encoding='utf-8')
    shutil.copy(_REPO_ROOT / 'conftest.py', tmp_path / 'conftest.py')
    (tmp_path / 'pytest.ini').write_text(_INI, encoding='utf-8')

    def run(*args):
        done = subprocess.run(
            [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider',
             *args], cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode in (0, 5), done.stdout + done.stderr
        return done.stdout
    return run


def _collected(stdout):
    """The test names a ``--collect-only -q`` run lists."""
    return sorted(line.split('::', 1)[1] for line in stdout.splitlines()
                  if line.startswith('test_probe.py::'))


_ALL = ['TestStyleClass::test_in_class', 'test_contract', 'test_style']


def test_a_default_run_deselects_the_style_gates(run_pytest):
    out = run_pytest('--collect-only', '-q', '-n', '0')
    assert _collected(out) == ['test_contract']
    assert '2 deselected' in out


def test_the_flag_runs_them(run_pytest):
    out = run_pytest('--collect-only', '-q', '-n', '0', '--style-gates')
    assert _collected(out) == _ALL
    assert 'deselected' not in out


def test_a_node_id_does_not_bypass_the_switch(run_pytest):
    out = run_pytest('--collect-only', '-q', '-n', '0',
                     'test_probe.py::test_style')
    assert _collected(out) == []
    assert '1 deselected' in out
    out = run_pytest('--collect-only', '-q', '-n', '0', '--style-gates',
                     'test_probe.py::test_style')
    assert _collected(out) == ['test_style']


def test_a_marker_expression_combines_with_the_switch(run_pytest):
    out = run_pytest('--collect-only', '-q', '-n', '0', '-m', 'style')
    assert _collected(out) == []
    out = run_pytest('--collect-only', '-q', '-n', '0', '-m', 'style',
                     '--style-gates')
    assert _collected(out) == ['TestStyleClass::test_in_class', 'test_style']
    out = run_pytest('--collect-only', '-q', '-n', '0', '-m', 'not slow')
    assert _collected(out) == ['test_contract']


def test_xdist_workers_follow_the_switch(run_pytest):
    assert '1 passed' in run_pytest('-q', '-n', '2')
    assert '3 passed' in run_pytest('-q', '-n', '2', '--style-gates')


_NOTICE = 'style gate(s) deselected; --style-gates runs them'


@pytest.mark.parametrize('workers', ['0', '2'])
def test_a_run_that_deselected_style_gates_says_so(run_pytest, workers):
    assert f'2 {_NOTICE}' in run_pytest('-q', '-n', workers)
    assert _NOTICE not in run_pytest('-q', '-n', workers, '--style-gates')
    # A style test named by its node id leaves nothing to run: the line is
    # what says why.
    out = run_pytest('-q', '-n', workers, 'test_probe.py::test_style')
    assert f'1 {_NOTICE}' in out and 'passed' not in out


def test_a_run_with_no_style_gate_says_nothing(run_pytest):
    assert _NOTICE not in run_pytest('-q', '-n', '0', '-k', 'contract',
                                     'test_probe.py::test_contract')


def test_the_flag_is_known_whatever_path_the_command_names(run_pytest):
    out = run_pytest('--collect-only', '-q', '-n', '0', '--style-gates', '.')
    assert _collected(out) == _ALL


def test_the_repository_registers_the_flag_above_every_test_path():
    """``pytest . --style-gates`` from the repository root: the flag is
    registered by the root ``conftest.py``, which every path is under. The
    package and the docs are left out of the walk, so nothing is collected
    (exit status 5) and the run takes a second."""
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-n', '0',
         '--collect-only', '-q', '--style-gates', '--ignore=uacpy',
         '--ignore=docs', '--ignore=uacpy_venv', '--ignore=data_cache', '.'],
        cwd=_REPO_ROOT, capture_output=True, text=True)
    assert 'unrecognized arguments' not in done.stderr
    assert done.returncode == 5, done.stdout + done.stderr
