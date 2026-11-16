"""``UACPY_REQUIRE_BINARIES`` (``1``, ``true`` or ``yes``): on a run that
declares every engine binary installed, a test skipped for want of one fails
instead, naming the binary; ``UACPY_BINARIES_NOT_BUILT`` lists the binaries
that install leaves out. Unset, nothing changes, and a skip for any other
reason stays a skip.

Each case runs pytest in a subprocess on a small tree whose conftest imports
the hook of ``uacpy/tests/conftest.py``, so the hook under test is the
suite's own.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import uacpy

_REPO_ROOT = Path(uacpy.__file__).resolve().parent.parent

_PROBE = '''\
import pytest

from uacpy.core.exceptions import ExecutableNotFoundError
from uacpy.tests.conftest import skip_missing_binary


def test_passes():
    pass


def test_engine_absent():
    try:
        raise ExecutableNotFoundError('Kraken', 'kraken.exe')
    except ExecutableNotFoundError:
        pytest.skip('Kraken binary not available')


def test_variant_absent():
    try:
        raise ExecutableNotFoundError('Bellhop', '/opt/bin/bellhopcuda')
    except ExecutableNotFoundError:
        pytest.skip('no bellhopcuda binary on this host')


def test_absent_by_the_tests_own_check():
    skip_missing_binary('bellhop')


def test_neither_of_two():
    skip_missing_binary('bellhopcxx', 'bellhopcuda')


def test_no_build_of_an_engine():
    # What an engine's own search raises when it looked for every build:
    # the error names the first, its search paths all of them.
    try:
        raise ExecutableNotFoundError(
            'Bellhop', 'bellhopcuda',
            ['/b/bellhopcuda', '/b/bellhopcuda.exe', '/b/bellhopcxx',
             '/b/bellhopcxx.exe', '/b/bellhop', '/b/bellhop.exe'])
    except ExecutableNotFoundError:
        pytest.skip('no Bellhop binary on this host')


@pytest.mark.xfail(reason='a known gap')
def test_expected_to_fail_while_handling_the_error():
    try:
        raise ExecutableNotFoundError('Kraken', 'kraken.exe')
    except ExecutableNotFoundError:
        assert False


@pytest.fixture
def engine():
    try:
        raise ExecutableNotFoundError('SPARC', 'sparc.exe')
    except ExecutableNotFoundError:
        pytest.skip('SPARC binary not available')


def test_absent_in_a_fixture(engine):
    pass


def test_offline():
    pytest.skip('no network')


def test_no_tmpfs():
    try:
        open('/no/such/dir/file')
    except OSError:
        pytest.skip('/dev/shm unavailable')
'''

_CONFTEST = ('from uacpy.tests.conftest import (  # noqa: F401\n'
             '    pytest_configure, pytest_runtest_makereport)\n')

_VARIABLES = ('UACPY_REQUIRE_BINARIES', 'UACPY_BINARIES_NOT_BUILT')


def _outcomes(stdout):
    """``{test name: outcome word}`` from a ``-rA`` short summary."""
    found = {}
    for line in stdout.splitlines():
        word, _, rest = line.partition(' ')
        if word in ('PASSED', 'SKIPPED', 'FAILED', 'ERROR',
                    'XFAIL') and '::' in rest:
            found[rest.split('::', 1)[1].split(' ', 1)[0]] = word
        elif word == 'SKIPPED':                 # "SKIPPED [1] file:line: why"
            found[rest.split(': ', 1)[1]] = word
    return found


@pytest.fixture
def run_pytest(tmp_path):
    """``run_pytest(*args, **variables) -> (exit status, stdout)`` of pytest
    run on the probe tree with only ``variables`` of the two set."""
    (tmp_path / 'test_probe.py').write_text(_PROBE, encoding='utf-8')
    (tmp_path / 'conftest.py').write_text(_CONFTEST, encoding='utf-8')

    def run(*args, **variables):
        env = {name: value for name, value in os.environ.items()
               if name not in _VARIABLES}
        env.update(variables)
        done = subprocess.run(
            [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-rA',
             '-q', *args], cwd=tmp_path, capture_output=True, text=True,
            env=env)
        return done.returncode, done.stdout + done.stderr
    return run


_SKIPS_UNSET = {'Kraken binary not available',
                'no bellhopcuda binary on this host',
                'bellhop not installed',
                'bellhopcxx / bellhopcuda not installed',
                'no Bellhop binary on this host',
                'SPARC binary not available', 'no network',
                '/dev/shm unavailable'}


@pytest.mark.parametrize('value', [None, '', '0', 'false', 'False', 'no',
                                   'off', '2'])
def test_without_the_variable_every_skip_is_a_skip(run_pytest, value):
    """Only ``1``, ``true`` and ``yes`` switch it on."""
    variables = {} if value is None else {'UACPY_REQUIRE_BINARIES': value}
    status, out = run_pytest('-n', '0', **variables)
    assert status == 0, out
    outcomes = _outcomes(out)
    assert outcomes.pop('test_passes') == 'PASSED'
    assert outcomes.pop(
        'test_expected_to_fail_while_handling_the_error') == 'XFAIL'
    assert outcomes == dict.fromkeys(_SKIPS_UNSET, 'SKIPPED')


@pytest.mark.parametrize('value, workers', [
    ('1', '0'), ('1', '2'), ('true', '0'), ('TRUE', '0'), ('Yes', '0')])
def test_with_it_a_skip_for_want_of_a_binary_fails_naming_the_binary(
        run_pytest, value, workers):
    status, out = run_pytest('-n', workers, UACPY_REQUIRE_BINARIES=value)
    assert status == 1, out
    outcomes = _outcomes(out)
    assert {name for name, word in outcomes.items() if word == 'FAILED'} == {
        'test_engine_absent', 'test_variant_absent',
        'test_absent_by_the_tests_own_check', 'test_neither_of_two',
        'test_no_build_of_an_engine'}
    assert outcomes['test_absent_in_a_fixture'] == 'ERROR'
    # A skip for any other reason is untouched, and so is an expected
    # failure, whatever error it was handling.
    assert outcomes['no network'] == 'SKIPPED'
    assert outcomes['/dev/shm unavailable'] == 'SKIPPED'
    assert outcomes[
        'test_expected_to_fail_while_handling_the_error'] == 'XFAIL'
    assert outcomes['test_passes'] == 'PASSED'
    for binary in ('kraken.exe', 'bellhopcuda', 'bellhop', 'sparc.exe',
                   'bellhopcxx, bellhopcuda',
                   'bellhopcuda, bellhopcxx, bellhop'):
        assert (f'skipped for want of {binary}, and UACPY_REQUIRE_BINARIES '
                f'says') in out


@pytest.mark.parametrize('not_built', ['bellhopcuda,ramgeo',
                                       ' bellhopcuda , ,ramgeo,'])
def test_a_binary_the_install_leaves_out_stays_a_skip(run_pytest, not_built):
    status, out = run_pytest('-n', '0', UACPY_REQUIRE_BINARIES='1',
                             UACPY_BINARIES_NOT_BUILT=not_built)
    assert status == 1, out
    outcomes = _outcomes(out)
    assert outcomes['no bellhopcuda binary on this host'] == 'SKIPPED'
    assert outcomes['test_engine_absent'] == 'FAILED'
    # Where any of several builds would do, those that are built are owed.
    assert outcomes['test_neither_of_two'] == 'FAILED'
    assert 'skipped for want of bellhopcxx, and' in out
    assert outcomes['test_no_build_of_an_engine'] == 'FAILED'
    assert 'skipped for want of bellhopcxx, bellhop, and' in out


def test_a_name_no_engine_launches_stops_the_session(run_pytest):
    """A typo in ``UACPY_BINARIES_NOT_BUILT`` would exempt nothing, so with
    the switch on the session does not start with one."""
    status, out = run_pytest('-n', '0', UACPY_REQUIRE_BINARIES='1',
                             UACPY_BINARIES_NOT_BUILT='bellhopcudda,ramgeo')
    assert status == 4, out
    assert ("UACPY_BINARIES_NOT_BUILT names ['bellhopcudda'], which no "
            "engine launches") in out
    assert 'bellhopcuda' in out                 # the names that would do


@pytest.mark.parametrize('required', [None, '', '0', 'false'])
def test_with_the_switch_off_the_list_is_not_read(run_pytest, required):
    variables = {'UACPY_BINARIES_NOT_BUILT': 'bellhopcudda,ramgeo'}
    if required is not None:
        variables['UACPY_REQUIRE_BINARIES'] = required
    status, out = run_pytest('-n', '0', **variables)
    assert status == 0, out
    outcomes = _outcomes(out)
    assert outcomes.pop('test_passes') == 'PASSED'
    assert outcomes.pop(
        'test_expected_to_fail_while_handling_the_error') == 'XFAIL'
    assert outcomes == dict.fromkeys(_SKIPS_UNSET, 'SKIPPED')


_ABSENT_SCOOTER = '''\
"""Makes Scooter look not installed, for one run."""
import pytest

from uacpy.core.exceptions import ExecutableNotFoundError
from uacpy.models import _launch


@pytest.fixture(autouse=True)
def _no_scooter(monkeypatch):
    find = _launch.find_executable_in_paths

    def absent(names, *args, model_name, **kwargs):
        if model_name == 'Scooter':
            raise ExecutableNotFoundError(model_name, names[0])
        return find(names, *args, model_name=model_name, **kwargs)

    monkeypatch.setattr(_launch, 'find_executable_in_paths', absent)
'''


def test_a_real_test_of_an_engine_made_to_look_absent(tmp_path):
    """One test of the suite that builds a Scooter, run with Scooter's
    binary made unfindable: a skip as the suite stands, a failure naming
    ``scooter.exe`` under the variable."""
    (tmp_path / 'absent_scooter.py').write_text(_ABSENT_SCOOTER,
                                                encoding='utf-8')
    target = ('uacpy/tests/test_capability_flags.py'
              '::test_unsupported_beam_pattern_is_rejected')

    def run(**variables):
        env = {name: value for name, value in os.environ.items()
               if name not in _VARIABLES}
        env.update(variables, PYTHONPATH=str(tmp_path))
        return subprocess.run(
            [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider',
             '-p', 'absent_scooter', '-n', '0', '-rA', '-q', target],
            cwd=_REPO_ROOT, capture_output=True, text=True, env=env)

    as_it_stands = run()
    assert as_it_stands.returncode == 0, as_it_stands.stdout
    assert 'Scooter binary not available' in as_it_stands.stdout
    required = run(UACPY_REQUIRE_BINARIES='1')
    assert required.returncode == 1, required.stdout
    assert 'skipped for want of scooter.exe, and' in required.stdout
