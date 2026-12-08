"""How much text an engine run puts in front of the user: a failure
message, a relayed engine warning, a near-range notice.

A binary echoes its deck and every progress block to its streams, and writes
one ``Warning in ...`` line per mode or per step to its ``.prt``. Both reach
the user through uacpy — the streams in a :class:`ModelExecutionError`, the
``.prt`` lines as :class:`IOWarning` — and both are held here to a bounded
size: the message quotes the tail of each stream and states what it left out,
the full text staying on the exception; the relay emits one warning per kind
of line, the lines that differ only in a number being one kind, with its
count. The near-range notice of Kraken and of RAM is held to the range, the
remedy and a pointer to the docs.
"""

import subprocess
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import (
    IOWarning, ModelExecutionError, NumericsWarning,
)
from uacpy.models._launch import (
    require_output, run_subprocess, warn_on_prt_warnings,
)


#: The size a failure message stays under whatever the binary printed.
MESSAGE_BOUND = 4000


def _chatty(n_lines, word='progress'):
    return ''.join(f"{word} block {i:6d} of the march\n"
                   for i in range(n_lines))


class TestAFailureMessageQuotesTheTailOfEachStream:

    def test_the_message_is_bounded_and_ends_on_the_last_lines(self):
        stdout, stderr = _chatty(20000), _chatty(300, 'diag') + "STOP boom\n"
        exc = ModelExecutionError('Stub', 3, stdout=stdout, stderr=stderr)
        text = str(exc)
        assert len(text) < MESSAGE_BOUND, len(text)
        assert 'progress block  19999' in text
        assert 'STOP boom' in text
        assert 'progress block      0' not in text

    def test_the_full_streams_stay_on_the_exception(self):
        stdout, stderr = _chatty(20000), _chatty(300, 'diag')
        exc = ModelExecutionError('Stub', 3, stdout=stdout, stderr=stderr)
        assert exc.stdout == stdout
        assert exc.stderr == stderr

    def test_the_message_states_how_many_lines_it_left_out(self):
        exc = ModelExecutionError('Stub', 3, stdout=_chatty(20000))
        kept = sum('progress block' in line
                   for line in str(exc).splitlines())
        assert 0 < kept <= 40
        assert f"{20000 - kept} " in str(exc)
        assert '.stdout' in str(exc)

    def test_a_short_stream_is_quoted_whole_with_nothing_said_omitted(self):
        exc = ModelExecutionError('Stub', 3, stdout='one\ntwo\n',
                                  stderr='STOP boom')
        text = str(exc)
        assert 'one\ntwo' in text and 'STOP boom' in text
        assert 'omitted' not in text

    def test_one_endless_line_is_bounded_too(self):
        exc = ModelExecutionError('Stub', 3, stdout='x' * 500000)
        assert len(str(exc)) < MESSAGE_BOUND
        assert len(exc.stdout) == 500000

    @pytest.mark.parametrize('frame', [
        "#{i}  0x7f3c9a2b{i:04x} in __some_very_long_module_name_mod_MOD_"
        "some_very_long_procedure_name_{i}\n\tat /home/user/builds/"
        "Acoustics-Toolbox/Kraken/some_long_file_name_{i}.f90:{line}\n",
        "#{i}  0x7f3c9a2b{i:04x} in __some_very_long_module_name_mod_MOD_"
        "some_very_long_procedure_name_{i} at /home/user/builds/"
        "Acoustics-Toolbox/Kraken/some_long_file_name_{i}.f90:{line}\n",
    ])
    def test_a_runtime_error_keeps_its_reason_above_a_long_backtrace(
            self, frame):
        """gfortran states the reason on the first lines of stderr and a
        backtrace follows: stderr is quoted by its first and its last
        lines, with the count of the lines between them."""
        import re
        stderr = ("At line 207 of file ram1.5.f (unit = 1, file = 'ram.in')\n"
                  "Fortran runtime error: End of file\n\n"
                  "Error termination. Backtrace:\n"
                  + ''.join(frame.format(i=i, line=100 + i)
                            for i in range(24)))
        exc = ModelExecutionError('Stub', 2, stdout=_chatty(20000),
                                  stderr=stderr)
        text = str(exc)
        assert 'Fortran runtime error: End of file' in text
        assert stderr.splitlines()[-1] in text      # the last frame
        assert len(text) < MESSAGE_BOUND, len(text)
        assert exc.stderr == stderr
        omitted = int(re.search(
            r"\[(\d+) line\(s\) omitted; the whole text is the "
            r"exception's \.stderr\]", text)[1])
        shown = set(text.splitlines())
        kept = sum(line in shown for line in stderr.splitlines())
        assert omitted > 0 and omitted + kept == len(stderr.splitlines())

    def test_blank_lines_after_the_last_word_do_not_hide_it(self):
        """A binary that stops on a banner and then flushes blank lines:
        the tail quoted ends on the banner, not on thirty blanks."""
        stdout = _chatty(100) + " *** FATAL: bad thing ***\n" + "\n" * 40
        exc = ModelExecutionError('Stub', 3, stdout=stdout)
        assert 'FATAL: bad thing' in str(exc)
        assert exc.stdout == stdout


class TestATimeoutNamesItsOwnRemedy:

    def test_a_chatty_binary_past_its_timeout_gives_a_bounded_message(
            self, tmp_path):
        # 5000 progress lines, then a march that outlasts the timeout.
        chatter = ('i=0; while [ $i -lt 5000 ]; do '
                   'echo "march step $i of a long run"; i=$((i+1)); done; '
                   'sleep 30')
        with pytest.raises(ModelExecutionError,
                           match='execution timed out') as info:
            run_subprocess('Stub', ['sh', '-c', chatter], cwd=tmp_path,
                           timeout=3, verbose=False)
        text = str(info.value)
        assert len(info.value.stdout) > 10 * MESSAGE_BOUND
        assert len(text) < MESSAGE_BOUND, len(text)
        assert 'timeout=' in text

    def test_the_remedy_of_a_timeout_is_not_the_one_of_a_crash(self):
        timed_out = ModelExecutionError('Stub', -1, stderr='Timed out.',
                                        timed_out=True)
        crashed = ModelExecutionError('Stub', 3, stderr='STOP boom')
        assert 'timeout=' in timed_out.remediation
        assert 'frequencies' in timed_out.remediation
        assert 'timeout=' not in crashed.remediation
        assert timed_out.remediation != crashed.remediation

    def test_a_kill_keeps_its_out_of_memory_note(self):
        assert 'out-of-memory' in str(ModelExecutionError('Stub', -9))


def test_a_missing_output_keeps_its_statement_over_a_long_stderr(tmp_path):
    """The sentence naming the file the run owed is uacpy's, not the
    binary's: it stays in the message whatever the binary printed."""
    process = subprocess.CompletedProcess(
        ['stub'], 0, stdout=_chatty(20000), stderr=_chatty(5000, 'diag'))
    with pytest.raises(ModelExecutionError, match='did not produce') as info:
        require_output('Stub', [tmp_path / 'absent.out'], what='an output',
                       process=process)
    text = str(info.value)
    assert len(text) < 2 * MESSAGE_BOUND, len(text)
    assert 'absent.out' in text
    assert 'diag block   4999' in text
    assert info.value.stdout == process.stdout
    # The binary's stderr is whole on the exception; the message quotes its
    # last lines, each one whole, under the count of the ones left out.
    assert info.value.stderr == process.stderr
    quoted = [line for line in text.splitlines() if 'diag block' in line]
    assert 0 < len(quoted) <= 30
    assert all(line in process.stderr.splitlines() for line in quoted)
    assert f"{5000 - len(quoted)} " in text and '.stderr' in text


_INVERSE = ('Warning in KRAKENC - InverseIteration : Inverse iteration '
            'failed to converge')
_SECANT = ('Warning in KRAKENC - RootFinderSecant : Failure to converge in '
           'RootFinderSecant')


class TestRelayedPrtWarningsAreGroupedByKind:
    """``warn_on_prt_warnings`` emits one warning per kind of ``.prt``
    line, lines that differ only in a number being one kind."""

    @staticmethod
    def _relay(tmp_path, text, notes=()):
        (tmp_path / 'model.prt').write_text(text)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warn_on_prt_warnings('Stub', tmp_path, 'model', notes=notes)
        assert all(w.category is IOWarning for w in caught)
        return [str(w.message) for w in caught]

    @staticmethod
    def _one_per_mode(modes):
        return ''.join(f" mode = {mode:12d}\n {_INVERSE}\n" for mode in modes)

    def test_lines_that_differ_only_in_a_number_make_one_warning(
            self, tmp_path):
        said = self._relay(
            tmp_path, f" {_SECANT}\n" + self._one_per_mode(range(10, 705)))
        assert len(said) == 2
        assert sum(map(len, said)) < 1500
        inverse = next(m for m in said if 'InverseIteration' in m)
        assert '695' in inverse.splitlines()[0]
        assert [f"(mode = {mode})" in inverse
                for mode in (10, 11, 12, 13)] == [True, True, True, False]

    def test_a_single_warning_is_its_line_under_a_count_of_one(
            self, tmp_path):
        said = self._relay(tmp_path, " Warning in BELLHOP : Too few beams\n")
        assert len(said) == 1
        head, line = said[0].splitlines()
        assert ' 1 ' in head
        assert line.strip() == 'Warning in BELLHOP : Too few beams'

    def test_a_line_repeated_verbatim_is_counted_and_shown_once(
            self, tmp_path):
        said = self._relay(tmp_path, f" {_SECANT}\n" * 40)
        assert len(said) == 1
        assert said[0].count(_SECANT) == 1
        assert '40' in said[0].splitlines()[0]

    def test_the_note_of_a_kind_is_stated_once(self, tmp_path):
        note = ' [what the binary does next]'
        said = self._relay(tmp_path, self._one_per_mode(range(1, 60)),
                           notes=(('Inverse iteration', note),))
        assert len(said) == 1
        assert said[0].count(note.strip()) == 1

    def test_the_count_covers_a_log_of_any_size(self, tmp_path):
        """A megabyte of ``.prt``: every line is counted, and the lines
        quoted are the first the log holds."""
        (message,) = self._relay(tmp_path,
                                 self._one_per_mode(range(1, 10001)))
        assert (tmp_path / 'model.prt').stat().st_size > 900_000
        assert '10000' in message.splitlines()[0]
        assert [f"(mode = {mode})" in message
                for mode in (1, 2, 3, 4)] == [True, True, True, False]

    def test_names_that_end_in_a_digit_stay_apart(self, tmp_path):
        said = self._relay(
            tmp_path,
            " Warning in TraceRay2D : Insufficient storage for ray "
            "trajectory\n"
            " Warning in TraceRay3D : Insufficient storage for ray "
            "trajectory\n")
        assert len(said) == 2


@pytest.mark.slow
@pytest.mark.requires_binary
def test_a_sloping_bottom_kraken_run_relays_a_handful_of_warnings():
    """Coupled modes over an elastic wedge make KRAKENC report an
    inverse-iteration failure per mode and per range segment: hundreds of
    ``.prt`` lines, relayed as one warning per kind."""
    env = uacpy.Environment(bathymetry=[(0, 200), (10_000, 50)], ssp=1500,
                            bottom='sand')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        uacpy.Kraken().run(
            env, uacpy.Source(depths=30, frequencies=150),
            uacpy.Receiver(depths=np.linspace(1, 200, 20),
                           ranges=np.linspace(50, 10000, 30)))
    relayed = [str(w.message) for w in caught if w.category is IOWarning]
    assert 1 <= len(relayed) <= 5, len(relayed)
    assert sum(map(len, relayed)) < 3000
    assert any(int(m.split(' reported ')[1].split()[0]) > 100
               for m in relayed)


@pytest.mark.requires_binary
@pytest.mark.parametrize('engine, page, sentences, length', [
    # Kraken's notice has one sentence more than RAM's, on the paths the
    # seabed reflects.
    ('Kraken', 'docs/reference/models/kraken.md', 3, 500),
    ('RAM', 'docs/reference/models/ram.md', 2, 360),
])
def test_the_near_range_warning_of_the_first_docs_example_is_short(
        engine, page, sentences, length):
    """On the "Start here" grid of the README (ranges from 50 m) Kraken and
    RAM each warn once about the near range: the range the field is
    unreliable below (100 m of water, source 25 m, deepest receiver 99 m, a
    30.0 deg cut: 124 m / tan), the remedy and the docs page that holds the
    rest."""
    env = uacpy.Environment(
        bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(sound_speed=1650.0, density=1.8,
                                        attenuation=0.6))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        getattr(uacpy, engine)().run_settings(
            env, uacpy.Source(depths=25.0, frequencies=200.0),
            uacpy.Receiver(depths=np.linspace(1, 99, 100),
                           ranges=np.linspace(50, 5000, 250)))
    (message,) = [str(w.message) for w in caught
                  if w.category is NumericsWarning]
    assert len(message) < length, len(message)
    assert message.count('. ') < sentences
    assert int(message.split('closer than ')[1].split()[0]) == 215
    assert page in message


class TestOasesStdoutIsHeldToTheSameBounds:
    """OASES writes no ``.prt``: its fatal and its warnings are read from
    stdout, and reach the user as the Acoustics Toolbox's do — the whole
    stream on the exception under a bounded message, the warnings one per
    kind with a count."""

    @staticmethod
    def _model():
        from types import SimpleNamespace
        from uacpy.models.oases._base import OASES
        return OASES, SimpleNamespace(
            model_name='OAST',
            _STDOUT_FATAL_MARKERS=OASES._STDOUT_FATAL_MARKERS)

    @staticmethod
    def _stdout(text):
        from types import SimpleNamespace
        return SimpleNamespace(stdout=text)

    def _relay(self, text):
        oases, model = self._model()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            oases._warn_on_stdout_warnings(model, self._stdout(text))
        assert all(w.category is IOWarning for w in caught)
        return [str(w.message) for w in caught]

    def test_a_fatal_keeps_the_whole_stream_on_the_exception(self):
        oases, model = self._model()
        stdout = _chatty(20000) + " >>> FATAL: SOURCE IN LAYER 9 <<<\n"
        with pytest.raises(ModelExecutionError, match='SOURCE IN LAYER') as info:
            oases._raise_on_stdout_fatal(model, self._stdout(stdout))
        assert info.value.stdout == stdout
        assert len(str(info.value)) < MESSAGE_BOUND

    def test_warnings_that_differ_only_in_a_number_make_one_warning(self):
        said = self._relay(
            " >>> Entering SOLDIS <<<\n"
            " >>>>>WARNING: UNPHYSICAL SPEED RATIO\n"
            + ''.join(f" >>> WARNING: ARRAY OVERFLOW IN RINTPL, ARG= {i}.5\n"
                      for i in range(400)))
        assert len(said) == 2
        assert sum(map(len, said)) < 1000
        overflow = next(m for m in said if 'ARRAY OVERFLOW' in m)
        assert '400' in overflow.splitlines()[0]
        assert [f"ARG= {i}.5" in overflow
                for i in (0, 1, 2, 3)] == [True, True, True, False]

    def test_a_single_warning_is_its_line_under_a_count_of_one(self):
        said = self._relay(" >>>>>WARNING: UNPHYSICAL SPEED RATIO\n")
        assert len(said) == 1
        head, line = said[0].splitlines()
        assert ' 1 ' in head and 'stdout' in head
        assert line.strip() == '>>>>>WARNING: UNPHYSICAL SPEED RATIO'
