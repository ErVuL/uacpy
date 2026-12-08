"""A refusal's stable identity: the ``code`` and ``parameter`` attributes of
every :class:`~uacpy.UACPYError`, and the codes the shared validators
(``core/_validate.py``, ``models/_knobs.py``, ``models/_checks.py``) raise
with. A test asserts on these instead of on the wording of the message.
"""
import ast
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import uacpy
from uacpy.core import _validate
from uacpy.core.exceptions import (
    ConfigurationError, DataFetchError, ExecutableNotFoundError,
    FileFormatError, InvalidDepthError, MissingFileError, ModelExecutionError,
    OutputContractError, UACPYError, UnsupportedFeatureError)
from uacpy.models import _checks, _knobs

_PACKAGE = Path(uacpy.__file__).resolve().parent

#: ``<subject>.<problem>``: lowercase words joined by ``_``, dotted.
_CODE_FORMAT = re.compile(r'[a-z][a-z0-9]*(_[a-z0-9]+)*'
                          r'(\.[a-z][a-z0-9]*(_[a-z0-9]+)*)+')


# ── the two attributes ──────────────────────────────────────────────────────

def test_a_refusal_carries_its_code_and_parameter():
    exc = ConfigurationError('dz must be positive.', code='knob.not_positive',
                             parameter='dz')
    assert (exc.code, exc.parameter) == ('knob.not_positive', 'dz')
    assert str(exc) == 'dz must be positive.'
    assert repr(exc) == ("ConfigurationError('dz must be positive.', "
                         "code='knob.not_positive', parameter='dz')")


def test_both_are_none_unless_given():
    exc = UACPYError('plain', remediation='Do this.')
    assert (exc.code, exc.parameter) == (None, None)
    assert repr(exc) == "UACPYError('plain')"
    assert str(exc) == 'plain\n\nHow to fix:\nDo this.'


def test_remediation_keeps_its_position_and_the_two_are_keyword_only():
    assert UACPYError('m', 'Do this.').remediation == 'Do this.'
    with pytest.raises(TypeError, match='positional'):
        UACPYError('m', 'Do this.', 'knob.unknown')


@pytest.mark.parametrize('exc, code', [
    (ExecutableNotFoundError('Bellhop', 'bellhop.exe'),
     'executable.not_found'),
    (ModelExecutionError('Kraken', 1), 'engine.failed'),
    (InvalidDepthError(200.0, 100.0, 'Source'), 'depth.beyond_domain'),
    (UnsupportedFeatureError('Kraken', 'rays'), 'feature.unsupported'),
    (MissingFileError('no such file'), 'file.missing'),
    (OutputContractError('another class'), 'output.contract_broken'),
], ids=lambda value: type(value).__name__)
def test_a_class_that_names_one_situation_has_a_default_code(exc, code):
    assert exc.code == code
    assert exc.parameter is None
    assert f"code={code!r}" in repr(exc)


def test_an_unsupported_feature_takes_a_narrower_code():
    exc = UnsupportedFeatureError('OAST', 'run parameter(s): sample_rate',
                                  code='run_keyword.unsupported',
                                  parameter='sample_rate')
    assert (exc.code, exc.parameter) == ('run_keyword.unsupported',
                                         'sample_rate')
    assert str(exc) == 'OAST does not support: run parameter(s): sample_rate'


@pytest.mark.parametrize('exc', [
    UACPYError('base', code='value.not_finite', parameter='depths'),
    ConfigurationError('bad', remediation='fix', code='knob.unknown',
                       parameter='c_hig'),
    MissingFileError('absent', parameter='filepath'),
    DataFetchError('no cell', code='cell.dry'),
    FileFormatError('cut short', code='file.truncated'),
    OutputContractError('another class'),
    InvalidDepthError(200.0, 100.0, 'Source'),
    ExecutableNotFoundError('Bellhop', 'bellhop.exe', ['/a']),
    ModelExecutionError('Kraken', 1, stderr='e'),
    UnsupportedFeatureError('Kraken', 'rays', ['Bellhop'],
                            code='run_mode.unsupported',
                            parameter='run_mode'),
], ids=lambda value: type(value).__name__)
def test_code_and_parameter_survive_pickling(exc):
    """``run_parallel`` returns a worker's error through pickle."""
    back = pickle.loads(pickle.dumps(exc))
    assert type(back) is type(exc)
    assert (back.code, back.parameter) == (exc.code, exc.parameter)
    assert str(back) == str(exc) and repr(back) == repr(exc)


# ── the codes in the package source ─────────────────────────────────────────

def _codes_in(tree, error_names):
    """``(class name, code node, lineno)`` for every ``code=`` passed to a
    package exception class in ``tree`` and every ``code = ...`` such a class
    declares in its body."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, 'id', getattr(node.func, 'attr', None))
            if name in error_names:
                found += [(name, kw.value, node.lineno)
                          for kw in node.keywords if kw.arg == 'code']
        elif isinstance(node, ast.ClassDef) and node.name in error_names:
            for stmt in node.body:
                target = (stmt.target if isinstance(stmt, ast.AnnAssign)
                          else stmt.targets[0] if isinstance(stmt, ast.Assign)
                          else None)
                if (getattr(target, 'id', None) == 'code'
                        and not (isinstance(stmt.value, ast.Constant)
                                 and stmt.value.value is None)):
                    found.append((node.name, stmt.value, stmt.lineno))
    return found


def _package_trees():
    return [(path.relative_to(_PACKAGE).as_posix(),
             ast.parse(path.read_text(encoding='utf-8')))
            for path in sorted(_PACKAGE.rglob('*.py'))
            if not {'tests', 'third_party', 'examples'}
            & set(path.relative_to(_PACKAGE).parts)]


def test_every_code_is_a_literal_of_the_format_and_belongs_to_one_class():
    """A code is a string literal at the raise site (no table to keep in
    step), spelled ``<subject>.<problem>``, and names one exception class."""
    trees = _package_trees()
    error_names = {node.name for _, tree in trees for node in ast.walk(tree)
                   if isinstance(node, ast.ClassDef)
                   and node.name.endswith('Error')}
    problems, classes = [], {}
    for rel, tree in trees:
        for cls, value, lineno in _codes_in(tree, error_names):
            if not (isinstance(value, ast.Constant)
                    and isinstance(value.value, str)):
                problems.append(f'{rel}:{lineno}: code is not a string '
                                f'literal')
            elif not _CODE_FORMAT.fullmatch(value.value):
                problems.append(f'{rel}:{lineno}: {value.value!r} is not '
                                f'<subject>.<problem> in lowercase words')
            else:
                classes.setdefault(value.value, set()).add(cls)
    # A sweep that stopped reading the calls would pass silently.
    assert len(classes) >= 40, f'only {len(classes)} codes were found'
    problems += [f'{code!r} is raised as {sorted(names)}'
                 for code, names in sorted(classes.items()) if len(names) > 1]
    assert not problems, '\n'.join(problems)


#: Modules whose every refusal of a caller's input carries its code: the
#: OASES deck writer and the OASES reader (a file's own defects there are
#: FileFormatError, the file family, not a caller's input).
_CODED_MODULES = ('io/oases_writer.py', 'io/oases_reader.py')


def test_every_oases_deck_refusal_carries_a_code():
    missing = []
    for rel in _CODED_MODULES:
        tree = ast.parse((_PACKAGE / rel).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Raise)
                    and isinstance(node.exc, ast.Call)):
                continue
            name = getattr(node.exc.func, 'id',
                           getattr(node.exc.func, 'attr', None))
            if (name in ('ConfigurationError', 'UnsupportedFeatureError')
                    and not any(kw.arg == 'code'
                                for kw in node.exc.keywords)):
                missing.append(f'{rel}:{node.lineno}')
    assert not missing, 'a refusal without code=:\n  ' + '\n  '.join(missing)


# ── the codes in DOCUMENTATION.md ───────────────────────────────────────────

_DOCUMENTATION = _PACKAGE.parent / 'DOCUMENTATION.md'
_BACKTICKED_CODE = re.compile(r'`([^`\s]+)`')


def _package_codes():
    """Every code a package exception class can carry: the literals of
    :func:`_codes_in` (the test above refuses a code that is not one)."""
    trees = _package_trees()
    error_names = {node.name for _, tree in trees for node in ast.walk(tree)
                   if isinstance(node, ast.ClassDef)
                   and node.name.endswith('Error')}
    return {value.value for _, tree in trees
            for _, value, _ in _codes_in(tree, error_names)}


def _documented_codes(text):
    """The codes in backticks in the first cell of a row of a
    ``| Code | Refused |`` table of ``text``."""
    codes, in_table = set(), False
    for line in text.splitlines():
        if line.strip() == '| Code | Refused |':
            in_table = True
        elif not line.startswith('|'):
            in_table = False
        elif in_table and line.count('|') >= 3:
            first_cell = line.split('|')[1]
            codes.update(token for token in _BACKTICKED_CODE.findall(first_cell)
                         if _CODE_FORMAT.fullmatch(token))
    return codes


def _documentation_code_problems(text):
    package, documented = _package_codes(), _documented_codes(text)
    problems = []
    if package - documented:
        problems.append(
            'refusal codes with no row in a `| Code | Refused |` table of '
            'DOCUMENTATION.md: ' + ', '.join(sorted(package - documented))
            + '. Add one row each to the table of the section that '
              'documents the raising function (or start one there, headed '
              '`| Code | Refused |`); the raising call is the code= '
              'argument in the package source.')
    if documented - package:
        problems.append(
            'rows of DOCUMENTATION.md for codes the package no longer '
            'raises: ' + ', '.join(sorted(documented - package))
            + '. Delete the row, or correct the code.')
    return problems


def test_every_refusal_code_has_a_row_in_the_documentation():
    """Each code the package can raise is in backticks in the first cell of
    a ``| Code | Refused |`` row of ``DOCUMENTATION.md``, and each such row
    names a code the package raises."""
    if not _DOCUMENTATION.is_file():
        pytest.skip('DOCUMENTATION.md is not present')
    text = _DOCUMENTATION.read_text(encoding='utf-8')
    # A parser that stopped reading the tables would pass the reverse check.
    assert len(_documented_codes(text)) >= 40
    problems = _documentation_code_problems(text)
    assert not problems, '\n'.join(problems)


# ── the shared validators ───────────────────────────────────────────────────

def _env(**kw):
    return uacpy.Environment(bathymetry=100.0, **kw)


_SOURCE = uacpy.Source(depths=50.0, frequencies=100.0)
_RECEIVER = uacpy.Receiver(depths=[30.0], ranges=[1000.0])
_TIME_SERIES = uacpy.RunMode.TIME_SERIES

#: One call per refusal of ``core/_validate.py``: (call, code, parameter).
_VALIDATE_REFUSALS = [
    (lambda: _validate.reject_complex([1j], 'X'), 'value.complex', None),
    (lambda: _validate.require_finite([np.nan], 'X'),
     'value.not_finite', None),
    (lambda: _validate.require_whole_index(1.5, 'f', 'layer'),
     'index.not_whole', 'layer'),
    (lambda: _validate.require_whole_count(0, 'f', 'sps', 'samples'),
     'count.not_whole', 'sps'),
    (lambda: _validate.whole_count('n_stability', 2.5, 1),
     'knob.not_a_whole_count', 'n_stability'),
    (lambda: _validate.whole_count('Kraken: each n_mesh count', 0, 1),
     'knob.not_a_whole_count', None),
    (lambda: _validate.require_real_scalar(True, 'X'),
     'value.not_a_number', None),
    (lambda: _validate.require_real_scalar('5', 'f: dz', parameter='dz'),
     'value.not_a_number', 'dz'),
    (lambda: _validate.require_real_array(['a', 'b'], 'X'),
     'value.not_a_number', None),
    (lambda: _validate.scalar_or_none(True, lambda value: 'a bool.'),
     'value.not_a_number', None),
    (lambda: _validate.require_positive([1.0, 0.0], 'X'),
     'value.not_positive', None),
    (lambda: _validate.require_frequency_bins([10.0, 10.0], 'X', who='f'),
     'frequencies.duplicated', None),
    (lambda: _validate.require_non_negative([-1.0], 'X'),
     'value.negative', None),
    (lambda: _validate.refuse_depth_above_the_surface([-1.0], 'X'),
     'depth.above_surface', None),
    (lambda: _validate.require_attenuation_in_range(1e3, 'X attenuation'),
     'attenuation.above_ceiling', None),
    (lambda: _validate.require_attenuation_in_range(
        1e3, 'X shear_attenuation'), 'attenuation.above_ceiling', None),
    (lambda: _validate.require_strictly_increasing([], 'X'),
     'axis.empty', None),
    (lambda: _validate.require_strictly_increasing([1.0, 1.0], 'X'),
     'axis.not_increasing', None),
    (lambda: _validate.require_strictly_increasing(
        [1.0, 1.0 + 1e-9], 'X', min_step=1e-6), 'axis.step_too_small', None),
    (lambda: _validate.require_positive_finite_scalar(
        0.0, 'f', 'sample_rate', ' Hz'), 'value.not_positive', 'sample_rate'),
    (lambda: _validate.require_positive_finite_scalar(
        True, 'f', 'sample_rate'), 'value.not_a_number', 'sample_rate'),
    (lambda: _validate.require_positive_finite_scalar(
        np.inf, 'f', 'sample_rate'), 'value.not_finite', 'sample_rate'),
    (lambda: _validate.require_positive_finite_scalar(
        np.nan, 'f', 'sample_rate'), 'value.not_finite', 'sample_rate'),
    (lambda: _validate.require_probability([0.5, np.nan], 'f', 'pf'),
     'probability.out_of_range', 'pf'),
    (lambda: _validate.require_generator(7, 'f'),
     'rng.not_a_generator', 'rng'),
    (lambda: _validate.refuse_non_finite_samples(
        np.array([[1.0, np.nan]]), 'f'), 'signal.not_finite', None),
    (lambda: _validate.require_finite_signal(object(), 'f', 'x'),
     'signal.not_an_array', 'x'),
    (lambda: _validate.require_finite_signal([], 'f'),
     'signal.empty', 'data'),
    (lambda: _validate.require_finite_signal([np.inf], 'f'),
     'signal.not_finite', 'data'),
    (lambda: _validate.require_real_signal([1j], 'f'),
     'signal.complex', 'data'),
    (lambda: _validate.require_real_signal(np.ones((2, 2)), 'f'),
     'signal.wrong_dimension', 'data'),
    (lambda: _validate.normalize_axis(np.ones(3), 'x', 'f'),
     'array_axis.not_an_integer', 'axis'),
    (lambda: _validate.normalize_axis(np.ones(3), 2, 'f'),
     'array_axis.out_of_range', 'axis'),
    (lambda: _validate.require_below_nyquist(
        50.0, 100.0, 'f', 'fc', 'it aliases'),
     'frequency.above_nyquist', None),
    (lambda: _validate.require_at_most_nyquist(
        np.array([10.0, 60.0]), 100.0, 'f', 'bins', 'they alias'),
     'frequency.above_nyquist', None),
    (lambda: _validate.checked_transect(5, 'Environment'),
     'transect.not_a_pair', 'transect'),
    (lambda: _validate.canonical_choice('x', ('a', 'b'), 'f', 'method'),
     'choice.unknown', 'method'),
    (lambda: _validate.refuse_two_columns(
        np.ones((2, 5)), who='f', name='ssp', columns='depths, speeds',
        pair='depth, speed', carrier='a profile', remediation='Stack them.'),
     'table.two_columns', 'ssp'),
    (lambda: _validate.water_pairs(np.ones((2, 3)), name='salinity',
                                   who='f'),
     'water_profile.wrong_shape', 'salinity'),
    (lambda: _validate.water_pairs([(-1.0, 35.0), (5.0, 35.0)],
                                   name='salinity', who='f'),
     'water_profile.negative_depth', 'salinity'),
    (lambda: _validate.water_shape([(0, 20), (100,)], name='salinity',
                                   who='f'),
     'water_property.ragged', 'salinity'),
    (lambda: _validate.water_shape('warm', name='temperature', who='f'),
     'value.not_a_number', 'temperature'),
    (lambda: _validate.water_property(np.ones(3), np.ones(4), name='pH',
                                      who='f'),
     'water_property.wrong_shape', 'pH'),
    (lambda: _validate.water_property(np.ones((3, 2)), None, name='pH',
                                      who='f'),
     'water_property.needs_depth', 'pH'),
    (lambda: _validate.water_point_values(
        who='f', salinity=_validate.water_pairs(
            [(0.0, 35.0)], name='salinity', who='f')),
     'water_property.profile_without_depth', 'salinity'),
    (lambda: _validate.water_point_values(who='f', a=np.ones(2),
                                          b=np.ones(3)),
     'water_property.shapes_differ', None),
]

#: The same for ``models/_knobs.py``.
_KNOB_REFUSALS = [
    (lambda: _knobs.read_numeric_knob('RAM', 'dz', True),
     'value.not_a_number', 'dz'),
    (lambda: _knobs.positive_finite('SPARC: rmax_factor', 0.0),
     'knob.not_positive', 'rmax_factor'),
    (lambda: _knobs.positive_finite('OASP: freq_max (Hz)', -1.0,
                                    optional=True),
     'knob.not_positive', 'freq_max'),
    (lambda: _knobs.positive_finite('SPARC: rmax_factor', np.inf),
     'knob.not_finite', 'rmax_factor'),
    (lambda: _knobs.positive_finite('SPARC: rmax_factor', np.nan),
     'knob.not_finite', 'rmax_factor'),
    (lambda: _knobs.positive_finite('SPARC: rmax_factor', '2'),
     'knob.not_a_number', 'rmax_factor'),
    (lambda: _knobs.positive_finite('SPARC: rmax_factor', True),
     'knob.not_a_number', 'rmax_factor'),
    (lambda: _knobs.non_negative_finite('OASP: freq_min (Hz)', -10.0,
                                        optional=True),
     'knob.negative', 'freq_min'),
    (lambda: _knobs.non_negative_finite('OASP: freq_min (Hz)', np.inf),
     'knob.not_finite', 'freq_min'),
    (lambda: _knobs.non_negative_finite('OASP: freq_min (Hz)', 'x'),
     'knob.not_a_number', 'freq_min'),
    (lambda: _knobs.band_edges('SPARC', 200.0, 50.0, why='w'),
     'freq_min.not_below_freq_max', 'freq_min'),
    (lambda: _knobs.band_edges('OASP', None, 0.0, why='w',
                               unset_freq_min=0.0),
     'knob.not_positive', 'freq_max'),
    (lambda: _knobs.boolean_knob('Kraken: leaky_modes', 'no'),
     'knob.not_boolean', 'leaky_modes'),
    (lambda: _knobs.refuse_unknown_knob(_Carrier(c_high=None), 'c_hig'),
     'knob.unknown', 'c_hig'),
]


def _irc_env(tmp_path):
    table = tmp_path / 'angles.brc'
    table.write_text('3\n0.0 1.0 0.0\n45.0 0.5 10.0\n90.0 0.2 20.0\n')
    return _env(bottom=uacpy.BoundaryProperties(
        acoustic_type='precalc', reflection_file=str(table)))


def _with_engine(call, kind, code, parameter, needs='binary'):
    """A case that builds an engine, which resolves its binary."""
    return pytest.param(call, kind, code, parameter,
                        marks=getattr(pytest.mark, f'requires_{needs}'))


#: The same for ``models/_checks.py``; a call takes ``tmp_path``.
_STAGE_REFUSALS = [
    (lambda tmp: _checks.check_carrier_types('Bellhop', _SOURCE, _env(),
                                             _RECEIVER),
     ConfigurationError, 'carriers.wrong_type', 'env'),
    (lambda tmp: _checks.reject_malformed_irc_bottom('Kraken',
                                                     _irc_env(tmp)),
     ConfigurationError, 'reflection_file.not_irc', 'reflection_file'),
    _with_engine(lambda tmp: uacpy.Scooter().validate_inputs(
        _env(), uacpy.Source(depths=50.0, frequencies=100.0,
                             beam_pattern=np.array([[-90.0, 0.0],
                                                    [90.0, 0.0]])),
        _RECEIVER),
        ConfigurationError, 'beam_pattern.unsupported', 'source'),
    _with_engine(lambda tmp: uacpy.OASN().validate_inputs(
        _env(), uacpy.Source(depths=[20.0, 50.0], frequencies=100.0),
        _RECEIVER, run_mode=uacpy.RunMode.COVARIANCE),
        ConfigurationError, 'source.multiple_depths', 'source',
        needs='oases'),
    _with_engine(lambda tmp: _checks.check_source_depths(
        uacpy.Kraken(), _env(), _fake_source([-5.0])),
        ConfigurationError, 'source.above_surface', 'source'),
    _with_engine(lambda tmp: _checks.validate_geometry(
        uacpy.Kraken(), _env(), _SOURCE, _fake_receiver([-5.0], [1000.0]),
        uacpy.RunMode.COHERENT_TL),
        ConfigurationError, 'receiver.above_surface', 'receiver'),
    _with_engine(lambda tmp: uacpy.Kraken().validate_inputs(
        _env(), _SOURCE, uacpy.Receiver(depths=[30.0], ranges=[0.0])),
        ConfigurationError, 'receiver.no_positive_range', 'receiver'),
    (lambda tmp: _checks.reject_unsupported_run_kwargs(
        'OAST', sample_rate=8000.0, source_waveform=None),
     UnsupportedFeatureError, 'run_keyword.unsupported', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, None, 8000.0),
     ConfigurationError, 'time_series.signal_missing', 'source_waveform'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8), None),
     ConfigurationError, 'time_series.signal_missing', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8), 0.0),
     ConfigurationError, 'value.not_positive', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8), np.inf),
     ConfigurationError, 'value.not_finite', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8), np.nan),
     ConfigurationError, 'value.not_finite', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8), 'fast'),
     ConfigurationError, 'value.not_a_number', 'sample_rate'),
    (lambda tmp: _checks.require_timeseries_signal(
        'Kraken', _TIME_SERIES, np.ones(8) * 1j, 8000.0),
     ConfigurationError, 'source_waveform.not_a_real_pulse',
     'source_waveform'),
    (lambda tmp: _checks.reject_precalc_surface(
        _SurfaceOnly('precalc'), model_name='Kraken'),
     UnsupportedFeatureError, 'surface.precalc_unsupported', None),
]


class _Carrier:
    """A bag of attributes standing in for a carrier a check reads."""

    def __init__(self, **attributes):
        vars(self).update(attributes)


def _fake_source(depths):
    return _Carrier(depths=np.asarray(depths, dtype=float),
                    beam_pattern=None)


def _fake_receiver(depths, ranges):
    return _Carrier(depths=np.asarray(depths), ranges=np.asarray(ranges),
                    depth_min=float(np.min(depths)),
                    depth_max=float(np.max(depths)),
                    range_max=float(np.max(ranges)))


def _SurfaceOnly(acoustic_type):
    return _Carrier(surface=_Carrier(
        nodes=[_Carrier(acoustic_type=acoustic_type)]))


@pytest.mark.parametrize('call, code, parameter',
                         _VALIDATE_REFUSALS + _KNOB_REFUSALS)
def test_a_shared_validator_names_its_refusal(call, code, parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        call()
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter


@pytest.mark.parametrize('call, kind, code, parameter', _STAGE_REFUSALS)
def test_a_stage_check_names_its_refusal(call, kind, code, parameter,
                                         tmp_path):
    with pytest.raises(kind) as excinfo:
        call(tmp_path)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter


@pytest.mark.parametrize('value, problem', [
    (np.inf, 'not_finite'), (-np.inf, 'not_finite'), (np.nan, 'not_finite'),
    (0.0, 'not_positive'), (-1.0, 'not_positive')])
def test_the_positive_guards_give_one_scalar_one_problem(value, problem):
    """The array guard, the scalar guard, the knob check and the pulse-rate
    check name the same problem for the same number, and say what they said
    for it before the finiteness test came first."""
    guards = [
        (lambda: _validate.require_positive([value], 'X'), 'value'),
        (lambda: _validate.require_positive_finite_scalar(value, 'f', 'x'),
         'value'),
        (lambda: _knobs.positive_finite('x', value), 'knob'),
        (lambda: _checks.require_timeseries_signal(
            'Kraken', _TIME_SERIES, np.ones(8), value), 'value'),
    ]
    for call, subject in guards:
        with pytest.raises(ConfigurationError) as excinfo:
            call()
        assert excinfo.value.code in ('value.not_finite', 'knob.not_finite',
                                      'value.not_positive',
                                      'knob.not_positive')
        assert excinfo.value.code == f'{subject}.{problem}'
    with pytest.raises(ConfigurationError,
                       match=r'f: x must be > 0 and finite \(got '):
        _validate.require_positive_finite_scalar(value, 'f', 'x')
    with pytest.raises(ConfigurationError,
                       match=r'^x must be positive and finite; got '):
        _knobs.positive_finite('x', value)
    # The pulse-rate check is the scalar guard, naming the run.
    with pytest.raises(ConfigurationError,
                       match=r'^Kraken\.run\(run_mode=TIME_SERIES\): '):
        _checks.require_timeseries_signal('Kraken', _TIME_SERIES,
                                          np.ones(8), value)


@pytest.mark.requires_binary
def test_a_source_below_the_domain_keeps_the_class_code():
    with pytest.raises(InvalidDepthError,
                       match='exceeds resolvable depth') as excinfo:
        uacpy.Kraken().validate_inputs(
            _env(), uacpy.Source(depths=500.0, frequencies=100.0), _RECEIVER)
    assert excinfo.value.code == 'depth.beyond_domain'


@pytest.mark.parametrize('label, knob', [
    ('SPARC: rmax_factor', 'rmax_factor'),
    ('OASP: freq_max (Hz)', 'freq_max'),
    ('angle_max_deg', 'angle_max_deg'),
    ('Kraken: each n_mesh count', None),
])
def test_a_knob_label_names_its_knob(label, knob):
    """The knob checks receive ``'<engine>: <knob> (<unit>)'``; the refusal's
    ``parameter`` is the knob alone, or ``None`` when the label names none."""
    with pytest.raises(ConfigurationError) as excinfo:
        _knobs.positive_finite(label, -1.0)
    assert excinfo.value.parameter == knob
