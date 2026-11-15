"""``docs/generate_tables.py``: the cells of the documentation that state a
fact of the code are written by the generator, between
``<!-- generated: KIND -->`` and ``<!-- /generated -->``; everything else on
a page is left as written.

The cases run the generator on small synthetic pages against made-up code
facts, so each rule is read off a page a few lines long. The last ones run
it on a copy of a real page against the real code.
"""
import importlib.util
import shutil
from pathlib import Path

import pytest

import uacpy

_REPO_ROOT = Path(uacpy.__file__).resolve().parent.parent
_SCRIPT = _REPO_ROOT / 'docs' / 'generate_tables.py'

pytestmark = pytest.mark.skipif(
    not _SCRIPT.parent.is_dir(),
    reason="docs/ is not present (source checkout only)")


def _generator():
    spec = importlib.util.spec_from_file_location('_docs_generate_tables',
                                                  _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def gen():
    return _generator()


@pytest.fixture
def facts(gen):
    """Two engines and a two-program family, with what each can do."""
    return gen.Facts(
        run_modes=['TL', 'RAYS', 'EIGENRAYS', 'MODES', 'BROADBAND'],
        modes={'Ray': ['TL', 'RAYS', 'EIGENRAYS', 'BROADBAND'],
               'Mode': ['TL', 'MODES'],
               'OasA': ['TL'], 'OasB': ['BROADBAND']},
        columns={'Ray': ['Ray'], 'Mode': ['Mode'], 'OASES': ['OasA', 'OasB']},
        features={'Ray': {'altimetry', 'range_dependent_bathymetry',
                          'range_dependent_ssp'},
                  'Mode': {'elastic_media', 'layered_bottom'},
                  'OasA': {'elastic_media'}, 'OasB': set()},
        routes={('layered_bottom', 'Ray')},
        signatures={
            'Ray': {'step': None, 'n_beams': 0, 'angles': (-80, 80),
                    'timeout': 600.0, 'beam': 'G', 'shift': False},
            'Mode': {'c_low': None, 'c_high': None, 'timeout': 600.0},
            'Source': {'depths': gen.REQUIRED, 'kind': 'point'},
            'engines': {'timeout': 600.0},
        },
        examples={1: 'Basic run', 2: 'A second run'},
    )


def _page(kind, *rows):
    return '\n'.join(['Before.', '', f'<!-- generated: {kind} -->',
                      *rows, '<!-- /generated -->', '', 'After.', ''])


def _rows(text):
    """The table lines between the markers of a one-region page."""
    body = text.split('-->', 1)[1].split('<!-- /generated', 1)[0]
    return [line for line in body.splitlines() if line.startswith('|')]


# ── regions ─────────────────────────────────────────────────────────────────

def test_only_the_text_between_the_markers_changes(gen, facts):
    page = _page('run-modes', '| | Ray | Mode |', '|---|:--:|:--:|',
                 '| `MODES` | ✅ | ✗ |')
    new, problems = gen.regenerate(page, facts)
    assert not problems
    assert new.startswith('Before.\n\n<!-- generated: run-modes -->\n')
    assert new.endswith('<!-- /generated -->\n\nAfter.\n')
    assert '| `MODES` | ✗ | ✅ |' in new


def test_an_up_to_date_page_comes_back_unchanged(gen, facts):
    page = _page('run-modes', '| | Ray | Mode | OASES |',
                 '|---|:--:|:--:|:--:|',
                 '| `TL` | ✅ | ✅ | ✅ |', '| `RAYS` / `EIGENRAYS` | ✅ | ✗ | ✗ |',
                 '| `MODES` | ✗ | ✅ | ✗ |', '| `BROADBAND` | ✅ | ✗ | ✅ |')
    assert gen.regenerate(page, facts) == (page, [])


def test_a_marker_written_as_inline_code_opens_no_region(gen, facts):
    page = ('Mark a table with `<!-- generated: run-modes -->` and close it '
            'with `<!-- /generated -->`.\n')
    assert gen.regenerate(page, facts) == (page, [])


def test_the_regions_of_a_page_are_listed_by_what_their_marker_says(gen):
    page = (_page('defaults Ray complete', '| Name | Default |', '|---|---|')
            + 'All <!-- generated: example-count -->3<!-- /generated -->.\n'
            + 'Not `<!-- generated: features -->`.\n')
    assert gen.region_specs(page) == ['defaults Ray complete',
                                      'example-count']


def test_an_unknown_kind_and_an_unclosed_region_are_problems(gen, facts):
    _, problems = gen.regenerate(_page('colours', '| a |', '|---|'), facts)
    assert len(problems) == 1 and "unknown kind 'colours'" in problems[0]
    _, problems = gen.regenerate('<!-- generated: run-modes -->\n| a |\n',
                                 facts)
    assert len(problems) == 1 and 'never closed' in problems[0]


def test_a_marker_inside_a_fenced_block_opens_no_region(gen, facts):
    sample = ['```markdown', '<!-- generated: run-modes -->',
              '| | Ray |', '|---|:--:|', '| `MODES` | ✅ |',
              '<!-- /generated -->', '```']
    page = '\n'.join(['How a region looks:', '', *sample, '']) + _page(
        'run-modes', '| | Ray | Mode | OASES |', '|---|:--:|:--:|:--:|',
        '| `MODES` | ✅ | ✗ | ✗ |')
    new, problems = gen.regenerate(page, facts)
    assert not problems
    assert '\n'.join(sample) in new                  # the sample, untouched
    assert '| `MODES` | ✗ | ✅ | ✗ |' in new          # the region, rewritten
    # A sample that shows the opening marker alone swallows no later region.
    page = ('~~~\n<!-- generated: features -->\n~~~\n'
            'All <!-- generated: example-count -->9<!-- /generated -->.\n')
    new, problems = gen.regenerate(page, facts)
    assert not problems and '-->2<!-- /generated' in new
    assert gen.region_specs(page) == ['example-count']


def test_a_table_indented_in_a_list_keeps_its_indent(gen, facts):
    page = '\n'.join([
        '- The knobs:', '', '  <!-- generated: defaults Mode complete -->',
        '  | Name | Default |', '  |---|---|', '  | `c_low` | `1.0` |',
        '  <!-- /generated -->', ''])
    new, problems = gen.regenerate(page, facts)
    assert not problems
    assert new.splitlines()[3:7] == [
        '  | Name | Default |', '  |---|---|', '  | `c_low` | `None` |',
        '  | `c_high` | `None` |']


@pytest.mark.parametrize('kind, rows, line, what', [
    ('defaults Ray', ['| Name | Default | Meaning |', '|---|---|---|',
                      '| `step` | `None` | Step. |', 'A stray sentence.',
                      '| `beam` | `"G"` | Beam. |'], 7, 'not a table row'),
    ('defaults Ray', ['| Name | Default | Meaning |', '|---|---|---|',
                      '| `step` |'], 6, '1 cell(s)'),
    ('capabilities',
     ['| Model | Run modes | Range-dep. | Elastic | Altimetry | Broadband |',
      '|---|---|---|---|---|---|', '| **Ray** | TL |'], 6, '2 cell(s)'),
    ('examples', ['| # | Topic |', '|---|---|', '|'], 6, 'not a table row'),
])
def test_a_table_the_script_cannot_read_is_reported_with_its_line(
        gen, facts, tmp_path, capsys, kind, rows, line, what):
    """A stray line between rows, or a row short of its header: the region
    is left as written and the report names the page line."""
    page = _page(kind, *rows)
    new, problems = gen.regenerate(page, facts)
    assert new == page
    assert len(problems) == 1
    assert f'line {line}: ' in problems[0] and what in problems[0]
    _tree(tmp_path, page)
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 1
    assert f'{_PAGE}:3: {kind}: line {line}: ' in capsys.readouterr().out


# ── the ✅/✗ matrices ────────────────────────────────────────────────────────

def test_a_run_mode_matrix_gains_the_row_and_the_column_it_lacks(gen, facts):
    page = _page('run-modes', '| | Ray | Mode |', '|---|:--:|:--:|',
                 '| `TL` | ✅ | ✅ |', '| `RAYS` / `EIGENRAYS` | ✅ | ✗ |',
                 '| `MODES` | ✗ | ✅ |')
    new, problems = gen.regenerate(page, facts)
    assert not problems
    assert _rows(new) == [
        '| | Ray | Mode | OASES |', '|---|:--:|:--:|:--:|',
        '| `TL` | ✅ | ✅ | ✅ |', '| `RAYS` / `EIGENRAYS` | ✅ | ✗ | ✗ |',
        '| `MODES` | ✗ | ✅ | ✗ |', '| `BROADBAND` | ✅ | ✗ | ✅ |']


def test_a_family_column_is_the_union_of_its_programs(gen, facts):
    page = _page('run-modes', '| | Ray | Mode | OASES |',
                 '|---|:--:|:--:|:--:|', '| `TL` | ✅ | ✅ | ✗ |',
                 '| `BROADBAND` | ✅ | ✗ | ✗ |', '| `MODES` | ✗ | ✅ | ✅ |')
    new, _ = gen.regenerate(page, facts)
    assert _rows(new)[2:5] == ['| `TL` | ✅ | ✅ | ✅ |',
                               '| `BROADBAND` | ✅ | ✗ | ✅ |',
                               '| `MODES` | ✗ | ✅ | ✗ |']


def test_a_matrix_reports_what_it_cannot_write(gen, facts):
    page = _page('run-modes', '| | Ray | Wave |', '|---|:--:|:--:|',
                 '| `TL` / `MODES` | ✅ | ✅ |', '| `SPECTRA` | ✅ | ✅ |')
    new, problems = gen.regenerate(page, facts)
    text = '\n'.join(problems)
    assert "column 'Wave' names no engine" in text
    assert "row '`SPECTRA`' names no run mode" in text
    assert "Ray supports only part of `TL` / `MODES`" in text
    # What it cannot decide stays as written.
    assert '| `TL` / `MODES` | ✅ | ✅ |' in new
    assert '| `SPECTRA` | ✅ | ✅ |' in new


def test_a_feature_cell_keeps_its_footnote(gen, facts):
    page = _page('features', '| | Ray | Mode | OASES |',
                 '|---|:--:|:--:|:--:|',
                 '| Sea-surface altimetry | ✗⁹ | ✅ | ✗ |',
                 '| Elastic media (shear) | ✅ | ✗² | ✗ |')
    new, problems = gen.regenerate(page, facts)
    assert '| Sea-surface altimetry | ✅⁹ | ✗ | ✗ |' in new
    assert '| Elastic media (shear) | ✗ | ✅² | ✅ |' in new
    # The rows the page lacks are added, and reported nowhere as problems.
    assert '| Range-dep. SSP | ✅ | ✗ | ✗ |' in new
    assert not problems


def test_a_feature_carried_by_another_route_reads_as_carried(gen, facts):
    page = _page('features', '| | Ray | Mode | OASES |',
                 '|---|:--:|:--:|:--:|', '| Layered bottom | ✗¹ | ✗ | ✅ |')
    new, _ = gen.regenerate(page, facts)
    assert '| Layered bottom | ✅¹ | ✅ | ✗ |' in new


def test_a_feature_row_with_an_unknown_label_is_reported(gen, facts):
    page = _page('features', '| | Ray |', '|---|:--:|', '| Sparkle | ✅ |')
    new, problems = gen.regenerate(page, facts)
    assert any("row 'Sparkle' names no capability" in p for p in problems)
    assert '| Sparkle | ✅ |' in new


# ── the per-engine capability table ─────────────────────────────────────────

def test_the_capability_table_restates_values_and_keeps_notes(gen, facts):
    page = _page(
        'capabilities',
        '| Model | Run modes | Range-dep. | Elastic | Altimetry | Broadband |',
        '|---|---|---|---|---|---|',
        '| **Ray** | TL, RAYS | no (collapsed) | yes (`x`) | no | no |',
        '| **Mode** | TL | bathy + SSP + layers (field path) | no | yes '
        '| (a sweep) |')
    new, problems = gen.regenerate(page, facts)
    assert not problems
    assert _rows(new)[2:] == [
        '| **Ray** | TL, RAYS, EIGENRAYS, BROADBAND | bathy + SSP (collapsed) '
        '| no (`x`) | yes | yes |',
        # A Broadband cell that opens with no yes/no is hand-written.
        '| **Mode** | TL, MODES | no + layers (field path) | yes | no '
        '| (a sweep) |',
        '| **OasA** | TL | no | yes | no | no |',
        '| **OasB** | BROADBAND | no | no | no | yes |']


def test_a_capability_row_for_no_engine_is_reported(gen, facts):
    page = _page(
        'capabilities',
        '| Model | Run modes | Range-dep. | Elastic | Altimetry | Broadband |',
        '|---|---|---|---|---|---|',
        '| **Wave** | TL | no | no | no | no |')
    new, problems = gen.regenerate(page, facts)
    assert any("row '**Wave**' names no engine" in p for p in problems)
    assert '| **Wave** | TL | no | no | no | no |' in new


# ── the Default column of a parameter table ─────────────────────────────────

def _defaults(gen, facts, args, *rows, header='| Name | Default | Meaning |'):
    page = _page(f'defaults {args}', header,
                 '|' + '---|' * header.count('|', 1), *rows)
    new, problems = gen.regenerate(page, facts)
    return _rows(new)[2:], problems


def test_a_stale_default_is_restated_and_its_note_kept(gen, facts):
    rows, problems = _defaults(
        gen, facts, 'Ray',
        '| `step` | `0.5` (derived) | Ray step (m). |',
        '| `beam` | `"B"` | Beam type. |')
    assert rows == ['| `step` | `None` (derived) | Ray step (m). |',
                    "| `beam` | `'G'` | Beam type. |"]
    assert not problems


def test_a_default_that_already_says_the_value_is_kept_as_written(gen, facts):
    rows, _ = _defaults(gen, facts, 'Ray',
                        '| `angles` | `(-80.0, 80.0)` | Fan. |',
                        '| `timeout` | `6e2` | Limit (s). |',
                        '| `n_beams` | `False` | Count. |')
    assert rows == ['| `angles` | `(-80.0, 80.0)` | Fan. |',
                    '| `timeout` | `6e2` | Limit (s). |',
                    # 0 is not False: a count and a switch read differently.
                    '| `n_beams` | `0` | Count. |']


def test_a_default_cell_that_states_no_literal_is_hand_written(gen, facts):
    rows, problems = _defaults(gen, facts, 'Ray',
                               '| `step` | — | Always given. |',
                               '| — | — | Ray takes no mesh. |')
    assert rows == ['| `step` | — | Always given. |',
                    '| — | — | Ray takes no mesh. |']
    assert not problems


def test_a_row_naming_several_parameters_states_each_default(gen, facts):
    rows, _ = _defaults(gen, facts, 'Ray Mode',
                        '| `c_low`, `c_high` | `0` | Bounds. |',
                        '| `step`/`n_beams` | `None`/`None` | Sizes. |',
                        '| `step`, `shift` | `None` | Mixed. |')
    assert rows == ['| `c_low`, `c_high` | `None` | Bounds. |',
                    '| `step`/`n_beams` | `None`/`0` | Sizes. |',
                    '| `step`, `shift` | `None`, `False` | Mixed. |']


def test_a_required_parameter_and_a_dotted_name(gen, facts):
    rows, problems = _defaults(
        gen, facts, 'Source',
        '| `Source.depths` | m | `None` | Depths. |',
        '| `Source.kind` | — | *required* | Kind. |',
        header='| Parameter | Unit | Default | Meaning |')
    assert rows == ['| `Source.depths` | m | *required* | Depths. |',
                    "| `Source.kind` | — | `'point'` | Kind. |"]
    assert not problems


def test_a_row_for_a_parameter_the_code_lacks_is_reported_not_deleted(
        gen, facts):
    rows, problems = _defaults(gen, facts, 'Mode',
                               '| `c_hig` | `None` | Upper bound. |')
    assert rows == ['| `c_hig` | `None` | Upper bound. |']
    assert any('`c_hig`' in p and 'no parameter of Mode' in p
               for p in problems)


def test_parameters_that_disagree_between_the_targets_are_reported(gen,
                                                                   facts):
    facts.signatures['Mode']['step'] = 2.0
    rows, problems = _defaults(gen, facts, 'Ray Mode',
                               '| `step` | `None` | Step. |')
    assert rows == ['| `step` | `None` | Step. |']
    assert any('`step`' in p and 'Ray' in p and 'Mode' in p for p in problems)


def test_a_complete_table_gains_a_row_for_each_parameter_it_lacks(gen, facts):
    rows, problems = _defaults(
        gen, facts, 'Mode complete',
        '| `c_low` | m/s | `None` | Lower bound. |',
        header='| Parameter | Unit | Default | Meaning |')
    # ``timeout`` is every engine's, so the engines' own table lists it.
    assert rows == ['| `c_low` | m/s | `None` | Lower bound. |',
                    '| `c_high` |  | `None` |  |']
    assert not problems
    rows, _ = _defaults(gen, facts, 'engines complete',
                        header='| Parameter | Unit | Default | Meaning |')
    assert rows == ['| `timeout` |  | `600.0` |  |']


# ── the examples index ──────────────────────────────────────────────────────

def test_the_examples_index_follows_the_scripts_on_disk(gen, facts):
    page = _page('examples', '| # | Topic |', '|---|-------|',
                 '| 01 | The first one, as its author described it |',
                 '| 07 | A script that is gone |')
    new, problems = gen.regenerate(page, facts)
    assert _rows(new)[2:] == [
        '| 01 | The first one, as its author described it |',
        '| 07 | A script that is gone |',
        '| 02 | A second run |']
    assert any('row 07' in p and 'no script' in p for p in problems)


def test_the_example_count_is_written_inline(gen, facts):
    page = ('All <!-- generated: example-count -->50<!-- /generated --> '
            'runnable scripts.\n')
    new, problems = gen.regenerate(page, facts)
    assert new == ('All <!-- generated: example-count -->2<!-- /generated '
                   '--> runnable scripts.\n')
    assert not problems


# ── the command ─────────────────────────────────────────────────────────────

#: The one page of the synthetic tree; its region opens on line 3.
_PAGE = 'docs/page.md'


def _tree(tmp_path, text):
    (tmp_path / 'docs').mkdir()
    page = tmp_path / _PAGE
    page.write_text(text, encoding='utf-8')
    return page


def test_check_names_the_stale_region_and_writes_nothing(gen, facts, tmp_path,
                                                         capsys):
    stale = _page('run-modes', '| | Ray | Mode | OASES |',
                  '|---|:--:|:--:|:--:|', '| `TL` | ✅ | ✗ | ✅ |',
                  '| `RAYS` / `EIGENRAYS` | ✅ | ✗ | ✗ |',
                  '| `MODES` | ✗ | ✅ | ✗ |', '| `BROADBAND` | ✅ | ✗ | ✅ |')
    page = _tree(tmp_path, stale)
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 1
    out = capsys.readouterr().out
    assert f'{_PAGE}:3: run-modes is stale' in out
    assert '-| `TL` | ✅ | ✗ | ✅ |' in out and '+| `TL` | ✅ | ✅ | ✅ |' in out
    assert page.read_text(encoding='utf-8') == stale


def test_a_run_rewrites_the_page_and_the_check_then_passes(gen, facts,
                                                           tmp_path, capsys):
    page = _tree(tmp_path, _page('run-modes', '| | Ray |', '|---|:--:|',
                                 '| `TL` | ✗ |'))
    assert gen.main([], root=tmp_path, facts=facts) == 0
    assert '| `TL` | ✅ | ✅ | ✅ |' in page.read_text(encoding='utf-8')
    assert f'{_PAGE}:3: run-modes rewritten' in capsys.readouterr().out
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 0


@pytest.mark.parametrize('newline', ['\r\n', '\n'])
def test_a_rewritten_page_keeps_its_line_endings(gen, facts, tmp_path,
                                                 newline):
    stale = _page('run-modes', '| | Ray | Mode | OASES |',
                  '|---|:--:|:--:|:--:|', '| `MODES` | ✅ | ✅ | ✅ |')
    page = _tree(tmp_path, '')
    page.write_bytes(stale.replace('\n', newline).encode('utf-8'))
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 1
    assert gen.main([], root=tmp_path, facts=facts) == 0
    written = page.read_bytes().decode('utf-8')
    assert '| `MODES` | ✗ | ✅ | ✗ |' in written
    assert written.count(newline) == written.count('\n') > 8
    assert ('\r' in written) == (newline == '\r\n')
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 0


def test_a_problem_fails_the_run_and_the_check_alike(gen, facts, tmp_path,
                                                     capsys):
    _tree(tmp_path, _page('defaults Mode', '| Name | Default | Meaning |',
                          '|---|---|---|', '| `c_hig` | `None` | Bound. |'))
    assert gen.main([], root=tmp_path, facts=facts) == 1
    assert gen.main(['--check'], root=tmp_path, facts=facts) == 1
    assert 'no parameter of Mode' in capsys.readouterr().out


# ── against the real code ───────────────────────────────────────────────────

#: One cell of a real page made stale: (page, kind of its region, the start
#: of the row, what to replace in that row, with what).
_STALE_CELLS = [
    ('docs/models/README.md', 'run-modes', '| `MODES` |', '✅', '✗'),
    ('docs/models/README.md', 'features', '| Elastic media (shear) |',
     '✅³', '✗³'),
    ('docs/models/kraken.md', 'defaults Kraken', '| `leaky_modes` |',
     '`False`', '`True`'),
    ('DOCUMENTATION.md', 'capabilities', '| **Scooter** | COHERENT_TL',
     'COHERENT_TL, BROADBAND', 'COHERENT_TL, MODES, BROADBAND'),
    ('DOCUMENTATION.md', 'capabilities', '| **RAM** | COHERENT_TL',
     'yes (`ramsurf`)', 'no (`ramsurf`)'),
    ('DOCUMENTATION.md', 'defaults engines complete', '| `timeout` |',
     '`600.0`', '`60.0`'),
    ('DOCUMENTATION.md', 'defaults Bellhop complete', '| `beam_type` |',
     "`'G'`", "`'B'`"),
    ('DOCUMENTATION.md', 'example-count', 'All <!-- generated:',
     'example-count -->', 'example-count -->1'),
]


@pytest.mark.parametrize('page, kind, row_start, old, new', _STALE_CELLS,
                         ids=[f'{kind}-{n}' for n, (_, kind, *_)
                              in enumerate(_STALE_CELLS)])
def test_a_stale_cell_of_a_real_page_is_caught_and_rewritten(
        gen, tmp_path, capsys, page, kind, row_start, old, new):
    """A copy of the page passes the check; with one cell changed the check
    names its region and a run restores the page byte for byte."""
    copy = tmp_path / page
    copy.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'docs').mkdir(exist_ok=True)
    shutil.copy(_REPO_ROOT / page, copy)
    assert gen.main(['--check'], root=tmp_path) == 0
    text = copy.read_text(encoding='utf-8')
    row = next(line for line in text.splitlines()
               if line.startswith(row_start))
    assert old in row
    copy.write_text(text.replace(row, row.replace(old, new, 1)),
                    encoding='utf-8')
    capsys.readouterr()
    assert gen.main(['--check'], root=tmp_path) == 1
    assert f': {kind} is stale' in capsys.readouterr().out
    assert gen.main([], root=tmp_path) == 0
    assert copy.read_text(encoding='utf-8') == text


def test_the_route_read_for_bellhop_is_the_one_a_default_run_takes(gen):
    """The "Layered bottom" ✅ of Bellhop rests on a route, not on its flag:
    with ``auto_bounce`` at its constructor default a layered seabed goes
    through BOUNCE. The generator reads the default; this holds the default
    to what a run does with it."""
    import inspect
    import types
    from uacpy.models.bellhop import Bellhop
    from uacpy.models.bellhop._bounce_route import bounce_route
    from uacpy.tests.conftest import range_independent_layered_env

    facts = gen.code_facts()
    assert facts.routes == {('layered_bottom', 'Bellhop')}
    assert 'layered_bottom' not in facts.features['Bellhop']
    unset = inspect.signature(Bellhop.__init__).parameters[
        'auto_bounce'].default
    as_a_run_reads_it = Bellhop._auto_bounce.fget(
        types.SimpleNamespace(auto_bounce=unset))
    assert as_a_run_reads_it is True
    route = bounce_route(range_independent_layered_env(), None,
                         auto_bounce=as_a_run_reads_it)
    assert route is not None and route[0] == 'auto_bounce'


def test_the_code_facts_cover_every_registered_engine(gen):
    from uacpy.models._registry import ENGINES
    facts = gen.code_facts()
    names = {entry.class_name for entry in ENGINES.values()}
    assert set(facts.modes) == set(facts.features) == names
    assert names <= set(facts.signatures)
    assert {name for members in facts.columns.values()
            for name in members} == names
    assert set(facts.signatures['engines']) == {
        'executable', 'use_tmpfs', 'verbose', 'work_dir', 'cleanup',
        'timeout', 'collapse'}
    assert list(facts.signatures['run']) == [
        'run_mode', 'frequencies', 'source_waveform', 'sample_rate',
        'output_duration', 't_start']
    assert facts.examples and min(facts.examples) == 1
