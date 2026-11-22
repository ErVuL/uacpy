"""Rules about the SHAPE of the package, not the value of any number.

Each rule is narrow — a rule that cannot say precisely what is wrong is a rule
that gets suppressed — and names what it catches:

* :func:`test_no_plotter_branches_on_a_model_name` — a plotter draws what it
  is handed. A ``plot_absorption(frequencies, model='thorp')`` would both
  select a formula and draw it, a second spelling of
  ``Thorp().table(f).plot()``.
* :func:`test_no_vocabulary_is_declared_twice` — a vocabulary such as
  ``LOSS_KINDS`` is declared once: a kind added to one of two copies would
  make ``Field.max`` report the loud end while the 1-D cut drew its axis the
  other way.
* :func:`test_a_decibel_is_never_spelled_db` — ``db`` is a database and ``dB``
  is a decibel; the identifiers that keep ``db`` are real databases and are
  listed.
* :func:`test_every_refusal_pin_names_its_refusal` — a ``pytest.raises`` that
  pins the exception type alone is satisfied by any refusal of that type: a
  test built to reach one refusal stays green when another, earlier one fires
  instead.
"""
import ast
import builtins
import collections
import re
from pathlib import Path

import pytest

import uacpy
import uacpy.core.exceptions as _exceptions
import numpy as np
from uacpy.models.ram import _mpirams as ram_mpirams
from uacpy.tests._doc_gate import (
    engines_missing_from, package_python_files, _REPO_ROOT)
from uacpy.tests._internal_modules import (
    PACKAGE_INTERNAL_MODULES, PRIVATE_NAMES_ACROSS_BOUNDARIES,
    crosses_a_package, module_of, private_module, private_module_imports)

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention

_PACKAGE = Path(uacpy.__file__).resolve().parent
_SKIP = ('__pycache__', 'third_party', '/build/', '/tests/', '/examples/')


def _sources():
    """Every first-party module, excluding vendored and generated trees."""
    for path in sorted(_PACKAGE.rglob('*.py')):
        if any(part in str(path) for part in _SKIP):
            continue
        try:
            yield path, ast.parse(path.read_text(encoding='utf-8'))
        except (SyntaxError, UnicodeDecodeError):       # pragma: no cover
            continue


def _rel(path):
    return str(path.relative_to(_PACKAGE.parent))


#: Identifiers that end in ``_db`` and mean a *database*. Anything else ending
#: that way is a decibel wearing the wrong case and fails the rule.
_KNOWN_DATABASES = frozenset({
    'download_crust1_db', 'download_diesing_db', 'download_emodnet_db',
    'download_globsed_db', 'download_glodap_db', 'download_graw_db',
    'download_seaice_db', 'download_sediment_db', 'download_wind_db',
    'sediment_db',
})

#: Parameters whose value names a formula, model or backend. A plotter that
#: branches on one of these is choosing physics, not drawing it.
_SELECTOR_NAMES = frozenset({'model', 'formula', 'method', 'backend'})


def _selects_by_name(func_node, selectors):
    """Where ``func_node`` uses a selector parameter to CHOOSE something.

    Three spellings, because the rule originally saw only the first and so
    could not catch the construct its own docstring cites — a registry
    subscript is how ``plot_absorption`` would most naturally have been
    written, and reinstating it passed the suite:

    * ``model == 'thorp'`` / ``model in ('fg', …)``  — a comparison
    * ``_FORMULAS[model]``                            — a registry subscript
    * ``_FORMULAS.get(model)``                        — the same, softened

    ``model.lower()`` and ``str(model)`` wrap the name before any of these, so
    the operand is unwrapped first.
    """
    def names_a_selector(node):
        while isinstance(node, ast.Call) and node.args:
            node = node.args[0] if not isinstance(node.func, ast.Attribute) \
                else node.func.value                    # model.lower() / str(model)
        if isinstance(node, ast.Attribute):
            node = node.value
        return isinstance(node, ast.Name) and node.id.lstrip('_') in selectors

    for inner in ast.walk(func_node):
        if isinstance(inner, ast.Compare):
            if names_a_selector(inner.left):
                yield inner.lineno, 'compares'
        elif isinstance(inner, ast.Subscript):
            if names_a_selector(inner.slice):
                yield inner.lineno, 'indexes a registry with'
        elif (isinstance(inner, ast.Call)
              and isinstance(inner.func, ast.Attribute)
              and inner.func.attr in ('get', 'pop')
              and inner.args and names_a_selector(inner.args[0])):
            yield inner.lineno, 'looks up'
        elif isinstance(inner, ast.Match) and names_a_selector(inner.subject):
            yield inner.lineno, 'matches on'


def test_no_plotter_branches_on_a_model_name():
    """A ``plot_*`` function, or any method named ``plot``, may not select a
    formula by name.

    Drawing and choosing are separate jobs. When they are the same call the
    computation has no entry point of its own — the only way to get the
    numbers is to draw them — and the plotter grows a private registry nothing
    else can reach. That is what ``plot_absorption`` was.
    """
    offenders = []
    for path, tree in _sources():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # Carriers spell it ``plot``; module-level plotters ``plot_*``.
            if not (node.name.startswith('plot_') or node.name == 'plot'):
                continue
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            selectors = {a.lstrip('_') for a in args} & _SELECTOR_NAMES
            if not selectors:
                continue
            # Follow local aliases to a fixed point. The original code read
            # ``m = str(model).lower().replace('-', '_')`` and then compared
            # ``m``, so a rule watching only the parameter itself missed the
            # very construct it was written for.
            selectors = set(selectors)
            for _ in range(4):
                grown = set(selectors)
                for assign in ast.walk(node):
                    if not isinstance(assign, ast.Assign):
                        continue
                    mentioned = {n.id.lstrip('_') for n in ast.walk(assign.value)
                                 if isinstance(n, ast.Name)}
                    if mentioned & selectors:
                        grown |= {t.id for t in assign.targets
                                  if isinstance(t, ast.Name)}
                if grown == selectors:
                    break
                selectors = grown
            for lineno, how in _selects_by_name(node, selectors):
                offenders.append(f'{_rel(path)}:{lineno}: {node.name} '
                                 f'{how} a model name')
    assert not offenders, (
        'a plotter is choosing physics by name instead of drawing what it '
        'was handed:\n  ' + '\n  '.join(sorted(set(offenders))))


def _string_vocabulary(node):
    """The string vocabulary a literal collection declares, or ``None``.

    Keyed on the **members**, and for a mapping on its **keys**: a registry
    maps a vocabulary to callables, so requiring constant values made the rule
    blind to ``_FORMULAS`` — the very duplication its docstring cites. Lists
    and ``frozenset({...})`` count too; each hid a live duplication when this
    rule looked only at tuples, sets and constant-valued dicts.
    """
    if isinstance(node, ast.Call):                      # frozenset({...}), set([...])
        func = node.func
        name = getattr(func, 'id', getattr(func, 'attr', None))
        if name in ('frozenset', 'set', 'tuple', 'list') and len(node.args) == 1:
            return _string_vocabulary(node.args[0])
        return None
    if isinstance(node, (ast.Tuple, ast.Set, ast.List)):
        members = tuple(sorted(e.value for e in node.elts
                               if isinstance(e, ast.Constant)
                               and isinstance(e.value, str)))
        return members if len(members) == len(node.elts) else None
    if isinstance(node, ast.Dict):
        # A mapping is compared on its keys AND values, so only a fully
        # identical table matches another. A dict keyed by a vocabulary is a
        # payload — ``RAY_CLASS_COLOURS`` gives each bounce class a colour —
        # and is not a second copy of that vocabulary. Those are held to
        # their owner by ``TestEveryKeyedTableCoversItsVocabulary`` instead.
        pairs = tuple(sorted(
            (k.value, repr(getattr(v, 'value', ast.dump(v))))
            for k, v in zip(node.keys, node.values)
            if isinstance(k, ast.Constant) and isinstance(k.value, str)))
        return ('dict',) + pairs if len(pairs) == len(node.keys) else None
    return None


def test_no_vocabulary_is_declared_twice():
    """The same set of string members may not be declared in two modules.

    One of them is a copy, and copies drift. This covers tuples, sets, lists,
    dict keys and ``frozenset({...})``, and both plain and annotated
    assignment, because every one of those spellings has hidden a real
    duplication in this package.
    """
    seen = collections.defaultdict(set)
    for path, tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            # ``__all__`` is a re-export list: naming the same symbols as the
            # module it re-exports from is the point, not a copy.
            if any(getattr(t, 'id', None) == '__all__' for t in targets):
                continue
            members = _string_vocabulary(value)
            if members and len(members) >= 2:
                seen[members].add(_rel(path))
    duplicated = {k: v for k, v in seen.items() if len(v) > 1}
    assert not duplicated, (
        'the same vocabulary is declared in more than one module; import it '
        'from the one that owns it:\n  ' + '\n  '.join(
            f'{list(k)} in {sorted(v)}' for k, v in sorted(duplicated.items())))


@pytest.mark.style
def test_a_decibel_is_never_spelled_db():
    """``db`` is a database; ``dB`` is a decibel. No exception for the kind of
    identifier — a parameter, a variable and an attribute all read the same
    way to whoever is scanning the line."""
    offenders = []
    for path, tree in _sources():
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.arg):
                names.append((node.arg, node.lineno))
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.append((node.id, node.lineno))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Every entry in _KNOWN_DATABASES is a FUNCTION name, so the
                # whitelist is only reachable when function names are
                # inspected here.
                names.append((node.name, node.lineno))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                # self.vmin_db — an attribute, which the docstring promises to
                # cover ("a parameter, a variable and an attribute").
                names.append((node.attr, node.lineno))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.append((node.target.id, node.target.lineno))
            elif isinstance(node, ast.Call):
                # g(vmin_db=1) — the name is written at the call, so a reader
                # scanning the line sees it whether or not the callee spells
                # it correctly.
                names.extend((kw.arg, node.lineno) for kw in node.keywords
                             if kw.arg)
            for name, lineno in names:
                if name.endswith('_db') and name not in _KNOWN_DATABASES:
                    offenders.append(f'{_rel(path)}:{lineno}: {name}')
    assert not offenders, (
        'a decibel spelled _db (or a database missing from the list in this '
        'file):\n  ' + '\n  '.join(sorted(set(offenders))))


#: Engines a message could quote a measurement against, matched without case
#: on word boundaries.
_OTHER_MODELS = (r"(?i:kraken(?:c|\.exe)?|scooter|oassp|oas[tpnrs]|oases|"
                 r"ramgeo|ramsurf|rams|ram|mpirams|bellhop(?:cxx|cuda)?|"
                 r"sparc|bounce|couple07)")
#: A level, share or factor: "4 dB", "2.8 dB rms", "30 %", "3-10×".
_QUOTED_NUMBER = re.compile(
    r"\d[\d.,]*\s*(?:dB\b|%|×|x\b|times\b|-fold\b)")
#: The engine a sentence measures against: "against / than / from / off /
#: below / above / vs / versus / compared with / relative to <engine>",
#: "<n> dB of <engine>", or an engine in a sentence that says
#: "differ(s) by".
_AGAINST_A_MODEL = re.compile(
    rf"\b(?:against|than|from|off|below|above|vs\.?|versus|"
    rf"compared\s+(?:with|to)|relative\s+to)\s+(?:the\s+|a\s+)?"
    rf"\b{_OTHER_MODELS}\b"
    rf"|\d[\d.,]*\s*(?:dB|%)\s+(?:rms\s+)?of\s+(?:the\s+)?\b{_OTHER_MODELS}\b"
    rf"|\b{_OTHER_MODELS}\b(?=.*\bdiffer\w*\s+by\b)"
    rf"|\bdiffer\w*\s+by\b(?=.*\b{_OTHER_MODELS}\b)")
#: Abbreviations whose dot does not end a sentence.
_ABBREVIATIONS = re.compile(
    r"\b(e\.g|i\.e|cf|vs|etc|approx|Eqs?|[Ss]ect|ch|pp?|Fig|al)\.")


def _flat_text(node, constants, depth=0):
    """The text a string expression builds: literal parts joined across
    ``+`` and ``%``, f-string placeholders replaced by the module-level
    constant they name (``'{}'`` where they name none)."""
    if depth > 8:
        return '{}'
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool):
            return repr(node.value)
        return '{}'
    if isinstance(node, ast.JoinedStr):
        return ''.join(_flat_text(part, constants, depth + 1)
                       for part in node.values)
    if isinstance(node, ast.FormattedValue):
        return _flat_text(node.value, constants, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return (_flat_text(node.left, constants, depth + 1)
                + _flat_text(node.right, constants, depth + 1))
    if isinstance(node, (ast.Tuple, ast.List)):
        return ' '.join(_flat_text(e, constants, depth + 1) for e in node.elts)
    name = (node.id if isinstance(node, ast.Name)
            else node.attr if isinstance(node, ast.Attribute) else None)
    if name in constants:
        return _flat_text(constants[name], constants, depth + 1)
    return '{}'


@pytest.mark.style
def test_no_message_quotes_a_measurement_against_another_model():
    """A warning, refusal, notice or remedy states what the code or the
    engine does and the theory a result is read by; a number measured
    against another model belongs in the docs, labelled as an illustration.

    Every string expression in the package but its tests and examples is
    read as the text it builds — ``+`` and ``%`` joined, f-string
    placeholders replaced by the module-level constant they name —
    and each sentence of it is checked. Docstrings and bare documentation
    strings may carry such a measurement, as comments may. The check sees a
    sentence that quotes a number in dB, %, or a factor and names the other
    engine through a comparison; it cannot see a level quoted without naming
    what it was measured against, a number spelled out in words, a
    comparison split across sentences, or text assembled at run time from
    values other than module-level constants."""
    sources = list(_sources())
    constants = {}
    for _, tree in sources:
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, (ast.Constant, ast.JoinedStr,
                                                ast.BinOp))):
                constants.setdefault(node.targets[0].id, node.value)
    offenders = []
    for path, tree in sources:
        parents = {id(child): parent for parent in ast.walk(tree)
                   for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                continue
            if isinstance(node, ast.Constant) and not isinstance(node.value,
                                                                 str):
                continue
            parent = parents.get(id(node))
            # The documentation strings, and the parts of a larger string
            # expression, which is read whole at its top.
            if isinstance(parent, (ast.Expr, ast.BinOp, ast.JoinedStr,
                                   ast.FormattedValue)):
                continue
            text = _ABBREVIATIONS.sub(r'\1', _flat_text(node, constants))
            for sentence in re.split(r'(?<=[.;!?])\s+', text):
                if (_QUOTED_NUMBER.search(sentence)
                        and _AGAINST_A_MODEL.search(sentence)):
                    offenders.append(f'{_rel(path)}:{node.lineno}: '
                                     f'{sentence.strip()[:120]}')
    assert not offenders, (
        'a message quotes a measurement against another model (state the '
        'theory; put the measurement in the docs as an illustration):'
        '\n  ' + '\n  '.join(sorted(set(offenders))))


class TestKnobsNothingElseEverPasses:
    """Public parameters with no caller anywhere in the repository.

    An unused knob is not a dead one — several here are whole alternative
    input modes, and removing them on a usage count would be the mistake.
    But unused also means *unverified*, and this package has already shipped
    one that could never work: a mode-excitation `env=` called a method
    no version of uacpy has ever had, and a bare `except` turned that into a
    silent 1500 m/s.

    So these are executed rather than counted. Every one below was reported
    by an AST sweep as never passed anywhere, including tests and examples.
    """

    @staticmethod
    def _modes():
        import numpy as _np
        from uacpy.core.results.modes import Modes
        z = _np.linspace(0.0, 100.0, 51)
        k = 2 * _np.pi * 100.0 / _np.array([1600.0, 1520.0, 1450.0])
        phi = _np.stack([_np.sin((m + 1) * _np.pi * z / 100.0)
                         for m in range(3)], axis=1)
        return Modes(k=k, phi=phi, depths=z, frequencies=100.0, model='T')

    def test_modal_pressure_field_source_density_changes_the_answer(self):
        """A knob that did nothing would be worse than an absent one."""
        import numpy as _np
        kw = dict(source_depth=50.0, receiver_depths=_np.array([50.0]),
                  ranges=_np.array([1000.0]))
        modes = self._modes()
        light = float(_np.asarray(
            modes.modal_pressure_field(**kw, source_density=1.0).tl)[0, 0])
        heavy = float(_np.asarray(
            modes.modal_pressure_field(**kw, source_density=2.0).tl)[0, 0])
        assert heavy > light + 1.0, (light, heavy)

    def test_the_alternative_and_cosmetic_knobs_all_execute(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as _np
        import uacpy
        from uacpy import acoustic_signal
        from uacpy.core.results import ambiguity_field

        rng = _np.random.default_rng(0)
        t = _np.linspace(0.0, 1e-3, 64)
        x = _np.sin(2 * _np.pi * 5e3 * t)
        modes, src = self._modes(), uacpy.Source(depths=50.0,
                                                 frequencies=100.0)
        calls = {
            # a whole alternative input mode, not a toggle
            'plot_roc(pfa=, pd=)': lambda: uacpy.plot.plot_roc(
                pfa=_np.linspace(1e-3, 1.0, 20), pd=_np.linspace(0.0, 1.0, 20)),
            'cwt(w0=)': lambda: acoustic_signal.cwt(x, 1e6, w0=8.0),
            'wigner_ville(analytic=)': lambda: acoustic_signal.wigner_ville(
                x, 1e6, analytic=False),
            'plot_mode_excitation(dynamic_range_dB=)': lambda: uacpy.plot.plot_mode_excitation(
                modes.excitation_pattern(src, sound_speed=1500.0),
                dynamic_range_dB=30.0),
            'plot_mode_excitation(show_array_factor=)':
                lambda: uacpy.plot.plot_mode_excitation(
                    modes.excitation_pattern(src, sound_speed=1500.0),
                    show_array_factor=False),
            'plot_matched_field(mark_peak=)': lambda: uacpy.plot.plot_matched_field(
                ambiguity_field(
                    _np.abs(rng.normal(size=(15, 20))) + 1e-6,
                    {'depth': _np.linspace(0.0, 100.0, 15),
                     'range': _np.linspace(0.0, 5e3, 20)},
                    reference_unit='1'),
                mark_peak=False),
        }
        for label, call in calls.items():
            try:
                call()
            except Exception as exc:                    # pragma: no cover
                pytest.fail(f'{label} raised {type(exc).__name__}: {exc}')
            finally:
                plt.close('all')


class TestEveryKeyedTableCoversItsVocabulary:
    """A table keyed by a vocabulary must key on all of it, and only it.

    These are not duplicates — `RAY_CLASS_COLOURS` gives each bounce class a
    colour, which is a payload the vocabulary does not carry — so the
    duplicate-vocabulary rule leaves them alone. The risk is the other one:
    a member added to the vocabulary and not to a table keyed by it, which
    surfaces as a `KeyError` on whichever input reaches the gap first, or
    worse as a silently skipped case.

    Each pair below is measured equal today. The assertion is equality rather
    than containment so growth on either side is caught, in whichever module
    it happens.
    """

    @staticmethod
    def _pairs():
        from uacpy.acoustic_signal.gathers import _RADON_KINDS
        from uacpy.acoustic_signal.spectral import _SPECTRAL_SCALINGS
        from uacpy.core.results.rays import _BOUNCE_KINDS
        from uacpy.core.source import VALID_SOURCE_TYPES
        from uacpy.data.sound_speed import _GRIDS
        from uacpy.data.woa23_local import _CODE
        from uacpy.io.bellhop_writer import _VALID_BEAM_TYPES
        from uacpy.io.oalib_writer import SOURCE_TYPE_CODE
        from uacpy.models.bellhop._tables import (_BEAM_TYPE_RUN_TYPES,
                                                  _INFLUENCE_ROUTINE)
        from uacpy.visualization.style import RAY_CLASS_COLOURS
        from uacpy.acoustic_signal._results import POWER_UNITS
        from uacpy.visualization.plots.signal import (
            _HISTOGRAM_KIND, _RADON_AXIS, _SCALING_KIND)
        return [
            ('rays._BOUNCE_KINDS', _BOUNCE_KINDS,
             'style.RAY_CLASS_COLOURS', RAY_CLASS_COLOURS),
            ('source.VALID_SOURCE_TYPES', VALID_SOURCE_TYPES,
             'oalib_writer.SOURCE_TYPE_CODE', SOURCE_TYPE_CODE),
            ('estimate._SPECTRAL_SCALINGS', _SPECTRAL_SCALINGS,
             '_results.POWER_UNITS', POWER_UNITS),
            ('estimate._SPECTRAL_SCALINGS', _SPECTRAL_SCALINGS,
             'signal._SCALING_KIND', _SCALING_KIND),
            ('estimate._SPECTRAL_SCALINGS', _SPECTRAL_SCALINGS,
             'signal._HISTOGRAM_KIND', _HISTOGRAM_KIND),
            ('arrays._RADON_KINDS', _RADON_KINDS,
             'signal._RADON_AXIS', _RADON_AXIS),
            ('bellhop_writer._VALID_BEAM_TYPES', _VALID_BEAM_TYPES,
             'bellhop._tables._BEAM_TYPE_RUN_TYPES', _BEAM_TYPE_RUN_TYPES),
            ('bellhop_writer._VALID_BEAM_TYPES', _VALID_BEAM_TYPES,
             'bellhop._tables._INFLUENCE_ROUTINE', _INFLUENCE_ROUTINE),
            ('sound_speed._GRIDS', _GRIDS, 'woa23_local._CODE', _CODE),
        ]

    def test_each_table_keys_on_exactly_its_vocabulary(self):
        mismatched = []
        for vocab_name, vocab, table_name, table in self._pairs():
            stray = set(table) - set(vocab)
            missing = set(vocab) - set(table)
            if stray or missing:
                mismatched.append(
                    f'{table_name} vs {vocab_name}: '
                    f'stray={sorted(stray)} missing={sorted(missing)}')
        assert not mismatched, '\n  '.join([''] + mismatched)


class TestEveryCollapseMethodReachesAnImplementation:
    """The model layer's collapse registry and the carriers must agree.

    ``PropagationModel.__init__`` validates ``collapse=`` against
    ``VALID_COLLAPSE_METHODS`` so a bad method fails at construction rather
    than from inside a writer at ``run()``-time. That promise holds only
    while every method the registry lists is one the carrier actually
    implements: a method accepted at construction and refused by the carrier
    raises from a class the user never named, after the run has started.

    ``VALID_COLLAPSE_METHODS`` is now built from the carriers' own
    vocabularies, so the two sides cannot disagree by construction. This
    gate covers the half that construction cannot: that each carrier's
    *implementation* still accepts every method its vocabulary names. A
    branch deleted from a ladder is invisible to the registry.
    """

    @staticmethod
    def _range_dependent_ssp():
        from uacpy.core.ssp import SoundSpeedProfile
        return SoundSpeedProfile(depths=[0.0, 100.0],
                                 sound_speed=[[1500.0, 1510.0], [1490.0, 1495.0]],
                                 ranges=[0.0, 1000.0])

    @staticmethod
    def _range_dependent_surface():
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.surface import Surface
        return Surface(nodes=[
            BoundaryProperties(acoustic_type='half-space', sound_speed=340.0,
                               density=0.0012, attenuation=0.0,
                               roughness=r)
            for r in (0.0, 0.5)],
            ranges=[0.0, 1000.0])

    @staticmethod
    def _range_dependent_bottom():
        from uacpy.core.bottom import Bottom
        # Half-spaces, not layer stacks: 'mean' over a layered bottom is
        # undefined by design (a stack cannot be averaged) and refuses with
        # its own message, which is a property of the *input*, not of the
        # vocabulary this gate measures.
        return Bottom.from_halfspaces(
            ranges=[0.0, 1000.0], sound_speed=[1600.0, 1700.0],
            density=[1.9, 2.0], attenuation=[0.5, 0.6])

    @staticmethod
    def _layered_column():
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        from uacpy.core.bottom import SeabedColumn
        return SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                  density=1.8, attenuation=0.3)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1800.0, density=2.0,
                                         attenuation=0.5))

    def _cases(self):
        """``(registry key, description, call)`` per carrier-backed key.

        ``'altimetry'`` and ``'elastic'`` are absent on purpose: both are
        implemented inside ``models/base.py`` itself rather than on a
        carrier, so there is no second layer for them to drift from.
        """
        from uacpy.core.environment import Environment
        env = Environment(name='slope',
                          bathymetry=[(0.0, 100.0), (1000.0, 200.0)])
        ssp = self._range_dependent_ssp()
        surface = self._range_dependent_surface()
        bottom = self._range_dependent_bottom()
        column = self._layered_column()
        return [
            ('bathymetry', 'Bathymetry.collapse_range',
             env.bathymetry.collapse_range),
            ('ssp', 'SoundSpeedProfile.collapse_range', ssp.collapse_range),
            ('surface', 'Surface.collapse_range', surface.collapse_range),
            ('bottom_range', 'Bottom.collapse_range',
             lambda m: bottom.collapse_range(m)),
            ('bottom_layers', 'SeabedColumn.collapse_layers', column.collapse_layers),
        ]

    def test_each_carrier_accepts_every_method_the_registry_lists(self):
        from uacpy.models._projection import VALID_COLLAPSE_METHODS
        refused = []
        for key, who, call in self._cases():
            for method in sorted(VALID_COLLAPSE_METHODS[key]):
                try:
                    call(method)
                except Exception as exc:          # noqa: BLE001 — reported
                    refused.append(
                        f"collapse[{key!r}]={method!r} is accepted by "
                        f"PropagationModel but {who} raises "
                        f"{type(exc).__name__}: {exc}")
        assert not refused, '\n  '.join([''] + refused)

    @staticmethod
    def _degenerate_cases():
        """The same carriers with nothing to reduce.

        Every fixture above is range-*dependent*, which is the branch that
        reaches the reducing code — and it is not the branch most callers
        are on. A guard placed after the "nothing to reduce" early return
        accepts any string on a 1-D profile and refuses it on a 2-D one, so
        a typo surfaces only when the user moves to a range-dependent
        environment. That is the case this covers.
        """
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.bottom import Bottom, SeabedColumn
        from uacpy.core.environment import Environment
        from uacpy.core.ssp import SoundSpeedProfile
        from uacpy.core.surface import Surface
        flat = Environment(name='flat', bathymetry=100.0)
        return [
            ('bathymetry', 'Bathymetry.collapse_range',
             flat.bathymetry.collapse_range),
            ('ssp', 'SoundSpeedProfile.collapse_range',
             SoundSpeedProfile(depths=[0.0, 100.0],
                               sound_speed=[1500.0, 1480.0]).collapse_range),
            ('surface', 'Surface.collapse_range',
             Surface(nodes=[
                 BoundaryProperties(acoustic_type='vacuum')]).collapse_range),
            ('bottom_range', 'Bottom.collapse_range',
             Bottom.from_halfspaces(ranges=[0.0], sound_speed=[1600.0],
                                    density=[1.9],
                                    attenuation=[0.5]).collapse_range),
            # A column with no layers is a pure half-space: the degenerate
            # case for flattening a stack, and the fifth key, so this gate
            # covers the same five as _cases rather than four of them.
            ('bottom_layers', 'SeabedColumn.collapse_layers',
             SeabedColumn(layers=[], halfspace=BoundaryProperties(
                 acoustic_type='half-space', sound_speed=1800.0,
                 density=2.0, attenuation=0.5)).collapse_layers),
        ]

    def test_a_carrier_with_nothing_to_reduce_refuses_a_stranger(self):
        """A typo must not wait for a range-dependent environment to show up."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.models._projection import VALID_COLLAPSE_METHODS
        accepted = []
        for key, who, call in self._degenerate_cases():
            stranger = 'not_a_collapse_method'
            assert stranger not in VALID_COLLAPSE_METHODS[key]
            try:
                call(stranger)
            except ConfigurationError:
                continue
            accepted.append(f"{who} accepted {stranger!r} when there was "
                            f"nothing to reduce")
        assert not accepted, '\n  '.join([''] + accepted)

    def test_a_carrier_with_nothing_to_reduce_accepts_each_listed_method(self):
        """And the guard must not have overshot into refusing real ones."""
        from uacpy.models._projection import VALID_COLLAPSE_METHODS
        refused = []
        for key, who, call in self._degenerate_cases():
            for method in sorted(VALID_COLLAPSE_METHODS[key]):
                try:
                    call(method)
                except Exception as exc:      # noqa: BLE001 — reported
                    refused.append(f"{who}({method!r}) raised "
                                   f"{type(exc).__name__}: {exc}")
        assert not refused, '\n  '.join([''] + refused)

    def test_each_carrier_refuses_a_method_the_registry_does_not_list(self):
        """Silence above must mean "accepted", never "accepts anything"."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.models._projection import VALID_COLLAPSE_METHODS
        accepted = []
        for key, who, call in self._cases():
            stranger = 'not_a_collapse_method'
            assert stranger not in VALID_COLLAPSE_METHODS[key]
            try:
                call(stranger)
            except ConfigurationError:
                continue
            accepted.append(f"{who} accepted {stranger!r}")
        assert not accepted, '\n  '.join([''] + accepted)


class TestEveryDrawableTypeNamesItsPlotter:
    """Every type that draws itself names its plotter on the class: a
    ``Result`` subclass and a carrier in ``_plotter`` (a ``Field`` choosing
    among its views in ``_plotter_name``), a signal result in ``_plotter`` or
    in its own ``_plotter_name``. ``plot_result``, ``plot_carrier`` and every
    ``.plot()`` look that name up in :mod:`uacpy.visualization.plots`, so a
    name that is not a plotter there would fail only when an object of the
    type is drawn; these tests fail on the declaration.

    ``_draws_env`` says whether the view takes ``env=``. It is checked
    against the plotter's own signature both ways: a type cannot promise an
    environment its plotter cannot accept, nor have ``env=`` refused for a
    plotter that draws one.
    """

    @staticmethod
    def _result_types():
        """Every importable ``Result`` subclass except the base and the
        stack. ``ResultStack``'s slabs are drawn one at a time, so it is
        refused before any lookup."""
        import uacpy.core.results as results_pkg
        from uacpy.core.results import Result, ResultStack
        return {name: obj for name in dir(results_pkg)
                if isinstance(obj := getattr(results_pkg, name), type)
                and issubclass(obj, Result)
                and obj not in (Result, ResultStack)}

    @staticmethod
    def _carriers():
        """Every class :mod:`uacpy.core` exports with a ``plot`` method that
        is not a result: the carriers :func:`plot_carrier` draws."""
        import uacpy.core as core
        from uacpy.core.results import Result
        return {name: obj for name in core.__all__
                if isinstance(obj := getattr(core, name), type)
                and callable(getattr(obj, 'plot', None))
                and not issubclass(obj, Result)}

    @staticmethod
    def _self_drawing_types():
        """Every public class of the signal, comms, noise and sonar packages
        (and the package root) that names a plotter in a ``_plotter``
        attribute, results apart."""
        import importlib
        from uacpy.core.results import Result
        found = {}
        for mod_name in ('uacpy', 'uacpy.acoustic_signal', 'uacpy.comms',
                         'uacpy.noise', 'uacpy.sonar', 'uacpy.data'):
            mod = importlib.import_module(mod_name)
            for name in getattr(mod, '__all__', ()):
                obj = getattr(mod, name, None)
                if (isinstance(obj, type) and hasattr(obj, '_plotter')
                        and not issubclass(obj, Result)):
                    found[name] = obj
        return found

    @staticmethod
    def _returned_names(cls):
        """The plotter names every ``_plotter_name`` on ``cls``'s MRO can
        return: each string a ``return`` gives (either branch of a
        conditional expression), and ``cls._plotter`` where it returns
        ``self._plotter``."""
        import inspect
        import textwrap

        def given(expr):
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                return {expr.value}
            if isinstance(expr, ast.IfExp):
                return given(expr.body) | given(expr.orelse)
            if isinstance(expr, ast.Attribute) and expr.attr == '_plotter':
                return {cls._plotter}
            return set()

        names = set()
        for klass in cls.__mro__:
            fn = klass.__dict__.get('_plotter_name')
            if fn is None:
                continue
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Return) and node.value is not None:
                    names |= given(node.value)
        names.discard('')
        return names

    def test_the_discovery_walks_find_the_known_drawable_types(self):
        """Silence must mean "they all name a plotter", never "nothing was
        discovered"."""
        results, carriers = self._result_types(), self._carriers()
        drawing = self._self_drawing_types()
        assert len(results) >= 8, sorted(results)
        assert {'Field', 'Rays', 'Arrivals', 'Modes'} <= set(results)
        assert len(carriers) >= 5, sorted(carriers)
        assert {'Environment', 'SoundSpeedProfile', 'Bathymetry'} <= set(
            carriers)
        assert len(drawing) >= 15, sorted(drawing)
        assert {'SpectralEstimate', 'FKResult', 'WenzNoise',
                'BathyGrid'} <= set(drawing)

    def test_every_named_plotter_is_a_plotter_of_the_package(self):
        from uacpy.visualization import plots
        wrong = []
        types = {**self._result_types(), **self._carriers(),
                 **self._self_drawing_types()}
        for type_name, cls in sorted(types.items()):
            names = self._returned_names(cls)
            if getattr(cls, '_plotter', ''):
                names.add(cls._plotter)
            if not names:
                wrong.append(f'{type_name} names no plotter')
            for name in sorted(names):
                if not callable(getattr(plots, name, None)):
                    wrong.append(f'{type_name} names {name!r}, which is not '
                                 f'a plotter of uacpy.visualization.plots')
                elif not name.startswith('_') and name not in plots.__all__:
                    wrong.append(f'{type_name} names {name!r}, which '
                                 f'uacpy.plot does not export')
        assert not wrong, '\n  '.join([''] + wrong)

    def test_every_result_and_carrier_declares_its_plotter(self):
        """A result and a carrier each declare ``_plotter`` on the class, and
        a carrier is a ``CarrierExport``, the type :func:`plot_carrier`
        draws."""
        from uacpy.core._export import CarrierExport
        missing = [name for name, cls in {**self._result_types(),
                                          **self._carriers()}.items()
                   if not getattr(cls, '_plotter', '')]
        assert not missing, missing
        not_carriers = [name for name, cls in self._carriers().items()
                        if not issubclass(cls, CarrierExport)]
        assert not not_carriers, not_carriers

    @staticmethod
    def _takes_env(plotter):
        import inspect
        params = inspect.signature(plotter).parameters
        return 'env' in params, any(p.kind is inspect.Parameter.VAR_KEYWORD
                                    for p in params.values())

    def _check_env(self, label, plotter_name, draws_env, wrong):
        from uacpy.visualization import plots
        named, sink = self._takes_env(getattr(plots, plotter_name))
        if draws_env and not (named or sink):
            wrong.append(f'{label}: draws an environment but {plotter_name} '
                         f'has no env parameter')
        if not draws_env and named:
            wrong.append(f'{label}: draws no environment but {plotter_name} '
                         f'names an env parameter, so env= is refused for a '
                         f'plotter that accepts it')

    def test_draws_env_iff_the_plotter_takes_env(self):
        """A type whose ``_draws_env`` is a class attribute is checked
        against ``_plotter`` and every other view its ``_plotter_name`` can
        pick, since the one flag answers for each. A type that computes it
        (a property, as ``Field`` and ``VectorField`` do, whose view depends
        on what they hold) is checked per view, on one sample per view it
        can pick (:meth:`_views`): read on the class, the property is a
        truthy object whatever it returns, so the class-level check would
        pass it whatever its views take."""
        import inspect
        views = self._views()
        wrong = []
        for name, cls in sorted(self._result_types().items()):
            if not isinstance(inspect.getattr_static(cls, '_draws_env'),
                              property):
                for plotter in sorted(self._returned_names(cls)
                                      | {cls._plotter}):
                    self._check_env(name, plotter, cls._draws_env, wrong)
                continue
            if cls not in views:
                wrong.append(f'{name}: _draws_env is computed per view, and '
                             f'no sample of its views is built to check it '
                             f'on')
                continue
            for label, result in views[cls].items():
                self._check_env(f'{name} ({label})', result._plotter_name(),
                                result._draws_env, wrong)
        assert not wrong, '\n  '.join([''] + wrong)

    def _views(self):
        """One sample per view, for each type that picks its view by what
        it holds."""
        from uacpy.core.results import Field, VectorField
        return {Field: self._field_views(), VectorField: self._vector_views()}

    @staticmethod
    def _field_views():
        """One field per view ``Field._plotter_name`` picks."""
        from uacpy.core.results import Field
        depth, rng = np.array([10.0, 20.0]), np.array([100.0, 200.0, 300.0])
        plane = {'depth': depth, 'range': rng}
        ranges = np.geomspace(5.0, 5000.0, 60)
        sel = Field(data=(200.0 - 20.0 * np.log10(ranges))[None, :],
                    coords={'depth': np.array([10.0]), 'range': ranges},
                    kind='sound_exposure', unit='dB')
        return {
            'pressure plane': Field(data=np.ones((2, 3)) + 0j, coords=plane,
                                    kind='pressure', unit='Pa'),
            'source-depth panels': Field(
                data=np.ones((2, 2, 3)) + 0j,
                coords={'source_depth': np.array([5.0, 15.0]), **plane},
                kind='pressure', unit='Pa'),
            'track plan view': sel.track_exposure(
                np.arange(-500.0, 501.0, 100.0),
                closest_approach=np.linspace(10.0, 2000, 12),
                along=np.linspace(-1500.0, 1500.0, 13)),
            'signal excess': Field(data=np.ones((2, 3)), coords=plane,
                                   kind='signal_excess', unit='dB'),
            'detection probability': Field(data=np.full((2, 3), 0.5),
                                           coords=plane,
                                           kind='probability_of_detection',
                                           unit='1'),
            'ambiguity plane': Field(data=np.zeros((2, 3)), coords=plane,
                                     kind='ambiguity', unit='dB'),
            'difference map': Field(data=np.zeros((2, 3)), coords=plane,
                                    kind='difference', unit='dB'),
        }

    def test_the_field_samples_cover_every_view(self):
        """Each view ``Field._plotter_name`` can return is picked by one
        sample above, so the env check covers every Field view."""
        from uacpy.core.results import Field
        picked = [f._plotter_name() for f in self._field_views().values()]
        assert sorted(picked) == sorted(self._returned_names(Field)), picked

    @staticmethod
    def _vector_views():
        """One vector per view ``VectorField._plotter_name`` picks."""
        from uacpy.core.results import Field, VectorField
        plane = {'depth': np.array([10.0, 20.0]),
                 'range': np.array([100.0, 200.0, 300.0])}

        def velocity(coords, data, frame='cylindrical'):
            names = ('radial', 'vertical') if frame == 'cylindrical' else (
                'x', 'y', 'z')
            parts = {'pressure': Field(data=data, coords=coords,
                                       kind='pressure', unit='Pa')}
            for name in names:
                parts[name] = Field(data=data * 1e-6, coords=coords,
                                    kind=f'velocity_{name}', unit='m/s')
            return VectorField(parts, frame=frame)

        time = {'time': np.linspace(0.0, 0.1, 50)}
        return {
            'velocity map': velocity(plane, np.ones((2, 3)) + 1j),
            'intensity map': velocity(plane, np.ones((2, 3)) + 1j).intensity(),
            'sensor traces': velocity(time, np.sin(time['time'] * 60.0),
                                      frame='sensor'),
        }

    def test_the_vector_samples_cover_every_view(self):
        """Each view ``VectorField._plotter_name`` can return is picked by
        one sample above, so the env check covers every vector view."""
        from uacpy.core.results import VectorField
        picked = [v._plotter_name() for v in self._vector_views().values()]
        assert sorted(picked) == sorted(
            self._returned_names(VectorField)), picked


class TestEveryResultCarrierCanDrawItself:
    """``result = compute(...)`` then ``fig, ax = result.plot()``, everywhere.

    Every public named carrier a measurement returns has a ``.plot()`` that
    delegates to the plotter drawing it, so a reader need not know which
    plotter takes which arrays in which order. The plotter still takes
    arrays — ``.plot()`` is the one obvious way, not the only way. A carrier
    without one is listed in ``_CARRIERS_WITHOUT_PLOTTER`` with the reason.
    """

    #: Carriers with no plotter in the package, and the reason. A name here
    #: is a statement that nothing draws it, not that nothing should.
    _CARRIERS_WITHOUT_PLOTTER = {
        'NoiseComponents': 'a view of the five WenzNoise terms; WenzNoise '
                           'itself plots them, together or alone',
        'DataProvenance': 'attribution metadata, not a measurement',
        'JanusReception': 'a decode: 64 bits and a CRC verdict; the '
                          'detection statistic it carries is drawn by no '
                          'plotter in the package',
        'Snapshots': 'an intermediate on the way to a covariance; what you '
                     'draw is the covariance or the beam surface it feeds, '
                     'and neither is this carrier',
        'Warped': 'an intermediate on the way back through unwarp_signal; '
                  'what you read is its spectrogram, a result of its own',
        'AlongTrack': 'a fetched quantity at transect waypoints; '
                      'plot_environment(sea_ice=...) draws a sea-ice one, no '
                      'plotter takes the record on its own',
        'TSProfile': 'temperature/salinity columns; what is drawn is the '
                     'sound-speed profile computed from them',
        'ArgoProfile': 'one cast\'s temperature/salinity columns; as '
                       'TSProfile, the sound-speed profile computed from it '
                       'is what plots',
        'PHProfile': 'a pH column, an input of the absorption laws; no '
                     'plotter draws it',
        'SeaStateRecord': 'one point\'s sea state: scalars, no axis to draw',
        'SeabedSample': 'one seabed record at a point: scalars, no axis to '
                        'draw',
        'Crust1Profile': 'a layered column that becomes a seabed, which '
                         'plot_environment and plot_bottom_properties draw; '
                         'no plotter takes the record on its own',
    }

    @staticmethod
    def _public_carriers():
        """Every public named-tuple carrier and ``Result`` subclass.

        Structural, not by name: a carrier is a public class that is either
        a ``namedtuple`` (it has ``_fields``) or a ``Result`` subclass. A
        name-based rule would miss ``ComplexCepstrum`` and ``ChannelTaps``,
        neither of which is called a Result.
        """
        import importlib
        import inspect
        from uacpy.core._export import ExportRecord
        from uacpy.core.results._base import Result
        found = {}
        for mod_name in ('uacpy', 'uacpy.acoustic_signal', 'uacpy.comms',
                         'uacpy.noise', 'uacpy.sonar', 'uacpy.core.results',
                         'uacpy.data'):
            mod = importlib.import_module(mod_name)
            for attr in getattr(mod, '__all__', ()):
                obj = getattr(mod, attr, None)
                if not inspect.isclass(obj):
                    continue
                # The data layer's fetched records (BathyGrid, TSProfile …)
                # are carriers too: what a fetcher returns.
                is_carrier = (issubclass(obj, tuple)
                              and hasattr(obj, '_fields')) or (
                                  issubclass(obj, Result) and obj is not Result
                              ) or (mod_name == 'uacpy.data'
                                    and issubclass(obj, ExportRecord))
                if is_carrier:
                    found[attr] = obj
        return found

    def test_the_discovery_walk_finds_the_known_carriers(self):
        """Silence must mean "they all plot", never "none were found"."""
        found = self._public_carriers()
        assert len(found) >= 15, sorted(found)
        for expect in ('SpectralEstimate', 'FKResult', 'ComplexCepstrum',
                       'Field', 'ChannelTaps', 'BathyGrid'):
            assert expect in found, (expect, sorted(found))

    def test_each_one_has_a_plot_method(self):
        missing = [name for name, cls in self._public_carriers().items()
                   if not hasattr(cls, 'plot')
                   and name not in self._CARRIERS_WITHOUT_PLOTTER]
        assert not missing, (
            f'result carrier(s) with no .plot(): {sorted(missing)}. Add one '
            f'delegating to the plotter that draws it, or record in '
            f'_CARRIERS_WITHOUT_PLOTTER why nothing does.')

    def test_the_exemptions_are_real(self):
        """An exemption naming a carrier that *does* plot is stale, and an
        exemption for a name that no longer exists is worse — it would
        silently excuse a future carrier that reused the name."""
        carriers = self._public_carriers()
        for name in self._CARRIERS_WITHOUT_PLOTTER:
            if name in carriers:
                assert not hasattr(carriers[name], 'plot'), (
                    f'{name} has a .plot() but is listed as having no '
                    f'plotter — drop it from _CARRIERS_WITHOUT_PLOTTER')

    def test_plot_returns_a_figure_and_an_axis(self):
        """The shape the whole package promises, measured on one carrier of
        each construction: a plain namedtuple subclass, a namedtuple with
        attributes, and a non-tuple carrier."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        import uacpy
        from uacpy import acoustic_signal as sig

        fs = 2000.0
        x = np.sin(2 * np.pi * 200 * np.arange(1024) / fs)
        panel = np.stack([np.roll(x, 3 * i) for i in range(8)], axis=1)
        for carrier in (sig.spectrogram(x, fs),
                        sig.fk_transform(panel, fs, 1.0),
                        uacpy.Thorp().table(np.array([1e2, 1e3, 1e4]))):
            out = carrier.plot()
            try:
                assert isinstance(out, tuple) and len(out) == 2, (
                    f'{type(carrier).__name__}.plot() returned {out!r}')
            finally:
                plt.close('all')


class TestBothSpellingsOfAPlotAgree:
    """``carrier.plot()`` and ``plot_x(carrier)`` must be the same call.

    ``.plot()`` is the one obvious way; the free plotter is the one that
    still takes bare arrays, for numbers that did not come from uacpy. Both
    have to exist and they have to draw the same thing, or the convenience
    method becomes a second, subtly different renderer. A plotter that
    declares the other arrays as required positionals would refuse its own
    carrier — ``plot_spectrogram(result)`` a ``TypeError`` from the signature
    before any code ran.
    """

    @staticmethod
    def _plotted_result_classes():
        """Every ``PlottedResult`` subclass, found by enumeration.

        ``uacpy.acoustic_signal`` loads its submodules lazily, so each one
        is imported first: without that, ``__subclasses__()`` sees only the
        carriers some earlier import happened to load."""
        import importlib
        import pkgutil
        import uacpy.acoustic_signal
        import uacpy.comms
        import uacpy.noise
        import uacpy.sonar
        from uacpy.acoustic_signal._results import PlottedResult
        for package in (uacpy.acoustic_signal, uacpy.comms, uacpy.noise,
                        uacpy.sonar):
            for module in pkgutil.iter_modules(package.__path__):
                importlib.import_module(f'{package.__name__}.{module.name}')
        found, todo = set(), [PlottedResult]
        while todo:
            for sub in todo.pop().__subclasses__():
                found.add(sub)
                todo.append(sub)
        return found

    @staticmethod
    def _builders():
        """One way to build each carrier, keyed by class name, with the free
        plotter that draws it: ``(build, plotter, kwargs)``."""
        import numpy as np
        from uacpy import acoustic_signal as sig, comms, sonar
        fs = 2000.0
        x = np.sin(2 * np.pi * 200 * np.arange(1024) / fs)
        y = np.convolve(x, [1.0, 0.5, -0.25])[:x.size]
        panel = np.stack([np.roll(x, 3 * i) for i in range(8)], axis=1)
        moveout = np.linspace(-1e-3, 1e-3, 21)
        noise_x = np.random.default_rng(0).standard_normal(8 * 2048)
        positions = 0.75 * np.arange(8)
        welch = sig.welch(x, fs)
        return {
            'SpectralEstimate': (lambda: sig.welch(x, fs), 'plot_psd', {}),
            'ProbabilisticSpectralEstimate': (
                lambda: sig.probabilistic_welch(noise_x, fs,
                                                segment_duration=0.5,
                                                nperseg=256),
                'plot_ppsd', {}),
            'BandLevels': (
                lambda: sig.band_levels(welch.power, welch.frequencies,
                                        band_type='octave', ref=1.0),
                'plot_band_levels', {}),
            'SpectrogramResult': (lambda: sig.spectrogram(x, fs),
                                  'plot_spectrogram', {}),
            'STFTResult': (lambda: sig.stft(x, fs), 'plot_spectrogram', {}),
            'CWTResult': (lambda: sig.cwt(x, fs), 'plot_cwt', {}),
            'WignerVilleResult': (lambda: sig.wigner_ville(x[:256], fs),
                                  'plot_wigner_ville', {}),
            'ComplexCepstrum': (lambda: sig.complex_cepstrum(x),
                                'plot_cepstrum', {}),
            'Cepstrum': (lambda: sig.cepstrum(x, sample_rate=fs),
                         'plot_cepstrum', {}),
            'CQTResult': (lambda: sig.constant_q_transform(x, fs),
                          'plot_constant_q_transform', {}),
            'CQSpectrogramResult': (lambda: sig.constant_q_spectrogram(x, fs),
                                    'plot_constant_q_spectrogram', {}),
            'AmbiguityResult': (lambda: sig.ambiguity_function(x[:256], fs),
                                'plot_ambiguity', {}),
            'FKResult': (lambda: sig.fk_transform(panel, fs, 1.0),
                         'plot_fk', {}),
            'TauPResult': (lambda: sig.taup_transform(panel, fs, 1.0),
                           'plot_taup', {}),
            'RadonResult': (lambda: sig.radon_transform(panel, fs, 1.0,
                                                        moveout=moveout * 1e-3,
                                                        kind='parabolic'),
                            'plot_radon', {}),
            'FRFResult': (lambda: sig.frf_welch(x, y, fs, nperseg=256),
                          'plot_frf', {}),
            'BeamformedField': (
                lambda: sig.beamform_field(
                    np.exp(1j * np.arange(8) * 0.3), positions,
                    np.linspace(-60.0, 60.0, 13), 1000.0),
                'plot_beam_power', {}),
            'BerCurve': (
                lambda: comms.ber_sweep('bpsk', [0.0, 4.0], n_bits=2000,
                                        rng=np.random.default_rng(1)),
                'plot_ber_curve', {}),
            'DopplerEstimate': (
                lambda: comms.estimate_doppler_scale(
                    x, x, np.linspace(-2e-3, 2e-3, 21)),
                'plot_doppler_ambiguity', {}),
            'JanusDetection': (
                lambda: comms.janus_detect(np.concatenate([
                    np.zeros(800), comms.janus_transmit(
                        comms.JanusPacket(), sample_rate=48000.0)]),
                    48000.0),
                'plot_sync_metric', {}),
            'BerTheory': (lambda: comms.ber_theory_curve('qpsk', [0.0, 4.0]),
                          'plot_ber_curve', {}),
            'ChannelResponse': (
                lambda: sig.channel_response([1.0, 0.5j, -0.25], fs),
                'plot_channel_response', {}),
            'RocCurve': (lambda: sonar.roc_curve(2.0, n_points=16),
                         'plot_roc', {}),
        }

    @classmethod
    def _cases(cls):
        import numpy as np
        import uacpy
        from uacpy import noise
        f = np.array([100.0, 1000.0, 10000.0])
        cases = [(build(), plotter, kwargs)
                 for build, plotter, kwargs in cls._builders().values()]
        # Carriers that are not PlottedResults but plot themselves the same way.
        return cases + [
            (uacpy.Thorp().table(f), 'plot_absorption', {}),
            (noise.WenzNoise(f, wind_speed_kn=15.0), 'plot_wenz', {}),
        ]

    def test_every_plotted_result_has_a_case(self):
        """The case list is checked against the classes themselves, so a new
        carrier cannot be left out of the two tests below unnoticed."""
        classes = {klass.__name__ for klass in self._plotted_result_classes()}
        assert len(classes) >= 17, sorted(classes)
        missing = classes - set(self._builders())
        assert not missing, (
            f'PlottedResult subclasses with no case in _builders: '
            f'{sorted(missing)}')

    @staticmethod
    def _drawn(ax):
        """What an axis actually has on it, cheaply comparable.

        Lines, images and mesh collections, because the family draws all
        three: comparing only ``ax.lines`` would call two heatmaps equal
        whatever they contain, which is the failure this gate exists to
        catch. A two-panel plotter's ``(ax_a, ax_b)`` pair is read panel by
        panel.
        """
        import numpy as np
        if isinstance(ax, (tuple, np.ndarray)):
            return [TestBothSpellingsOfAPlotAgree._drawn(one) for one in ax]
        # A NaN sample (a gap in the curve) compares equal to itself here.
        lines = [tuple('nan' if v != v else v for v in
                       np.asarray(ln.get_ydata()).ravel()[:8].tolist())
                 for ln in ax.lines]
        images = [float(np.nansum(im.get_array())) for im in ax.images]
        meshes = [float(np.nansum(c.get_array())) for c in ax.collections
                  if getattr(c, 'get_array', None) is not None
                  and c.get_array() is not None]
        return lines, images, meshes

    def test_every_plotter_accepts_its_own_carrier(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from uacpy import plot as visualization
        refused = []
        cases = self._cases()
        assert len(cases) >= 13, len(cases)
        for carrier, plotter, kwargs in cases:
            try:
                getattr(visualization, plotter)(carrier, **kwargs)
            except Exception as exc:                  # noqa: BLE001 reported
                refused.append(f'{plotter}({type(carrier).__name__}) raised '
                               f'{type(exc).__name__}: {exc}')
            finally:
                plt.close('all')
        assert not refused, '\n  '.join([''] + refused)

    def test_the_two_spellings_draw_the_same_thing(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from uacpy import plot as visualization
        differ = []
        for carrier, plotter, kwargs in self._cases():
            try:
                _f1, ax1 = getattr(visualization, plotter)(carrier, **kwargs)
                _f2, ax2 = carrier.plot(**kwargs)
                if self._drawn(ax1) != self._drawn(ax2):
                    differ.append(f'{type(carrier).__name__}: {plotter}'
                                  f'(carrier) and .plot() drew differently')
            finally:
                plt.close('all')
        assert not differ, '\n  '.join([''] + differ)

    def test_a_carrier_with_real_arrays_beside_it_is_not_unpacked(self):
        """The only input the "others must be None" guard decides.

        Passing three ndarrays is settled one line later by the ``_fields``
        test, so it re-tests that instead. This passes a *namedtuple* in the
        first slot with real arrays in the others — without the guard the
        carrier wins and the two explicit arrays are silently discarded.
        """
        import collections
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from uacpy import acoustic_signal as sig, plot as visualization
        result = sig.spectrogram(
            np.sin(2 * np.pi * 200 * np.arange(1024) / 2000.0), 2000.0)
        # A namedtuple whose leading fields match, so only the guard can
        # tell this call from the carrier form.
        Triple = collections.namedtuple(
            'SpectrogramResult', 'frequencies times power')
        # Same shapes, different values, so only which one was READ can
        # separate the two calls.
        decoy = Triple(result.frequencies, result.times, result.power * 100.0)
        from uacpy.core.exceptions import ConfigurationError
        try:
            # Guarded, the carrier is left alone, so `frequencies` is still a
            # 3-tuple and the call fails loudly. Unguarded, the carrier wins
            # and the call SUCCEEDS while quietly drawing the decoy's power
            # instead of the array handed to it — a wrong figure, not an
            # error. Refusal here is the pin.
            with pytest.raises(ConfigurationError,
                               match='does not match the coordinate lengths'):
                visualization.plot_spectrogram(
                    decoy, result.times, result.power)
            # The carrier form alone still works, so the guard has not
            # simply disabled the feature.
            _fig, ax = visualization.plot_spectrogram(decoy)
            assert self._drawn(ax)
        finally:
            plt.close('all')

    def test_an_array_call_is_never_reinterpreted(self):
        """The carrier form is recognised only when the other positional
        arguments are None, so passing arrays still means arrays."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from uacpy import acoustic_signal as sig, plot as visualization
        result = sig.spectrogram(
            np.sin(2 * np.pi * 200 * np.arange(1024) / 2000.0), 2000.0)
        try:
            _f1, ax1 = visualization.plot_spectrogram(
                result.frequencies, result.times, result.power)
            _f2, ax2 = visualization.plot_spectrogram(result)
            assert self._drawn(ax1) == self._drawn(ax2)
        finally:
            plt.close('all')

    def test_a_plain_tuple_of_data_is_data_not_a_carrier(self):
        """The detection keys on ``_fields``, not on ``isinstance(tuple)``.

        ``plot_cepstrum(tuple_of_64_floats)`` is a legitimate array call with
        no other argument to disambiguate it. Reading any tuple as a carrier
        drew its first element as a one-point line — a silent wrong answer,
        not an error.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from uacpy import plot as visualization
        values = tuple(float(v) for v in np.sin(np.arange(64) / 5.0))
        try:
            _fig, ax = visualization.plot_cepstrum(values)
            assert len(ax.lines[0].get_ydata()) == len(values)
        finally:
            plt.close('all')

    def test_an_incomplete_array_call_is_refused_by_name(self):
        """Giving the arrays None defaults must not turn a missing argument
        into a crash inside matplotlib."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from uacpy import plot as visualization
        from uacpy.core.exceptions import ConfigurationError
        try:
            with pytest.raises(ConfigurationError, match='or one'):
                visualization.plot_spectrogram(np.arange(4), np.arange(3))
            with pytest.raises(ConfigurationError, match='or one'):
                visualization.plot_taup(np.arange(4))
        finally:
            plt.close('all')


class TestAPlotterDrawsOnlyItsOwnCarrier:
    """Every carrier against every plotter, not a sample.

    The array parameters default to ``None``, so the signature checks no
    type, and comparing ``_fields`` alone cannot separate
    ``SpectrogramResult`` from ``CQSpectrogramResult``, both ``(frequencies,
    times, power)``. Drawing either with the other's plotter is a unit error
    in both directions: a density comes out labelled ``Pa²``, geometric bins
    get a linear axis, and linear bins get a log axis whose first bin is 0 Hz.

    A sample of pairs can miss one, so this sweeps the whole matrix.
    """

    @staticmethod
    def _matrix():
        import numpy as np
        from uacpy import acoustic_signal as sig
        fs = 2000.0
        x = np.sin(2 * np.pi * 200 * np.arange(2048) / fs)
        panel = np.stack([np.roll(x, 3 * i) for i in range(8)], axis=1)
        moveout = np.linspace(-1e-3, 1e-3, 21)
        carriers = {
            'SpectrogramResult': sig.spectrogram(x, fs),
            'CQSpectrogramResult': sig.constant_q_spectrogram(x, fs),
            'WignerVilleResult': sig.wigner_ville(x[:256], fs),
            'TauPResult': sig.taup_transform(panel, fs, 1.0),
            'RadonResult': sig.radon_transform(panel, fs, 1.0,
                                               moveout=moveout * 1e-3, kind='parabolic'),
            'STFTResult': sig.stft(x, fs),
            'FKResult': sig.fk_transform(panel, fs, 1.0),
            'AmbiguityResult': sig.ambiguity_function(x[:256], fs),
            'CQTResult': sig.constant_q_transform(x, fs),
            'CWTResult': sig.cwt(x, fs),
            'ComplexCepstrum': sig.complex_cepstrum(x),
            'Cepstrum': sig.cepstrum(x, sample_rate=fs),
        }
        owner = {
            'plot_spectrogram': ('SpectrogramResult', 'STFTResult'),
            'plot_constant_q_spectrogram': 'CQSpectrogramResult',
            'plot_wigner_ville': 'WignerVilleResult',
            'plot_taup': 'TauPResult',
            'plot_radon': 'RadonResult',
            'plot_fk': 'FKResult',
            'plot_ambiguity': 'AmbiguityResult',
            'plot_constant_q_transform': 'CQTResult',
            'plot_cwt': 'CWTResult',
            'plot_cepstrum': ('ComplexCepstrum', 'Cepstrum'),
        }
        extra = {'plot_fk': {'scaling': 'density'}}
        return carriers, owner, extra

    def test_each_plotter_accepts_its_own_carrier_and_no_other(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from uacpy import plot as visualization
        carriers, owner, extra = self._matrix()
        assert len(carriers) == 12 and len(owner) == 10, (
            'the matrix has stopped covering the family')
        from uacpy.core.exceptions import ConfigurationError
        accepted_foreign, refused_own, refused_by_luck = [], [], []
        for plotter, own in owner.items():
            fn = getattr(visualization, plotter)
            for name, carrier in carriers.items():
                why = None
                try:
                    fn(carrier, **extra.get(plotter, {}))
                    drew = True
                except ConfigurationError as exc:
                    drew, why = False, str(exc)
                except Exception as exc:          # noqa: BLE001 — classified
                    drew, why = False, f'{type(exc).__name__}: {exc}'
                finally:
                    plt.close('all')
                if name in (own if isinstance(own, tuple) else (own,)):
                    if not drew:
                        refused_own.append(f'{plotter}({name}): {why}')
                    continue
                if drew:
                    accepted_foreign.append(f'{plotter}({name})')
                # Refused BY THE CARRIER GUARD, not by luck further down.
                # `plot_ambiguity(SpectrogramResult)` was already refused by
                # a grid-shape accident before any type check existed, so
                # counting "did not draw" as a pass would leave that cell
                # green with the guard deleted. Either of the guard's two
                # messages counts — the width branch ("needs N") and the
                # identity branch ("that <plotter> draws") are both it doing
                # its job; anything else is downstream.
                elif not any(phrase in (why or '') for phrase in
                             (f'that {plotter} draws',
                              f'{plotter} needs')):
                    refused_by_luck.append(f'{plotter}({name}): {why}')
        assert not accepted_foreign, (
            'plotter(s) drew a carrier that is not theirs: '
            + ', '.join(accepted_foreign))
        assert not refused_own, (
            'plotter(s) refused their own carrier:\n  '
            + '\n  '.join(refused_own))
        assert not refused_by_luck, (
            'foreign carrier(s) refused for a reason other than the type '
            'check, so these cells would stay green without it:\n  '
            + '\n  '.join(refused_by_luck))


# The subpackages whose ``__all__`` lists only functions, classes and
# constants. A submodule listed there reads as a callable in tab completion
# beside the functions (``sonar.target_strength`` sat next to ``ts_sphere``)
# and is still reachable as an attribute without being listed.
_ALL_WITHOUT_SUBMODULES = ('core', 'models', 'io', 'acoustic_signal', 'comms',
                           'data', 'sonar', 'noise', 'core.results')


@pytest.mark.parametrize('package', _ALL_WITHOUT_SUBMODULES)
def test_a_subpackage_all_lists_no_submodule(package):
    import importlib
    import types
    module = importlib.import_module(f'uacpy.{package}')
    listed = [name for name in module.__all__
              if isinstance(getattr(module, name, None), types.ModuleType)]
    assert not listed, f'uacpy.{package}.__all__ lists submodule(s) {listed}'


# ── the import graph, read from the source ────────────────────────────────

def _module_name(path):
    """``uacpy/core/ssp.py`` -> ``uacpy.core.ssp``; a package's
    ``__init__.py`` is named by its package."""
    parts = path.relative_to(_PACKAGE.parent).with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def _module_file(dotted):
    """The source file of the uacpy module ``dotted``, or ``None`` when
    ``dotted`` names no module (a class, a function, a constant)."""
    base = _PACKAGE.parent.joinpath(*dotted.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def _uacpy_imports(module, tree):
    """``(kind, target, name, bound, lineno)`` for every import of a uacpy
    module in ``tree``, the source of ``module``.

    ``kind`` is ``'top'`` (runs when the module is imported), ``'lazy'``
    (inside a function body) or ``'tc'`` (under ``if TYPE_CHECKING``).
    ``target`` is the module imported from. ``name`` is the attribute
    imported from it, or ``None`` when the statement imports a module.
    ``bound`` is the local name the statement binds.
    """
    path = _module_file(module)
    is_package = path is not None and path.name == '__init__.py'
    found = []

    def visit(node, kind):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda)):
                visit(child, 'lazy' if kind == 'top' else kind)
            elif (isinstance(child, ast.If)
                  and (getattr(child.test, 'id', None)
                       or getattr(child.test, 'attr', None))
                  == 'TYPE_CHECKING'):
                for stmt in child.body:
                    visit(ast.Module(body=[stmt], type_ignores=[]), 'tc')
                for stmt in child.orelse:
                    visit(ast.Module(body=[stmt], type_ignores=[]), kind)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    if alias.name.split('.')[0] == 'uacpy':
                        found.append((kind, alias.name, None,
                                      alias.asname or 'uacpy', child.lineno))
            elif isinstance(child, ast.ImportFrom):
                target = child.module
                if child.level:
                    here = module.split('.')[:None if is_package else -1]
                    here = here[:len(here) - child.level + 1]
                    target = '.'.join(here + ([child.module]
                                              if child.module else []))
                if not target or target.split('.')[0] != 'uacpy':
                    continue
                for alias in child.names:
                    sub = f'{target}.{alias.name}'
                    found.append((kind,) + (
                        (sub, None) if _module_file(sub) is not None
                        else (target, alias.name))
                        + (alias.asname or alias.name, child.lineno))
            else:
                visit(child, kind)

    visit(tree, 'top')
    return found


def _package_modules():
    """``{module name: parsed source}`` for every first-party module."""
    return {_module_name(path): tree for path, tree in _sources()}


# ── a patch on a module reaches the code that reads the name ──────────────

def _dotted_module(node, bindings):
    """The uacpy module an expression such as ``ram_module`` or
    ``uacpy.models.ram`` names, looked up in ``bindings`` (innermost scope
    first), or ``None``."""
    chain = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    for scope in bindings:
        if node.id in scope:
            dotted = '.'.join([scope[node.id]] + chain[::-1])
            return dotted if _module_file(dotted) is not None else None
    return None


def _module_bindings(module, statements):
    """``{local name: module}`` for the names ``statements`` bind to a
    uacpy module."""
    tree = ast.Module(body=list(statements), type_ignores=[])
    # ``import uacpy.core.ssp`` binds ``uacpy``, the package.
    return {bound: 'uacpy' if bound == 'uacpy' else target
            for _kind, target, name, bound, _line in _uacpy_imports(module,
                                                                    tree)
            if name is None}


def _names_reached(modules):
    """``{(module, name)}`` such that replacing ``name`` on ``module`` changes
    what the code of ``modules`` (``{module name: parsed source}``) sees at
    call time. A function reaches ``module.name`` when it is defined in
    ``module`` and reads ``name`` as a free name, when it imports ``name``
    from ``module`` in its body, or when it reads ``alias.name`` with
    ``alias`` bound to ``module`` in its own body or at module level. A
    module-level ``from module import name`` binds a copy the patch does not
    replace."""
    def imports_in(node):
        return (inner for inner in ast.walk(node)
                if isinstance(inner, (ast.Import, ast.ImportFrom)))

    reached = set()
    for module, tree in modules.items():
        for kind, target, name, _bound, _line in _uacpy_imports(module, tree):
            if kind == 'lazy' and name is not None:
                reached.add((target, name))
        top = {bound: 'uacpy' if bound == 'uacpy' else target
               for kind, target, name, bound, _line
               in _uacpy_imports(module, tree)
               if name is None and kind != 'lazy'}
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.Lambda)):
                continue
            # Two functions may bind one alias to two modules.
            bindings = [_module_bindings(module, imports_in(func)), top]
            for node in ast.walk(func):
                if isinstance(node, ast.Name) and isinstance(node.ctx,
                                                             ast.Load):
                    reached.add((module, node.id))
                elif (isinstance(node, ast.Attribute)
                      and isinstance(node.ctx, ast.Load)):
                    owner = _dotted_module(node.value, bindings)
                    if owner is not None:
                        reached.add((owner, node.attr))
    return reached


def test_a_patch_reaches_the_module_each_function_binds_its_alias_to():
    """Two functions that bind one alias to two modules each reach their own
    (``data/environment.py`` does this for every seabed backend, ``m``); a
    function-level ``from module import name`` reaches ``module.name``; a
    module-level one binds a copy and reaches nothing."""
    source = (
        "from uacpy.data.graw_local import fetch_bottom_graw\n"
        "def mars():\n"
        "    from uacpy.data import mars as m\n"
        "    return m.fetch_bottom_mars\n"
        "def crust1():\n"
        "    from uacpy.data import crust1_local as m\n"
        "    return m.fetch_bottom_crust1\n"
        "def waves():\n"
        "    from uacpy.data.waves import fetch_waves\n"
        "    return fetch_waves\n"
        "def graw():\n"
        "    return fetch_bottom_graw\n")
    reached = _names_reached({'uacpy.probe': ast.parse(source)})
    assert ('uacpy.data.mars', 'fetch_bottom_mars') in reached
    assert ('uacpy.data.crust1_local', 'fetch_bottom_crust1') in reached
    assert ('uacpy.data.mars', 'fetch_bottom_crust1') not in reached
    assert ('uacpy.data.waves', 'fetch_waves') in reached
    assert ('uacpy.data.graw_local', 'fetch_bottom_graw') not in reached


def _module_patches(tree):
    """``(lineno, module, name)`` for every patch in a test module that
    replaces a name on a uacpy MODULE: ``monkeypatch.setattr(mod, 'x', …)``,
    ``monkeypatch.setattr('uacpy.mod.x', …)``, ``patch.object(mod, 'x')``
    and ``patch('uacpy.mod.x')``. Class and instance attributes follow their
    object through a move and are not collected; neither is a target built
    at run time (``importlib.import_module(name)``)."""
    parents = {child: parent for parent in ast.walk(tree)
               for child in ast.iter_child_nodes(parent)}
    found = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        func = call.func
        verb = (func.attr if isinstance(func, ast.Attribute)
                else getattr(func, 'id', None))
        if verb not in ('setattr', 'object', 'patch'):
            continue
        first = call.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            if verb == 'object' or not first.value.startswith('uacpy.'):
                continue
            module, _, name = first.value.rpartition('.')
            if _module_file(module) is not None:
                found.append((call.lineno, module, name))
            continue
        if verb == 'patch' or len(call.args) < 2:
            continue
        second = call.args[1]
        if not (isinstance(second, ast.Constant)
                and isinstance(second.value, str)):
            continue
        # Imports in the enclosing functions shadow the test module's own.
        scopes, node = [], call
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append(_module_bindings('uacpy.tests', (
                    inner for inner in ast.walk(node)
                    if isinstance(inner, (ast.Import, ast.ImportFrom)))))
        scopes.append(_module_bindings('uacpy.tests', tree.body))
        module = _dotted_module(first, scopes)
        if module is not None:
            found.append((call.lineno, module, second.value))
    return found


def _unreached_module_patches(test_files, reached):
    """``(patches collected, offenders)`` over ``test_files``."""
    patches, offenders = 0, []
    for path in test_files:
        for lineno, module, name in _module_patches(
                ast.parse(path.read_text(encoding='utf-8'))):
            patches += 1
            if (module, name) not in reached:
                offenders.append(f'{path.name}:{lineno} patches '
                                 f'{module}.{name}')
    return patches, offenders


def test_every_module_patch_reaches_a_function_that_reads_it():
    """``monkeypatch.setattr(module, name, …)`` changes what a function sees
    only when the function looks ``name`` up through ``module`` at call
    time. When the reading code moves to another module and ``module``
    keeps only a re-import, the patch still succeeds, the moved code reads
    the original, and a test that compared two runs or asserted a silence
    passes on the unpatched path. So every module patch in the tests must
    reach a reader (:func:`_names_reached`)."""
    patches, offenders = _unreached_module_patches(
        sorted((_PACKAGE / 'tests').glob('test_*.py')),
        _names_reached(_package_modules()))
    # A resolver that stopped recognising the imports would pass silently.
    assert patches >= 300, f'only {patches} module patches were resolved'
    assert not offenders, (
        'module patches that no package function reads through the patched '
        'module (patch the module whose function reads the name): '
        + ', '.join(offenders))


# ── every warning names its cause ─────────────────────────────────────────

#: The uacpy warning classes a call may name (core/exceptions.py).
_WARNING_CAUSES = frozenset(
    name for name, cls in vars(_exceptions).items()
    if isinstance(cls, type)
    and issubclass(cls, _exceptions.UACPYWarning)
    and cls is not _exceptions.UACPYWarning)

#: The functions that warn with a class handed to them: their own
#: ``warnings.warn`` passes it on, and every call of the helper is held to
#: the rule instead (``_plot_warn``'s second argument, ``give_notice``'s
#: third, a ``Notice``'s ``category``). ``_reemit_job_warnings`` re-raises a
#: worker's warning under the category the worker recorded,
#: ``_announce_engine_settings`` a notice under the class it carries, and
#: ``_say_once`` a vector part's notice under the class its synthesis or
#: its extraction (``Field._at``, ``Field._eval``) gave.
_WARNING_FORWARDERS = {
    ('visualization/plots/_figure.py', '_plot_warn'),
    ('models/_notices.py', 'give_notice'),
    ('models/_notices.py', 'message_notice'),
    ('core/run_settings.py', '_saved_notice'),
    ('parallel.py', '_reemit_job_warnings'),
    ('models/base.py', '_announce_engine_settings'),
    ('core/results/vector.py', '_say_once'),
}


def _warning_categories(tree):
    """``(lineno, enclosing function, category source)`` for every
    ``warnings.warn`` call, every ``_plot_warn`` / ``give_notice`` call in
    ``tree``, and every ``Notice`` record; the category source is ``None``
    when the call names none."""
    found = []

    def category_of(call, position, keyword):
        if len(call.args) > position:
            return ast.unparse(call.args[position])
        for kw in call.keywords:
            if kw.arg == keyword:
                return ast.unparse(kw.value)
        return None

    def walk(node, fn):
        for ch in ast.iter_child_nodes(node):
            inner = (ch.name if isinstance(ch, (ast.FunctionDef,
                                                ast.AsyncFunctionDef))
                     else fn)
            if isinstance(ch, ast.Call):
                f = ch.func
                if (isinstance(f, ast.Attribute) and f.attr == 'warn'
                        and isinstance(f.value, ast.Name)
                        and f.value.id in ('warnings', '_warnings')):
                    found.append((ch.lineno, fn, category_of(ch, 1, 'category')))
                elif isinstance(f, ast.Name) and f.id == '_plot_warn':
                    found.append((ch.lineno, fn, category_of(ch, 1, 'category')))
                elif isinstance(f, ast.Name) and f.id == 'give_notice':
                    found.append((ch.lineno, fn, category_of(ch, 2, 'category')))
                elif isinstance(f, ast.Name) and f.id == 'Notice':
                    found.append((ch.lineno, fn, category_of(ch, 2, 'category')))
            walk(ch, inner)
    walk(tree, None)
    return found


def test_every_warning_names_its_cause():
    """Every warning package code emits passes one of the
    :class:`~uacpy.core.exceptions.UACPYWarning` causes, so a user can filter
    by cause and a test can assert one; a bare ``UserWarning`` (or a call
    that names no category, which means ``UserWarning``) is refused. The
    forwarding helpers pass their caller's class on and are held to the rule
    at their calls."""
    offenders, checked = [], 0
    for path in sorted(_PACKAGE.rglob('*.py')):
        rel = path.relative_to(_PACKAGE).as_posix()
        if rel.split('/')[0] in ('tests', 'examples', 'third_party'):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for lineno, fn, category in _warning_categories(tree):
            checked += 1
            if category in _WARNING_CAUSES:
                continue
            if (rel, fn) in _WARNING_FORWARDERS and category == 'category':
                continue
            # a sink forwarding a budget Notice's own class
            if category == 'notice.category':
                continue
            offenders.append(f'{rel}:{lineno} ({fn}): {category}')
    # A sweep that stopped recognising the calls would pass silently.
    assert checked >= 250, f'only {checked} warning calls found'
    assert not offenders, (
        f'warnings that name no uacpy cause (pass one of '
        f'{", ".join(sorted(_WARNING_CAUSES))}):\n  '
        + '\n  '.join(offenders))


# ── layering: which layer may import which ────────────────────────────────

#: The layers, bottom first. A module's layer is its subpackage
#: (``uacpy.<layer>``, with ``core.results`` and ``core.acoustics`` apart
#: from ``core``) or, for a top-level module, its own name; ``__root__`` is
#: ``uacpy/__init__.py`` and ``__main__`` the ``python -m uacpy`` install
#: check. A layer imports only from its own rank or below;
#: the exceptions are listed in :data:`_UPWARD_IMPORTS`.
_LAYER_ORDER = (
    ('core', 'core.acoustics', '_log', '_version'),
    ('acoustic_signal',),
    ('comms', 'noise'),
    ('core.results',),
    ('sonar', 'analytic'),
    ('io', 'data'),
    ('models',),
    ('parallel',),
    ('visualization',),
    ('__root__', '__main__', 'acoustics', 'materials', 'metrics', 'plot',
     'units'),
)

#: ``(importer, kind, imported module)`` for every import that points up the
#: layer order. The list may only shrink: a new upward import fails
#: :func:`test_layering`, and so does an entry whose import is gone.
_UPWARD_IMPORTS = frozenset({
    ('uacpy.acoustic_signal.beamforming', 'lazy', 'uacpy.core.results'),
    ('uacpy.core._plotting', 'lazy', 'uacpy.visualization.plots'),
})

#: Every module-private name (``_x``, not ``__x__``) imported across a layer
#: boundary is an entry of
#: :data:`uacpy.tests._internal_modules.PRIVATE_NAMES_ACROSS_BOUNDARIES`,
#: with its reason; that table says which list may grow and how.

#: Layers ``core`` may not import when one of its modules is imported.
_ABOVE_CORE_AT_IMPORT = ('models', 'io', 'visualization', 'data')


def _layer(module):
    parts = module.split('.')
    if len(parts) == 1:
        return '__root__'
    if parts[1] == 'core' and len(parts) > 2 and parts[2] in ('results',
                                                              'acoustics'):
        return f'core.{parts[2]}'
    return parts[1]


def _import_graph():
    """``(module, kind, target, name)`` for every uacpy import in the
    package; ``target`` is always a module."""
    return [(module, kind, target, name)
            for module, tree in _package_modules().items()
            for kind, target, name, _bound, _line in _uacpy_imports(module,
                                                                    tree)]


def _layering_violations(edges):
    """What :func:`test_layering` reports for ``edges``, as a list of
    sentences; empty when the graph keeps every rule."""
    rank = {layer: r for r, layers in enumerate(_LAYER_ORDER)
            for layer in layers}
    modules = {module for module, *_ in edges}
    unranked = sorted({_layer(m) for m in modules} - set(rank))
    if unranked:
        return [f'layer(s) {unranked} have no place in _LAYER_ORDER']
    problems = []

    graph = collections.defaultdict(set)
    for module, kind, target, _name in edges:
        if kind == 'top' and target != module:
            graph[module].add(target)
    cycle = _a_cycle(graph)
    if cycle:
        problems.append('module-level import cycle: ' + ' -> '.join(cycle))

    for module, kind, target, _name in edges:
        if (kind == 'top' and _layer(module).split('.')[0] == 'core'
                and _layer(target) in _ABOVE_CORE_AT_IMPORT):
            problems.append(f'{module} imports {target} at module level')

    upward = {(module, kind, target) for module, kind, target, _name in edges
              if kind != 'tc' and rank[_layer(module)] < rank[_layer(target)]}
    private = {(module, target, name) for module, _kind, target, name in edges
               if name and name.startswith('_') and not name.startswith('__')
               and _layer(module) != _layer(target)
               and private_module(target) not in PACKAGE_INTERNAL_MODULES}
    for label, measured, allowed in (
            ('upward import', upward, _UPWARD_IMPORTS),
            ('private name across layers', private,
             PRIVATE_NAMES_ACROSS_BOUNDARIES)):
        problems += [f'new {label}: {entry}'
                     for entry in sorted(measured - allowed)]
        problems += [f'{label} gone, delete its allow-list entry: {entry}'
                     for entry in sorted(allowed - measured)]
    return problems


def _a_cycle(graph):
    """One cycle of ``graph`` as a list of nodes (first repeated last), or
    ``None``."""
    state, stack = {}, []

    def walk(node):
        state[node] = 'open'
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 'open':
                return stack[stack.index(nxt):] + [nxt]
            if nxt not in state:
                found = walk(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 'done'
        return None

    for node in sorted(graph):
        if node not in state:
            found = walk(node)
            if found:
                return found
    return None


def test_layering():
    """The package imports downward: no module-level import cycle; ``core``
    loads no ``models``, ``io``, ``visualization`` or ``data`` module when
    it is imported; and the imports that point up :data:`_LAYER_ORDER`, and
    the module-private names that cross a layer, are exactly the listed
    ones. Both lists only shrink: a new entry is a new dependency to route
    downward, and a stale one is a fix to record by deleting it."""
    edges = _import_graph()
    # A sweep that stopped resolving imports would find no violation.
    assert len(edges) >= 1500, f'only {len(edges)} imports were resolved'
    problems = _layering_violations(edges)
    assert not problems, '\n'.join(problems)


def test_every_core_module_lists_its_public_definitions_in_all():
    """One ``__all__`` rule for the core leaf modules: a module whose name is
    public lists every public name it defines (a function, a class, a
    module-level constant). A listed name it does not define is one it
    re-exports on purpose (``environment`` restates the carriers)."""
    core = _PACKAGE / 'core'
    problems = []
    for path in sorted([*core.glob('*.py'), *(core / 'acoustics').glob('*.py')]):
        if path.name.startswith('_'):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        defined, listed = [], None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = node.name
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = (node.targets[0] if isinstance(node, ast.Assign)
                          else node.target)
                name = getattr(target, 'id', '_')
                if name == '__all__':
                    listed = ast.literal_eval(node.value)
                    continue
            else:
                continue
            if not name.startswith('_'):
                defined.append(name)
        rel = path.relative_to(_PACKAGE)
        if listed is None:
            problems.append(f'{rel}: no __all__')
        elif set(defined) - set(listed):
            problems.append(f'{rel}: __all__ omits '
                            f'{sorted(set(defined) - set(listed))}')
    assert not problems, '\n'.join(problems)


def test_the_signal_layer_imports_without_the_results_layer():
    """``acoustic_signal`` sits below ``core.results`` in
    :data:`_LAYER_ORDER`, so importing it in a fresh interpreter must not
    load ``uacpy.core.results``."""
    import subprocess
    import sys
    probe = ("import sys, uacpy, uacpy.acoustic_signal.spectral, "
             "uacpy.acoustic_signal.timefreq, uacpy.acoustic_signal.channel, "
             "uacpy.acoustic_signal.beamforming; "
             "print(uacpy.__file__); "
             "print('uacpy.core.results' in sys.modules)")
    out = subprocess.run([sys.executable, '-c', probe], check=True,
                         capture_output=True, text=True,
                         cwd=_PACKAGE.parent).stdout.split('\n')
    assert Path(out[0]).resolve().parent == _PACKAGE, out[0]
    assert out[1] == 'False'


# A pin on the exception TYPE alone passes for any refusal of that type: a
# test built to reach refusal B meets refusal A first and stays green, and a
# method called with a signature it does not take raises the TypeError a
# type-only pin accepts. Each entry is ``'file::qualname': reason``, for a test
# whose exception carries no stable message to name.
_TYPE_ONLY_RAISES_ALLOWED = {
}


def _package_error_names():
    """Names of the exception classes the package defines."""
    return {node.name for _, tree in _sources() for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
            and node.name.endswith(('Error', 'Exception'))}


_BUILTIN_ERRORS = frozenset(
    name for name, obj in vars(builtins).items()
    if isinstance(obj, type) and issubclass(obj, Exception)
    and not issubclass(obj, Warning))


def _raised_names(node):
    if isinstance(node, ast.Tuple):
        return [name for elt in node.elts for name in _raised_names(elt)]
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    return []


#: The codes the exception classes declare for themselves: asserting one
#: pins the type, which ``pytest.raises`` already does.
_CLASS_CODES = frozenset(
    cls.code for cls in vars(_exceptions).values()
    if isinstance(cls, type) and issubclass(cls, _exceptions.UACPYError)
    and vars(cls).get('code'))


def _names_a_refusal(test, name, arguments, class_codes):
    """Whether ``test``, the condition of an ``assert``, compares
    ``name.value.code`` or ``name.value.parameter`` with ``==`` or ``in``
    against string constants, none of them in ``class_codes``, or against one
    of ``arguments`` (the test's own parameters, a parametrized case); a term
    of an ``and`` counts, one of an ``or`` does not."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_names_a_refusal(term, name, arguments, class_codes)
                   for term in test.values)
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.In))):
        return False
    read, against = test.left, test.comparators[0]
    if not (isinstance(read, ast.Attribute)
            and read.attr in ('code', 'parameter')
            and isinstance(read.value, ast.Attribute)
            and read.value.attr == 'value'
            and isinstance(read.value.value, ast.Name)
            and read.value.value.id == name):
        return False
    if isinstance(against, ast.Name):
        return against.id in arguments
    values = (against.elts if isinstance(test.ops[0], ast.In)
              and isinstance(against, (ast.Tuple, ast.List, ast.Set))
              else [against])
    return bool(values) and all(
        isinstance(value, ast.Constant) and isinstance(value.value, str)
        and value.value not in class_codes for value in values)


def _identified_raises(func, class_codes):
    """The ``pytest.raises`` calls of test function ``func`` bound to a name
    (``with pytest.raises(...) as excinfo``) whose refusal an ``assert``
    names (:func:`_names_a_refusal`) after the block and before the name is
    bound again."""
    arguments = {a.arg for a in (func.args.posonlyargs + func.args.args
                                 + func.args.kwonlyargs)}
    bindings = [(block, item.optional_vars.id, item.context_expr)
                for block in ast.walk(func) if isinstance(block, ast.With)
                for item in block.items
                if isinstance(item.optional_vars, ast.Name)]
    asserts = [node for node in ast.walk(func)
               if isinstance(node, ast.Assert)]
    identified = set()
    for block, name, call in bindings:
        rebound = min((other.lineno for other, bound, _ in bindings
                       if bound == name and other.lineno > block.lineno),
                      default=float('inf'))
        if any(block.end_lineno < check.lineno < rebound
               and _names_a_refusal(check.test, name, arguments, class_codes)
               for check in asserts):
            identified.add(id(call))
    return identified


def _type_only_raises(tree, error_names, class_codes=_CLASS_CODES):
    """``(qualname, line)`` of each ``pytest.raises`` on a package or builtin
    error that names no refusal: it carries no ``match=`` and no ``assert``
    names the refusal it raised (:func:`_identified_raises`). A class the
    test module defines itself (a sentinel a stub raises) is the test's own
    and needs no message."""
    local = {node.name for node in ast.walk(tree)
             if isinstance(node, ast.ClassDef)}
    identified = {call for func in ast.walk(tree)
                  if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for call in _identified_raises(func, class_codes)}
    found = []

    def visit(node, qual):
        for child in ast.iter_child_nodes(node):
            name = getattr(child, 'name', None)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                visit(child, f'{qual}.{name}' if qual else name)
                continue
            if (isinstance(child, ast.Call)
                    and id(child) not in identified
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == 'raises'
                    and isinstance(child.func.value, ast.Name)
                    and child.func.value.id == 'pytest'
                    and child.args
                    and not any(k.arg == 'match' for k in child.keywords)
                    and any((n in error_names or n in _BUILTIN_ERRORS)
                            and n not in local
                            for n in _raised_names(child.args[0]))):
                found.append((qual, child.lineno))
            visit(child, qual)

    visit(tree, '')
    return found


def test_every_refusal_pin_names_its_refusal():
    """Every ``pytest.raises`` on a uacpy or builtin error in the suite names
    the refusal it expects: it carries ``match=``, or it is bound (``as
    excinfo``) and an ``assert`` after its block compares
    ``excinfo.value.code`` or ``.parameter`` with ``==`` or ``in`` against
    string constants or the test's own parameters (a code an exception class
    declares for itself names the type only). The listed tests are excepted,
    and every listed test still has the type-only pin its entry excuses."""
    error_names = _package_error_names()
    offenders, allowed_seen = [], set()
    for path in sorted((_PACKAGE / 'tests').glob('test_*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for qual, line in _type_only_raises(tree, error_names):
            key = f'{path.name}::{qual}'
            if key in _TYPE_ONLY_RAISES_ALLOWED:
                allowed_seen.add(key)
            else:
                offenders.append(f'{path.name}:{line} ({qual})')
    assert not offenders, (
        'pytest.raises on a uacpy or builtin error that names no refusal '
        'passes for any refusal of that type; bind it (as excinfo) and, '
        'after the block, assert excinfo.value.code == \'<its code>\' (or '
        '.parameter; a code its class declares does not count), or add '
        'match= on the fragment the refusal is about:\n  '
        + '\n  '.join(offenders))
    assert allowed_seen == set(_TYPE_ONLY_RAISES_ALLOWED), (
        'allow-list entries with no type-only pin left: '
        f'{sorted(set(_TYPE_ONLY_RAISES_ALLOWED) - allowed_seen)}')


#: One ``pytest.raises`` per case, each bound to the same name where it is
#: bound: (the call, the statement after its block, whether the pair names
#: its refusal).
_REFUSAL_PIN_CASES = [
    # the call forms the suite uses: a bare name, a dotted name, a tuple
    ('pytest.raises(ConfigurationError)', 'pass', False),
    ('pytest.raises(uacpy.ConfigurationError) as e', 'assert str(e.value)',
     False),
    ('pytest.raises((TypeError, ValueError))', 'pass', False),
    # what names a refusal
    ('pytest.raises(ConfigurationError, match="x")', 'pass', True),
    ('pytest.raises(_Stop)', 'pass', True),         # the test's own sentinel
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code == "knob.unknown"', True),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.parameter in ("dz", "dr")', True),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code == code', True),          # the test's parameter
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code == "a.b" and e.value.parameter is None', True),
    # what does not: a name bound again before any assert of it
    ('pytest.raises(ConfigurationError) as e', 'pass', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code is None', False),
    ('pytest.raises(ConfigurationError) as e', 'assert e.value.code', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.parameter is None', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code != "knob.unknown"', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value, e.value.code == "knob.unknown"', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code == local', False),
    ('pytest.raises(ConfigurationError) as e',
     'assert e.value.code == "a.b" or e.value.parameter == "dz"', False),
    ('pytest.raises(ConfigurationError) as e',
     'print(e.value.code == "knob.unknown")', False),
    # a code the class declares pins the type only
    ('pytest.raises(ModelExecutionError) as e',
     'assert e.value.code == "engine.failed"', False),
    ('pytest.raises(ModelExecutionError) as e',
     'assert e.value.code in ("engine.failed", "a.b")', False),
]


def test_the_refusal_pin_gate_sees_each_spelling():
    """The gate reads each form of ``_REFUSAL_PIN_CASES``: a call names its
    refusal by ``match=``, or by an ``assert`` after its block that compares
    the bound name's ``code`` or ``parameter`` with ``==`` or ``in`` against
    string constants (not a class's own code) or an argument of the test."""
    source = ('import pytest, uacpy\n'
              'class _Stop(Exception):\n'
              '    pass\n'
              'def test_a(code):\n')
    for call, after, _ in _REFUSAL_PIN_CASES:
        source += f'    with {call}:\n        pass\n    {after}\n'
    flagged = _type_only_raises(
        ast.parse(source), {'ConfigurationError', 'ModelExecutionError'},
        class_codes={'engine.failed'})
    assert flagged == [('test_a', 5 + 3 * n) for n, (_, _, names)
                       in enumerate(_REFUSAL_PIN_CASES) if not names]


def test_a_refusal_assert_before_its_block_names_nothing():
    tree = ast.parse(
        'def test_a():\n'
        '    assert e.value.code == "knob.unknown"\n'
        '    with pytest.raises(ConfigurationError) as e:\n'
        '        assert e.value.code == "knob.unknown"\n')
    assert _type_only_raises(tree, {'ConfigurationError'},
                             class_codes=set()) == [('test_a', 3)]


#: The public modules the unit-suffix sweep reads: the top level and every
#: subpackage or root module that declares an ``__all__``.
_SUFFIX_SWEEP_MODULES = (
    'uacpy', 'uacpy.models', 'uacpy.io', 'uacpy.acoustic_signal',
    'uacpy.noise', 'uacpy.sonar', 'uacpy.comms', 'uacpy.data',
    'uacpy.parallel', 'uacpy.acoustics', 'uacpy.metrics', 'uacpy.materials',
    'uacpy.units', 'uacpy.analytic', 'uacpy.plot')


def _public_named_surfaces():
    """Every name a caller of a public uacpy module types: each export's
    call parameters (``mod.callable(param)``), each exported class's public
    attributes over its uacpy bases (``mod.Class.attr``), and the parameters
    of those of them that are methods (``mod.Class.method(param)``).

    Both halves, because a unit suffix has to hold wherever the name is
    read: ``AmbiguityResult`` is a NamedTuple, so ``delays`` is a keyword
    at construction *and* an attribute afterwards. Sweeping the surfaces
    together is what makes a suffix rule checkable everywhere at once rather
    than at one site."""
    import dataclasses
    import importlib
    import inspect

    def add_parameters(prefix, obj):
        try:
            signature = inspect.signature(obj)
        except (TypeError, ValueError):
            return
        sites.update(f"{prefix}({param})" for param in signature.parameters
                     if param not in ('self', 'cls'))

    sites = set()
    for module_name in _SUFFIX_SWEEP_MODULES:
        module = importlib.import_module(module_name)
        for name in getattr(module, '__all__', ()):
            obj = getattr(module, name, None)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            add_parameters(f"{module_name}.{name}", obj)
            if not inspect.isclass(obj):
                continue
            attrs = set()
            for klass in obj.__mro__:
                if (klass.__module__ or '').startswith('uacpy'):
                    attrs |= {a for a in vars(klass) if not a.startswith('_')}
            # A namedtuple subclassed to carry methods keeps its field
            # descriptors on the base it was built from, so ``vars`` on
            # the subclass alone stops seeing them — the fields are still
            # readable attributes. Read them off ``_fields``, which does not
            # care which class in the chain holds them.
            attrs |= {a for a in getattr(obj, '_fields', ())
                      if not a.startswith('_')}
            # A dataclass field without a default is no class attribute,
            # only a field.
            if dataclasses.is_dataclass(obj):
                attrs |= {f.name for f in dataclasses.fields(obj)
                          if not f.name.startswith('_')}
            for attr in attrs:
                sites.add(f"{module_name}.{name}.{attr}")
                member = inspect.getattr_static(obj, attr, None)
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if inspect.isfunction(member):
                    add_parameters(f"{module_name}.{name}.{attr}", member)
    return sites


def _with_suffix(sites, suffix):
    """The sites whose *name* ends in ``suffix`` — the trailing ``)`` of a
    parameter site is stripped before matching."""
    return sorted(s for s in sites if s.rstrip(')').endswith(suffix))


def _sites_with_suffix(suffix):
    """The public surfaces whose name ends in ``suffix``."""
    return _with_suffix(_public_named_surfaces(), suffix)


#: The suffixes of SI units, which a public name leaves unsaid
#: (DOCUMENTATION.md §15): metres, seconds, hertz in either casing, metres
#: per second in the spellings it had, radians, steradians; and dB per
#: wavelength, the attenuation unit, which keeps a plain name.
_SI_UNIT_SUFFIXES = ('_m', '_s', '_sec', '_hz', '_Hz', '_mps', '_ms', '_m_s',
                     '_rad', '_sr', '_dB_per_wavelength', '_dB_lambda')

#: Suffixes ending in an SI letter that state a non-SI unit: dB per metre
#: is a level per metre (``Modes.with_attenuation(alpha_dB_per_m)``).
_NON_SI_SUFFIXES = ('_dB_per_m',)

#: The further suffixes a constant's name could spell its unit with: the SI
#: pascal and m/s², and the units of the quantities that keep plain names —
#: density (g/cm³), temperature (°C), salinity (PSU), latitude / longitude (°).
_CONSTANT_UNIT_SUFFIXES = ('_pa', '_m_s2', '_g_cm3', '_c', '_psu', '_lat_deg',
                           '_latitude_deg', '_lon_deg', '_longitude_deg')

#: Conversion factors, named by the two units they convert between.
_UNIT_RATIO_CONSTANTS = frozenset({'KNOTS_PER_M_PER_S'})


def _public_constants():
    """``(module, NAME)`` for every module-level upper-case binding of the
    package that has no leading underscore."""
    for path, tree in _sources():
        for node in tree.body:
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AnnAssign)
                       else [])
            for target in targets:
                if (isinstance(target, ast.Name) and target.id.isupper()
                        and not target.id.startswith('_')):
                    yield _rel(path), target.id


def _constants_with_a_unit_suffix(constants):
    """The constants whose name spells an SI unit or the unit of a
    plain-named quantity."""
    suffixes = (tuple(s.lower() for s in _SI_UNIT_SUFFIXES)
                + _CONSTANT_UNIT_SUFFIXES)
    non_si = tuple(s.lower() for s in _NON_SI_SUFFIXES)
    return sorted(f"{module}: {name}" for module, name in constants
                  if name not in _UNIT_RATIO_CONSTANTS
                  and name.lower().endswith(suffixes)
                  and not name.lower().endswith(non_si))


class TestNoPublicNameCarriesAnSIUnitSuffix:
    """A name carries a unit suffix only when its unit is not SI, on inputs
    and results alike: ``ranges``, ``rmax``, ``delays``, ``bandwidth``,
    ``phases`` (radians), but ``angles_deg``, ``wind_speed_kn``,
    ``max_distance_km``, ``source_level_dB``; density, attenuation (dB/λ),
    latitude / longitude, temperature and salinity keep plain names in their
    stated units — so a quantity has one spelling wherever it is passed or
    read (DOCUMENTATION.md §15)."""

    def test_no_public_name_ends_in_an_si_unit_suffix(self):
        sites = _public_named_surfaces()
        offenders = [site for suffix in _SI_UNIT_SUFFIXES
                     for site in _with_suffix(sites, suffix)
                     if not site.rstrip(')').endswith(_NON_SI_SUFFIXES)]
        assert not offenders, (
            "public name(s) spelling an SI unit, which a public name leaves "
            "unsaid:\n" + "\n".join(offenders))

    def test_no_public_constant_ends_in_an_si_unit_suffix(self):
        """Constants follow the same rule: ``DEFAULT_WATER_DENSITY``
        (g/cm³), ``EARTH_RADIUS`` (m), ``DEFAULT_RUN_TIMEOUT`` (s),
        ``REFERENCE_TEMPERATURE`` (°C), but ``EARTH_RADIUS_KM`` and
        ``NO_ENERGY_DB``."""
        offenders = _constants_with_a_unit_suffix(_public_constants())
        assert not offenders, (
            "public constant(s) spelling an SI unit or the unit of a "
            "plain-named quantity:\n" + "\n".join(offenders))

    def test_the_constant_sweep_reads_the_constants_the_rule_is_about(self):
        """The far side of the constant gate: the sweep sees the constants
        that once carried a suffix and those that keep a non-SI one, and its
        match flags each suffix kind while passing a unit ratio."""
        names = {name for _, name in _public_constants()}
        for name in ('DEFAULT_WATER_DENSITY', 'EARTH_RADIUS',
                     'DEFAULT_RUN_TIMEOUT', 'REFERENCE_TEMPERATURE',
                     'REFERENCE_SALINITY', 'REFERENCE_LATITUDE',
                     'STANDARD_GRAVITY', 'MAX_ATTENUATION', 'EARTH_RADIUS_KM',
                     'NO_ENERGY_DB', 'KNOTS_PER_M_PER_S'):
            assert name in names, name
        flagged = _constants_with_a_unit_suffix(
            [('m', n) for n in ('RADIUS_M', 'WAIT_S', 'DENSITY_G_CM3',
                                'GRAVITY_M_S2', 'TEMPERATURE_C', 'MAX_LAT_DEG',
                                'LOSS_DB_PER_WAVELENGTH', 'RADIUS_KM',
                                'LEVEL_DB', 'ALPHA_DB_PER_M',
                                'KNOTS_PER_M_PER_S')])
        assert flagged == ['m: DENSITY_G_CM3', 'm: GRAVITY_M_S2',
                           'm: LOSS_DB_PER_WAVELENGTH', 'm: MAX_LAT_DEG',
                           'm: RADIUS_M', 'm: TEMPERATURE_C', 'm: WAIT_S']

    def test_the_sweep_reads_the_sites_the_rule_is_about(self):
        """The far side of the gate: silence there must mean the sweep
        looked at the names, keywords and fields an SI unit was once
        spelled on, and at the names a degree angle now carries."""
        sites = _public_named_surfaces()
        for site in ('uacpy.acoustic_signal.AmbiguityResult.delays',
                     'uacpy.acoustic_signal.AmbiguityResult.doppler_shifts',
                     'uacpy.acoustic_signal.ChannelRegime(symbol_duration)',
                     'uacpy.acoustic_signal.ChannelRegime.coherence_bandwidth',
                     'uacpy.acoustic_signal.processing_gain_dB(bandwidth)',
                     'uacpy.acoustic_signal.arrival_impulse_response(delays_imag)',
                     'uacpy.acoustic_signal.arrival_transfer_function(phases)',
                     'uacpy.acoustic_signal.steering_vectors(positions)',
                     'uacpy.acoustic_signal.warp_signal(range)',
                     'uacpy.acoustic_signal.BeamformedField.angles_deg',
                     'uacpy.comms.ChannelTaps.first_arrival',
                     'uacpy.comms.doppler_from_speed(speed)',
                     'uacpy.acoustics.doppler_shifted_frequency(speed)',
                     'uacpy.comms.fading_taps(doppler_shift_max)',
                     'uacpy.sonar.detection_threshold_energy(integration_time)',
                     'uacpy.sonar.volume_reverberation(pulse_length)',
                     'uacpy.sonar.boundary_reverberation(horizontal_beamwidth)',
                     'uacpy.sonar.ts_sphere(radius)',
                     'uacpy.Field.band', 'uacpy.Field.stream_start',
                     'uacpy.ConstantAbsorption(value)',
                     'uacpy.BiologicalLayer.z_top',
                     'uacpy.Rays.distinct_paths(target_depth)',
                     'uacpy.Rays.launch_angles_deg',
                     'uacpy.Arrivals.source_angles_deg',
                     'uacpy.ReflectionCoefficient(angles_deg)',
                     'uacpy.ReflectionCoefficient.critical_angle_deg',
                     'uacpy.data.DataProvenance.split_depth',
                     'uacpy.models.rams_stable_dr(seabed_attenuation)',
                     'uacpy.models.Kraken(rmax)',
                     'uacpy.models.RAM(stability_range)',
                     'uacpy.models.RAM(angle_max_deg)',
                     'uacpy.models.RAM(rams_rotation_angle_deg)',
                     'uacpy.models.Bellhop(launch_angles_deg)',
                     'uacpy.models.OAST(dip_angle_deg)',
                     'uacpy.models.optimize_grid(angle_max_deg)',
                     'uacpy.models.OASR(angles_deg)',
                     'uacpy.io.write_water_attenuation_file(attenuation)',
                     'uacpy.io.read_shd_bin(xs)',
                     'uacpy.io.ShdFile.bearings_deg',
                     'uacpy.io.write_oasr_input(angle_max_deg)',
                     'uacpy.io.write_reflection_coefficient(angles_deg)',
                     'uacpy.plot.plot_time_snapshots(times)',
                     'uacpy.data.extend_ssp_below_data(latitude)',
                     'uacpy.acoustics.sound_speed_unesco(latitude)',
                     'uacpy.generate_sea_surface(rmax)',
                     'uacpy.generate_sea_surface(wind_speed_19_5m_kn)'):
            assert site in sites, site

    def test_the_suffix_match_reads_the_name_of_each_kind_of_site(self):
        sites = {'m.f(delay_s)', 'm.C.band_hz', 'm.C.g(fc)', 'm.h(speed)',
                 'm.k(speed_mps)', 'm.p(rmax_m)', 'm.q(alpha_dB_per_m)'}
        assert _with_suffix(sites, '_s') == ['m.f(delay_s)']
        assert _with_suffix(sites, '_hz') == ['m.C.band_hz']
        assert _with_suffix(sites, '_mps') == ['m.k(speed_mps)']
        assert _with_suffix(sites, '_m') == ['m.p(rmax_m)', 'm.q(alpha_dB_per_m)']
        assert 'm.q(alpha_dB_per_m)'.rstrip(')').endswith(_NON_SI_SUFFIXES)


class TestTheSeaSurfaceTakesThePiersonMoskowitzWind:
    """``generate_sea_surface``, ``sea_surface_n_points`` and
    ``Altimetry.from_sea_state`` take the Pierson-Moskowitz wind, defined at
    19.5 m (Brekhovskikh & Lysanov, Fig. 1.24), and their argument says so:
    ``wind_speed_19_5m_kn``. Every other wind argument is the 10 m wind,
    ``wind_speed_kn``; a 10 m reading divides by 0.94 first (Ainslie 2010
    Eq. 8.12)."""

    _PM_ENTRIES = ('uacpy.generate_sea_surface',
                   'uacpy.core.altimetry.sea_surface_n_points',
                   'uacpy.core.altimetry.Altimetry.from_sea_state')

    def test_each_entry_names_the_height_of_its_wind(self):
        import inspect
        for dotted in self._PM_ENTRIES:
            params = inspect.signature(
                TestTheWindArgumentsTakeKnots._resolve(dotted)).parameters
            assert 'wind_speed_19_5m_kn' in params, dotted
            assert 'wind_speed_kn' not in params, dotted

    def test_unset_is_the_documented_default_wind(self):
        import inspect
        params = inspect.signature(uacpy.generate_sea_surface).parameters
        # None takes the default, 10 m/s written in the knots the argument
        # takes, as Altimetry.from_sea_state's None does
        from uacpy.core.altimetry import DEFAULT_SEA_SURFACE_WIND_KN
        assert params['wind_speed_19_5m_kn'].default is None
        assert inspect.signature(uacpy.Altimetry.from_sea_state).parameters[
            'wind_speed_19_5m_kn'].default is None
        assert float(uacpy.units.knots_to_mps(DEFAULT_SEA_SURFACE_WIND_KN)) == pytest.approx(10.0, rel=1e-15)
        unset = uacpy.generate_sea_surface(
            5000.0, rng=np.random.default_rng(3))
        given = uacpy.generate_sea_surface(
            5000.0, DEFAULT_SEA_SURFACE_WIND_KN, rng=np.random.default_rng(3))
        np.testing.assert_array_equal(unset, given)

    def test_the_pm_wind_keyword_sets_the_wave_height(self):
        # The name is pinned on the live signature above; this pins that it
        # is the wind speed, so the gate cannot be satisfied by a parameter
        # that merely spells itself right.
        calm = uacpy.generate_sea_surface(
            2000.0, wind_speed_19_5m_kn=10.0, n_points=256,
            rng=np.random.default_rng(3))
        blow = uacpy.generate_sea_surface(
            2000.0, wind_speed_19_5m_kn=30.0, n_points=256,
            rng=np.random.default_rng(3))
        # Pierson-Moskowitz: Hs = 0.021*U^2, so 30 kn is 9x the 10 kn sea.
        assert float(np.std(blow[:, 1])) > 5.0 * float(np.std(calm[:, 1]))

    def test_the_10_m_wind_keyword_is_not_accepted(self):
        # The other side of the same boundary: the 10 m spelling every other
        # wind argument uses is a TypeError here, so a fetched 10 m wind
        # cannot reach the PM spectrum under its own name.
        with pytest.raises(TypeError, match='wind_speed_kn'):
            uacpy.generate_sea_surface(2000.0, wind_speed_kn=5.0, n_points=64)


class TestTheWindArgumentsTakeKnots:
    """Every public wind argument is in knots and says so (``_kn``); a law
    stated in m/s converts once, at its entry. Each m/s-native entry is
    pinned against its own m/s formula fed the converted value, so dropping
    a conversion (or adding a second one) fails here."""

    _ENTRIES = ('uacpy.noise.WenzNoise', 'uacpy.noise.wind_noise_level',
                'uacpy.sonar.chapman_harris_surface',
                'uacpy.sonar.apl_uw_surface_backscatter',
                'uacpy.core.acoustics.bubble_surface_loss')

    @staticmethod
    def _resolve(dotted):
        import importlib
        parts = dotted.split('.')
        for cut in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module('.'.join(parts[:cut]))
            except ImportError:
                continue
            for name in parts[cut:]:
                obj = getattr(obj, name)
            return obj
        raise AssertionError(dotted)

    def test_every_wind_entry_names_its_argument_in_knots(self):
        import inspect
        entries = (self._ENTRIES
                   + TestTheSeaSurfaceTakesThePiersonMoskowitzWind._PM_ENTRIES)
        for dotted in entries:
            params = inspect.signature(self._resolve(dotted)).parameters
            winds = [p for p in params if p.startswith('wind_speed')]
            assert winds and all(p.endswith('_kn') for p in winds), dotted
        for dotted in self._ENTRIES:
            params = inspect.signature(self._resolve(dotted)).parameters
            assert 'wind_speed_kn' in params, dotted

    def test_the_suffix_sweep_finds_the_knots_sites(self):
        assert _sites_with_suffix('_kn') == [
            'uacpy.Altimetry.from_sea_state(wind_speed_19_5m_kn)',
            'uacpy.acoustics.bubble_surface_loss(wind_speed_kn)',
            'uacpy.generate_sea_surface(wind_speed_19_5m_kn)',
            'uacpy.noise.WenzNoise(wind_speed_kn)',
            'uacpy.noise.wind_noise_level(wind_speed_kn)',
            'uacpy.sonar.apl_uw_surface_backscatter(wind_speed_kn)',
            'uacpy.sonar.chapman_harris_surface(wind_speed_kn)',
        ]

    def test_the_coates_wind_term_reads_its_m_per_s_from_knots(self):
        from uacpy.noise import ambient
        f = np.array([1000.0, 10000.0])
        got = ambient._wind_coates(f, wind_speed_kn=uacpy.units.mps_to_knots(10.0))
        fk = f / 1000.0
        want = (50.0 + 7.5 * np.sqrt(10.0) + 20.0 * np.log10(fk)
                - 40.0 * np.log10(fk + 0.4))
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_the_merklinger_wind_term_reads_knots_as_given(self):
        """DRDC eq. 8 is fitted in knots and reads ``u`` as given: 59.66 dB
        re 1 µPa²/Hz at 1 kHz for 10 kn (the knots-native level the
        WenzNoise doctest's 59.7 dB total rounds); a conversion on the way in
        would read 19.4 kn or 5.1 kn instead."""
        from uacpy.noise import wind_noise_level
        level = wind_noise_level(np.array([1000.0]), wind_speed_kn=10.0)[0]
        assert level == pytest.approx(59.66190058726154, abs=1e-9)

    def test_the_apl_surface_model_reads_its_m_per_s_from_knots(self):
        from uacpy.sonar import scattering
        theta = np.array([10.0, 30.0, 60.0])
        got = scattering.apl_uw_surface_backscatter(
            frequency=25e3, grazing_deg=theta,
            wind_speed_kn=uacpy.units.mps_to_knots(8.0))
        want = scattering._strength(theta, 25e3, 8.0)
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_the_sea_surface_sizing_reads_its_m_per_s_from_knots(self):
        from uacpy.core.altimetry import sea_surface_n_points
        from uacpy.core.constants import STANDARD_GRAVITY
        lambda_p = 2 * np.pi * 10.0 ** 2 / STANDARD_GRAVITY     # U = 10 m/s
        n, needed = sea_surface_n_points(10_000.0, uacpy.units.mps_to_knots(10.0))
        assert needed == int(np.ceil(8 * 10_000.0 / lambda_p)) + 1


class TestACallCarriesWhatItAskedFor:
    """What one call asked for travels on the checked call (``_RunCall``),
    handed to the stages that read it, never through context variables: the
    one ContextVar of the models is ``_INSIDE_RUN``, which tells a run
    started inside another that it is not the call the user made."""

    def test_the_models_declare_one_context_variable(self):
        found = []
        for path in sorted((_PACKAGE / 'models').rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                value = node.value
                func = getattr(value, 'func', None)
                name = (func.attr if isinstance(func, ast.Attribute)
                        else getattr(func, 'id', None))
                if name == 'ContextVar':
                    targets = (node.targets if isinstance(node, ast.Assign)
                               else [node.target])
                    found += [(path.name, t.id) for t in targets]
        assert found == [('_notices.py', '_INSIDE_RUN')]

    def test_the_producer_engines_run_the_base_projection(self):
        """``PropagationModel._producer_settings`` projects with the pure
        ``_environment_projection``, which is what a producer's stage 1 is
        only while no producer engine overrides ``_project_environment``."""
        from uacpy.models import OASP, OAST, Bounce
        from uacpy.models.base import PropagationModel
        for cls in (Bounce, OASP, OAST):
            assert (cls._project_environment
                    is PropagationModel._project_environment), cls


class TestEveryLaunchPassesOneRunner:
    """Every engine binary is launched as a ``Launch`` record through
    ``_launch.run_launch``, which reaches the model's ``_run_subprocess``
    (the seam a test or a timeout stops a run at) only through the
    ``LaunchContext`` ``PropagationModel._launch_context`` builds."""

    def test_the_subprocess_seam_is_reached_from_one_place(self):
        sites = []
        for path in sorted((_PACKAGE / 'models').rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute)
                        and node.attr == '_run_subprocess'):
                    sites.append(path.name)
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == 'run_subprocess'):
                    sites.append(path.name)
        assert sites == ['base.py', 'base.py'], sites


# ── a writer names a knob as its model does ──────────────────────────────

#: The io writers that write a deck for one engine, by module and function.
_WRITER_ENGINES = {
    ('io/mpirams_writer.py', 'write_mpirams_inpe'): 'RAM',
    ('io/mpirams_writer.py', 'write_mpirams_sediment'): 'RAM',
    ('io/ramsurf_writer.py', 'write_ram_in'): 'RAM',
    ('io/oalib_writer.py', 'write_fieldflp'): 'Kraken',
    ('io/oalib_writer.py', 'write_field3dflp'): 'Kraken',
    ('io/oalib_writer.py', 'write_kraken_env_file'): 'Kraken',
    ('io/oalib_writer.py', 'write_scooter_env_file'): 'Scooter',
    ('io/oalib_writer.py', 'write_sparc_env_file'): 'SPARC',
    ('io/oalib_writer.py', 'write_bounce_input_file'): 'Bounce',
    ('io/bellhop_writer.py', 'write_bellhop_env_file'): 'Bellhop',
    ('io/oases_writer.py', 'write_oast_input'): 'OAST',
    ('io/oases_writer.py', 'write_oasn_input'): 'OASN',
    ('io/oases_writer.py', 'write_oasp_input'): 'OASP',
    ('io/oases_writer.py', 'write_oassp_input'): 'OASSP',
    ('io/oases_writer.py', 'write_oasr_input'): 'OASR',
    ('io/oases_writer.py', 'write_oass_input'): 'OASS',
}

#: The deck / Fortran spellings of a knob, by the knob's name (a writer
#: takes the knob's name).
_KNOB_ALIASES = {
    'q_factor': ('Q',), 'record_duration': ('T',),
    'dz': ('deltaz',), 'dr': ('deltar',), 'n_pade': ('np_pade', 'np'),
    'n_stability': ('nss', 'ns_stab', 'ns'), 'stability_range': ('rs', 'rs_stab'),
    'depth_decimation': ('dzm', 'ndz'), 'c0': ('c0_user',), 'earth_curvature': ('iflat',),
    'n_sediment_points': ('nzs',), 'rams_rotation': ('irot',), 'rams_rotation_angle_deg': ('theta',),
    # FLP MLimit (field.f90:67-68, :185, M = MIN(MLimit, MSrc)) is the n_modes knob
    'n_modes': ('M_limit', 'mode_limit'), 'n_wavenumbers': ('nw_samples', 'nk'),
    'launch_angles_deg': ('alpha',), 'ray_step': ('step',), 'time_max': ('t_max',),
    'n_time_samples': ('n_t_out',), 'march_start': ('t_start',), 'courant_factor': ('t_mult',),
    'freq_min': ('f_min', 'fmin'), 'freq_max': ('f_max', 'fmax'),
    'range_min': ('plot_rmin',), 'range_max': ('plot_rmax',),
    'integrand_plot_step': ('freq_output_increment',),
    'plot_frequency_step': ('freq_output_increment',),
    'plot_angle_step': ('angle_output_increment',),
    'window_sound_speed': ('sound_speed',),
}


def _writer_knob_misnames(sources=None):
    """``[(module:function, parameter, knob)]``: every parameter of a deck
    writer that is a deck spelling of a knob its engine has
    (:data:`_KNOB_ALIASES`) instead of the knob's own name."""
    import inspect
    from uacpy.models._registry import ENGINES
    knobs = {}
    for entry in ENGINES.values():
        cls = entry.load()
        knobs[entry.class_name] = set(inspect.signature(cls.__init__).parameters)
    found = []
    for (rel, func), engine in sorted(_WRITER_ENGINES.items()):
        text = (sources or {}).get(rel)
        if text is None:
            text = (_PACKAGE / rel).read_text(encoding='utf-8')
        tree = ast.parse(text)
        node = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == func)
        a = node.args
        for p in [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]:
            if p in knobs[engine]:
                continue
            for knob, aliases in _KNOB_ALIASES.items():
                if p in aliases and knob in knobs[engine]:
                    found.append((f'{rel}:{func}', p, knob))
    return found


def test_every_deck_writer_names_a_knob_as_its_model_does():
    """A writer parameter that carries a model knob is spelled
    as the knob, so a caller passing ``RAM.dz`` writes ``dz=`` and the deck
    writer's own vocabulary never leaks into the API."""
    bad = _writer_knob_misnames()
    assert not bad, '\n'.join(f'{w}: {p} should be {k}' for w, p, k in bad)


def test_the_writer_knob_gate_sees_a_deck_spelling():
    """The gate reads the writer it is pointed at: ``write_mpirams_inpe`` spelled
    with the deck's ``deltaz`` is reported."""
    rel = 'io/mpirams_writer.py'
    text = (_PACKAGE / rel).read_text(encoding='utf-8')
    bad = _writer_knob_misnames(
        {rel: text.replace('def write_mpirams_inpe(\n    filepath: Union[str, Path],\n',
                           'def write_mpirams_inpe(\n    filepath: Union[str, Path],\n    deltaz,\n', 1)})
    assert ('io/mpirams_writer.py:write_mpirams_inpe', 'deltaz', 'dz') in bad


# ── a docstring the interpreter cannot see ──────────────────────────────────
#
# A module whose first statement is an import and whose "docstring" comes after
# it has no docstring at all: the string is a bare expression statement,
# `__doc__` is None, and `help()`, a doc gate and every other tool see nothing.
# It reads as documentation to a human and does not exist to anything else.
#
# An edit that inserts a line at position 1 leaves a file in this shape; this
# walk finds one.

def _shadowed_module_docstring(tree):
    """Line number of a module-level bare string in a module that has no
    docstring, or ``None`` when the module is well formed.

    A module with a real docstring is fine however many strings follow it, and
    a module with no strings at all is fine; the defect is specifically a
    string sitting at module level with nothing claiming it.
    """
    if not tree.body or ast.get_docstring(tree) is not None:
        return None
    for node in tree.body:
        if (isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            return node.lineno
    return None


def test_no_module_hides_its_docstring_behind_an_import():
    """Every ``.py`` uacpy ships states its docstring where Python reads it.

    Vendored ``third_party/`` is excluded: it is upstream code and rewriting it
    would fork the tree.
    """
    offenders, scanned = [], 0
    for path in package_python_files(_REPO_ROOT / "uacpy"):
        if "third_party" in path.parts:
            continue
        scanned += 1
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:                       # pragma: no cover - not ours
            continue
        lineno = _shadowed_module_docstring(tree)
        if lineno is not None:
            offenders.append(
                f"{path.relative_to(_REPO_ROOT)}:{lineno}: module-level string "
                f"with no docstring above it — __doc__ is None")

    # Silence must mean "every file is well formed", never "the walk found
    # nothing".
    assert scanned > 250, (
        f"only {scanned} modules were scanned — the package layout has changed "
        f"and this gate needs updating")
    assert not offenders, (
        "module docstring(s) the interpreter cannot see — move the import below "
        "the docstring:\n" + "\n".join(offenders))


def test_the_shadowed_docstring_detector_fires_on_the_shape_it_hunts():
    """Anti-vacuity: the gate above passes on a clean tree, so the detector
    itself is pinned against the broken shape and the two well-formed ones it
    must not confuse with it."""
    broken = ast.parse("import warnings\n'''Looks like a docstring.'''\n")
    assert _shadowed_module_docstring(broken) == 2

    proper = ast.parse("'''A real docstring.'''\nimport warnings\n")
    assert _shadowed_module_docstring(proper) is None

    # A real docstring followed by other strings is still well formed.
    trailing = ast.parse("'''Real.'''\nimport warnings\n'''incidental'''\n")
    assert _shadowed_module_docstring(trailing) is None

    # No strings at all is well formed.
    assert _shadowed_module_docstring(ast.parse("import warnings\n")) is None


# ─────────────────────────────────────────────────────────────────────────────
# Private names crossing a package boundary
# ─────────────────────────────────────────────────────────────────────────────


def _cross_package_private_imports():
    """Every ``from <other package> import _name`` (``_x``, not ``__x__``)
    in the shipped tree, as ``(file, module, name)``."""
    import uacpy
    package = Path(uacpy.__file__).resolve().parent

    def owner(relative: str) -> str:
        head = relative.split('/')[0]
        return head if '/' in relative else '<top>'

    found = set()
    for path in package_python_files(package):
        relative = path.relative_to(package).as_posix()
        if relative.split('/')[0] in ('third_party', 'tests', 'examples'):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith('uacpy'):
                continue
            source = node.module[len('uacpy.'):] if node.module != 'uacpy' \
                else '<top>'
            source_owner = source.split('.')[0] if source != '<top>' \
                else '<top>'
            if source_owner == owner(relative):
                continue
            if private_module(node.module) in PACKAGE_INTERNAL_MODULES:
                continue
            for alias in node.names:
                if (alias.name.startswith('_')
                        and not alias.name.startswith('__')
                        and f'{node.module}.{alias.name}'
                        not in PACKAGE_INTERNAL_MODULES):
                    found.add((relative, node.module, alias.name))
    return found


def _cross_package_private_modules():
    """``(importer, private module)`` for every import of a ``_``-prefixed
    module of another top-level package in the shipped tree."""
    import uacpy
    package = Path(uacpy.__file__).resolve().parent
    found = set()
    for path in package_python_files(package):
        relative = path.relative_to(package).as_posix()
        if relative.split('/')[0] in ('third_party', 'tests', 'examples'):
            continue
        found |= private_module_imports(
            ast.parse(path.read_text(encoding='utf-8')), relative, package)
    return found


def _private_module_findings(found, table):
    """``(undeclared, stale)``: the private modules imported across a
    package boundary that ``table`` does not declare, and the entries of
    ``table`` no such import uses."""
    used = {module for _importer, module in found}
    undeclared = sorted({(importer, module) for importer, module in found
                         if module not in table})
    return undeclared, sorted(set(table) - used)


def test_a_private_module_crosses_a_package_boundary_only_when_declared():
    """A ``_``-prefixed module may be imported from another top-level
    package only when ``PACKAGE_INTERNAL_MODULES`` declares it, with the
    reason it is shared; an entry no import uses any more is deleted. The
    private-name list below reads names only, so without this a public name
    taken from a private module (``from uacpy.data._http import
    http_get``) crossed a package boundary unseen."""
    found = _cross_package_private_modules()
    # A sweep that stopped resolving imports would find nothing to hold.
    assert len(found) >= 100, f'only {len(found)} imports were found'
    undeclared, stale = _private_module_findings(
        found, PACKAGE_INTERNAL_MODULES)
    assert not undeclared, (
        f"private module(s) imported from another package without a "
        f"declaration: {undeclared}. Import a public name instead, or add "
        f"the module to PACKAGE_INTERNAL_MODULES with the reason it is "
        f"shared.")
    assert not stale, (
        f"PACKAGE_INTERNAL_MODULES declares module(s) no other package "
        f"imports: {stale}. Delete them.")
    assert all(reason.strip() for reason in
               PACKAGE_INTERNAL_MODULES.values())


def test_the_private_module_gate_reads_every_import_form():
    """``from <private module> import name``, ``from <package> import
    <_module>`` and ``import <private module>`` from another package are
    each found; the same import from inside the owning package, a dunder
    and a public module are not."""
    import uacpy
    package = Path(uacpy.__file__).resolve().parent
    tree = ast.parse(
        'from uacpy.data._http import http_get\n'
        'from uacpy.data import _cache\n'
        'import uacpy.core._validate\n'
        'from uacpy.data import fetch_ssp\n'
        'from uacpy import __version__\n')
    assert private_module_imports(tree, 'visualization/x.py', package) == {
        ('visualization/x.py', 'uacpy.data._http'),
        ('visualization/x.py', 'uacpy.data._cache'),
        ('visualization/x.py', 'uacpy.core._validate')}
    assert private_module_imports(tree, 'data/x.py', package) == {
        ('data/x.py', 'uacpy.core._validate')}


def test_the_private_module_gate_refuses_undeclared_and_stale_entries():
    """Both sides of the table: an undeclared private module is reported
    with its importer, a declared one passes, and an entry nothing imports
    is reported stale."""
    found = {('visualization/basemap.py', 'uacpy.data._http'),
             ('models/base.py', 'uacpy._log')}
    table = {'uacpy._log': 'r', 'uacpy.core._host_memory': 'r'}
    undeclared, stale = _private_module_findings(found, table)
    assert undeclared == [('visualization/basemap.py', 'uacpy.data._http')]
    assert stale == ['uacpy.core._host_memory']
    assert _private_module_findings(
        found, {'uacpy._log': 'r', 'uacpy.data._http': 'r'}) == ([], [])


def test_no_undocumented_private_name_crosses_a_package_boundary():
    """A leading underscore says "not public API"; it says nothing about
    which package may import the name.

    So the convention cannot answer the question a maintainer renaming a
    private actually has — who depends on this? — and the answer is spread
    across five packages. ``PRIVATE_NAMES_ACROSS_BOUNDARIES``
    (``tests/_internal_modules.py``) is that answer, one entry per
    dependency with its reason; its entries that cross a top-level package
    (:func:`crosses_a_package`) are the imports read here.

    BLIND SPOT, stated because a green run here is not coverage: only
    ``from … import _name`` is read. A private reached as an attribute
    (``module._name()``) never appears in an ``ImportFrom`` node and is
    invisible here."""
    found = {(module_of(relative), module, name)
             for relative, module, name in _cross_package_private_imports()}
    listed = {entry for entry in PRIVATE_NAMES_ACROSS_BOUNDARIES
              if crosses_a_package(entry)}
    added = sorted(found - listed)
    dropped = sorted(listed - found)
    assert not added, (
        f"private name(s) newly crossing a package boundary: {added}. Add "
        f"each to PRIVATE_NAMES_ACROSS_BOUNDARIES with the reason it is not "
        f"public, or import a public name instead.")
    assert not dropped, (
        f"PRIVATE_NAMES_ACROSS_BOUNDARIES names package-crossing "
        f"dependencies that no longer exist: {dropped}. Drop them.")


@pytest.mark.style
def test_dev_md_points_at_the_list_rather_than_restating_it():
    """``docs/DEV.md``'s underscore convention sends the reader to the list
    above instead of summarising it.

    A count or a set of directions written into that prose is a second copy
    that nothing checks — the bullet said "Fifteen" and named six of the eight
    package pairs, both already wrong. So the prose is held to naming the two
    identifiers a reader needs to find, and to carrying no total."""
    dev_md = _REPO_ROOT / 'docs' / 'DEV.md'
    if not dev_md.is_file():
        pytest.skip('docs/DEV.md is not present')
    text = dev_md.read_text(encoding='utf-8')

    bullets = [b for b in text.split('\n- ')
               if 'leading underscore' in b.split('\n')[0]]
    assert len(bullets) == 1, 'expected exactly one underscore-convention bullet'
    bullet = bullets[0]

    assert 'PRIVATE_NAMES_ACROSS_BOUNDARIES' in bullet
    assert 'test_no_undocumented_private_name_crosses_a_package_boundary' in bullet

    # A cardinal applied to the things the list holds is a claim about the
    # list's size that only the list can settle. ``one`` is excluded from the
    # alternation: in this bullet it is an article ("in one place", "the same
    # edit"), not a total.
    counted = re.findall(
        r'\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
        r'thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|'
        r'twenty|\d+)\b[^.]{0,60}?\b(names?|imports?|privates?|entries|'
        r'pairs?|directions?|dependencies|sites?)\b',
        bullet, flags=re.IGNORECASE)
    assert not counted, (
        f"docs/DEV.md's underscore bullet states a count {counted} that "
        f"nothing gates; point at PRIVATE_NAMES_ACROSS_BOUNDARIES instead")


def test_the_private_name_sweep_reads_the_shipped_tree():
    """The sweep itself, so an empty collection cannot pass as a green gate."""
    found = _cross_package_private_imports()
    assert len(found) >= 10
    assert ('models/bounce/_model.py', 'uacpy.io.refl_io',
            '_scale_irc_impedance') in found


# ── how much a single try block in models/ may hold ───────────────────────

#: Longest ``try`` block permitted in ``uacpy/models/``, in source lines.
#: The three that exceeded it were binary round-trips whose ``try`` held the
#: deck write, the launch, the read *and* the whole assembly of the result —
#: 136, 140 and 163 lines, against a package median well under 20. Each now
#: ends by delegating to a named assembly helper, and the longest remaining
#: block is 125. The ceiling sits above that with room to edit, and below the
#: smallest of the three, so restoring any of them fails here.
_MAX_TRY_SPAN_IN_MODELS = 135


def _try_block_spans():
    """``(span, path, lineno)`` for every ``try`` in ``uacpy/models/`` and
    its subpackages, ``path`` relative to ``uacpy/models/``.

    Refuses a sweep that read no file of some registered engine, which is
    what a flat ``glob`` reads of an engine laid out as a package."""
    import ast

    models_dir = _REPO_ROOT / "uacpy" / "models"
    paths = package_python_files(models_dir)
    missing = engines_missing_from(paths, models_dir)
    assert not missing, (
        f"the try-span sweep read no file of the engine(s) {missing}")
    spans = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                spans.append((node.end_lineno - node.lineno,
                              str(path.relative_to(models_dir)),
                              node.lineno))
    return sorted(spans, reverse=True)


@pytest.mark.style
def test_no_try_block_in_models_swallows_a_whole_run():
    """A ``try`` that spans the deck write, the launch, the read and the
    assembly puts a hundred lines of array algebra inside the scope whose
    ``finally`` deletes the work dir — and hides which of them the ``finally``
    is actually protecting.

    ``Kraken.run`` is the counter-example the finding cited: it dispatches
    more run modes than any of the three and ends by delegating.
    """
    over = [f"{name}:{line} spans {span} lines"
            for span, name, line in _try_block_spans()
            if span > _MAX_TRY_SPAN_IN_MODELS]
    assert not over, (
        f"try block(s) longer than {_MAX_TRY_SPAN_IN_MODELS} lines in "
        f"uacpy/models/: {over}. End the block by delegating to an assembly "
        f"helper, as _assemble_tl_field / _assemble_broadband_field / "
        f"a staged engine's _to_result / Bellhop's assemble do.")


@pytest.mark.style
def test_the_try_span_sweep_reads_real_blocks():
    """A walk that found nothing would pass the ceiling silently."""
    spans = _try_block_spans()
    assert len(spans) >= 20, f"only {len(spans)} try blocks found"
    assert spans[0][0] >= 50, (
        f"the longest try block is {spans[0][0]} lines — the sweep is either "
        f"reading the wrong tree or the ceiling is no longer meaningful")


def test_each_binary_round_trip_ends_by_delegating():
    """The four assembly helpers exist and are reached from the ``run`` path.

    Named individually so deleting one and inlining it back — which the line
    ceiling alone would not necessarily catch, since each is under it — fails
    here instead.
    """
    from uacpy.models.bellhop import Bellhop, _output as bellhop_output
    from uacpy.models.oases import OASP
    assert callable(ram_mpirams.assemble_tl_field)
    assert callable(ram_mpirams.assemble_broadband_field)
    assert '_to_result' in vars(OASP)
    assert '_to_result' in vars(Bellhop)
    assert callable(bellhop_output.assemble)


# ── names state what the code does ──────────────────────────────────────────

#: Tokens that place a name in time rather than describing what it asserts.
#: ``..._still_runs`` / ``..._is_scored_as_before`` / ``..._no_longer_raises``
#: each describe a *diff*: they go stale the moment the history stops
#: mattering, and they tell a reader who never saw the bug nothing about the
#: contract being pinned. The measured before/after belongs in the body or the
#: docstring as evidence, never in the name.
_HISTORICAL_TOKENS = frozenset({'still', 'previously', 'anymore', 'again'})

#: The same idea spelled across two tokens.
_HISTORICAL_BIGRAMS = frozenset({('as', 'before'), ('no', 'longer'),
                                 ('used', 'to')})

#: Names where the word is a *physical* state rather than a diff. Each entry
#: is checked to still exist, so a stale exemption fails rather than widens
#: the gate silently.
_PHYSICAL_STATE_NAMES = {
    # A SPARC trace that has not decayed by time_max: "still ringing" is what the
    # trace is doing, not what the code used to do.
    'test_a_still_ringing_trace_is_reported',
}

#: ``unchanged`` / ``untouched`` are deliberately absent from the token set;
#: the gate's own docstring below carries the reason.


def _identifier_words(name: str):
    """The lowercase words of a ``snake_case`` or ``CamelCase`` identifier."""
    return [w.lower() for w in
            re.findall(r'[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+', name)]


def _historical_words(name: str):
    """The banned tokens and bigrams ``name`` carries, as whole words."""
    words = _identifier_words(name)
    return (sorted(set(words) & _HISTORICAL_TOKENS)
            + [f'{a} {b}' for a, b in zip(words, words[1:])
               if (a, b) in _HISTORICAL_BIGRAMS])


def _defined_names():
    """``(relative path, lineno, name)`` for every ``def``/``class`` under
    ``uacpy/``, vendored sources excluded."""
    package = _REPO_ROOT / "uacpy"
    found = []
    for path in package_python_files(package):
        if "third_party" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                found.append((str(path.relative_to(_REPO_ROOT)), node.lineno,
                              node.name))
    return found


_DEFINED_NAMES = _defined_names()


@pytest.mark.style
def test_the_name_sweep_reads_the_whole_package():
    """A walk that found nothing would pass the gate below silently."""
    assert len(_DEFINED_NAMES) >= 5000, (
        f"only {len(_DEFINED_NAMES)} def/class names found under uacpy/ — "
        f"the walk is reading the wrong tree")
    files = {path for path, _, _ in _DEFINED_NAMES}
    assert len(files) >= 200, f"only {len(files)} files walked"


@pytest.mark.style
def test_no_name_places_itself_in_time_instead_of_stating_the_behaviour():
    """``still`` / ``as before`` / ``no longer`` / ``used to`` / ``previously``
    / ``anymore`` / ``again`` in a ``def`` or ``class`` name.

    Rename to the behaviour or the invariant the name is about:
    ``test_a_track_that_stays_above_two_cells_runs``, not
    ``test_a_track_still_runs``; ``test_oast_writes_the_rounded_count_not_the
    _one_asked_for``, not ``test_oast_no_longer_writes_the_wrong_count``.
    A word that names a *physical* state goes in ``_PHYSICAL_STATE_NAMES``
    with the reason, not into the general vocabulary.

    **``unchanged`` and ``untouched`` are deliberately NOT banned here**, and
    adding them would make this gate worse rather than stricter. The test is
    what the word is *about*: in this tree these two overwhelmingly name the
    **pass-through contract** — "a real half-space is left untouched", "valid
    samples pass through unchanged", "TL at a range is unchanged *by* a finer
    output grid". That is what the code does to its input, not a claim about
    an earlier revision, and a reader who never saw the bug learns the
    contract from the name. Banning the words would flag every one of those to
    reach the few whose subject is really the code's earlier state, and the
    allowlist would end up longer than the set it protects — a shape this
    project has rejected before. Those few were found and renamed by reading
    each name against its assertions, which is not something a sweep can do.

    Matching is on identifier **words**, not substrings, and
    :func:`test_the_matcher_reads_whole_words_not_substrings` below owns that
    claim rather than this paragraph: ``against`` contains ``again``, and a
    substring test would flag every ``..._measured_against_...`` in the tree
    and teach the next reader to widen the exemptions instead of fix a name.
    """
    offenders = []
    for path, lineno, name in _DEFINED_NAMES:
        if name in _PHYSICAL_STATE_NAMES:
            continue
        hit = _historical_words(name)
        if hit:
            offenders.append(f"{path}:{lineno}: {name} — {', '.join(hit)}")
    assert not offenders, (
        f"{len(offenders)} name(s) describe a diff against an earlier state "
        f"instead of the behaviour they pin:\n" + "\n".join(offenders))


@pytest.mark.style
@pytest.mark.parametrize('name,expected', [
    # The substring traps. Each of these is a real shape in the tree, and a
    # naive ``'again' in name`` would flag every one of them.
    ('test_broadside_gain_against_isotropic_noise', []),
    ('TestAgainstPublishedExpressions', []),
    ('test_a_wavenumber_is_measured_against_float64', []),
    ('test_the_used_topology_is_the_resolved_one', []),
    # …and the shapes that must be caught, snake_case and CamelCase alike.
    # A physics use of the word is caught here too — the matcher only reads
    # words; ``_PHYSICAL_STATE_NAMES`` is what lets one through, in the gate.
    ('test_a_still_ringing_trace_is_reported', ['still']),
    ('test_a_track_still_runs', ['still']),
    ('TestTheDeckStillWrites', ['still']),
    ('test_it_is_scored_as_before', ['as before']),
    ('test_it_no_longer_raises', ['no longer']),
    ('test_it_used_to_clamp_to_one', ['used to']),
    ('test_it_previously_returned_nan', ['previously']),
    ('test_it_does_not_warn_anymore', ['anymore']),
    ('test_a_second_geometry_warns_again', ['again']),
])
def test_the_matcher_reads_whole_words_not_substrings(name, expected):
    """The claim the gate's docstring makes, owned by an assertion instead.

    ``against`` / ``Against`` carry ``again`` as a substring and are ordinary
    English; ``used_topology`` carries ``used`` without the bigram. A
    substring matcher would flag all three and push the next reader towards
    widening ``_PHYSICAL_STATE_NAMES`` rather than fixing a name — which is
    how an exemption list grows past the set it protects.
    """
    assert _historical_words(name) == expected


@pytest.mark.style
def test_every_physical_state_exemption_names_a_live_definition():
    """A renamed or deleted test must not leave its exemption behind widening
    the gate for whatever takes the name next."""
    defined = {name for _, _, name in _DEFINED_NAMES}
    stale = sorted(_PHYSICAL_STATE_NAMES - defined)
    assert not stale, (
        f"exemption(s) in _PHYSICAL_STATE_NAMES name nothing in the tree: "
        f"{stale}. Drop them, or fix the name they were meant to cover.")


def test_a_virtualenv_inside_the_package_is_not_swept_as_source(tmp_path):
    """``package_python_files`` drops anything under a directory carrying
    ``pyvenv.cfg``, whatever it is named: the repo layout doubles the
    ``uacpy`` name, so a venv created one directory too deep lands inside
    the package and would hand every source-convention gate pip's vendored
    code to fail on."""
    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")
    env = tmp_path / "oddly-named-env"
    (env / "lib").mkdir(parents=True)
    (env / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    (env / "lib" / "vendored.py").write_text("import random\n",
                                             encoding="utf-8")
    swept = package_python_files(tmp_path)
    assert [p.name for p in swept] == ["mod.py"]


_EVENT_NAMED_TEST_FILE = re.compile(r"audit|20\d{6}|round\d|batch",
                                    re.IGNORECASE)

#: Words that name a *kind* of code rather than a subject. A file called
#: ``utils`` or ``helpers`` tells a reader nothing about what breaks when it
#: goes red, and it attracts whatever has no home (a grid check, a keyword
#: guard and a table index in one module). The scope is every module a reader
#: searches or imports by
#: name: public and private modules and the test files.
_CONTENT_FREE_NAME_WORDS = frozenset({
    'util', 'utils', 'utilities', 'helper', 'helpers', 'misc', 'functions',
    'stuff', 'things', 'various', 'comprehensive', 'extra', 'common',
})


def _content_free_words(stem: str):
    """The content-free words ``stem`` carries, as whole underscore words.

    Whole words, not substrings: ``uncommon`` carries ``common`` and
    ``extrapolation`` carries ``extra`` as substrings, and a substring sweep
    would flag both and teach the next reader to widen an exemption list
    instead of fix a name.
    """
    return sorted(set(stem.split('_')) & _CONTENT_FREE_NAME_WORDS)


def _searchable_module_names():
    """``(relative path, stem)`` for every name a reader searches by: the
    modules under ``uacpy/``, public and private, and the test files."""
    package = _REPO_ROOT / "uacpy"
    out = []
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT)
        if "third_party" in rel.parts or "examples" in rel.parts:
            continue
        stem = path.stem
        if stem != "__init__":
            out.append((str(rel), stem))
    return out


@pytest.mark.style
def test_no_searchable_name_says_a_kind_of_code_instead_of_a_subject():
    """A module, public or private, or a test file is named for what it
    holds, never ``utils`` / ``helpers`` / ``functions`` / ``comprehensive``
    / ``common``.

    A file named for a kind of code is a different subject underneath: the
    checks a writer makes on its input, readers and writers, published check
    values. The name is what a reader searches and what a new test is filed
    under, so a content-free one collects whatever has no home — a
    "utilities" module holding a grid check, a keyword guard and a table
    index at once.

    The sibling ``_content_free_words`` matches whole underscore words, and
    :func:`test_the_kind_matcher_reads_whole_words_not_substrings` owns that
    claim.
    """
    offenders = [f"{path} — {', '.join(hit)}"
                 for path, stem in _searchable_module_names()
                 if (hit := _content_free_words(stem))]
    assert not offenders, (
        f"{len(offenders)} name(s) say a kind of code rather than the subject "
        f"they hold:\n" + "\n".join(offenders))


@pytest.mark.style
@pytest.mark.parametrize('stem,expected', [
    # the substring traps: a naive ``'common' in stem`` flags both of these
    ('test_uncommon_grid_spacings', []),
    ('test_extrapolation_beyond_the_fit', []),
    # and the shapes the gate exists for
    ('test_io_functions', ['functions']),
    ('utils', ['utils']),
    ('test_acoustics_helpers', ['helpers']),
    ('test_oases_comprehensive', ['comprehensive']),
    # a subject name carries none
    ('test_io_oalib', []), ('_fortran_records', []),
])
def test_the_kind_matcher_reads_whole_words_not_substrings(stem, expected):
    assert _content_free_words(stem) == expected


@pytest.mark.style
def test_the_kind_sweep_reaches_both_test_files_and_public_modules():
    """The gate above passes trivially if its sweep reaches nothing, and a
    filter written for ``rglob`` is exactly the kind that can stop matching
    without anyone noticing — so this pins what the sweep sees: a test file,
    a nested public module and a private one.
    """
    seen = dict(_searchable_module_names())
    assert seen.get("uacpy/tests/test_packaging.py") == "test_packaging"
    assert seen.get("uacpy/io/input_checks.py") == "input_checks"
    assert seen.get("uacpy/core/acoustics/seawater.py") == "seawater"
    assert seen.get("uacpy/io/_fortran_records.py") == "_fortran_records"
    assert len(seen) > 200, len(seen)


@pytest.mark.style
def test_no_test_file_is_named_after_the_work_session_that_produced_it():
    """Test files are named by the module or behaviour they pin, never by
    the audit, date, round, or batch that produced them: an event name says
    nothing about what breaks when the file goes red, and the tests inside
    it drift away from the per-module file the next reader searches.

    ``round\\d`` rather than ``round`` keeps roundtrip names out of the
    sweep."""
    tests_dir = Path(__file__).resolve().parent
    offenders = sorted(
        path.name for path in tests_dir.glob("test_*.py")
        if _EVENT_NAMED_TEST_FILE.search(path.name))
    assert not offenders, (
        f"test file(s) named after a work session rather than what they "
        f"pin: {offenders}. Move each test into the per-module file that "
        f"covers the same code.")


#: The modules that must stay engine-neutral: the particle-velocity
#: derivation reads what limits an engine's field through its run record
#: (``EngineSettings._derivative_limits``), and the record words each remedy
#: in the engine's own knobs (``EngineSettings._derivative_remedy``).
_ENGINE_NEUTRAL = ('core/results/_velocity_derivation.py',)

#: Words that are an engine's backend or knob and also plain English the
#: derivation needs: Kraken's ``field`` backend (field.exe), RAM's
#: ``accuracy`` knob, OASES's ``interface`` knob and Bellhop's
#: ``component`` knob (a velocity component).
_PLAIN_ENGINE_WORDS = frozenset({'field', 'accuracy', 'interface',
                                 'component'})


def _engine_vocabulary():
    """Every registered engine's class name and registry key, the backends
    it launches (``_BINARIES``) and its constructor knobs beyond the base
    model's, less :data:`_PLAIN_ENGINE_WORDS`."""
    import inspect
    from uacpy.models._registry import ENGINES
    from uacpy.models.base import PropagationModel
    base = set(inspect.signature(PropagationModel.__init__).parameters)
    words = set()
    for key, entry in ENGINES.items():
        cls = entry.load()
        words |= {cls.__name__, key}
        words |= set(getattr(cls, '_BINARIES', None) or {})
        words |= set(inspect.signature(cls.__init__).parameters) - base
    return ({str(word) for word in words} - {'self', 'kwargs'}
            - _PLAIN_ENGINE_WORDS)


def test_the_velocity_derivation_names_no_engine_backend_or_knob():
    """The particle-velocity derivation is engine-neutral: what limits an
    engine's field, and how that engine's knobs meet a need, come from its
    run record, so adding an engine or changing its knobs touches that
    engine alone. The module names no engine, backend or engine knob
    anywhere, docstrings and comments included (whole words, any case)."""
    words = _engine_vocabulary()
    # A sweep that lost the registry would pass on nothing.
    assert {'Kraken', 'RAM', 'mpirams', 'n_mesh', 'dz', 'grid_type'} <= words
    pattern = re.compile(
        r'(?<![A-Za-z0-9_])('
        + '|'.join(sorted(map(re.escape, words), key=len, reverse=True))
        + r')(?![A-Za-z0-9_])', re.IGNORECASE)
    found = [f"{rel}:{lineno}: {match.group(0)}"
             for rel in _ENGINE_NEUTRAL
             for lineno, line in enumerate(
                 (_PACKAGE / rel).read_text(encoding='utf-8').splitlines(), 1)
             for match in pattern.finditer(line)]
    assert not found, '\n'.join(found)
