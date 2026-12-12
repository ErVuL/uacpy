"""Rules about the SHAPE of the package, not the value of any number.

Each rule is narrow — a rule that cannot say precisely what is wrong is a rule
that gets suppressed — and names what it catches:

* :func:`test_no_vocabulary_is_declared_twice` — a vocabulary such as the
  kinds that are losses is declared once: a kind added to one of two copies
  would make ``Field.max`` report the loud end while the 1-D cut drew its axis
  the other way.
* :func:`test_every_refusal_pin_names_its_refusal` — a ``pytest.raises`` that
  pins the exception type alone is satisfied by any refusal of that type: a
  test built to reach one refusal stays green when another, earlier one fires
  instead.
"""
import ast
import builtins
import collections
from pathlib import Path

import pytest

import uacpy
import uacpy.core.exceptions as _exceptions
import numpy as np
from uacpy.tests._doc_gate import package_python_files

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
        from uacpy.io.at_codes import BELLHOP_BEAM_TYPE_CODES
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
            ('at_codes.BELLHOP_BEAM_TYPE_CODES', BELLHOP_BEAM_TYPE_CODES,
             'bellhop._tables._BEAM_TYPE_RUN_TYPES', _BEAM_TYPE_RUN_TYPES),
            ('at_codes.BELLHOP_BEAM_TYPE_CODES', BELLHOP_BEAM_TYPE_CODES,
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
                    np.exp(1j * np.arange(8) * 0.3),
                    np.linspace(-60.0, 60.0, 13), positions=positions,
                    frequency=1000.0),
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
    problems += [f'new upward import: {entry}'
                 for entry in sorted(upward - _UPWARD_IMPORTS)]
    problems += [f'upward import gone, delete its allow-list entry: {entry}'
                 for entry in sorted(_UPWARD_IMPORTS - upward)]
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
    it is imported; and the imports that point up :data:`_LAYER_ORDER` are
    exactly the listed ones. The list only shrinks: a new entry is a new
    dependency to route downward, and a stale one is a fix to record by
    deleting it."""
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


#: The suffixes of SI units, which a public name leaves unsaid
#: (guide/conventions.md §1 "An SI unit goes unsaid"): metres, seconds,
#: hertz in either casing, metres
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
    read (guide/conventions.md §1)."""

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
        ``LAMBERT_MU_DB``."""
        offenders = _constants_with_a_unit_suffix(_public_constants())
        assert not offenders, (
            "public constant(s) spelling an SI unit or the unit of a "
            "plain-named quantity:\n" + "\n".join(offenders))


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


    def test_the_producer_engines_run_the_base_projection(self):
        """``PropagationModel._producer_settings`` projects with the pure
        ``_environment_projection``, which is what a producer's stage 1 is
        only while no producer engine overrides ``_project_environment``."""
        from uacpy.models import OASP, OAST, Bounce
        from uacpy.models.base import PropagationModel
        for cls in (Bounce, OASP, OAST):
            assert (cls._project_environment
                    is PropagationModel._project_environment), cls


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
    'dz': ('deltaz',), 'dr': ('deltar',), 'n_pade': ('np_pade', 'np'),
    'n_stability': ('nss', 'ns_stab', 'ns'), 'stability_range': ('rs', 'rs_stab'),
    'depth_decimation': ('dzm', 'ndz'), 'c0': ('c0_user',), 'earth_curvature': ('iflat',),
    'n_sediment_points': ('nzs',), 'rams_rotation': ('irot',), 'rams_rotation_angle_deg': ('theta',),
    # FLP MLimit (field.f90:67-68, :185, M = MIN(MLimit, MSrc)) is the n_modes knob
    'n_modes': ('M_limit', 'mode_limit'), 'n_wavenumbers': ('nw_samples', 'nk'),
    'launch_angles_deg': ('alpha',), 'ray_step': ('step',), 'time_max': ('t_max',),
    'n_time_samples': ('n_t_out',), 'march_start': ('t_start',), 'courant_factor': ('t_mult',),
    'freq_min': ('f_min', 'fmin'), 'freq_max': ('f_max', 'fmax'),
    'rmin': ('plot_rmin',), 'rmax': ('plot_rmax',),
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
