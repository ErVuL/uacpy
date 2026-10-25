"""The harmonisation gates: one rule each over the public API read as one
surface (``uacpy.__all__`` and the ``__all__`` of every submodule ``uacpy``
exposes), or over the package source by AST.

Each gate measures its offenders and fails naming every one. A gate with a
list of deliberate exceptions (:data:`_SENTENCE_TAILS`) also fails when a
listed entry does not occur, so the list holds only live exceptions.
"""
import ast
import dataclasses
import importlib
import inspect
import re
import warnings
from pathlib import Path

import uacpy
from uacpy.core import constants

_PACKAGE = Path(uacpy.__file__).resolve().parent

# ── the public surface ────────────────────────────────────────────────────

def _public_objects():
    """``(label, object)`` for every public name: the root's ``__all__``, the
    ``__all__`` of each lazily exposed submodule, ``uacpy.core`` and
    ``uacpy.core.results``, each object once."""
    modules = ['uacpy', *uacpy._LAZY_SUBMODULES.values(), 'uacpy.core',
               'uacpy.core.results']
    seen, out = set(), []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name in modules:
            mod = importlib.import_module(name)
            for attr in getattr(mod, '__all__', ()):
                obj = getattr(mod, attr, None)
                if obj is None or inspect.ismodule(obj) or id(obj) in seen:
                    continue
                seen.add(id(obj))
                out.append((f'{name}.{attr}', obj))
    return out


def _signature(obj):
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


def _uacpy_mro(klass):
    """``klass`` and the bases it inherits from that uacpy defines (a
    private base's public methods included), nearest first."""
    return [k for k in klass.__mro__
            if k.__module__.split('.')[0] == 'uacpy']


def _public_callables(*, inherited=False):
    """``(label, callable)`` for every public function, public class (its
    constructor) and public method a public class defines — or, with
    ``inherited``, also inherits from a uacpy base (``Exportable.to_netcdf``
    on every result), the nearest definition of each name."""
    out = []
    for label, obj in _public_objects():
        if inspect.isclass(obj):
            if issubclass(obj, BaseException):
                continue
            out.append((label, obj))
            seen = set()
            for klass in (_uacpy_mro(obj) if inherited else [obj]):
                for name, member in vars(klass).items():
                    if name.startswith('_') or name in seen:
                        continue
                    seen.add(name)
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member):
                        out.append((f'{label}.{name}', member))
        elif callable(obj):
            out.append((label, obj))
    return out


def _parameters(*, inherited=False):
    """``(label, Parameter)`` for every parameter of every public callable
    (:func:`_public_callables`), ``self``/``cls`` and
    ``*args``/``**kwargs`` left out."""
    for label, obj in _public_callables(inherited=inherited):
        sig = _signature(obj)
        if sig is None:
            continue
        for p in sig.parameters.values():
            if p.name in ('self', 'cls') or p.kind in (p.VAR_POSITIONAL,
                                                       p.VAR_KEYWORD):
                continue
            yield label, p


def _package_trees():
    """``(relative path, ast tree)`` of every package module (tests,
    examples and third_party left out)."""
    for path in sorted(_PACKAGE.rglob('*.py')):
        rel = path.relative_to(_PACKAGE).as_posix()
        if rel.split('/')[0] in ('tests', 'examples', 'third_party'):
            continue
        yield rel, ast.parse(path.read_text(encoding='utf-8'))


def _check(measured, what, allowed=()):
    """Fail naming every offender ``measured`` holds outside ``allowed``, and
    every ``allowed`` entry that does not occur (delete it)."""
    new = sorted(set(measured) - set(allowed))
    gone = sorted(set(allowed) - set(measured))
    problems = [f'{what}: {x}' for x in new] + \
        [f'{what} does not occur, delete its entry: {x}' for x in gone]
    assert not problems, '\n'.join(problems)


# ── rule 1: one word per idea ─────────────────────────────────────────────

def _type_of(p):
    """The annotation of ``p`` as text, ``Optional[...]`` and ``None``
    unions reduced to the inner type; ``None`` when it has none."""
    ann = p.annotation
    if ann is p.empty:
        return None
    text = ann if isinstance(ann, str) else \
        ann.__name__ if isinstance(ann, type) else str(ann)
    text = text.replace('typing.', '')
    if text == 'Any':
        return None
    text = re.sub(r'^Optional\[(.*)\]$', r'\1', text)
    text = re.sub(r'\s*\|\s*None$', '', text)
    return text


#: Words that name a carrier wherever they name a parameter.
_CARRIER_WORDS = {'env': 'Environment', 'environment': 'Environment',
                  'receiver': 'Receiver'}


def _carrier_words_naming_something_else():
    return {f'{label}({p.name}: {_type_of(p)})' for label, p in _parameters()
            if p.name in _CARRIER_WORDS and _type_of(p) is not None
            and _CARRIER_WORDS[p.name] not in _type_of(p)}


def test_a_carrier_word_names_its_carrier():
    """``env``, ``environment`` and ``receiver`` name their carrier in every
    public signature that annotates them: a Hamilton & Bachman fit string is
    ``hamilton_fit``, never ``environment``."""
    offenders = sorted(_carrier_words_naming_something_else())
    assert not offenders, offenders


#: Names that read ``max_<thing>`` / ``min_<thing>`` because they are caps
#: (at most so many points, so far, so many days), not the largest value of
#: a quantity.
_CAPS = frozenset({'max_points', 'max_order', 'max_distance_km', 'max_days',
                   'min_gap', 'max_depths', 'max_deg', 'min_deg',
                   'max_miss', 'max_launches'})


def _prefix_bounds():
    out = set()
    for label, obj in _public_callables():
        name = label.rsplit('.', 1)[-1]
        if re.match(r'^(max|min)_', name) and name not in _CAPS:
            out.add(label)
        sig = _signature(obj)
        for p in (sig.parameters.values() if sig else ()):
            if re.match(r'^(max|min)_', p.name) and p.name not in _CAPS:
                out.add(f'{label}({p.name})')
    for label, obj in _public_objects():
        if inspect.isclass(obj):
            for name, member in vars(obj).items():
                if isinstance(member, property) and \
                        re.match(r'^(max|min)_', name) and name not in _CAPS:
                    out.add(f'{label}.{name}')
    return out


def test_a_bound_is_spelt_quantity_then_bound():
    """The largest value of a quantity, or an interval's upper end, is
    ``<quantity>_max`` (``range_max``, ``depth_max``, ``freq_max``); the
    prefix form is kept for caps only (:data:`_CAPS`): an
    ``Environment.max_range`` beside ``Receiver.range_max`` fails it."""
    _check(_prefix_bounds(), 'prefix bound')


#: Pairs of keywords that name one argument.
_SYNONYM_PAIRS = (('ax', 'axes'), ('angle', 'theta'))


def _synonym_keywords():
    out = set()
    for label, obj in _public_callables():
        sig = _signature(obj)
        names = set(sig.parameters) if sig else set()
        for a, b in _SYNONYM_PAIRS:
            if a in names and b in names:
                out.add(f'{label}({a}, {b})')
    return out


def test_one_keyword_per_argument():
    """No public signature takes two keywords for one value, as
    ``plot_transfer_function(axes=, ax=)`` would."""
    _check(_synonym_keywords(), 'synonym pair')


#: Spellings an idea had beside its canonical one, each mapped to the one the
#: package uses. ``who`` is the label a refusal names: it lives on the private
#: form (``_name(..., *, who)``), never on a public signature.
_NON_CANONICAL_SPELLINGS = {
    'center_frequency': 'fc', 'centre': 'fc', 'centres': 'centers',
    'n_freqs': 'n_frequencies', 'nfreq': 'n_frequencies', 'seed': 'rng',
    'who': 'the private _name form',
    # "speed" for the scalar, as phase_speeds; every model's phase-speed
    # window; latitude keeps its plain name (degrees, stated); the ram.in
    # output strides, as the RAM model spells its own knob.
    'group_velocity': 'group_speeds', 'cmin': 'c_low', 'cmax': 'c_high',
    'latitude_deg': 'latitude', 'ndr': 'range_decimation',
    'ndz': 'depth_decimation',
    # An angle in degrees says so; radians, the SI unit, go unsaid.
    'angles': 'angles_deg', 'launch_angles': 'launch_angles_deg',
    'source_angles': 'source_angles_deg',
    'receiver_angles': 'receiver_angles_deg',
    'grazing_angles': 'grazing_angles_deg',
    'pattern_angles': 'pattern_angles_deg',
    'critical_angle': 'critical_angle_deg', 'best_angle': 'best_angle_deg',
    'bearings': 'bearings_deg', 'dip_angle': 'dip_angle_deg',
    'rams_rotation_angle': 'rams_rotation_angle_deg',
    # One keyword picks an interpolation; a count is n_ + what it counts; a
    # plotter's unit keyword is <axis>_unit; a seabed speed is a sound speed;
    # the density at a source is the source's density, as on modal_field.
    'interp': 'method', 'n_doppler': 'n_doppler_shifts',
    'n_slowness': 'n_slownesses', 'time_units': 'time_unit',
    'seabed_speed': 'seabed_sound_speed', 'c_bottom': 'seabed_sound_speed',
    'rho_source': 'source_density',
}


def _record_classes():
    """Every engine's settings record: its fields are saved with each
    result, so they are public names too."""
    import uacpy.models  # noqa: F401  (imports every engine's record)
    from uacpy.core.run_settings import EngineSettings
    found, todo = [], [EngineSettings]
    while todo:
        for sub in todo.pop().__subclasses__():
            found.append(sub)
            todo.append(sub)
    return found


#: Parsed source files, by path, for :func:`_self_attributes`.
_SOURCE_TREES = {}


def _self_attributes(klass):
    """The public attribute names the methods of ``klass`` (one uacpy
    class, its own body only) assign on ``self`` — ``self.name = …`` and the
    frozen form ``object.__setattr__(self, 'name', …)`` — read from the
    source file its methods were compiled from."""
    files = set()
    for member in vars(klass).values():
        if isinstance(member, (staticmethod, classmethod)):
            member = member.__func__
        if isinstance(member, property):
            member = member.fget
        code = getattr(member, '__code__', None)
        if code is not None and not code.co_filename.startswith('<'):
            files.add(code.co_filename)
    names = set()
    for path in files:
        if path not in _SOURCE_TREES:
            _SOURCE_TREES[path] = ast.parse(
                Path(path).read_text(encoding='utf-8'))
        for node in ast.walk(_SOURCE_TREES[path]):
            if not (isinstance(node, ast.ClassDef)
                    and node.name == klass.__name__):
                continue
            for sub in ast.walk(node):
                targets = []
                if isinstance(sub, ast.Assign):
                    targets = sub.targets
                elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                    targets = [sub.target]
                for target in targets:
                    if (isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == 'self'):
                        names.add(target.attr)
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == '__setattr__'
                        and len(sub.args) >= 2
                        and isinstance(sub.args[0], ast.Name)
                        and sub.args[0].id == 'self'
                        and isinstance(sub.args[1], ast.Constant)
                        and isinstance(sub.args[1].value, str)):
                    names.add(sub.args[1].value)
    return {name for name in names if not name.startswith('_')}


def _public_attributes(klass):
    """The public names an instance of ``klass`` answers besides its
    methods: the properties and other class-level attributes, and the
    attributes its methods set on ``self``, over ``klass`` and the uacpy
    bases it inherits from."""
    names = set()
    for base in _uacpy_mro(klass):
        names |= {name for name, member in vars(base).items()
                  if not name.startswith('_')
                  and not inspect.isfunction(member)
                  and not isinstance(member, (staticmethod, classmethod))}
        names |= _self_attributes(base)
    return names


def _attributes_set_from_outside():
    """``'<file>:<line> .<name> = …'`` for every assignment in the package
    that sets a non-canonical spelling as an attribute of any object — the
    ``slab.source_weights = …`` form a run stamps its results with, which no
    class body shows — including the elements of a tuple or list target
    (``slab.nfreq, n = …``, starred ones too), ``setattr(x, '<name>', …)``
    and ``object.__setattr__(x, '<name>', …)``."""
    def flat(targets):
        for target in targets:
            if isinstance(target, (ast.Tuple, ast.List)):
                yield from flat(target.elts)
            elif isinstance(target, ast.Starred):
                yield from flat([target.value])
            else:
                yield target

    out = set()
    for rel, tree in _package_trees():
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                targets = [node.target]
            names = [target.attr for target in flat(targets)
                     if isinstance(target, ast.Attribute)]
            if (isinstance(node, ast.Call)
                    and getattr(node.func, 'id',
                                getattr(node.func, 'attr', None))
                    in ('setattr', '__setattr__')
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)):
                names.append(node.args[1].value)
            off = [name for name in names if name in _NON_CANONICAL_SPELLINGS]
            if not off:
                continue
            # A comprehension carries no line of its own; its target does.
            line = getattr(node, 'lineno', None) or node.target.lineno
            out |= {f'{rel}:{line} .{name} = -> {_NON_CANONICAL_SPELLINGS[name]}'
                    for name in off}
    return out


def _non_canonical_spellings():
    """``'<where> <name> -> <canonical>'`` for every public parameter
    (inherited methods included), public class or record field, public
    attribute, property or class attribute, attribute set from outside a
    class, and documented metadata key spelt a non-canonical way."""
    def entry(where, name):
        return f'{where} {name} -> {_NON_CANONICAL_SPELLINGS[name]}'

    out = {entry(label, p.name) for label, p in _parameters(inherited=True)
           if p.name in _NON_CANONICAL_SPELLINGS}
    classes = [(label, obj) for label, obj in _public_objects()
               if inspect.isclass(obj)]
    classes += [(f'{k.__module__}.{k.__qualname__}', k)
                for k in _record_classes()]
    for label, klass in classes:
        names = list(getattr(klass, '_fields', ()))
        if dataclasses.is_dataclass(klass):
            names += [f.name for f in dataclasses.fields(klass)]
        names += sorted(_public_attributes(klass))
        out |= {entry(label, name) for name in names
                if name in _NON_CANONICAL_SPELLINGS}
    out |= _attributes_set_from_outside()
    from uacpy.core.results._base import _DOCUMENTED_METADATA
    out |= {entry(f'{model} metadata key', key)
            for model, key in _DOCUMENTED_METADATA
            if key in _NON_CANONICAL_SPELLINGS}
    return out


def test_one_spelling_per_idea():
    """A public parameter, a result or record field and a documented
    metadata key spell an idea one way: ``fc`` for a centre or carrier
    frequency, ``centers``, ``n_frequencies``, ``rng`` for a random
    generator, ``group_speeds``, ``c_low`` / ``c_high`` for a phase-speed
    window, ``latitude``, ``range_decimation`` / ``depth_decimation``, and
    an angle in degrees with its ``_deg`` (``angles_deg``,
    ``launch_angles_deg``, ``bearings_deg`` …); and no public signature
    takes the ``who`` label."""
    found = sorted(_non_canonical_spellings())
    assert not found, '\n'.join(found)


# ── rule 2: the dB reference ──────────────────────────────────────────────

_REFERENCE_NAMES = ('REFERENCE_PRESSURE_WATER', 'REFERENCE_PRESSURE_AIR')


def _default_pairs(fn):
    a = fn.args
    pos = a.posonlyargs + a.args
    return list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + \
        [(x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]


def _name_of(node):
    return node.id if isinstance(node, ast.Name) else \
        node.attr if isinstance(node, ast.Attribute) else None


def _reference_offenders():
    out = set()
    for rel, tree in _package_trees():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or \
                    fn.name.startswith('_') and fn.name != '__init__':
                continue
            for arg, default in _default_pairs(fn):
                named = _name_of(default)
                if named in _REFERENCE_NAMES and arg.arg != 'ref':
                    out.add(f'{rel} {fn.name}({arg.arg})')
                if arg.arg == 'ref' and named not in _REFERENCE_NAMES and \
                        not (isinstance(default, ast.Constant)
                             and default.value is None):
                    out.add(f'{rel} {fn.name}(ref={ast.unparse(default)})')
    return out


def test_the_dB_reference_is_always_ref():
    """A parameter defaulting to a reference pressure is named ``ref``, and
    ``ref`` defaults to a reference pressure or ``None``: a
    ``Field.sound_exposure_level(reference=REFERENCE_PRESSURE_WATER)`` fails
    it."""
    offenders = sorted(_reference_offenders())
    assert not offenders, offenders


def _is_level_unit(node):
    """Whether a declared unit is a level in decibels: ``'dB'``, ``'dB re
    …'`` or a ``level_unit(...)`` call. A rate in dB (``'dB/λ'``, the
    attenuation's plain-named unit) is not a level."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value == 'dB' or node.value.startswith('dB re')
    return isinstance(node, ast.Call) and _name_of(node.func) == 'level_unit'


def _declared_level_fields(trees):
    """``'path Class.field'`` for every field a class declares a level unit
    for — in ``_REPR_UNITS`` or the dict its ``_field_units`` returns — whose
    name does not end in ``_dB``."""
    out = set()
    for rel, tree in trees:
        for klass in ast.walk(tree):
            if not isinstance(klass, ast.ClassDef):
                continue
            tables = []
            for node in ast.walk(klass):
                if isinstance(node, ast.Assign) and any(
                        _name_of(t) == '_REPR_UNITS' for t in node.targets):
                    tables.append(node.value)
                elif (isinstance(node, ast.FunctionDef)
                      and node.name == '_field_units'):
                    tables += [d for d in ast.walk(node)
                               if isinstance(d, ast.Dict)]
            for table in tables:
                if not isinstance(table, ast.Dict):
                    continue
                for key, unit in zip(table.keys, table.values):
                    if (isinstance(key, ast.Constant) and _is_level_unit(unit)
                            and not key.value.endswith('_dB')):
                        out.add(f'{rel} {klass.name}.{key.value}')
    return out


def test_a_level_in_dB_carries_its_suffix():
    """A result or record field whose declared unit is a level in dB is
    named ``…_dB`` — ``BandLevels.levels_dB``,
    ``ProbabilisticSpectralEstimate.level_edges_dB``,
    ``OasnNoise.surface_noise_level_dB`` — as every dB input and result is
    (DOCUMENTATION.md §15). Attenuation in dB per wavelength keeps its plain
    name: its unit is a rate, not a level."""
    offenders = sorted(_declared_level_fields(_package_trees()))
    assert not offenders, offenders


def test_the_level_sweep_reads_both_unit_tables():
    """The far side: the sweep flags a plain-named level declared either
    way and passes a suffixed one and a dB rate."""
    tree = ast.parse(
        "class A:\n"
        "    _REPR_UNITS = {'gain': 'dB', 'gain_dB': 'dB',"
        " 'attenuation': 'dB/λ', 'depth': 'm'}\n"
        "class B:\n"
        "    def _field_units(self):\n"
        "        return {'levels': level_unit(self.ref, 'spectrum'),"
        " 'edges': 'dB re 1 µPa²', 'centers': 'Hz'}\n")
    assert sorted(_declared_level_fields([('m.py', tree)])) == [
        'm.py A.gain', 'm.py B.edges', 'm.py B.levels']


# ── rule 3: one place decides a default ───────────────────────────────────

#: Writer -> the engine whose knobs it writes.
_WRITER_ENGINE = {
    'write_bellhop_env_file': 'Bellhop', 'write_kraken_env_file': 'Kraken',
    'write_scooter_env_file': 'Scooter', 'write_sparc_env_file': 'SPARC',
    'write_bounce_input_file': 'Bounce', 'write_oast_input': 'OAST',
    'write_oasn_input': 'OASN', 'write_oasp_input': 'OASP',
    'write_oasr_input': 'OASR', 'write_oass_input': 'OASS',
    'write_oassp_input': 'OASSP',
}

#: Knobs of the host, not of the deck: a writer may default them.
_HOST_KNOBS = frozenset({'verbose'})


def _writer_defaults():
    import uacpy.io as io
    out = set()
    for writer, engine in _WRITER_ENGINE.items():
        fn = getattr(io, writer, None)
        cls = getattr(uacpy, engine)
        if fn is None:
            continue
        knobs = set(inspect.signature(cls).parameters) - _HOST_KNOBS
        for p in inspect.signature(fn).parameters.values():
            if p.name in knobs and p.default is not p.empty \
                    and p.default is not None:
                out.add(f'{writer}({p.name}={p.default!r})')
    return out


def _engine_default_constants():
    """``{name: knob}`` of :mod:`uacpy.core.engine_defaults`, read from its
    source: the knob is the name after the engine prefix."""
    tree = ast.parse((_PACKAGE / 'core' / 'engine_defaults.py')
                     .read_text(encoding='utf-8'))
    names = [n.targets[0].id for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id.isupper() and n.targets[0].id != '__all__']
    return {n: n.split('_', 1)[1].lower() for n in names}


def _knob_default_offenders():
    """A knob with a named default stated as anything else: an engine
    constructor whose default is not the constant (or None), a writer
    whose default is not None or whose body never reads the constant."""
    import uacpy.io as io
    consts = _engine_default_constants()
    out = set()
    for writer, engine in _WRITER_ENGINE.items():
        prefix = engine.upper() + '_'
        mine = {k: n for n, k in consts.items() if n.startswith(prefix)}
        cls = getattr(uacpy, engine)
        init = inspect.getsource(cls.__init__)
        fn = getattr(io, writer, None)
        wsrc = inspect.getsource(fn) if fn is not None else ''
        for knob, name in mine.items():
            p = inspect.signature(cls).parameters.get(knob)
            if p is not None and p.default is not None and \
                    not re.search(rf'\b{knob}\b[^=\n]*= {name}\b', init):
                out.add(f'{engine}({knob}) states its default as a literal')
            if fn is None:
                continue
            wp = inspect.signature(fn).parameters.get(knob)
            if wp is not None and wp.default is not None:
                out.add(f'{writer}({knob}) has a default of its own')
            if wp is not None and name not in wsrc:
                out.add(f'{writer}({knob}) never reads {name}')
    return out


def test_a_knob_default_has_one_source():
    """An engine and its writer state a shared knob default once, as the
    named constant of :mod:`uacpy.core.engine_defaults`: the constructor
    defaults to it, the writer defaults to None and reads it."""
    _check(_knob_default_offenders(), 'knob default stated twice')


def test_no_engine_default_is_defined_twice():
    """A name of :mod:`uacpy.core.engine_defaults` is assigned nowhere
    else in the package."""
    names = set(_engine_default_constants())
    out = set()
    for rel, tree in _package_trees():
        if rel == 'core/engine_defaults.py':
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        out.add(f'{rel} {target.id}')
    _check(out, 'engine default defined twice')


def test_a_writer_states_no_default_the_model_resolves():
    """An io writer does not decide a knob's default a second time: a writer
    parameter named as its engine's knob has no default but ``None``."""
    _check(_writer_defaults(), 'writer default')


#: The constants a default must be spelt as, by parameter-name pattern.
_DEFAULT_CONSTANTS = (
    (r'(^|_)(sound_speed|c0)$', 'DEFAULT_SOUND_SPEED'),
    (r'^ref$', 'REFERENCE_PRESSURE_WATER'),
    (r'(^|_)density(_z)?$', 'DEFAULT_WATER_DENSITY'),
)


def _literal_defaults():
    out = set()
    for rel, tree in _package_trees():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            a = fn.args
            pos = a.posonlyargs + a.args
            pairs = list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + \
                [(x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d]
            for arg, default in pairs:
                if not isinstance(default, ast.Constant) or \
                        isinstance(default.value, bool) or \
                        not isinstance(default.value, (int, float)):
                    continue
                for rx, const in _DEFAULT_CONSTANTS:
                    if re.search(rx, arg.arg) and \
                            float(default.value) == getattr(constants, const):
                        out.add(f'{rel}:{fn.lineno} {fn.name}({arg.arg}) '
                                f'-> {const}')
    return out


def test_defaults_name_their_constant():
    """A default equal to a package constant is spelt as the constant, so
    changing the package's water or reference pressure changes every
    signature at once."""
    offenders = sorted(_literal_defaults())
    assert not offenders, offenders


# ── rule 4: signature order ───────────────────────────────────────────────

#: Functions and methods that take a sample rate but no sampled record (they
#: create the samples): their ``sample_rate`` is keyword-only.
_NO_RECORD = (
    'uacpy.acoustic_signal.lfm_chirp', 'uacpy.acoustic_signal.hfm_chirp',
    'uacpy.acoustic_signal.tone_burst', 'uacpy.acoustic_signal.bpsk_modulate',
    'uacpy.acoustic_signal.make_bandlimited_noise',
    'uacpy.acoustic_signal.make_mseq_probe', 'uacpy.comms.janus_modulate',
    'uacpy.comms.janus_transmit', 'uacpy.comms.multipath_channel',
    'uacpy.comms.fading_taps', 'uacpy.acoustic_signal.impulse_response',
    'uacpy.Field.impulse_response', 'uacpy.Field.to_time_trace',
    'uacpy.Field.synthesize_time_series', 'uacpy.Arrivals.impulse_response',
    'uacpy.Arrivals.synthesize_time_series',
)

#: Functions that take a sampled record first: ``sample_rate`` follows it
#: positionally.
_AFTER_RECORD = ('uacpy.acoustic_signal.cepstrum', 'uacpy.acoustic_signal.welch')


def _sample_rate_kind(label):
    """The kind of ``sample_rate`` on ``label``: a module function
    (``pkg.mod.fn``) or a method of a class the module holds
    (``pkg.Class.method``)."""
    parts = label.split('.')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for cut in range(len(parts) - 1, 0, -1):
            try:
                obj = importlib.import_module('.'.join(parts[:cut]))
            except ImportError:
                continue
            for name in parts[cut:]:
                obj = getattr(obj, name)
            break
    return inspect.signature(obj).parameters['sample_rate'].kind


def test_sample_rate_follows_its_record():
    """``sample_rate`` is positional after the record it samples and
    keyword-only when there is no record: ``lfm_chirp(f0, f1, duration, *,
    sample_rate)``, ``cepstrum(data, sample_rate)``,
    ``H.impulse_response(sample_rate=fs)``."""
    from inspect import Parameter
    wrong = [f'{f} (positional)' for f in _NO_RECORD
             if _sample_rate_kind(f) != Parameter.KEYWORD_ONLY]
    wrong += [f'{f} (keyword-only)' for f in _AFTER_RECORD
              if _sample_rate_kind(f) == Parameter.KEYWORD_ONLY]
    # and nowhere is it the first positional
    wrong += [label for label, p in _parameters() if p.name == 'sample_rate'
              and p.kind is Parameter.POSITIONAL_OR_KEYWORD
              and list(inspect.signature(dict(_public_callables())[label])
                       .parameters).index('sample_rate') == 0]
    assert not wrong, wrong


#: A family's core arguments, in the order every member takes them.
_FAMILIES = {
    'beamforming': ('positions', 'angles_deg', 'frequency', 'sound_speed'),
}

def _out_of_order():
    out = set()
    for label, obj in _public_callables():
        sig = _signature(obj)
        if sig is None:
            continue
        names = [n for n, p in sig.parameters.items()
                 if p.kind is not p.KEYWORD_ONLY]
        for family, order in _FAMILIES.items():
            present = [n for n in order if n in names]
            if len(present) >= 2 and \
                    [n for n in names if n in present] != present:
                out.add(f'{label} ({family})')
    return out


def test_a_family_keeps_one_argument_order():
    """The core arguments of a family come in one order in every member's
    positional parameters (:data:`_FAMILIES`)."""
    _check(_out_of_order(), 'out-of-order member')


# ── rule 5: errors ────────────────────────────────────────────────────────

_BUILTIN_USER_ERRORS = ('ValueError', 'RuntimeError', 'AssertionError')

def _builtin_raises():
    out = set()
    for rel, tree in _package_trees():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or \
                    (fn.name.startswith('__') and fn.name != '__post_init__'):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) \
                        and isinstance(node.exc.func, ast.Name) \
                        and node.exc.func.id in _BUILTIN_USER_ERRORS:
                    out.add(f'{rel} {fn.name} {node.exc.func.id}')
    return out


def test_user_errors_are_uacpy_errors():
    """A refusal a user can reach raises a :class:`~uacpy.UACPYError`
    subclass, so ``except uacpy.UACPYError`` catches every one: a
    ``ValueError`` in ``RunSettings.__post_init__`` fails it."""
    _check(_builtin_raises(), 'builtin raise')


def _message_text(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value if isinstance(v, ast.Constant) else '{}'
                       for v in node.values)
    return None


#: Error classes that build their message from structured arguments.
_COMPOSED_ERRORS = frozenset({'UnsupportedFeatureError',
                              'ExecutableNotFoundError', 'InvalidDepthError'})

#: Refusals whose last interpolation is itself a stopped sentence: a
#: producer's problem, hint or remediation text, another uacpy error's
#: message, the NMFS-group sentence (``weighting._nmfs_group_note``), or
#: a " Did you mean 'x'?" after a stopped sentence (``_carrier``'s
#: ``_did_you_mean``, empty when nothing is close). The literal ends
#: mid-sentence; the message a user reads ends with the stop that text
#: carries.
_SENTENCE_TAILS = frozenset({
    'acoustic_signal/_synthesis.py require_source_waveform: ...{}: {}',
    'core/_beamforming.py snapshot_covariance: ...be a numeric array; got {}. {}',
    'core/_carrier.py __init__: ...xpected keyword argument {}.{}',
    'core/_carrier.py _carrier_init: ...xpected keyword argument {}.{}',
    'core/_carrier.py refuse_unknown_attribute: ... change nothing the {} uses.{}',
    'core/acoustics/weighting.py _hearing_group: ...{}: {}',
    'core/_validate.py _nyquist_check: ...{}: {} ({} Hz) is {} {}',
    'core/_validate.py _nyquist_check: ...{}: {} {} Hz are {} {}',
    'core/_validate.py require_finite_signal: ...umpy holds as dtype=object. {}',
    'core/_validate.py require_positive_finite_scalar: ...e > 0{} and finite (got {}).{}',
    'core/_validate.py require_real_scalar: ...{} must be {}{} (got {}).{}',
    'core/_validate.py require_real_signal: ... be real (got complex input){}',
    'core/boundary.py _delegate_write: ...{}.{} = {}: {}',
    'data/wind_live.py _wind_speed: ... no wind speed at ({}, {}): {}',
    'io/bathy_io.py _boundary_rows: ..., value) rows, got shape {}.{}',
    'io/env_reader.py _vector: ...read_env: {}, {}: {}',
    'io/oases_reader.py read_oases_rhs_header: ...s smooth. Underlying error: {}',
    'models/_checks.py require_timeseries_signal: ....run(run_mode=TIME_SERIES): {}',
    'models/_knobs.py refuse_unknown_knob: ... change nothing a run reads.{}',
    'models/oases/oasp.py _oasp_sweep: ...ompute the top of the band. {}',
    'models/ram/_band.py broadband_frequencies: ...ro or negative frequencies. {}',
    'models/ram/_grid.py optimize_grid_relaxing: ...this range. Optimiser said: {}',
    'models/scooter/_plan.py refuse_too_few_wavenumbers: ...w = {} and c_high = {} m/s. {}',
})


def _refusal_message(call):
    """The node holding the message text of the error ``call`` builds:
    ``stderr=`` for a ModelExecutionError (its first argument is the
    model's name), ``None`` for an error that composes its message from
    structured arguments (:data:`_COMPOSED_ERRORS`: the feature, the
    executable, the depths), the first argument otherwise."""
    name = _name_of(call.func)
    if name in _COMPOSED_ERRORS:
        return None
    if name == 'ModelExecutionError':
        return {k.arg: k.value for k in call.keywords}.get('stderr')
    return call.args[0] if call.args else None


def _unstopped_in(rel, tree):
    """``rel function: ...tail`` for each raise in ``tree`` whose literal
    message does not end as a sentence does."""
    out = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Raise)
                    and isinstance(node.exc, ast.Call)):
                continue
            message = _refusal_message(node.exc)
            text = _message_text(message) if message is not None else None
            # an interpolation is not a stop: '{got!r}.' ends one
            if text and not text.rstrip().endswith(
                    ('.', '?', ')', '"', "'", ':')):
                out.add(f'{rel} {fn.name}: ...{text.rstrip()[-30:]}')
    return out


def _unstopped_messages():
    out = set()
    for rel, tree in _package_trees():
        out |= _unstopped_in(rel, tree)
    return out


def test_the_stop_rule_reads_only_the_message_argument():
    """The rule reads the message an error is built from, never another
    argument: a composed error's feature name and a ModelExecutionError's
    model name are not messages."""
    source = (
        "def f():\n"
        "    raise UnsupportedFeatureError('OASP', 'read_oasp_trf')\n"
        "def g():\n"
        "    raise ModelExecutionError('OASSP', return_code=0,\n"
        "                              stderr='the rhs differs.')\n"
        "def h():\n"
        "    raise ModelExecutionError('OASSP', return_code=0,\n"
        "                              stderr='the rhs differs')\n"
        "def k():\n"
        "    raise ConfigurationError('no stop here')\n")
    found = _unstopped_in('m.py', ast.parse(source))
    assert found == {'m.py h: ...the rhs differs',
                     'm.py k: ...no stop here'}, found


def test_every_refusal_ends_with_a_stop():
    """A literal refusal message ends as a sentence does; a message whose last
    character is an interpolation has no stop."""
    _check(_unstopped_messages(), 'unstopped message', _SENTENCE_TAILS)


# ── rule 6: numpydoc ──────────────────────────────────────────────────────

def _documented_names(doc, section='Parameters'):
    lines = doc.splitlines()
    names, inside = [], False
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ''
        if re.fullmatch(r'-{3,}', nxt.strip()) and line.strip():
            inside = line.strip() in (section, 'Other Parameters')
            continue
        if inside:
            m = re.match(r'^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)'
                         r'\s*(:|$)', line)
            if m:
                names += [n.strip().lstrip('*') for n in m.group(1).split(',')]
    return names


def _parameter_names(sig):
    """The names a Parameters section owes an entry: every parameter of
    ``sig`` but ``self`` / ``cls`` (a method reached through its class
    carries one) and the ``*args`` / ``**kwargs`` catch-alls."""
    return [n for n, p in (sig.parameters.items() if sig else ())
            if n not in ('self', 'cls')
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def test_a_method_owes_no_entry_for_self():
    """``self``, ``cls`` and the catch-alls owe no entry; every other
    parameter does."""
    class Probe:
        def only_self(self):
            pass

        def with_args(self, a, *rest, b=1, **extra):
            pass

        @classmethod
        def build(cls, c):
            pass

    assert _parameter_names(inspect.signature(Probe.only_self)) == []
    assert _parameter_names(inspect.signature(Probe.with_args)) == ['a', 'b']
    assert _parameter_names(inspect.signature(Probe.__dict__['build']
                                              .__func__)) == ['c']


def _undocumented():
    out = set()
    for label, obj in _public_callables():
        doc = inspect.getdoc(obj) or ''
        if not re.search(r'^Parameters\n-{3,}', doc, re.M):
            continue
        sig = _signature(obj)
        if sig is None:
            continue
        documented = set(_documented_names(doc))
        missing = [n for n in _parameter_names(sig) if n not in documented]
        if missing:
            out.add(f'{label}: {", ".join(missing)}')
    return out


def test_every_documented_callable_names_its_parameters():
    """A Parameters section names every parameter of its signature."""
    _check(_undocumented(), 'undocumented parameter set')


def _no_parameters_section():
    out = set()
    for label, obj in _public_callables():
        if not inspect.isfunction(obj) or label.count('.') > 2 and \
                inspect.isclass(dict(_public_objects()).get(
                    label.rsplit('.', 1)[0])):
            continue
        names = _parameter_names(_signature(obj))
        if names and not re.search(r'^Parameters\n-{3,}',
                                   inspect.getdoc(obj) or '', re.M):
            out.add(label)
    return out


def test_a_public_function_with_parameters_has_a_Parameters_section():
    """A public function that takes parameters documents them in a
    numpydoc Parameters section."""
    _check(_no_parameters_section(), 'function without a Parameters section')


# ── rule 7: the export protocol ───────────────────────────────────────────

#: Behavioural classes, which hold no record to export.
_BEHAVIOURAL = frozenset({
    'Job', 'ModelSpec', 'FRF', 'CommsReceiver', 'OFDMReceiver',
    'OFDMTransmitter', 'Transmitter', 'Modulator', 'ConvCode', 'DFE',
})

def _not_exportable():
    from uacpy.core._export import Exportable
    from uacpy.models.base import PropagationModel
    out = set()
    for label, obj in _public_objects():
        if not inspect.isclass(obj) or issubclass(obj, BaseException) or \
                issubclass(obj, PropagationModel) or \
                obj.__name__ in _BEHAVIOURAL or \
                any(b.__name__ == 'Enum' for b in obj.__mro__):
            continue
        if not issubclass(obj, Exportable) and not (
                hasattr(obj, 'to_dict') and hasattr(obj, 'from_dict')):
            out.add(label)
    return out


def test_every_public_record_type_is_exportable():
    """A public record type is on the export protocol (or at least saves
    and loads through ``to_dict`` / ``from_dict``)."""
    _check(_not_exportable(), 'record type off the protocol')


# ── rule 8: package code never reads metadata ─────────────────────────────

def _metadata_reads():
    out = set()
    for rel, tree in _package_trees():
        for node in ast.walk(tree):
            target = None
            if isinstance(node, ast.Subscript) and \
                    isinstance(node.ctx, ast.Load) and \
                    isinstance(node.value, ast.Attribute) and \
                    node.value.attr == 'metadata' and \
                    isinstance(node.slice, ast.Constant):
                target = node.slice.value
            elif isinstance(node, ast.Call) and \
                    isinstance(node.func, ast.Attribute) and \
                    node.func.attr == 'get' and node.args and \
                    isinstance(node.args[0], ast.Constant):
                holder = node.func.value
                # ``(x.metadata or {}).get(key)`` reads metadata too
                if isinstance(holder, ast.BoolOp):
                    holder = holder.values[0]
                if isinstance(holder, ast.Attribute) and \
                        holder.attr == 'metadata':
                    target = node.args[0].value
            if target is not None:
                out.add(f'{rel}: {target}')
    return out


def test_package_code_reads_no_metadata_key():
    """Package code reads no ``metadata`` key: metadata is identity and
    provenance, and a setting is read from ``result.run_settings`` (a
    ``Covariance`` reading its unit from ``metadata['unit']`` fails it)."""
    _check(_metadata_reads(), 'metadata read')
