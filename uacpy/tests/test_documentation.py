"""
Gate tests for the ``docs/`` tree.

The two checkers under ``docs/`` are the single source of truth; this module
imports and runs them so a developer gets the same verdict from ``pytest`` as
from the command line, and so CI enforces them without extra workflow steps.

Both checks are pure-Python and take about a second — no binaries, no network,
no ``slow`` marker. Figure regeneration is deliberately *not* tested here: it
needs the native binaries and runs for several minutes, so it stays a manual
step (``python docs/generate_model_figures.py``).

What these catch that the rest of the suite does not: a renamed page leaving a
dead cross-reference, and the wreckage of an interrupted or twice-applied edit
— duplicated blocks, unbalanced fences, code samples that fail to parse.

The second half of this module holds the pages to the *code*. The cells
that state a fact of the code — the capability and run-mode matrices, the
Default column of every parameter table, the examples index — are written
by ``docs/generate_tables.py`` between ``generated`` markers, and one test
here runs its check. Each model page's worked-example code must be verbatim
figure-script code (the pages claim "the code below is that code"), and the
samples of every page must name what the package has.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import uacpy

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention

DOCS_DIR = Path(uacpy.__file__).resolve().parent.parent / "docs"
REPO_ROOT = Path(uacpy.__file__).resolve().parent.parent

#: Applied to the tests that actually READ ``docs/``. It is deliberately
#: NOT a module-level ``pytestmark``: much of this file gates the shipped
#: sources and the README, and those must keep running in a checkout without
#: ``docs/`` -- the one place where a silently skipped doc gate would matter
#: most.
requires_docs = pytest.mark.skipif(
    not DOCS_DIR.is_dir(),
    reason="docs/ is not present (source checkout only)",
)


def _load(name: str) -> ModuleType:
    """Import a checker from ``docs/`` by path; it is not an installed module."""
    path = DOCS_DIR / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"{path} is missing")
    spec = importlib.util.spec_from_file_location(f"_docs_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The repo-root pages sit outside docs/ and would otherwise escape every gate.
REPO_ROOT_MD_PAGES = ("README.md",)


def _gate_pages(checker):
    """The pages the four docs gates hold: the ``docs/`` tree plus the
    repo-root ``README.md``."""
    yield from checker.markdown_files(DOCS_DIR)
    for name in REPO_ROOT_MD_PAGES:
        path = DOCS_DIR.parent / name
        if path.is_file():
            yield path


@requires_docs
def test_no_broken_relative_links() -> None:
    """Every relative link and image target in the docs resolves on disk."""
    checker = _load("check_links")

    broken = [
        f"{path.relative_to(checker.REPO_ROOT)}:{line}: -> {target}"
        for path in _gate_pages(checker)
        for line, target in checker.broken_links(path)
    ]

    assert not broken, "broken relative link(s):\n" + "\n".join(broken)


@requires_docs
def test_every_linked_doc_target_is_tracked_by_git() -> None:
    """A link target that exists on disk but not in git resolves in the
    checkout that wrote it and 404s in every fresh clone — the local suite
    stays green on a tree CI fails. Needs git metadata: a tarball or
    exported checkout skips, and CI's fresh clone is the backstop there."""
    import subprocess

    checker = _load("check_links")
    repo = checker.REPO_ROOT
    if not (repo / ".git").exists():
        pytest.skip("no git metadata in this checkout")
    proc = subprocess.run(["git", "-C", str(repo), "ls-files"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.skip("git unavailable")
    tracked = set(proc.stdout.splitlines())

    untracked = []
    for path in _gate_pages(checker):
        text = path.read_text(encoding="utf-8", errors="replace")
        for line, target in checker.link_targets(text):
            from urllib.parse import unquote
            file_part = unquote(target.split("#", 1)[0])
            if not file_part:
                continue
            resolved = (path.parent / file_part).resolve()
            if not resolved.exists() or resolved.is_dir():
                continue
            rel = str(resolved.relative_to(repo))
            if rel not in tracked:
                untracked.append(
                    f"{path.relative_to(repo)}:{line}: -> {target}")
    assert not untracked, (
        "doc link target(s) present on disk but not tracked by git — "
        "`git add` them or the linking page breaks in every fresh clone:\n"
        + "\n".join(untracked))


@requires_docs
def test_every_section_cross_reference_names_a_real_heading() -> None:
    """Every ``#fragment`` in the docs resolves to a heading in the file it
    points at.

    The pages cross-reference each other by section number — ``[§4](#4-…)`` —
    so renumbering or retitling a heading breaks every pointer at it while the
    file path stays valid, which is all :func:`broken_links` looks at.
    """
    checker = _load("check_links")
    cache = {}

    dead = [
        f"{path.relative_to(checker.REPO_ROOT)}:{line}: -> {target}"
        for path in _gate_pages(checker)
        for line, target in checker.broken_anchors(path, cache)
    ]

    assert not dead, "dead section anchor(s):\n" + "\n".join(dead)


@requires_docs
def test_documentation_is_structurally_sound() -> None:
    """No unbalanced fences, duplicated blocks, dead figures or bad tables."""
    checker = _load("check_structure")

    problems = [
        f"{path.relative_to(checker.REPO_ROOT)}: {kind}: {detail}"
        for path in _gate_pages(checker)
        for kind, detail in checker.check_page(path)
    ]

    assert not problems, "structural problem(s):\n" + "\n".join(problems)


@requires_docs
def test_every_documented_code_sample_parses() -> None:
    """Python samples and REPL transcripts are syntactically valid.

    Separated from the structural test so a broken sample names itself in the
    failure rather than hiding among unrelated formatting problems.
    """
    checker = _load("check_structure")

    broken = [
        f"{path.relative_to(checker.REPO_ROOT)}: {kind}: {detail}"
        for path in _gate_pages(checker)
        for kind, detail in checker.check_page(path)
        if kind.startswith("SYNTAX_")
    ]

    assert not broken, "unparseable code sample(s):\n" + "\n".join(broken)


# ═══════════════════════════════════════════════════════════════════════════
# Documentation ↔ code consistency
# ═══════════════════════════════════════════════════════════════════════════

import ast      # noqa: E402
import pkgutil  # noqa: E402
import inspect  # noqa: E402
import re       # noqa: E402

# ── the generated regions ─────────────────────────────────────────────────
#
# The cells that state a fact of the code — the capability and run-mode
# matrices, the examples index — sit between ``generated`` markers and are written by
# ``docs/generate_tables.py``; ``test_docs_generated_tables.py`` tests the
# generator itself.


def _region_specs(path: Path) -> list:
    """The ``KIND [ARGUMENTS]`` of each generated region of a page."""
    return _load("generate_tables").region_specs(
        path.read_text(encoding="utf-8"))


@requires_docs
def test_the_generated_regions_say_what_the_code_says(capsys) -> None:
    """``python docs/generate_tables.py --check`` passes: every generated
    region states the run modes, capability flags and example scripts the
    code has, and none names an engine, a parameter or a script
    the code lacks."""
    status = _load("generate_tables").main(["--check"])
    assert status == 0, (
        "generated documentation regions are stale or need a decision; run "
        "`python docs/generate_tables.py`:\n" + capsys.readouterr().out)


@requires_docs
def test_every_table_of_code_facts_is_a_generated_region() -> None:
    """The check holds only what is marked, so the marks are held here:
    ``docs/reference/models/index.md`` carries the capability table and the
    two matrices, ``docs/examples.md`` the examples index and its count."""
    index = DOCS_DIR / "reference" / "models" / "index.md"
    assert {"capabilities", "features", "run-modes"} <= set(
        _region_specs(index))
    examples = DOCS_DIR / "examples.md"
    assert {"examples", "example-count"} <= set(_region_specs(examples))


# ── worked example ↔ figure script containment ────────────────────────────

def _strip_inline_comment(line: str) -> str:
    """``line`` without any trailing ``#`` comment (quote-aware), stripped."""
    out, quote = [], None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out).strip()


def _code_line_set(text: str) -> set:
    """Every non-blank line of ``text``, comment-stripped and whitespace-
    normalized — the unit the containment gate compares at."""
    return {s for s in map(_strip_inline_comment, text.splitlines()) if s}


#: ``<!-- figure-script: kraken.py -->`` on the line above a heading: the
#: section under that heading draws its figures with code from that
#: ``docs/figure_scripts/`` module, and its python blocks are that code.
_FIGURE_SCRIPT_MARKER = re.compile(
    r"^<!-- figure-script: (\w+\.py) -->\n(#+) .*$", re.M)


def _marked_section(page_text: str, match) -> str:
    """The section under the marked heading, to the next heading of the same
    or a shallower level. A ``#`` line inside a code fence is a comment."""
    rest = page_text[match.end():]
    heading = re.compile(rf"#{{1,{len(match.group(2))}}} ")
    fenced, end = False, 0
    for line in rest.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and heading.match(line):
            return rest[:end]
        end += len(line)
    return rest


@requires_docs
def test_worked_examples_are_drawn_from_the_figure_scripts() -> None:
    """A page section marked with its figure script holds that script's code.

    Every code line of every ```python block in a section marked
    ``<!-- figure-script: NAME.py -->`` must appear verbatim in that
    ``docs/figure_scripts/`` module or in ``_common.py`` (the scripts import
    their shared scenarios from there; the pages inline them), so the code a
    page shows cannot drift from the figure it shows.

    Comparison is per line, whitespace-normalized, with trailing ``#``
    comments stripped on both sides. Three doc-side line kinds are exempt,
    because the pages legitimately condense the scripts there: ``import`` /
    ``from`` lines (scripts also import matplotlib and ``_common``), pure
    comments, and ``...`` elision markers.
    """
    common = _code_line_set(
        (DOCS_DIR / "figure_scripts" / "_common.py").read_text(
            encoding="utf-8"))

    problems, pages, total = [], set(), 0
    for page_path in sorted(DOCS_DIR.rglob("*.md")):
        page_text = page_path.read_text(encoding="utf-8")
        page = page_path.relative_to(DOCS_DIR).as_posix()
        for match in _FIGURE_SCRIPT_MARKER.finditer(page_text):
            script = match.group(1)
            script_path = DOCS_DIR / "figure_scripts" / script
            if not script_path.is_file():
                problems.append(f"{page}: no figure script {script}")
                continue
            corpus = _code_line_set(
                script_path.read_text(encoding="utf-8")) | common
            blocks = re.findall(r"```python\n(.*?)```",
                                _marked_section(page_text, match), re.S)
            checked = 0
            for bi, block in enumerate(blocks):
                for line in block.splitlines():
                    s = _strip_inline_comment(line)
                    if not s or s.startswith(("import ", "from ", "...")):
                        continue
                    checked += 1
                    if s not in corpus:
                        problems.append(
                            f"{page} (block {bi}): not in {script} or "
                            f"_common.py: {s!r}")
            # Silence must mean "every line agreed", never "the parser
            # matched nothing".
            if checked < 5:
                problems.append(
                    f"{page}: only {checked} checked line(s) under the "
                    f"{script} marker")
            pages.add(script)
            total += checked
    assert not problems, ("worked-example ↔ figure-script drift:\n"
                          + "\n".join(problems))
    # Every engine with a figure script shows one marked section somewhere.
    assert {"bellhop.py", "bounce.py", "kraken.py", "ram.py", "scooter.py",
            "sparc.py"} <= pages, sorted(pages)
    assert total >= 60, total


# ═══════════════════════════════════════════════════════════════════════════
# Documented samples and example scripts ↔ the live API
# ═══════════════════════════════════════════════════════════════════════════

#: ``docs/superpowers/`` holds dated implementation plans and design specs —
#: records of what was proposed on a given day, not claims about today's API.
_API_SCAN_SKIP_DIRS = ("superpowers",)


def _uacpy_bindings(tree: ast.AST) -> dict:
    """``local name -> dotted uacpy path`` for every uacpy import in ``tree``."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "uacpy" or alias.name.startswith("uacpy."):
                    out[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname
                        else alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level or not (module == "uacpy"
                                  or module.startswith("uacpy.")):
                continue
            for alias in node.names:
                if alias.name != "*":
                    out[alias.asname or alias.name] = f"{module}.{alias.name}"
    return out


def _resolve_dotted(dotted: str):
    """``(object, None)`` or ``(None, first unresolvable prefix)``."""
    parts = dotted.split(".")
    obj = importlib.import_module(parts[0])
    seen = parts[0]
    for part in parts[1:]:
        seen += "." + part
        nxt = getattr(obj, part, None)
        if nxt is None:
            try:
                nxt = importlib.import_module(seen)
            except ImportError:
                return None, seen
        obj = nxt
    return obj, None


def _attribute_chain(node: ast.AST):
    """``Name.a.b`` -> ``['Name', 'a', 'b']``; None for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return list(reversed(parts))


def _method_on_fresh_instance(call: ast.Call, bindings: dict):
    """``(display chain, dotted path)`` for ``Class(...).method(...)``.

    Returns None unless the receiver is a direct construction of a uacpy class
    — a factory or classmethod call returns something this walker cannot name.
    """
    func = call.func
    if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call)):
        return None
    ctor = _attribute_chain(func.value.func)
    if not ctor or ctor[0] not in bindings:
        return None
    dotted = ".".join([bindings[ctor[0]]] + ctor[1:])
    obj, _ = _resolve_dotted(dotted)
    if obj is None or not inspect.isclass(obj):
        return None
    return [".".join(ctor) + "()", func.attr], f"{dotted}.{func.attr}"


def _constructed_instances(tree: ast.AST, bindings: dict) -> dict:
    """``variable -> dotted class path`` for names assigned exactly once from
    a direct class construction. A classmethod or factory call returns
    something this walker cannot name, so only real classes are recorded."""
    counts, candidates = {}, {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            counts[target.id] = counts.get(target.id, 0) + 1
            if not isinstance(node.value, ast.Call):
                continue
            chain = _attribute_chain(node.value.func)
            if not chain or chain[0] not in bindings:
                continue
            dotted = ".".join([bindings[chain[0]]] + chain[1:])
            obj, missing = _resolve_dotted(dotted)
            if obj is not None and inspect.isclass(obj):
                candidates[target.id] = dotted
    return {k: v for k, v in candidates.items() if counts.get(k) == 1}


def _api_problems(label: str, tree: ast.AST, inherited: dict = None) -> list:
    """Names and keyword arguments in ``tree`` that the live API cannot take.

    ``inherited`` carries the imports the rest of the page already made: a
    doc page imports once near the top and the later blocks use the names
    without repeating the import.
    """
    bindings = dict(inherited or {})
    bindings.update(_uacpy_bindings(tree))
    if not bindings:
        return []
    instances = _constructed_instances(tree, bindings)
    found, seen = [], set()

    def note(detail):
        if detail not in seen:
            seen.add(detail)
            found.append(f"{label}: {detail}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _attribute_chain(node)
            if chain and len(chain) > 1 and chain[0] in bindings:
                dotted = ".".join([bindings[chain[0]]] + chain[1:])
                if _resolve_dotted(dotted)[0] is None:
                    note(f"{'.'.join(chain)} does not resolve "
                         f"({_resolve_dotted(dotted)[1]})")
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if chain is None:
            # ``Bellhop().supports_mode(...)`` — the receiver is a fresh
            # instance rather than a name, so read the method off the class
            # the constructor call names.
            inner = _method_on_fresh_instance(node, bindings)
            if inner is None:
                continue
            chain, dotted = inner
        elif chain[0] in bindings:
            dotted = ".".join([bindings[chain[0]]] + chain[1:])
        elif chain[0] in instances and len(chain) == 2:
            # One hop only: ``model.run(...)`` names a method of the class,
            # while a deeper chain walks through instance attributes that are
            # invisible on the class object.
            dotted = ".".join([instances[chain[0]]] + chain[1:])
        else:
            continue
        obj, missing = _resolve_dotted(dotted)
        if obj is None:
            note(f"{'.'.join(chain)} does not resolve ({missing})")
            continue
        if not (inspect.isclass(obj) or inspect.isfunction(obj)
                or inspect.ismethod(obj)):
            continue
        try:
            sig = inspect.signature(
                obj.__init__ if inspect.isclass(obj) else obj)
        except (TypeError, ValueError):
            continue
        params = dict(sig.parameters)
        first = next(iter(params), None)
        if first in ("self", "cls"):
            params.pop(first)
        if any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in params.values()):
            continue
        accepted = {n for n, p in params.items()
                    if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                  inspect.Parameter.KEYWORD_ONLY)}
        for keyword in node.keywords:
            if keyword.arg is not None and keyword.arg not in accepted:
                note(f"{'.'.join(chain)}({keyword.arg}=…) is not a parameter; "
                     f"it takes {sorted(accepted)}")
    return found


def _page_code_blocks(path: Path):
    """``(first line number, tree)`` for each python block in a markdown page."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        fence = re.match(r"^\s*```(\w*)\s*$", lines[i])
        if not fence:
            i += 1
            continue
        start = i + 1
        j = start
        while j < len(lines) and not re.match(r"^\s*```\s*$", lines[j]):
            j += 1
        body, i = lines[start:j], j + 1
        if fence.group(1).lower() not in ("python", "py", "pycon"):
            continue
        source = "\n".join(body)
        if any(ln.startswith(">>> ") for ln in body):
            source = "\n".join(
                ln[4:] for ln in body
                if ln.startswith(">>> ") or ln.startswith("... "))
        try:
            yield start + 1, ast.parse(source)
        except SyntaxError:
            continue            # already reported by the parse gate above


def _documented_python_units():
    """``(label, tree, page imports)`` for every python sample in the docs and
    every example script — the two places the package shows code it claims a
    user can run. A page's blocks share the imports made anywhere on it, since
    a page imports once near the top and the later blocks just use the names.
    """
    root = Path(uacpy.__file__).resolve().parent.parent
    for directory in ((root / "uacpy" / "examples"),
                      (DOCS_DIR / "figure_scripts")):
        for path in sorted(directory.glob("*.py")):
            yield (str(path.relative_to(root)),
                   ast.parse(path.read_text(encoding="utf-8")), {})

    pages = [p for p in sorted(DOCS_DIR.rglob("*.md"))
             if not any(d in p.parts for d in _API_SCAN_SKIP_DIRS)]
    if (root / "README.md").is_file():
        pages.append(root / "README.md")
    for path in pages:
        blocks = list(_page_code_blocks(path))
        page_bindings = {}
        for _, tree in blocks:
            page_bindings.update(_uacpy_bindings(tree))
        for line, tree in blocks:
            yield f"{path.relative_to(root)}:{line}", tree, page_bindings


#: The namespaces a guide table's bare call name is looked up in; the
#: public classes each lists contribute their methods.
_TABLE_CALL_NAMESPACES = (
    'uacpy', 'uacpy.acoustics', 'uacpy.sonar', 'uacpy.noise',
    'uacpy.acoustic_signal', 'uacpy.comms', 'uacpy.metrics', 'uacpy.data',
    'uacpy.plot', 'uacpy.io')
_TABLE_CALL = re.compile(r"`([A-Za-z_][\w.]*)\(([^`]*)\)`")
_TABLE_IDENT = re.compile(r"^[A-Za-z_]\w*$")


def _table_call_candidates(dotted: str) -> list:
    """Every callable a table's ``name(...)`` can mean: the object a dotted
    ``uacpy.…`` path names, else each function and public-class method of
    that name in :data:`_TABLE_CALL_NAMESPACES`."""
    if dotted.startswith('uacpy.') and '.' in dotted:
        module, _, attr = dotted.rpartition('.')
        try:
            obj = getattr(importlib.import_module(module), attr, None)
        except ImportError:
            obj = None
        if callable(obj):
            return [obj]
    name = dotted.split('.')[-1]
    found = []
    for module_name in _TABLE_CALL_NAMESPACES:
        module = importlib.import_module(module_name)
        obj = getattr(module, name, None)
        if callable(obj) and obj not in found:
            found.append(obj)
        for cls_name in getattr(module, '__all__', ()):
            cls = getattr(module, cls_name, None)
            meth = cls.__dict__.get(name) if inspect.isclass(cls) else None
            if callable(meth) and meth not in found:
                found.append(meth)
    return found


def _table_call_problems(sig: inspect.Signature, args: list):
    """What a reader copying ``args`` into a call would trip on, or ``None``
    when ``args`` holds values (a call such as ``m_sequence(10)``) rather
    than parameter names.

    A bare name before ``*`` must be positional in the code, and there must
    be no more of them than the code's positional parameters; a ``name=``
    must be a parameter. Defaults are compared only in a row written as a
    signature (one holding a bare ``*``), since in a call ``name=value`` is
    a value."""
    params = [p for p in sig.parameters.values()
              if p.name not in ('self', 'cls')]
    by_name = {p.name: p for p in params}
    takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params)
    takes_args = any(p.kind == p.VAR_POSITIONAL for p in params)
    n_positional = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                       for p in params)
    is_signature = '*' in args
    problems, keyword_only, bare = [], False, 0
    for arg in args:
        if arg == '*':
            keyword_only = True
            continue
        if arg.startswith('*'):
            continue
        name, eq, value = (part.strip() for part in arg.partition('='))
        if not _TABLE_IDENT.match(name):
            return None
        param = by_name.get(name)
        if not eq:
            if keyword_only:
                continue
            bare += 1
            if param is not None and param.kind == param.KEYWORD_ONLY:
                problems.append(f"{name} is keyword-only")
            continue
        if param is None:
            if not takes_kwargs:
                problems.append(f"no parameter {name}")
            continue
        if value and is_signature:
            try:
                documented = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                continue
            if (param.default is not inspect.Parameter.empty
                    and param.default != documented):
                problems.append(f"{name} defaults to {param.default!r}, "
                                f"not {documented!r}")
    if bare > n_positional and not takes_args:
        problems.append(f"{bare} positional arguments, the code takes "
                        f"{n_positional}")
    return problems


@requires_docs
def test_guide_table_calls_fit_the_signatures() -> None:
    """A guide table's backticked ``name(...)`` is a call a reader copies:
    ``ts_cylinder(radius, length, frequency_hz, *, ...)`` printed a
    keyword-only argument as positional and the copied call raised
    ``TypeError``. A row passes when any callable of that name accepts it."""
    found = []
    for page in sorted((DOCS_DIR / 'guide').glob('*.md')):
        for no, line in enumerate(page.read_text(encoding='utf-8')
                                  .splitlines(), 1):
            if not line.lstrip().startswith('|'):
                continue
            for match in _TABLE_CALL.finditer(line):
                inner = match.group(2)
                if '…' in inner or '...' in inner:
                    continue
                args = [a.strip() for a in inner.split(',') if a.strip()]
                verdicts = []
                for fn in _table_call_candidates(match.group(1)):
                    try:
                        sig = inspect.signature(fn)
                    except (TypeError, ValueError):
                        continue
                    verdicts.append(_table_call_problems(sig, args))
                verdicts = [v for v in verdicts if v is not None]
                if verdicts and all(verdicts):
                    found.append(f"guide/{page.name}:{no} "
                                 f"{match.group(1)}({inner}): "
                                 + '; '.join(verdicts[0]))
    assert not found, ("guide table rows a copied call would fail on:\n"
                       + '\n'.join(found))


@requires_docs
def test_documented_samples_use_names_the_package_has() -> None:
    """Every ``uacpy.…`` name and keyword argument used by a documented sample
    or an example script exists in the live API.

    The parse gate above proves a sample is syntactically valid; this proves
    it would still bind. A renamed attribute, a dropped keyword or a moved
    submodule turns a documented example into a `AttributeError`/`TypeError`
    that nothing else in the suite notices — the examples' own smoke tests
    only cover ``uacpy/examples/``, not the pages.

    Resolution is deliberately conservative: chains rooted at a uacpy import,
    plus one hop off a variable assigned directly from a uacpy class. Anything
    it cannot name for certain it leaves alone, so a pass means "nothing
    provably broken", never "everything checked".
    """
    problems = []
    units = 0
    for label, tree, page_bindings in _documented_python_units():
        units += 1
        problems += _api_problems(label, tree, page_bindings)
    assert units > 150, (
        f"only {units} code units were discovered — the docs layout has "
        f"changed and the gate needs updating"
    )
    assert not problems, ("documented API drift:\n" + "\n".join(problems))


# ── docstring prose against the signature it is written on ──────────────────
#
# Everything above gates the `docs/` tree and its tables, and every one of
# those checks reads a *table*. Nothing above checks a sentence.
#
# The gates below add the one prose-to-code direction that can be checked
# without guessing: a numpydoc `Parameters` entry names a parameter and sits on
# the function whose signature defines it, so the subject of the sentence is
# known exactly rather than inferred. Two claims are compared against that
# signature: every documented parameter name exists in it, and every documented
# default written as a literal equals the real one. Parsing is structural (the
# section found by its underline, entries by their indentation, the default by
# a literal token) and reads no other prose, so rewording a description cannot
# fire either — only renaming a parameter, or changing a default without
# changing the sentence that states it, does.
#
# Scope of the evidence behind them. The survey that chose this measured the
# *defaults* category and found zero drift across 173 markdown sentences and 21
# hand-checked claims. That is not evidence that doc prose is accurate in
# general: the two documented cases of real drift this project has seen — a
# `UserWarning` described after its deadband was removed, and a fixed default
# described after it became derived — were NOT in the defaults category, and
# both lived in the warns/threshold prose that was scanned and then excluded as
# mechanically unresolvable. Those categories remain unmeasured and ungated.
#
# What these deliberately do NOT catch, measured on this tree when they were
# written. The first five are the skip rules the parser applies; each costs
# coverage, and the counts are what they cost:
#
# * Markdown prose — the whole `docs/` tree. A sentence there has no signature
#   attached to it, and the same identifier is a parameter of several unrelated
#   callables with different defaults (`nperseg` is None on the FRF methods and
#   8192 on `psd`; `scaling` is 'density' on the linear estimators and
#   'spectrum' on the constant-Q family; `vmin` differs across three plotters).
#   Resolving the subject from the page is guesswork, and guessing produced
#   false positives on every disagreement it found — prose states non-defaults
#   (`merge=False` "returns the raw records") in the shape it states defaults.
# * Entries heading more than one parameter (`c_low, c_high : float`) — 64
#   entries covering 151 parameters. One stated default cannot have two
#   subjects, and in that very example it belongs to `c_high` alone.
# * `**kwargs` entries — 4 entries holding 27 default mentions, all of them
#   defaults of the keys being forwarded rather than of the parameter.
# * Derived defaults. When the signature default is None the docstring
#   describes what None resolves to, not the literal, so those are skipped:
#   `plot_field`'s `value` "Defaults to 'real' for a time-series field" is
#   correct prose about a None sentinel. A derived default that drifts is
#   invisible here.
# * Descriptions stating two different defaults, and undelimited numbers
#   followed by a unit. The first has no single subject (`fetch_environment`'s
#   `with_absorption` gives pH's 8.1 before its own False); the second states a
#   physical quantity that need not be the stored value (`power_to_dB`'s
#   "1 µPa" is REFERENCE_PRESSURE_WATER, 1e-6 Pa). These two rules are what let
#   the claim pattern accept the connective-less "Default 10." that most of
#   this tree writes.
# * "X raises Y" and "X warns". Whether a function raises or warns is a
#   property of everything it calls, not of its own body, so neither is decided
#   by anything these can read.
# * Numbers quoted from a computation or a measurement — the dB figures,
#   tolerances and counts the guide pages quote from their figure scripts.
# * Defaults stated anywhere other than a `Parameters` entry: a module
#   docstring, a `Notes` section, or narrative in the body.


PKG_DIR = Path(uacpy.__file__).resolve().parent

# ``name : type`` opening an entry, or ``a, b : type`` for a shared one.
_PARAM_HEAD = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*:\s*")

# "Default is X" / "Defaults to X" / "Default: X" / "Default X", where X is a
# single token. The connective is optional because most of this tree writes
# "Default 10." with none; requiring one removed 86 of the comparisons below.
# The number pattern stops before a sentence's full stop, so "Default is 1e-9."
# yields ``1e-9`` and "(default: 1.4 for air)" yields ``1.4``.
_NUMBER = r"-?\d+(?:_\d+)*(?:\.\d*)?(?:[eE][+-]?\d+)?"
_DELIMITED = r"``[^`]+``|`[^`]+`|\([^)]*\)|'[^']*'|\"[^\"]*\""
# A unit directly after an undelimited number means the sentence states a
# physical quantity, which need not be the stored value: ``power_to_dB``'s
# "(default: 1 µPa, water)" is ``REFERENCE_PRESSURE_WATER``, i.e. 1e-6 Pa.
_UNIT = (r"(?:m/s|[µu]?Pa|[kMG]?Hz|dB|km|kg|ms|degrees?|deg|ppt|psu|°?C"
         r"|[ms])\b")
_DEFAULT_CLAIM = re.compile(
    r"\bdefaults?\b\s*(?:\bis\b|\bto\b|[:=])?\s*"
    r"(?:(" + _DELIMITED + r")"
    r"|(" + _NUMBER + r")(?!\.?\d)(?!\s*" + _UNIT + r")"
    r"|(True|False|None)\b)",
    re.I)


def _python_sources():
    """Every shipped ``.py`` file — the test suite itself is not documentation."""
    for path in sorted(PKG_DIR.rglob("*.py")):
        if "tests" not in path.parts:
            yield path


def _documented_units(tree: ast.AST):
    """``(label, docstring, signature_node)`` for each unit whose docstring
    documents parameters. A class documents ``__init__``'s signature."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = node
        elif isinstance(node, ast.ClassDef):
            fn = next((n for n in node.body
                       if isinstance(n, ast.FunctionDef)
                       and n.name == "__init__"), None)
            if fn is None:
                continue
        else:
            continue
        doc = ast.get_docstring(node)
        if doc:
            yield node.name, doc, fn


def _parameters_section(doc: str):
    """``(names, description)`` for every entry under a numpydoc
    ``Parameters`` heading."""
    lines = doc.expandtabs().splitlines()
    start = next((i + 2 for i, line in enumerate(lines[:-1])
                  if line.strip() == "Parameters"
                  and set(lines[i + 1].strip()) == {"-"}), None)
    if start is None:
        return
    end = len(lines)
    for i in range(start, len(lines) - 1):
        title, rule = lines[i].strip(), lines[i + 1].strip()
        if title and set(rule) == {"-"} and len(rule) >= len(title):
            end = i
            break
    body = [line for line in lines[start:end]]
    indents = [len(l) - len(l.lstrip()) for l in body if l.strip()]
    if not indents:
        return
    base = min(indents)

    names, desc = None, []
    for line in body:
        stripped = line.strip()
        if stripped and len(line) - len(line.lstrip()) == base:
            head = _PARAM_HEAD.match(stripped)
            if head:
                if names:
                    yield names, "\n".join(desc)
                names = [n.strip() for n in head.group(1).split(",")]
                desc = []
                continue
        desc.append(stripped)
    if names:
        yield names, "\n".join(desc)


def _signature_names(fn: ast.AST) -> list:
    args = fn.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


_CONSTANT_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")


def _package_constants() -> dict:
    """``UPPER_CASE`` module-level name -> value, for names the package binds
    to one literal everywhere. A name assigned different values in different
    modules is dropped: it cannot be resolved from a docstring alone."""
    found = {}
    for path in _python_sources():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            for target in targets:
                if not (isinstance(target, ast.Name)
                        and _CONSTANT_NAME.fullmatch(target.id)):
                    continue
                try:
                    literal = ast.literal_eval(value)
                except (ValueError, SyntaxError, TypeError):
                    continue
                found.setdefault(target.id, []).append(literal)
    return {name: values[0] for name, values in found.items()
            if all(v == values[0] for v in values)}


_CONSTANTS = None


def _constants() -> dict:
    global _CONSTANTS
    if _CONSTANTS is None:
        _CONSTANTS = _package_constants()
    return _CONSTANTS


def _resolve(node: ast.AST):
    """``(resolved, value)`` for a default expression: a literal, or a bare
    name the package binds to one constant."""
    try:
        return True, ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        pass
    if isinstance(node, ast.Name) and node.id in _constants():
        return True, _constants()[node.id]
    return False, None


def _signature_defaults(fn: ast.AST) -> dict:
    """Parameter name -> ``(resolved, value)`` for every defaulted argument."""
    args = fn.args
    positional = args.posonlyargs + args.args
    defaults = dict(zip(positional[len(positional) - len(args.defaults):],
                        args.defaults))
    defaults.update({a: d for a, d in zip(args.kwonlyargs, args.kw_defaults)
                     if d is not None})
    return {arg.arg: _resolve(node) for arg, node in defaults.items()}


def _claimed_default(desc: str):
    """``(found, resolved, value)`` for the default a description states.

    A description stating more than one default has no single subject and is
    not read: ``fetch_environment``'s ``with_absorption`` gives pH's 8.1
    before its own ``False``, and only the second one is about the parameter.
    """
    values = []
    for match in _DEFAULT_CLAIM.finditer(desc):
        token = next(g for g in match.groups() if g)
        token = token.strip().strip("`").strip()
        try:
            values.append((True, ast.literal_eval(token)))
            continue
        except (ValueError, SyntaxError):
            pass
        if token in _constants():
            values.append((True, _constants()[token]))
        else:
            values.append((False, token))

    if not values:
        return False, False, None
    resolved = [value for ok, value in values if ok]
    if not resolved:
        return True, False, values[0][1]
    first = repr(resolved[0])
    if any(repr(value) != first for value in resolved):
        return True, False, None
    return True, True, resolved[0]


def test_every_documented_parameter_exists_in_its_signature() -> None:
    """Every name given a numpydoc ``Parameters`` entry is an argument of the
    function that entry is written on.

    A parameter renamed in the signature but not in the docstring leaves prose
    describing an argument the caller cannot pass. Units taking ``**kwargs``
    forward arguments they do not name, so a documented name they lack is
    allowed there.
    """
    problems = []
    checked = 0
    for path in _python_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for label, doc, fn in _documented_units(tree):
            names = _signature_names(fn)
            forwards = fn.args.kwarg is not None
            for entry, _ in _parameters_section(doc):
                for param in entry:
                    param = param.lstrip("*")
                    checked += 1
                    if param in names or forwards:
                        continue
                    problems.append(
                        f"{path.relative_to(PKG_DIR.parent)}:{fn.lineno}: "
                        f"{label} documents {param!r}, which is not in "
                        f"({', '.join(names)})")

    # Silence here must mean "every entry agreed", never "the section parser
    # matched nothing". 1246 entries parsed when this was written.
    assert checked > 1000, (
        f"the Parameters parser only found {checked} entries — the docstring "
        f"format has changed and this gate needs updating"
    )
    assert not problems, (
        "documented parameter(s) absent from the signature:\n"
        + "\n".join(problems)
    )


def test_every_documented_default_equals_the_signature_default() -> None:
    """Every "Default is X" / "Defaults to X" written as a literal in a
    numpydoc ``Parameters`` entry equals that argument's real default.

    Descriptions stating no literal are not read, and a ``None`` default is
    skipped: ``None`` is this package's derive-it sentinel, so the sentence
    describes the derivation rather than the value in the signature.
    """
    problems = []
    compared = 0
    for path in _python_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for label, doc, fn in _documented_units(tree):
            defaults = _signature_defaults(fn)
            names = _signature_names(fn)
            for entry, desc in _parameters_section(doc):
                # An entry heading two parameters — ``c_low, c_high : float``
                # — states one default that belongs to only one of them, so
                # the subject is no longer known and the claim is not read.
                # A ``**kwargs`` entry lists the defaults of the keys it
                # forwards, none of which is its own.
                if len(entry) != 1 or entry[0].startswith("*"):
                    continue
                param, = entry
                found, resolved, claimed = _claimed_default(desc)
                if not found or not resolved or param not in names:
                    continue
                if param not in defaults:
                    problems.append(
                        f"{path.relative_to(PKG_DIR.parent)}:{fn.lineno}: "
                        f"{label}.{param} documents default "
                        f"{claimed!r} but the signature has none")
                    continue
                actual_resolved, actual = defaults[param]
                if not actual_resolved or (actual is None
                                           and claimed is not None):
                    continue
                # ``None`` documented against a ``None`` default still catches
                # a default that stops being None, but it compares no value,
                # so the floor below is not allowed to count it.
                if actual is not None or claimed is not None:
                    compared += 1
                if actual != claimed:
                    problems.append(
                        f"{path.relative_to(PKG_DIR.parent)}:{fn.lineno}: "
                        f"{label}.{param} documents default {claimed!r} "
                        f"but the signature default is {actual!r}")

    # Silence here must mean "every stated default agreed", never "the claim
    # parser matched nothing". 180 value-bearing comparisons were available
    # when this was written (216 including the ``None``-to-``None`` pairs this
    # count excludes), against 308 documented parameters whose signature
    # default is a resolvable non-``None`` value.
    assert compared > 150, (
        f"only {compared} documented defaults were compared — the claim "
        f"parser has stopped matching and this gate needs updating"
    )
    assert not problems, (
        "documented default(s) disagreeing with the signature:\n"
        + "\n".join(problems)
    )


def _normalised(path: Path) -> str:
    """One-line form of a markdown page, so a re-wrap cannot move a phrase."""
    return " ".join(path.read_text(encoding="utf-8").split())


# ─────────────────────────────────────────────────────────────────────────────
# The generated API reference: its page map, its examples
# ─────────────────────────────────────────────────────────────────────────────

import doctest       # noqa: E402
import warnings      # noqa: E402
from fnmatch import fnmatch  # noqa: E402

_API_FENCE = re.compile(r"^```\{api-page\}[ \t]*(\S*)[ \t]*\n```[ \t]*$", re.M)


@requires_docs
def test_every_public_name_is_on_exactly_one_reference_page():
    """``docs/api_map.py`` places each public name on one page, and the
    pages it names are the pages that carry an ``{api-page}`` fence: a name
    added to an ``__all__`` with no page, or a page file renamed, fails here
    rather than as a silent gap in the site."""
    api_map = _load("api_map")
    _, problems = api_map.assignment()
    assert not problems, "\n".join(problems)
    fenced = set()
    for path in (DOCS_DIR / "reference").rglob("*.md"):
        page = path.relative_to(DOCS_DIR).with_suffix("").as_posix()
        for match in _API_FENCE.finditer(path.read_text(encoding="utf-8")):
            fenced.add(match.group(1) or page)
    assert fenced == set(api_map.PAGES), (
        f"no page file: {sorted(set(api_map.PAGES) - fenced)}; "
        f"not in api_map.PAGES: {sorted(fenced - set(api_map.PAGES))}")


_SECTION_HEAD = re.compile(r"^([A-Z][A-Za-z ]+)\n-+[ \t]*$", re.M)


@requires_docs
def test_every_reference_entry_has_examples_and_see_also():
    """numpydoc validates the reference with its ``EX01`` and ``SA01``
    checks off, so that a method or a property need not carry them; an entry
    a page lists is the one place a reader lands, and must show a call and
    point onwards. A constant's text is its ``#:`` comment, not a docstring,
    and is not held to it."""
    api_map = _load("api_map")
    names = api_map.public_names()
    page_of, _ = api_map.assignment()
    lacking = []
    for dotted in sorted(page_of):
        obj = names[dotted]
        if api_map.kind(obj) == "autodata":
            continue
        heads = set(_SECTION_HEAD.findall(inspect.getdoc(obj) or ""))
        missing = {"Examples", "See Also"} - heads
        if missing:
            lacking.append(f"{dotted}: no {', '.join(sorted(missing))}")
    assert not lacking, "\n".join(lacking)


#: A call that needs an engine binary (constructing an engine resolves it, so
#: an example that only builds one still needs it), an OASES one, or the
#: network: the example carries the matching marker.
_ENGINE_CALL = re.compile(
    r"\b(Bellhop|Kraken|Scooter|SPARC|Bounce|RAM|MultimodalPE|STAR)\s*\(")
_OASES_CALL = re.compile(r"\b(OAST|OASN|OASR|OASP|OASS|OASSP)\s*\(")
_NETWORK_CALL = re.compile(r"\b(fetch_\w+|download_\w+_db)\s*\(")
_PYTHON_BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)


def _marks(code, *, network=True):
    marks = []
    if _ENGINE_CALL.search(code):
        marks.append(pytest.mark.requires_binary)
    if _OASES_CALL.search(code):
        marks += [pytest.mark.requires_binary, pytest.mark.requires_oases]
    if network and _NETWORK_CALL.search(code):
        marks.append(pytest.mark.requires_network)
    return marks


def _site_pages():
    """The Markdown pages the Sphinx build publishes: ``include_patterns``
    of ``docs/conf.py``, read without importing Sphinx. None in a checkout
    without ``docs/``."""
    if not DOCS_DIR.is_dir():
        return
    tree = ast.parse((DOCS_DIR / "conf.py").read_text(encoding="utf-8"))
    patterns = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and getattr(node.targets[0], "id", "") ==
                    "include_patterns")
    for path in sorted(DOCS_DIR.rglob("*.md")):
        rel = path.relative_to(DOCS_DIR).as_posix()
        if any(fnmatch(rel, p.replace("**", "*")) for p in patterns):
            yield path


def _page_param(path):
    code = "\n".join(_PYTHON_BLOCK.findall(path.read_text(encoding="utf-8")))
    return pytest.param(path, marks=_marks(code),
                        id=path.relative_to(DOCS_DIR).as_posix())


@pytest.mark.parametrize("page", [_page_param(p) for p in _site_pages()
                                  if _PYTHON_BLOCK.search(
                                      p.read_text(encoding="utf-8"))])
def test_every_markdown_example_runs(page, tmp_path, monkeypatch):
    """Every ```` ```python ```` block of a published page runs: the blocks
    of one page in order, in one namespace (a page reads like a notebook),
    in an empty directory. A snippet that is not meant to run is fenced
    ```` ```text ```` or ```` ```pycon ````."""
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__docs__"}
    text = page.read_text(encoding="utf-8")
    for match in _PYTHON_BLOCK.finditer(text):
        line = text.count("\n", 0, match.start()) + 2
        code = compile(match.group(1), f"{page}:{line}", "exec")
        exec(code, namespace)


def _reference_docstrings():
    """``(dotted name, object)`` for every entry of the reference, with the
    public methods and properties of each class. None in a checkout without
    ``docs/``."""
    if not DOCS_DIR.is_dir():
        return
    api_map = _load("api_map")
    page_of, _ = api_map.assignment()
    names = api_map.public_names()
    for dotted in sorted(page_of):
        obj = names[dotted]
        yield dotted, obj
        if inspect.isclass(obj):
            for member, value in vars(obj).items():
                if not member.startswith("_") and (
                        callable(value) or isinstance(value, property)):
                    yield f"{dotted}.{member}", value


#: A ``uacpy.io`` example that calls a writer builds every input it needs,
#: and leaves the directory as it found it (``tempfile``): it is the first
#: thing a reader of that writer copies.
_WRITER_CALL = re.compile(r"\bwrite_\w+\s*\(")


# A docstring example marks its network call ``+SKIP``, so it runs offline.
@pytest.mark.parametrize("dotted, obj", [
    pytest.param(d, o, marks=_marks(inspect.getdoc(o) or "", network=False),
                 id=d)
    for d, o in _reference_docstrings() if ">>>" in (inspect.getdoc(o) or "")])
def test_every_reference_docstring_example_runs(dotted, obj, tmp_path,
                                                monkeypatch):
    """The Examples of every docstring in the API reference run, in an empty
    directory, and print what they show. Nothing else executes a docstring:
    ``pyproject.toml`` sets no ``--doctest-modules``."""
    monkeypatch.chdir(tmp_path)
    finder = doctest.DocTestFinder(recurse=False)
    runner = doctest.DocTestRunner(
        optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS)
    target = obj.fget if isinstance(obj, property) else obj
    output = []
    for test in finder.find(target, dotted, globs={"uacpy": uacpy}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = runner.run(test, out=output.append)
        assert result.failed == 0, "".join(output)
    if dotted.startswith("uacpy.io.") and \
            _WRITER_CALL.search(inspect.getdoc(obj) or ""):
        assert list(tmp_path.iterdir()) == [], (
            f"{dotted}'s example wrote into the caller's working directory: "
            f"{[p.name for p in tmp_path.iterdir()]}")


# ── README.md's documentation bullet ──────────────────────────────────────


#: The phrase README.md's documentation bullet uses for each ``docs/guide/``
#: page. A new guide page has to be added here *and* to that sentence.
_GUIDE_PAGE_PHRASES = {
    'conventions': 'conventions',
    'environment': 'environments',
    'source-receiver': 'sources and receivers',
    'results': 'results',
    'plotting': 'plotting',
    'signal': 'signal processing',
    'arrays': 'arrays',
    'comms': 'communications',
    'noise': 'noise',
    'sonar': 'sonar',
    'data': 'external data',
    'io': 'I/O',
    'utilities': 'utilities',
    'reproducibility': 'reproducibility',
}


def _docs_bullet() -> str:
    """README.md's ``docs/`` bullet, up to the start of the next bullet, with
    its runs of whitespace collapsed — the bullet is wrapped, so a phrase like
    "external data" is split across two source lines."""
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index("the guided documentation.")
    return re.sub(r"\s+", " ", text[start:text.index("\n- **", start)])


@requires_docs
def test_the_readme_names_every_guide_page() -> None:
    """The same bullet enumerates the guides in prose. A page present on disk
    but absent from the sentence is invisible to a reader of the front page.
    ``index.md`` is the guides' list, not a guide."""
    guide = sorted(p.stem for p in (DOCS_DIR / "guide").glob("*.md")
                   if p.stem != "index")
    unmapped = sorted(set(guide) - set(_GUIDE_PAGE_PHRASES))
    assert unmapped == [], f"add these to _GUIDE_PAGE_PHRASES: {unmapped}"
    bullet = _docs_bullet()
    missing = sorted(stem for stem in guide
                     if _GUIDE_PAGE_PHRASES[stem] not in bullet)
    assert missing == []


# ── reproducibility.md's table of every drawing function ────────────────


#: Public functions whose draw happens inside another function they call, so
#: the AST sweep does not see it at their own definition: a private helper,
#: or (``fetch_sea_surface``) ``generate_sea_surface``, the drawing function
#: it forwards its ``rng`` to.
_DRAWS_THROUGH_A_HELPER = {'make_bandlimited_noise', 'fetch_sea_surface'}


def _reproducibility_table():
    """``{function name: (seeding argument, default column)}`` from the
    reproducibility guide's seeding table."""
    text = (DOCS_DIR / "guide" / "reproducibility.md").read_text(encoding="utf-8")
    table = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) != 4 or not cells[0].startswith('`uacpy'):
            continue
        knob = re.findall(r"`(\w+)=`", cells[2])
        if not knob:
            continue
        for name in re.findall(r"`(\w+)`", cells[1]):
            table[name] = (knob[0], cells[3].strip('* '))
    return table


def _public_draw_sites():
    """Every public, exported function whose own body calls ``default_rng``,
    constructs a ``Generator`` or takes one through ``require_generator``
    (which makes one when none is given) — an AST sweep, so a docstring
    example that seeds a generator is not counted as a draw."""
    package = Path(uacpy.__file__).resolve().parent
    exported = set(getattr(uacpy, '__all__', ()))
    for module in pkgutil.iter_modules([str(package)]):
        try:
            exported |= set(getattr(
                importlib.import_module(f"uacpy.{module.name}"), '__all__', ()))
        except Exception:                          # noqa: BLE001 — optional deps
            continue
    names = set()
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package).parts
        if parts and parts[0] in {'tests', 'examples'}:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith('_') or node.name not in exported:
                continue
            for call in (c for c in ast.walk(node) if isinstance(c, ast.Call)):
                func = call.func
                attr = (func.attr if isinstance(func, ast.Attribute)
                        else getattr(func, 'id', None))
                if attr in ('default_rng', 'Generator', 'require_generator'):
                    names.add(node.name)
                    break
    return names


@requires_docs
def test_the_reproducibility_page_enumerates_every_public_draw() -> None:
    """The seeding table is the one place whose job is to list what a caller
    must pin, and it claims to be exhaustive. A public drawing function missing from it is a
    stream a reader has no way to know to look for — whether or not that
    function happens to be seeded by default."""
    swept = _public_draw_sites() | _DRAWS_THROUGH_A_HELPER
    assert swept, "the draw-site sweep found nothing — this gate is blind"
    assert swept == set(_reproducibility_table())


#: One call per seeding-table row whose ``Default`` column says ``fixed sequence``: the
#: call that leaves the generator unset, so its repeat can be measured.
_FIXED_SEQUENCE_CALLS = {
    'schmidl_cox_preamble': lambda: uacpy.comms.schmidl_cox_preamble(64, 16),
}


@requires_docs
def test_each_default_column_matches_the_live_signature() -> None:
    """The seeding table's ``Default`` column is the load-bearing half: it
    says which of the listed functions a reproducible run has to pin. Every seeding argument
    defaults to ``None``; ``unseeded`` means that draws afresh, ``fixed
    sequence`` that it draws one fixed stream, which
    :func:`test_a_fixed_default_seed_really_repeats_without_being_asked`
    measures for each such row."""
    fixed = set()
    for name, (knob, default_column) in _reproducibility_table().items():
        function = _resolve_public(name)
        default = inspect.signature(function).parameters[knob].default
        assert default is None, (name, default)
        assert default_column in ('unseeded', 'fixed sequence'), (
            name, default_column)
        if default_column == 'fixed sequence':
            fixed.add(name)
    assert fixed == set(_FIXED_SEQUENCE_CALLS)


def test_a_fixed_default_seed_really_repeats_without_being_asked() -> None:
    """The claim the seeding table makes about its ``fixed sequence`` rows,
    measured rather than read off the signature."""
    import numpy as np

    for name, call in _FIXED_SEQUENCE_CALLS.items():
        assert np.array_equal(call(), call()), name


def _resolve_public(name):
    """The public function ``name`` refers to, from the surfaces the seeding
    table names."""
    for module in (uacpy, uacpy.acoustic_signal, uacpy.comms, uacpy.data):
        function = getattr(module, name, None)
        if function is not None:
            return function
    raise AssertionError(f"{name} is on no public surface")


@requires_docs
def test_every_enumerated_function_takes_the_seeding_argument_named() -> None:
    """A row that names ``rng=`` for a function taking ``seed=`` would send a
    reader to a keyword that raises."""
    for name, (knob, _default) in _reproducibility_table().items():
        function = _resolve_public(name)
        assert knob in inspect.signature(function).parameters, (name, knob)


def test_an_unseeded_sea_surface_draws_afresh_and_a_seeded_one_repeats() -> None:
    """The property the seeding table's row claims: the sea-surface generator
    is unseeded by default, and its ``rng=`` is effective."""
    import numpy as np

    assert not np.array_equal(uacpy.generate_sea_surface(1000.0, n_points=16),
                              uacpy.generate_sea_surface(1000.0, n_points=16))
    assert np.array_equal(
        uacpy.generate_sea_surface(1000.0, n_points=16,
                                   rng=np.random.default_rng(7)),
        uacpy.generate_sea_surface(1000.0, n_points=16,
                                   rng=np.random.default_rng(7)))


# ── docs/guide/data.md's cache section against uacpy.data ────────────────


@requires_docs
def test_the_data_guide_cache_section_teaches_the_public_names():
    """A user-facing guide reaching into ``uacpy.data._cache`` teaches an
    underscore import as the supported way to answer "where is my cache?"."""
    import uacpy.data
    page = (DOCS_DIR / 'guide' / 'data.md').read_text(encoding='utf-8')
    section = page.split('## Use the offline cache')[1].split('\n## ')[0]
    assert 'from uacpy.data import _cache' not in section
    assert '_cache.' not in section
    for name in ('cache_root', 'dataset_root', 'is_installed'):
        assert f'data.{name}(' in section, name
        assert name in uacpy.data.__all__, name


def test_the_cache_introspection_names_answer_without_an_exception():
    """What the data guide's cache section shows of them: a directory, a
    dataset directory, and a boolean that needs no ``try``/``except``."""
    from pathlib import Path

    import uacpy.data

    assert isinstance(uacpy.data.cache_root(), Path)
    assert (uacpy.data.dataset_root('woa23')
            == uacpy.data.cache_root() / 'woa23')
    assert isinstance(uacpy.data.is_installed('woa23'), bool)


def test_an_unknown_dataset_name_is_a_typo_not_an_uninstalled_dataset():
    """``is_installed`` answers ``False`` for a real dataset that is absent and
    raises for a name no dataset has — the two are different questions."""
    import uacpy.data
    from uacpy.core.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match='unknown dataset'):
        uacpy.data.is_installed('nope')


def test_is_installed_follows_the_cache_root_it_is_pointed_at(tmp_path,
                                                              monkeypatch):
    """Both sides of the boundary the predicate sits on: the dataset directory
    present, and absent."""
    import uacpy.data

    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    assert uacpy.data.is_installed('woa23') is False
    (tmp_path / 'woa23').mkdir()
    assert uacpy.data.is_installed('woa23') is True
    assert uacpy.data.is_installed('woa23', 'absent.nc') is False
    (tmp_path / 'woa23' / 'absent.nc').write_bytes(b'')
    assert uacpy.data.is_installed('woa23', 'absent.nc') is True


def test_no_example_reaches_into_the_private_cache_module():
    """The shipped examples are what a user copies. One hand-rolling an
    ``is_installed`` predicate out of ``_cache.require`` and ``try``/``except``
    teaches that shape as the supported one."""
    examples = Path(uacpy.__file__).resolve().parent / 'examples'
    offenders = [path.name for path in sorted(examples.rglob('*.py'))
                 if 'uacpy.data._cache' in path.read_text(encoding='utf-8')
                 or 'from uacpy.data import _cache' in path.read_text(encoding='utf-8')]
    assert offenders == []


#: Every page that prints a ``pytest -m`` command a contributor copies.
_MARKER_COMMAND_PAGES = ("README.md", "docs/guide/conventions.md",
                         "docs/DEV.md")


def test_every_documented_marker_expression_keeps_the_network_tests_out():
    """A command-line ``-m`` REPLACES ``addopts``' ``-m 'not
    requires_network'`` (pytest registers ``-m`` with ``action='store'``), so
    a documented ``-m "not slow"`` ran the live NOAA/GMRT/EMODnet tests the
    same README calls deselected by default. Every documented deselecting
    expression carries the network clause itself; the one that selects the
    network tests on purpose (``-m requires_network``) is unquoted and not
    matched."""
    import tomllib
    addopts = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(
        encoding="utf-8"))["tool"]["pytest"]["ini_options"]["addopts"]
    assert "not requires_network" in addopts, (
        "addopts no longer deselects the network tests; this gate's premise "
        "has moved")
    found, leaking = 0, []
    for rel in _MARKER_COMMAND_PAGES:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        for expr in re.findall(r'-m "(not [^"]*)"',
                               path.read_text(encoding="utf-8")):
            found += 1
            if "not requires_network" not in expr:
                leaking.append((rel, expr))
    assert found >= 8, "the documented marker commands have moved"
    assert leaking == [], (
        f"documented -m expressions that re-enable the live-network tests: "
        f"{leaking}")


def test_the_environment_docstring_states_the_live_default_seabed():
    """The default seabed the ``Environment`` docstring states for
    ``bottom=None`` (1600 / 1.5 / 0.5) is the one ``BoundaryProperties``
    builds; the default gate reads no number followed by a unit."""
    from uacpy.core.boundary import BoundaryProperties
    d = BoundaryProperties._ACOUSTIC_DEFAULTS
    text = " ".join(inspect.getdoc(uacpy.Environment).split())
    assert (f"{d['sound_speed']:g} m/s, {d['density']:g} g/cm³, "
            f"{d['attenuation']:g} dB/λ") in text


@requires_docs
def test_every_page_numbers_its_sections_in_reading_order():
    """A page's ``## N.`` headings run in order. ``arrays.md`` opened with
    "## 3a. Beamforming a whole field" ahead of "## 1.", so a reader met the
    field beamformer before the manifold it is built from. A lettered section
    (``3a``) sorts after its number."""
    offenders = []
    for page in sorted(DOCS_DIR.rglob("*.md")):
        if "superpowers" in page.parts:
            continue
        numbers = [(int(n), letter) for n, letter in re.findall(
            r"^## (\d+)([a-z]?)\. ", page.read_text(encoding="utf-8"), re.M)]
        if numbers != sorted(numbers):
            offenders.append((page.name, numbers))
    assert offenders == []


#: Entry points whose docstrings carry a runnable ``Examples`` block. Every
#: one needs no binary and no network, so doctest runs it here.
_DOCTESTED_ENTRY_POINTS = (
    ("uacpy.acoustic_signal", "welch"),
    ("uacpy.acoustic_signal", "beamform_field"),
    ("uacpy.noise", "WenzNoise"),
    ("uacpy.sonar", "detection_ranges"),
    ("uacpy.sonar", "passive_signal_excess"),
)


@pytest.mark.parametrize("module_name, name", _DOCTESTED_ENTRY_POINTS)
def test_entry_point_docstring_examples_run(module_name, name):
    """The ``Examples`` blocks that give ``help()`` a working call run as
    written and print what they claim. A block that stops matching the
    code fails here instead of misleading the reader."""
    obj = getattr(importlib.import_module(module_name), name)
    finder = doctest.DocTestFinder(recurse=False)
    tests = finder.find(obj, name, globs={name: obj})
    examples = sum(len(t.examples) for t in tests)
    assert examples >= 1, f"{module_name}.{name} has no Examples block"
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for t in tests:
        runner.run(t)
    assert runner.failures == 0, f"{module_name}.{name}: doctest failed"


# ── DEV §2.2: the engine hooks ───────────────────────────────────────────

def _dev_hook_rows():
    """``{hook: (stage, engines)}`` read off the hook table of docs/DEV.md
    §2.2, in the table's order; ``engines`` is ``None`` for "every engine"
    and an empty set for "—"."""
    text = (DOCS_DIR / "DEV.md").read_text(encoding="utf-8")
    section = text.split("### 2.2 ", 1)[1].split("\n### ", 1)[0]
    table = section.split("| Hook | Stage | Base default | Overridden by |",
                          1)[1]
    rows = {}
    for line in table.splitlines()[2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        hook = re.fullmatch(r"\**`([A-Za-z_]+)`\**", cells[0]).group(1)
        owners = cells[3]
        rows[hook] = (cells[1], None if owners == "every engine" else
                      set() if owners == "—" else
                      {name.strip() for name in owners.split(",")})
    return rows


def _engine_hook_census():
    """``{member: engines}``: every method or property of
    ``PropagationModel`` a registered engine class (or a base of its own,
    such as ``OASES``) defines again, with the engines that do. The
    declarations an engine makes (``spec``, ``outputs``, ...) are DEV §2.5's,
    not hooks."""
    import inspect
    from uacpy.models._registry import ENGINES
    from uacpy.models.base import PropagationModel
    members = [name for name, value in vars(PropagationModel).items()
               if not (name.startswith("__") and name.endswith("__"))
               and (inspect.isfunction(value) or isinstance(
                   value, (property, classmethod, staticmethod)))]
    census = {}
    for key in sorted(ENGINES):
        cls = ENGINES[key].load()
        own = cls.__mro__[:cls.__mro__.index(PropagationModel)]
        for name in members:
            if any(name in vars(klass) for klass in own):
                census.setdefault(name, set()).add(cls.__name__)
    return census


def test_dev_lists_every_engine_hook():
    """docs/DEV.md §2.2 lists every method of ``PropagationModel`` an engine
    may override, in the order of ``base._ENGINE_HOOKS``, and names the
    engines that override each: a hook the base declares, or one an engine
    overrides without the declaration, missing from the table fails, and
    so does an "Overridden by" cell that is not the census of the code."""
    from uacpy.models._registry import ENGINES
    from uacpy.models.base import _ENGINE_HOOKS, PropagationModel
    rows = _dev_hook_rows()
    assert list(rows) == list(_ENGINE_HOOKS), (
        "docs/DEV.md §2.2 hook table and base._ENGINE_HOOKS differ: "
        f"missing {sorted(set(_ENGINE_HOOKS) - set(rows))}, "
        f"extra {sorted(set(rows) - set(_ENGINE_HOOKS))}, or another order")
    for hook in _ENGINE_HOOKS:
        assert hook in vars(PropagationModel), (
            f"base._ENGINE_HOOKS names {hook!r}, which PropagationModel "
            f"does not define")
    census = _engine_hook_census()
    undeclared = sorted(set(census) - set(_ENGINE_HOOKS))
    assert not undeclared, (
        f"engines override {undeclared} of PropagationModel, which "
        f"base._ENGINE_HOOKS (and docs/DEV.md §2.2) do not list: "
        f"{ {name: sorted(census[name]) for name in undeclared} }")
    every = {ENGINES[key].load().__name__ for key in ENGINES}
    for hook, (_stage, owners) in rows.items():
        listed = every if owners is None else owners
        assert listed == census.get(hook, set()), (
            f"docs/DEV.md §2.2: {hook} is overridden by "
            f"{sorted(census.get(hook, set()))}, the table says "
            f"{sorted(listed)}")
