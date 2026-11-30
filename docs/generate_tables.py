#!/usr/bin/env python3
"""Write the cells of the documentation that state a fact of the code.

A page marks what this script owns with a pair of HTML comments, which a
rendered page does not show::

    <!-- generated: KIND [ARGUMENTS] -->
    ...
    <!-- /generated -->

Everything outside a region, and every prose cell inside one, stays as
written, line endings and indentation included; a marker inside a fenced
code block, or written as inline code, opens no region. ``KIND`` is one of

``run-modes``
    A ✅/✗ matrix: the header names engines (``OASES`` stands for its
    programs together), the first cell of a row names run modes.
``features``
    The same matrix with one row per label of :data:`FEATURE_ROWS`.
``capabilities``
    One row per engine: its run modes, then ``Range-dep.``, ``Elastic``,
    ``Altimetry`` and ``Broadband``.
``defaults TARGET... [complete]``
    The ``Default`` column of a parameter table. ``TARGET`` is an engine
    class, ``Source``, ``Receiver``, ``run`` or ``engines`` (the constructor
    parameters every engine shares). ``complete`` adds a row for each
    parameter of the first target the table lacks.
``examples`` / ``example-count``
    One index row per ``uacpy/examples/example_NN_*.py``, and their number.

A cell may carry a note after its value (``yes (`krakenc`)``, ``✅¹``,
```None` (derived)``): the value is restated and the note kept. A cell of a
``capabilities`` or ``defaults`` table that opens with no value (``—``,
``(multi-freq sweep)``) is hand-written and left alone. A row or a column the
code has and the table lacks is added; one the code no longer has is
reported, never deleted.

Usage
-----
    python docs/generate_tables.py           # rewrite the stale regions
    python docs/generate_tables.py --check   # name them, write nothing

Exit status is non-zero when ``--check`` finds a stale region, and in either
form when a region holds something only a person can settle.
``uacpy/tests/test_documentation.py`` runs the check, so ``pytest`` and the
command line give the same verdict.
"""

import ast
import dataclasses
import difflib
import inspect
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The default of a parameter that has none.
REQUIRED = inspect.Parameter.empty

#: Row label of a ``features`` matrix -> the capability flags it reports: ✅
#: when an engine of the column carries one of them.
FEATURE_ROWS = {
    "Range-dep. bathymetry": ("range_dependent_bathymetry",),
    "Range-dep. SSP": ("range_dependent_ssp",),
    "Range-dep. bottom": ("range_dependent_bottom",),
    "Sea-surface altimetry": ("altimetry",),
    "Layered bottom": ("layered_bottom",),
    "Rough surface/bottom (`sigma`)": ("rough_surface", "rough_bottom"),
    "Elastic media (shear)": ("elastic_media",),
    "Multiple source depths": ("multi_source_depth",),
    "Water-column absorption (`env.absorption`)": ("volume_attenuation",),
}

#: The words of a ``Range-dep.`` cell and the flag each stands for.
_RANGE_WORDS = (("bathy", "range_dependent_bathymetry"),
                ("SSP", "range_dependent_ssp"),
                ("bottom", "range_dependent_bottom"))

#: Working notes under ``docs/``, not published pages.
_SKIP_DIRS = {"superpowers", "other"}

# A marker written as inline code (after a backtick) describes the syntax and
# opens no region.
_REGION = re.compile(
    r"(?<!`)<!-- generated: (?P<spec>[^>]*?) -->(?P<body>.*?)"
    r"(?:(?P<close><!-- /generated -->)|\Z)", re.S)
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")
_CELL_EDGE = re.compile(r"(?<!\\)\|")
_NAMES = re.compile(r"`([^`]+)`")
_MARK = re.compile(r"[✅✗]")
_YES_NO = re.compile(r"(?:yes|no)\b")
_RANGE_VALUE = re.compile(
    r"no\b|(?:bathy|SSP|bottom)(?: \+ (?:bathy|SSP|bottom))*")
_DEFAULT_VALUES = re.compile(
    r"(?:`[^`]*`|\*required\*)(?:\s*[,/]\s*(?:`[^`]*`|\*required\*))*")


@dataclasses.dataclass
class Facts:
    """What the code says, in the terms the regions state it."""
    run_modes: list     #: every ``RunMode`` name
    modes: dict         #: engine -> its run modes, in ``spec`` order
    columns: dict       #: matrix column -> the engines it stands for
    features: dict      #: engine -> the flags a default instance carries
    routes: set         #: (flag, engine) carried by another route
    signatures: dict    #: target -> {parameter: default or REQUIRED}
    examples: dict      #: example number -> the script's title


def _parameters(function) -> dict:
    return {name: p.default
            for name, p in inspect.signature(function).parameters.items()
            if name != "self"}


def code_facts() -> Facts:
    """The facts, read from the engine registry, each engine's ``spec`` and
    constructor, the saved engine records and the examples directory."""
    import uacpy
    from uacpy.models import RunMode
    from uacpy.models._registry import ENGINES
    from uacpy.models.base import PropagationModel
    from uacpy.models.oases import OASES

    classes = {entry.class_name: entry.load() for entry in ENGINES.values()}
    # The flags of a default instance, as tests/data/engine_specs.json saves
    # them (test_capability_flags.py holds that file to the engines): reading
    # the record needs no binary, building an instance does.
    records = json.loads(
        (REPO_ROOT / "uacpy" / "tests" / "data" / "engine_specs.json")
        .read_text(encoding="utf-8"))
    features = {
        entry.class_name: {flag for flag, on in
                           records[key]["instance"]["features"].items() if on}
        for key, entry in ENGINES.items()}

    columns = {name: [name] for name, cls in classes.items()
               if not issubclass(cls, OASES)}
    columns["OASES"] = [name for name, cls in classes.items()
                        if issubclass(cls, OASES)]

    signatures = {name: _parameters(cls.__init__)
                  for name, cls in classes.items()}
    first, *others = signatures.values()
    signatures["engines"] = {
        name: default for name, default in first.items()
        if all(name in other and _same(other[name], default)
               for other in others)}
    signatures["Source"] = _parameters(uacpy.Source.__init__)
    signatures["Receiver"] = _parameters(uacpy.Receiver.__init__)
    signatures["run"] = {
        name: default
        for name, default in _parameters(PropagationModel.run).items()
        if name not in ("env", "source", "receiver")}

    # Bellhop keeps a layered bottom through BOUNCE while ``auto_bounce`` is
    # unset or True, though its ``layered_bottom`` flag reads False.
    routes = set()
    if signatures["Bellhop"].get("auto_bounce", False) in (None, True):
        routes.add(("layered_bottom", "Bellhop"))

    examples = {}
    for path in sorted((REPO_ROOT / "uacpy" / "examples")
                       .glob("example_*.py")):
        number = re.match(r"example_(\d+)_", path.name)
        if number:
            docstring = ast.get_docstring(
                ast.parse(path.read_text(encoding="utf-8"))) or path.stem
            examples[int(number.group(1))] = docstring.splitlines()[0]
    return Facts(run_modes=[mode.name for mode in RunMode],
                 modes={name: [mode.name for mode in cls.spec.modes]
                        for name, cls in classes.items()},
                 columns=columns, features=features, routes=routes,
                 signatures=signatures, examples=examples)


# ── tables ──────────────────────────────────────────────────────────────────

class _Unreadable(Exception):
    """A region this script cannot read as what its kind says it is;
    ``offset`` counts the lines from the opening marker to the one at
    fault."""

    def __init__(self, message, offset=None):
        super().__init__(message)
        self.offset = offset


def _table(body: str):
    """``(table, render)`` of a region body. ``table`` is one list of raw
    cells per line of its table, the header first and the rule second;
    ``render(table)`` is the body with that table in its place, at the
    indent the table had (inside a list item, say)."""
    lines = body.split("\n")
    at = [i for i, line in enumerate(lines) if line.lstrip().startswith("|")]
    if len(at) < 2:
        raise _Unreadable("the region holds no table")
    first, last = at[0], at[-1]
    indent = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
    table = []
    for offset, line in enumerate(lines[first:last + 1], first):
        cells = _CELL_EDGE.split(line.strip())[1:-1]
        if not line.lstrip().startswith("|") or not cells:
            raise _Unreadable(f"not a table row: {line.strip()[:40]!r}",
                              offset)
        if table and len(cells) < len(table[0]):
            raise _Unreadable(f"the row has {len(cells)} cell(s), the "
                              f"header {len(table[0])}", offset)
        table.append(cells)

    def render(table):
        rows = [indent + "|" + "|".join(row) + "|" for row in table]
        return "\n".join(lines[:first] + rows + lines[last + 1:])

    return table, render


def _put(cell: str, text: str) -> str:
    """Raw cell ``cell`` saying ``text``, its padding kept."""
    said = cell.strip()
    if not said:
        return f" {text} "
    start = cell.index(said)
    return cell[:start] + text + cell[start + len(said):]


def _restate(cell: str, value: str, grammar) -> str:
    """Raw cell ``cell`` with the value it opens with replaced by ``value``
    and the note after it kept; an empty cell takes ``value``. A cell that
    opens with something else is hand-written and comes back unchanged."""
    said = cell.strip()
    if not said:
        return _put(cell, value)
    opening = grammar.match(said)
    if opening is None:
        return cell
    return _put(cell, value + said[opening.end():])


# ── the ✅/✗ matrices ────────────────────────────────────────────────────────

def _matrix(body, facts, wanted, asked, answer, what):
    """A ✅/✗ matrix with one column per entry of ``facts.columns``.

    ``asked(key)`` is what a row's first cell asks about, ``wanted`` the rows
    the table has to hold as ``{first cell: what it asks}``, and
    ``answer(engines, items)`` is True, False, or None when the engines carry
    only part of ``items``. ``what`` names an item in a message."""
    table, render = _table(body)
    header, rule, rows = table[0], table[1], table[2:]
    problems = []
    names = [cell.strip() for cell in header[1:]]
    problems += [f"column {name!r} names no engine" for name in names
                 if name not in facts.columns]
    for name in facts.columns:
        if name not in names:
            names.append(name)
            header.append(f" {name} ")
            rule.append(":--:")
    covered = {item for row in rows for item in asked(row[0].strip()) or ()}
    rows += [[f" {key} "] for key, items in wanted.items()
             if not set(items) <= covered]
    for row in rows:
        row += ["  "] * (len(header) - len(row))
        key = row[0].strip()
        items = asked(key)
        if not items:
            problems.append(f"row {key!r} names no {what}")
            continue
        for i, name in enumerate(names, 1):
            if name not in facts.columns:
                continue
            said = row[i].strip()
            if said and not _MARK.match(said):
                problems.append(f"{key} × {name}: {said!r} is neither ✅ "
                                f"nor ✗")
                continue
            carried = answer(facts.columns[name], items)
            if carried is None:
                problems.append(f"{name} supports only part of {key}: give "
                                f"each {what} its own row")
                continue
            row[i] = _restate(row[i], "✅" if carried else "✗", _MARK)
    return render([header, rule, *rows]), problems


def _run_modes(body, args, facts):
    def asked(key):
        return [mode for mode in facts.run_modes
                if re.search(rf"\b{mode}\b", key)]

    def answer(engines, modes):
        supported = {mode for engine in engines
                     for mode in facts.modes[engine]}
        hits = [mode in supported for mode in modes]
        return True if all(hits) else None if any(hits) else False

    wanted = {f"`{mode}`": [mode] for mode in facts.run_modes}
    return _matrix(body, facts, wanted, asked, answer, "run mode")


def _features(body, args, facts):
    def answer(engines, flags):
        return any(flag in facts.features[engine]
                   or (flag, engine) in facts.routes
                   for engine in engines for flag in flags)

    return _matrix(body, facts, FEATURE_ROWS, FEATURE_ROWS.get, answer,
                   "capability")


# ── the per-engine capability table ─────────────────────────────────────────

def _capabilities(body, args, facts):
    table, render = _table(body)
    header = [cell.strip().lower() for cell in table[0]]
    rows = table[2:]

    def column(word):
        for i, title in enumerate(header):
            if word in title:
                return i
        raise _Unreadable(f"the table has no {word!r} column")

    modes, ranged = column("run modes"), column("range")
    elastic, altimetry = column("elastic"), column("altimetry")
    broadband = column("broadband")

    def engine(row):
        return re.sub(r"[*`]", "", row[0]).strip()

    listed = {engine(row) for row in rows}
    rows += [[f" **{name}** "] + ["  "] * (len(header) - 1)
             for name in facts.modes if name not in listed]
    problems = []
    for row in rows:
        name = engine(row)
        if name not in facts.modes:
            problems.append(f"row {row[0].strip()!r} names no engine")
            continue
        flags = facts.features[name]
        row[modes] = _put(row[modes], ", ".join(facts.modes[name]))
        row[ranged] = _restate(
            row[ranged], " + ".join(word for word, flag in _RANGE_WORDS
                                    if flag in flags) or "no", _RANGE_VALUE)
        for i, carried in ((elastic, "elastic_media" in flags),
                           (altimetry, "altimetry" in flags),
                           (broadband, "BROADBAND" in facts.modes[name])):
            row[i] = _restate(row[i], "yes" if carried else "no", _YES_NO)
    return render([*table[:2], *rows]), problems


# ── the Default column of a parameter table ─────────────────────────────────

def _same(a, b) -> bool:
    """Whether two defaults are one value: equal, a bool only with a bool
    (``0`` is not ``False``), a tuple and a list item by item."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def _literal(value) -> str:
    return "*required*" if value is REQUIRED else f"`{value!r}`"


def _token(value, written) -> str:
    """``written`` when it already states ``value`` (```6e2``` for 600.0),
    else the value's own literal."""
    if written is not None and value is not REQUIRED:
        try:
            if _same(ast.literal_eval(written.strip("`")), value):
                return written
        except (ValueError, SyntaxError):
            pass
    return _literal(value)


def _default_cell(cell: str, values: list) -> str:
    """Raw Default cell ``cell`` stating ``values``, one per parameter the
    row names: joined as the cell joins them (``, `` or ``/``), one literal
    for all of them when the cell has one and they are equal, the note after
    them kept. A cell that opens with no literal comes back unchanged."""
    said = cell.strip()
    stated = _DEFAULT_VALUES.match(said)
    if said and stated is None:
        return cell
    written = (re.findall(r"`[^`]*`|\*required\*", stated[0])
               if stated else [])
    note = said[stated.end():] if stated else ""
    joiner = ("/" if stated and "/" in re.sub(r"`[^`]*`", "", stated[0])
              else ", ")
    if len(written) == 1 and all(_same(v, values[0]) for v in values):
        tokens = [_token(values[0], written[0])]
    else:
        if len(written) != len(values):
            written = [None] * len(values)
        tokens = [_token(v, w) for v, w in zip(values, written)]
    return _put(cell, joiner.join(tokens) + note)


def _defaults(body, args, facts):
    complete = "complete" in args
    targets = [arg for arg in args if arg != "complete"]
    unknown = [t for t in targets if t not in facts.signatures]
    if unknown or not targets:
        raise _Unreadable(f"no signature for {unknown or 'no target'}")
    table, render = _table(body)
    header = [cell.strip().lower() for cell in table[0]]
    if "default" not in header:
        raise _Unreadable("the table has no 'Default' column")
    column = header.index("default")
    rows = table[2:]
    problems, named = [], set()
    for row in rows:
        values = []
        for name in _NAMES.findall(row[0]):
            owner, _, parameter = name.rpartition(".")
            found = {t: facts.signatures[t][parameter]
                     for t in ([owner] if owner else targets)
                     if t in targets and parameter in facts.signatures[t]}
            if not found:
                problems.append(f"row names `{name}`, which is no parameter "
                                f"of {' / '.join(targets)}")
                break
            value = next(iter(found.values()))
            if not all(_same(other, value) for other in found.values()):
                problems.append(
                    f"`{name}` has no one default: " + ", ".join(
                        f"{t} {_literal(v)}" for t, v in found.items()))
                break
            named.add(parameter)
            values.append(value)
        else:
            if values:
                row[column] = _default_cell(row[column], values)
    if complete:
        # An engine's own table leaves out what the engines' table lists.
        listed_once = (facts.signatures.get("engines", {})
                       if targets[0] in facts.modes else {})
        for parameter, default in facts.signatures[targets[0]].items():
            if parameter not in named and parameter not in listed_once:
                row = ["  "] * len(header)
                row[0] = f" `{parameter}` "
                row[column] = f" {_literal(default)} "
                rows.append(row)
    return render([*table[:2], *rows]), problems


# ── the examples index ──────────────────────────────────────────────────────

def _examples(body, args, facts):
    table, render = _table(body)
    rows = table[2:]
    listed = [int(row[0]) for row in rows if row[0].strip().isdigit()]
    problems = [f"row {number:02d} has no script "
                f"uacpy/examples/example_{number:02d}_*.py"
                for number in listed if number not in facts.examples]
    problems += [f"row {number:02d} is listed twice"
                 for number in sorted(set(listed)) if listed.count(number) > 1]
    rows += [[f" {number:02d} ", f" {title.replace('|', chr(92) + '|')} "]
             for number, title in sorted(facts.examples.items())
             if number not in listed]
    return render([*table[:2], *rows]), problems


def _example_count(body, args, facts):
    return str(len(facts.examples)), []


_KINDS = {"run-modes": _run_modes, "features": _features,
          "capabilities": _capabilities, "defaults": _defaults,
          "examples": _examples, "example-count": _example_count}


# ── pages ───────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class _Region:
    line: int           #: line of the opening marker
    spec: str           #: the marker's ``KIND [ARGUMENTS]``
    span: tuple         #: (start, end) of the body in the page text
    written: str        #: the body as the page has it
    generated: str      #: the body as the code has it
    problems: list


def _outside_code(text: str) -> str:
    """``text`` with every fenced code block blanked, character for
    character: a marker shown in a sample opens no region."""
    out, fence = [], None
    for line in text.splitlines(keepends=True):
        opening = _FENCE.match(line)
        if fence is None and opening is None:
            out.append(line)
            continue
        out.append(re.sub(r"[^\r\n]", " ", line))
        if fence is None:
            fence = opening[1][0]
        elif opening is not None and opening[1][0] == fence:
            fence = None
    return "".join(out)


def _regions(text: str, facts: Facts) -> list:
    found = []
    for match in _REGION.finditer(_outside_code(text)):
        start, end = match.span("body")
        spec, body = match["spec"].strip(), text[start:end]
        region = _Region(text.count("\n", 0, match.start()) + 1, spec,
                         (start, end), body, body, [])
        found.append(region)
        kind, *args = spec.split() or [""]
        if match["close"] is None or "<!-- generated:" in match["body"]:
            region.problems.append("the region is never closed")
        elif kind not in _KINDS:
            region.problems.append(f"unknown kind {kind!r}")
        else:
            # A region is read and written in the page's own line endings.
            newline = "\r\n" if "\r\n" in body else "\n"
            try:
                generated, region.problems = _KINDS[kind](
                    body.replace("\r\n", "\n"), args, facts)
                region.generated = generated.replace("\n", newline)
            except _Unreadable as exc:
                at = ("" if exc.offset is None
                      else f"line {region.line + exc.offset}: ")
                region.problems.append(f"{at}{exc}")
    return found


def _rewritten(text: str, regions: list) -> str:
    for region in reversed(regions):
        start, end = region.span
        text = text[:start] + region.generated + text[end:]
    return text


def region_specs(text: str) -> list:
    """The ``KIND [ARGUMENTS]`` of every region of a page, in page order."""
    return [match["spec"].strip()
            for match in _REGION.finditer(_outside_code(text))]


def regenerate(text: str, facts: Facts):
    """``(text with every region rewritten, problems)``; a problem reads
    ``'<line>: <KIND ARGUMENTS>: <what a person has to settle>'``."""
    regions = _regions(text, facts)
    return _rewritten(text, regions), [
        f"{region.line}: {region.spec}: {problem}"
        for region in regions for problem in region.problems]


def pages(root: Path):
    """The pages a region may sit on: ``DOCUMENTATION.md`` and ``docs/``."""
    if (root / "DOCUMENTATION.md").is_file():
        yield root / "DOCUMENTATION.md"
    for path in sorted((root / "docs").rglob("*.md")):
        if not _SKIP_DIRS & set(path.parts):
            yield path


def _read(path: Path) -> str:
    """The page's text with its line endings as they are on disk."""
    with open(path, encoding="utf-8", newline="") as page:
        return page.read()


def main(argv=None, *, root: Path = REPO_ROOT, facts: Facts = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if set(args) - {"--check"}:
        print(__doc__)
        return 2
    check = "--check" in args
    facts = facts or code_facts()
    n_regions = n_stale = n_problems = 0
    for path in pages(root):
        text = _read(path)
        regions = _regions(text, facts)
        where = path.relative_to(root).as_posix()
        for region in regions:
            n_regions += 1
            for problem in region.problems:
                n_problems += 1
                print(f"{where}:{region.line}: {region.spec}: {problem}")
            if region.generated != region.written:
                n_stale += 1
                print(f"{where}:{region.line}: {region.spec} "
                      f"{'is stale' if check else 'rewritten'}")
                for line in difflib.ndiff(region.written.splitlines(),
                                          region.generated.splitlines()):
                    if line[0] in "+-":
                        print(f"    {line[0]}{line[2:]}")
        new = _rewritten(text, regions)
        if new != text and not check:
            if _read(path) != text:
                print(f"{where}: changed while it was read; run again")
                return 1
            with open(path, "w", encoding="utf-8", newline="") as page:
                page.write(new)
    print(f"\n{n_regions} region(s), {n_stale} "
          f"{'stale' if check else 'rewritten'}, {n_problems} problem(s)")
    return 1 if n_problems or (check and n_stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
