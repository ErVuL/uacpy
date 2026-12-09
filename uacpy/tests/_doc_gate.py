"""The Markdown-citation gate's machinery, shared by more than one test module.

``test_citations.py`` runs these against the real tree. A plain module the
test modules import, so none loads another (which would re-execute its
module-level code to borrow a helper).

Not named ``test_*``, so pytest does not collect it.
"""

import re
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]


# ``file.md §N`` / ``file.md §N.M``, or ``file.md §<Heading>`` for a page whose
# sections are named, not numbered (the API reference pages: the name is the
# heading's first word), optionally carrying the phrase the citing comment
# leans on. The quote is what an address converted off a line number carries,
# and it is read against a single line of the document, so a phrase must not
# span one of the document's line breaks.
_DOC_ANCHOR = re.compile(
    r"(?<![\w./-])([\w./-]+\.md)\s+"
    r"§(\d+(?:\.\d+)*(?![\d.])|[A-Z][A-Za-z]+(?![\w-]))"
    r"(?:[ \t]*\"([^\"\n]+)\")?")


# A Markdown ATX heading, split into its ``#``s and its first word, so a
# numbered one (``## 6. Worked example``, ``### 6.5 Leaky modes``) can be told
# from a prose one (``### The modes``).
_MD_HEADING = re.compile(r"^(#{1,6})[ \t]+(\S+)")


# Floors on coverage, on the same reasoning as the vendored gate's: a regex
# that stops matching would otherwise leave the gate silently green. The
# second is the sharper of the two — a quote that wrapped onto the next source
# line stops being read *as a quote* while the anchor around it still
# resolves, so only a count of the quoted ones can see that happen.
_MIN_DOC_ANCHORS_RESOLVED = 60


_MIN_QUOTED_DOC_ANCHORS = 31


# Trees whose Markdown is not documentation: build products, dependencies, and
# tool caches. ``.pytest_cache`` earns its place here twice over — a stale
# artefact has no business in a gate's file set, and its ``README.md`` was one
# of the copies that made that basename ambiguous.
_NOT_DOCS = frozenset({
    "uacpy_venv", "build", ".git", ".tox", "node_modules", ".pytest_cache",
    "__pycache__", ".mypy_cache", ".ruff_cache", "dist", "site-packages",
})


def package_python_files(root):
    """Every ``.py`` under ``root`` that is package source, sorted.

    A virtualenv created inside the tree — its ``pyvenv.cfg`` is the
    structural marker, whatever the directory is called — is an
    environment, not source: sweeping it hands every source-convention
    gate pip's vendored code to fail on. The repo layout doubles the
    ``uacpy`` name, so a venv slips inside the package directory easily.
    """
    root = Path(root)
    venvs = [cfg.parent for cfg in root.rglob('pyvenv.cfg')]
    return sorted(
        path for path in root.rglob('*.py')
        if not any(venv in path.parents for venv in venvs)
    )


def engines_missing_from(paths, models_dir):
    """Keys of the registered engines that no file in ``paths`` belongs to.

    A sweep of ``models_dir`` that read no file of an engine measures
    nothing about that engine: ``glob('*.py')`` over an engine laid out as a
    package reads none of its code and stays green. A file belongs to an
    engine when its dotted name is the engine's registered module
    (``ENGINES[key].module``) or lies under it. Dotted names are taken
    relative to the directory two levels above ``models_dir``, so a copy of
    the tree elsewhere resolves the same way.
    """
    from uacpy.models._registry import ENGINES

    root = Path(models_dir).parent.parent
    dotted = set()
    for path in paths:
        parts = Path(path).relative_to(root).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        dotted.add('.'.join(parts))
    return sorted(
        key for key, entry in ENGINES.items()
        if not any(name == entry.module or name.startswith(entry.module + '.')
                   for name in dotted))


def _repo_markdown() -> dict:
    """Every Markdown file in the repo, indexed by basename."""
    by_name: dict = {}
    for path in _REPO_ROOT.rglob("*.md"):
        if set(path.parts) & _NOT_DOCS:
            continue
        by_name.setdefault(path.name, []).append(path)
    return by_name


def _resolve_markdown(by_name: dict, cited: str):
    """The one Markdown file ``cited`` names, or ``None`` if it is not ours or
    the basename is ambiguous."""
    wanted = Path(cited).parts
    hits = [p for p in by_name.get(wanted[-1], ())
            if p.parts[-len(wanted):] == wanted]
    # The API reference pages under docs/reference/ number no sections, so a
    # basename one shares with a numbered page names the latter.
    if len(hits) > 1:
        hits = [p for p in hits
                if p.relative_to(_REPO_ROOT).parts[:2] != ('docs', 'reference')]
    return hits[0] if len(hits) == 1 else None


def _headings(body):
    """``(index, depth, leading token)`` for every ATX heading in ``body``.

    Two kinds of line that merely *look* like headings are skipped, because
    these documents are full of both:

    * a ``#`` comment inside a fenced code block — reading ``# Force Scooter
      to use the near-source SSP`` as a level-1 heading ended the section
      containing it about 300 lines early;
    * a ``#`` inside an HTML comment.

    Fences follow CommonMark on the two points that matter here: a closing
    fence must use the same character as the opener and be at least as long,
    so a ```` ```` ```` block is not closed by an inner ``` and a ``~~~``
    block is not closed by a ``` at all.

    An **unbalanced** fence therefore runs to the end of the file and hides
    every heading after it — correct per CommonMark, and a real blind spot for
    the section walker rather than a bug in it. No document in this repo has
    one today; if one ever does, its citations will fail with "no heading
    numbered §N", which is the visible failure and not a silent pass.
    """
    fence = None
    in_html_comment = False
    for i, line in enumerate(body):
        stripped = line.lstrip()
        if in_html_comment:
            if "-->" in stripped:
                in_html_comment = False
            continue
        if fence is None and stripped.startswith("<!--"):
            if "-->" not in stripped:
                in_html_comment = True
            continue
        if stripped[:1] in ("`", "~"):
            char = stripped[0]
            run = len(stripped) - len(stripped.lstrip(char))
            if run >= 3:
                if fence is None:
                    fence = (char, run)
                elif fence[0] == char and run >= fence[1]:
                    fence = None
                continue
        if fence is not None:
            continue
        match = _MD_HEADING.match(line)
        if match is not None:
            yield i, len(match.group(1)), match.group(2).rstrip(".")


def _section_span(body, section: str):
    """``(first, last)`` 0-based line bounds of the ``§section`` heading's
    body, or ``None`` when no heading carries that number.

    A section runs to the next heading at the same or a shallower level, so
    ``§6`` contains ``§6.1`` and its unnumbered subsections.
    """
    start = level = None
    for i, depth, number in _headings(body):
        if start is None:
            if number == section:
                start, level = i, depth
            continue
        if depth <= level:
            return start, i - 1
    return None if start is None else (start, len(body) - 1)
