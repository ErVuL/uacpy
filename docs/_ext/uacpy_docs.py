"""Sphinx extension of the uacpy docs: the generated API pages and three fixes.

* A page holding the fence ```` ```{api-index} ```` gets the toctrees of
  every reference page, grouped as ``api_map.GROUPS`` says.
* A page holding the fence ```` ```{api-page} ```` gets, in its place, one
  autodoc entry per public name ``docs/api_map.py`` assigns to it; a class
  renders with its members.
* MathJax is served from the site itself: the SVG build and the components it
  loads on demand are copied from the ``sphinx-mathjax-offline`` package, so
  pages render from disk with no network and no web font.
* numpydoc renames a docstring's ``[1]_`` to ``R<hash>-1`` and relabels it
  through the citation's backrefs, which MyST pages leave empty; the
  references are relabelled by target name instead.
* A link to a ``docs/`` page that exists but is not in this build
  (``DEV.md``) renders as its text; a link to a missing file still fails.
"""

from __future__ import annotations

import functools
import inspect
import re
import shutil
import sys
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import logging

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^```\{api-page\}[ \t]*(\S*)[ \t]*\n```[ \t]*$', re.M)


def _api_map():
    if str(DOCS) not in sys.path:
        sys.path.insert(0, str(DOCS))
    import api_map
    return api_map


# -- the generated entries ---------------------------------------------------

@functools.lru_cache(maxsize=None)
def _page_of() -> dict:
    return _api_map().assignment()[0]


def _entry_block(page: str) -> str:
    """The ``eval-rst`` fence documenting every entry of ``page``."""
    api_map = _api_map()
    names = api_map.public_names()
    lines = ['```{eval-rst}']
    for dotted in api_map.entries(page):
        obj = names[dotted]
        kind = api_map.kind(obj)
        lines.append(f'.. {kind}:: {dotted}')
        if kind in ('autoclass', 'autoexception'):
            lines.append('   :members:')
        if kind == 'autodata' and not isinstance(obj, (int, float, str)):
            lines.append('   :no-value:')
        lines.append('')
    lines.append('```')
    return '\n'.join(lines)


INDEX_FENCE = re.compile(r'^```\{api-index\}[ \t]*\n```[ \t]*$', re.M)


def _index_block(docname: str) -> str:
    """One captioned toctree per group of ``api_map.GROUPS``, linking every
    page under ``reference/``."""
    api_map = _api_map()
    base = docname.rpartition('/')[0]
    groups = {}
    for caption, prefix in api_map.GROUPS:
        groups.setdefault(caption, []).extend(
            p for p in api_map.PAGES
            if (p.startswith(prefix) if prefix.endswith('/') else p == prefix))
    out = []
    for caption, pages in groups.items():
        out += ['```{toctree}', ':maxdepth: 1', f':caption: {caption}', '']
        out += [p[len(base) + 1:] if base else p for p in pages]
        out += ['```', '']
    return '\n'.join(out)


def _expand_api_page(app, docname, source):
    source[0] = INDEX_FENCE.sub(lambda m: _index_block(docname), source[0])

    def block(match):
        page = match.group(1) or docname
        if page not in _api_map().PAGES:
            logger.warning(f'{{api-page}}: no page {page!r} in api_map.PAGES',
                           location=docname)
            return ''
        return _entry_block(page)
    source[0] = FENCE.sub(block, source[0])


def _source_comment(modname, attr, seen=()):
    """The ``#:`` comment above ``attr``'s assignment, following the
    ``from X import attr`` re-exports from ``modname`` to the module that
    assigns it; None when there is none."""
    import ast
    import importlib.util
    from sphinx.pycode import ModuleAnalyzer
    try:
        analyzer = ModuleAnalyzer.for_module(modname)
        analyzer.analyze()
    except Exception:
        return None
    if analyzer.attr_docs.get(('', attr)):
        return list(analyzer.attr_docs[('', attr)])
    for node in ast.walk(ast.parse(analyzer.code)):
        if not isinstance(node, ast.ImportFrom):
            continue
        if not any(a.name in (attr, '*') and (a.asname or a.name) == a.name
                   for a in node.names):
            continue
        source = importlib.util.resolve_name(
            '.' * node.level + (node.module or ''), modname) \
            if node.level else node.module
        if source not in seen:
            found = _source_comment(source, attr, seen + (modname,))
            if found:
                return found
    return None


def _data_docstring(app, what, name, obj, options, lines):
    """Give a re-exported constant the ``#:`` comment where it is assigned.

    Autodoc reads ``#:`` comments only in the module it documents
    (``uacpy.noise``), not where the constant is assigned
    (``uacpy.core.acoustics.weighting``); it then falls back to the
    docstring of the value's type, which describes a (private) class, not
    the constant. The text is that comment, or nothing."""
    if what != 'data':
        return
    type_doc = (inspect.getdoc(type(obj)) or '').strip()
    text = '\n'.join(lines).strip()
    if text and text != type_doc:
        return
    modname, _, attr = name.rpartition('.')
    lines[:] = _source_comment(modname, attr) or []


def _skip_data_member(app, what, name, obj, skip, options):
    """Leave a class's plain data attributes out of its members: an
    engine's ``spec`` and ``outputs`` are declarations read through the
    methods, and a result's fields are its Attributes section. Methods and
    properties stay."""
    if what in ('class', 'exception') and not (inspect.isroutine(obj)
                                or isinstance(obj, property)):
        return True
    return None


def validation_exclude() -> set:
    """numpydoc_validation_exclude: every data entry. A constant's text is the
    comment or string beside its assignment, not a docstring, so numpydoc's
    sections do not apply to it."""
    api_map = _api_map()
    page_of, _ = api_map.assignment()
    names = api_map.public_names()
    excluded = sorted(re.escape(d) for d in page_of
                      if api_map.kind(names[d]) == 'autodata')
    return ({r'^(?:' + '|'.join(excluded) + r')(?:\.|$)'} if excluded
            else set())


# -- MathJax from the site ------------------------------------------------------

_MATHJAX_PARTS = ('tex-svg.js', 'input/tex/extensions', 'a11y', 'ui')


def _copy_mathjax(app, exception):
    if exception is not None or app.builder.format != 'html':
        return
    import importlib
    package = Path(importlib.import_module('sphinx-mathjax-offline').__file__)
    source = package.parent / 'static' / 'mathjax'
    target = Path(app.outdir) / '_static' / 'mathjax'
    for part in _MATHJAX_PARTS:
        src, dst = source / part, target / part
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


# -- numpydoc citations on MyST pages -------------------------------------------

def _relabel_citations(app, doctree):
    for xref in doctree.findall(addnodes.pending_xref):
        if xref.get('refdomain') != 'citation':
            continue
        match = re.fullmatch(r'\[R[0-9a-f]+-(\w+)\]', xref.astext())
        if match:
            xref.replace(xref[0], nodes.Text(f'[{match.group(1)}]'))


# -- links to pages outside the build -------------------------------------------

class _LinksOutsideTheBuild(SphinxPostTransform):
    """Runs before MyST's resolver (priority 9)."""

    default_priority = 8

    def run(self, **kwargs):
        srcdir = Path(self.app.srcdir)
        for node in list(self.document.findall(addnodes.pending_xref)):
            if node.get('reftype') != 'myst' or node.get('refdomain') != 'doc':
                continue
            target = node['reftarget']
            if target in self.env.all_docs:
                continue
            path = Path(target)
            if not path.is_absolute():
                path = srcdir / target
            if path.with_suffix('.md').is_file():
                node.replace_self(node[0].deepcopy())
                count = getattr(self.env, 'uacpy_links_outside', 0)
                self.env.uacpy_links_outside = count + 1


def _report(app, exception):
    count = getattr(app.env, 'uacpy_links_outside', 0)
    if count:
        logger.info(f'uacpy_docs: {count} links to pages outside this build '
                    'rendered as text')


def setup(app):
    app.connect('source-read', _expand_api_page)
    app.connect('autodoc-skip-member', _skip_data_member)
    app.connect('autodoc-process-docstring', _data_docstring,
                priority=90)
    app.connect('doctree-read', _relabel_citations, priority=600)
    app.connect('build-finished', _copy_mathjax)
    app.connect('build-finished', _report)
    app.add_post_transform(_LinksOutsideTheBuild)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
