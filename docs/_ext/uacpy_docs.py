"""Sphinx extension of the uacpy docs: the generated API pages and three fixes.

* A page holding the fence ```` ```{api-index} ```` gets, grouped as
  ``api_map.GROUPS`` says, the hidden toctrees of every reference page (the
  sidebar) and, under each page's title, the names it documents as links.
* A page holding the fence ```` ```{api-page} ```` gets, in its place, one
  autodoc entry per public name ``docs/api_map.py`` assigns to it; a class
  renders with its members, and with those it inherits from a private base
  that is not shared. On ``api_map.SHARED_PAGE`` the fence renders the
  members of ``api_map.SHARED``, under a heading per group.
* Such a page also gets a summary just before its first ``##`` heading, or
  where it holds the fence ```` ```{api-summary} ````: the link to its guide
  (``api_map.GUIDES``), then the names it documents as links to their
  entries; a class with its methods, its properties, the members it
  inherits from a documented class and the shared ones (see
  ``_summary_nodes``).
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
import math
import re
import shutil
import sys
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^```\{api-page\}[ \t]*(\S*)[ \t]*\n```[ \t]*$', re.M)
# Between two names in a list: a line breaks after the dot, never before it.
_DOT = '\N{NO-BREAK SPACE}\N{MIDDLE DOT} '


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
    if page == api_map.SHARED_PAGE:
        return _shared_block()
    names = api_map.public_names()
    lines = ['```{eval-rst}']
    for dotted in api_map.entries(page):
        obj = names[dotted]
        kind = api_map.kind(obj)
        lines.append(f'.. {kind}:: {dotted}')
        if kind in ('autoclass', 'autoexception'):
            lines.append('   :members:')
            others = _inherited_members(obj)
            if others:
                lines.append(f'   :inherited-members: {others}')
        if kind == 'autodata' and not isinstance(obj, (int, float, str)):
            lines.append('   :no-value:')
        lines.append('')
    lines.append('```')
    return '\n'.join(lines)


@functools.lru_cache(maxsize=None)
def _shared_bases() -> frozenset:
    api_map = _api_map()
    return frozenset(api_map.shared_member(dotted)[0]
                     for _, members in api_map.SHARED for dotted in members)


def _inherited_members(cls):
    """The ``:inherited-members:`` option of ``cls``'s entry, or None.

    A member ``cls`` inherits from a private base that is neither documented
    nor shared (``_RangeProfile``'s, on Bathymetry and Altimetry) is
    documented with ``cls``: the option names every other class of the MRO,
    whose members autodoc then leaves out."""
    kept = [base for base in cls.__mro__[1:]
            if base not in _documented_classes()
            and base not in _shared_bases()
            and (base.__module__ or '').startswith('uacpy.')
            and any(not name.startswith('_')
                    and (inspect.isroutine(value)
                         or isinstance(value, property))
                    for name, value in vars(base).items())]
    if not kept:
        return None
    return ', '.join(base.__name__ for base in cls.__mro__[1:]
                     if base not in kept)


def _shared_block() -> str:
    """The entries of ``api_map.SHARED``: a heading per group, over an
    autodoc entry per member."""
    api_map = _api_map()
    lines = []
    for heading, members in api_map.SHARED:
        lines += [f'### {heading}', '', '```{eval-rst}']
        for dotted in members:
            base, attr = api_map.shared_member(dotted)
            kind = ('autoproperty' if isinstance(vars(base)[attr], property)
                    else 'automethod')
            lines += [f'.. {kind}:: {dotted}', '']
        lines += ['```', '']
    return '\n'.join(lines)


def _shared_name(dotted: str) -> str:
    """A shared member as ``Base.member``."""
    return '.'.join(dotted.split('.')[-2:])


def _check_shared(app):
    for line in _api_map().shared_problems():
        logger.warning(f'api_map.SHARED: {line}')


INDEX_FENCE = re.compile(r'^```\{api-index\}[ \t]*\n```[ \t]*$', re.M)


@functools.lru_cache(maxsize=None)
def _entries(page: str) -> tuple:
    return tuple(_api_map().entries(page))


def _index_block(docname: str) -> str:
    """One hidden captioned toctree per group of ``api_map.GROUPS``, linking
    every page under ``reference/`` in the sidebar; then, under a heading per
    group, each page's title over the names it documents."""
    api_map = _api_map()
    base = docname.rpartition('/')[0]
    groups = {}
    for caption, prefix in api_map.GROUPS:
        groups.setdefault(caption, []).extend(
            p for p in api_map.PAGES
            if (p.startswith(prefix) if prefix.endswith('/') else p == prefix))
    out = []
    for caption, pages in groups.items():
        out += ['```{toctree}', ':hidden:', ':maxdepth: 1',
                f':caption: {caption}', '']
        out += [p[len(base) + 1:] if base else p for p in pages]
        out += ['```', '']
    shared = [f':py:obj:`{_shared_name(dotted)} <{dotted}>`'
              for _, members in api_map.SHARED for dotted in members]
    for caption, pages in groups.items():
        out += [f'## {caption}', '', '```{eval-rst}']
        for page in pages:
            out += [f':doc:`/{page}`', '   ' + _DOT.join(
                shared if page == api_map.SHARED_PAGE else
                [f':py:obj:`~{dotted}`' for dotted in _entries(page)]), '']
        out += ['```', '']
    return '\n'.join(out)


SUMMARY_FENCE = re.compile(r'^```\{api-summary\}[ \t]*\n```[ \t]*$', re.M)


def _expand_api_page(app, docname, source):
    source[0] = INDEX_FENCE.sub(lambda m: _index_block(docname), source[0])

    # The {api-summary} of the pages the {api-page} fences render: the page's
    # own fence, given their names; else one added just before the first
    # {api-page} fence, with :lead:, and moved up when it is written. Added
    # there, it shifts no line of the file above it, so Sphinx's line numbers
    # stay the file's.
    pages = ' '.join(m.group(1) or docname for m in FENCE.finditer(source[0])
                     if (m.group(1) or docname) in _api_map().PAGES)
    if pages and SUMMARY_FENCE.search(source[0]):
        source[0] = SUMMARY_FENCE.sub(
            lambda m: f'```{{api-summary}} {pages}\n```', source[0])
    elif pages:
        at = FENCE.search(source[0]).start()
        source[0] = (source[0][:at]
                     + f'```{{api-summary}} {pages}\n:lead:\n```\n\n'
                     + source[0][at:])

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


# -- the summary at the top of a reference page -------------------------------

class _summary(nodes.General, nodes.Element):
    """Where a page's summary goes; written once every page is read."""


class _ApiSummary(SphinxDirective):
    """``{api-summary} <pages>``: the summary of the entries of ``pages``.

    The source-read hook names the pages and adds the directive, with
    ``:lead:``, to a page that does not place it; ``:lead:`` moves the
    summary to just before the page's first ``##`` heading."""

    optional_arguments = 1
    final_argument_whitespace = True
    option_spec = {'lead': directives.flag}

    def run(self):
        if not self.arguments:
            logger.warning('{api-summary}: no {api-page} on this page',
                           location=self.get_location())
            return []
        return [_summary(pages=self.arguments[0].split(),
                         lead='lead' in self.options)]


@functools.lru_cache(maxsize=None)
def _public_names() -> dict:
    return _api_map().public_names()


@functools.lru_cache(maxsize=None)
def _documented_classes() -> dict:
    """Each class with an entry in the reference -> its canonical name."""
    return {obj: dotted for dotted, obj in _public_names().items()
            if dotted in _page_of() and inspect.isclass(obj)}


def _guide(page: str):
    """The guide ``api_map.GUIDES`` gives ``page``, or None."""
    guides = _api_map().GUIDES
    keys = [k for k in guides
            if page == k or (k.endswith('/') and page.startswith(k))]
    return guides[max(keys, key=len)] if keys else None


def _py_link(dotted: str, docname: str, text: str = None):
    """``text``, by default ``dotted``'s last part, as code linking to the
    entry of ``dotted``."""
    text = text or dotted.rpartition('.')[2]
    ref = addnodes.pending_xref('', refdomain='py', reftype='obj',
                                reftarget=dotted, refexplicit=True,
                                refwarn=True, refdoc=docname)
    ref += nodes.literal(text, text, classes=['xref', 'py', 'py-obj'])
    return ref


def _doc_link(page: str, docname: str):
    """A link to ``page`` under its own title."""
    ref = addnodes.pending_xref('', refdomain='std', reftype='doc',
                                reftarget='/' + page, refexplicit=False,
                                refwarn=True, refdoc=docname)
    ref += nodes.inline(page, page)
    return ref


@functools.lru_cache(maxsize=None)
def _asked_mode(function):
    """The ``RunMode`` member a ``compute_*`` method asks for, read from its
    ``self._require_mode(RunMode.X, ...)`` call; None if it names none or
    several."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    modes = {call.args[0].attr for call in ast.walk(tree)
             if isinstance(call, ast.Call)
             and getattr(call.func, 'attr', None) == '_require_mode'
             and call.args and isinstance(call.args[0], ast.Attribute)}
    return modes.pop() if len(modes) == 1 else None


def _runs(cls, attr: str) -> bool:
    """False for a ``compute_*`` method an engine inherits whose run mode
    its ``spec.modes`` lacks; an engine without a ``spec`` (the abstract
    ``OASES``) runs none."""
    import uacpy
    if not (attr.startswith('compute_')
            and issubclass(cls, uacpy.PropagationModel)):
        return True
    mode = _asked_mode(getattr(cls, attr))
    modes = getattr(getattr(cls, 'spec', None), 'modes', ())
    return mode is None or mode in {m.name for m in modes}


def _line(label: list, targets, docname: str, text=None):
    """``label: a · b · c``, each name a link; with no label, the names.
    ``text`` gives a target its link text (default: its last part)."""
    line = nodes.paragraph()
    if label:
        line += [nodes.strong('', '', *label), nodes.Text(': ')]
    for i, target in enumerate(targets):
        if i:
            line += nodes.Text(_DOT)
        line += _py_link(target, docname, text and text(target))
    return line


def _shared_link(docname: str):
    """``Shared:`` and a link to ``api_map.SHARED_PAGE``."""
    return nodes.paragraph('', '', nodes.strong('', 'Shared'),
                           nodes.Text(': '),
                           _doc_link(_api_map().SHARED_PAGE, docname))


def _members(content) -> list:
    """``(label, name)`` for each member entry the API section renders under
    a class (its ``content``), in its order; the label is Methods or
    Properties."""
    return [('Properties' if member['objtype'] == 'property' else 'Methods',
             member.children[0]['ids'][0])
            for member in content.children
            if isinstance(member, addnodes.desc)]


def _inherited(cls, env) -> list:
    """``(base, names)`` per documented base class of ``cls``: the members
    documented there that ``cls`` inherits from it, in source order."""
    objects = env.domains['py'].objects
    out = []
    for base in cls.__mro__[1:]:
        base_name = _documented_classes().get(base)
        if base_name is None:
            continue
        inherited = []
        for name, entry in objects.items():
            owner, _, attr = name.rpartition('.')
            if (owner == base_name and not entry.aliased
                    and next(c for c in cls.__mro__ if attr in vars(c)) is base
                    and _runs(cls, attr)):
                inherited.append(name)
        order = list(vars(base))
        inherited.sort(key=lambda name: order.index(name.rpartition('.')[2]))
        if inherited:
            out.append((base_name, inherited))
    return out


# The theme's text column at a 1280 px window: a line holds about 70
# characters of linked names (a name takes its length plus 3: its frame and
# the separator) and is 26.5 px high; paragraphs are 18 px apart. Above
# _SUMMARY_PX, a page's classes are listed by name only.
_LINE_CHARS, _LINE_PX, _GAP_PX = 70, 26.5, 18
_SUMMARY_PX = 500


def _height(lines) -> float:
    """The estimated height of paragraphs of names, each ``(label, names)``."""
    return sum(
        math.ceil((len(label) + 2 + sum(len(n.rpartition('.')[2]) + 3
                                        for n in names)) / _LINE_CHARS)
        * _LINE_PX + _GAP_PX for label, names in lines)


def _summary_nodes(document, env, pages, used: float) -> list:
    """The names of the entries of ``pages``, as links.

    A page of one class gets the class over its lines Methods, Properties,
    From ``<Base>`` (the members documented on that base that the class
    inherits, an engine's ``compute_*`` only for the run modes it runs) and
    Shared (the members of ``api_map.SHARED`` it inherits).
    Another page gets one line per class with members, the class and its own
    members, and its other names in one list (one per namespace where they
    span several), then one Shared line linking the shared page; if that
    would stand above ``_SUMMARY_PX`` with the ``used`` px above it, every
    name goes in the list. The Shared line gives way to one under each class
    line, the class's shared members, when every class that shares a member
    has a class line and the block stays under ``_SUMMARY_PX``. The shared
    page lists its members as ``Base.member``, one line per group."""
    docname = env.docname
    api_map = _api_map()
    if pages == [api_map.SHARED_PAGE]:
        return [_line([nodes.Text(heading)], members, docname,
                      text=_shared_name)
                for heading, members in api_map.SHARED]
    names = _public_names()
    descs = {}
    for desc in document.findall(addnodes.desc):
        for sig in desc.children:
            if isinstance(sig, addnodes.desc_signature):
                descs.update(dict.fromkeys(sig['ids'], desc))
    entries = []
    for dotted in (d for page in pages for d in _entries(page)):
        if dotted in descs:
            entries.append(dotted)
        else:
            logger.warning(f'{{api-summary}}: no entry {dotted}',
                           location=docname)
    members = {d: _members(descs[d].children[-1]) for d in entries
               if inspect.isclass(names[d])}
    shared = {d: api_map.shared_of(names[d]) for d in members}

    if len(entries) == 1 and entries[0] in members:
        dotted = entries[0]
        lines = [_line([nodes.Text(label)],
                       [m for kind, m in members[dotted] if kind == label],
                       docname)
                 for label in ('Methods', 'Properties')
                 if any(kind == label for kind, _ in members[dotted])]
        lines += [_line([nodes.Text('From '), _py_link(base, docname)],
                        inherited, docname)
                  for base, inherited in _inherited(names[dotted], env)]
        if shared[dotted]:
            lines.append(_line([nodes.Text('Shared')], shared[dotted],
                               docname))
        if lines:
            return [nodes.definition_list('', nodes.definition_list_item(
                '', nodes.term('', '', _py_link(dotted, docname)),
                nodes.definition('', *lines)))]

    def listed(detailed):
        groups = {}
        for dotted in entries:
            if dotted not in detailed:
                groups.setdefault(dotted.rpartition('.')[0], []).append(dotted)
        return [(ns if len(groups) > 1 else '', group)
                for ns, group in groups.items()]

    detailed = [d for d in entries if members.get(d)]
    classes = [(d, [m for _, m in members[d]]) for d in detailed]
    plain = listed(detailed)
    sharing = [d for d in entries if shared.get(d)]
    link = ([('Shared', [api_map.PAGES[api_map.SHARED_PAGE][0]])]
            if sharing else [])
    height = used + _height(plain + [(d.rpartition('.')[2], m)
                                     for d, m in classes])
    if height + _height(link) > _SUMMARY_PX:
        classes, plain = [], listed(())
    per_class = (bool(classes) and set(sharing) <= set(detailed)
                 and height + _height([('Shared', shared[d])
                                       for d in sharing]) <= _SUMMARY_PX)
    out = []
    for d, m in classes:
        out.append(_line([_py_link(d, docname)], m, docname))
        if per_class and shared[d]:
            out.append(_line([nodes.Text('Shared')], shared[d], docname))
    rest = [_line([nodes.literal(ns, ns)] if ns else [], group, docname)
            for ns, group in plain]
    block = (out + rest if detailed and entries[0] in detailed
             else rest + out)
    if sharing and not per_class:
        block.append(_shared_link(docname))
    return block


class _WriteSummary(SphinxPostTransform):
    """Writes each ``{api-summary}``: after every page is read, so that an
    inherited member links to its entry on its class's page, and before the
    references resolve (priority 10)."""

    default_priority = 7

    def run(self, **kwargs):
        for here in list(self.document.findall(_summary)):
            block = nodes.container(classes=['api-summary'])
            guide = _guide(self.env.docname)
            if guide:
                block += nodes.paragraph(
                    '', '', nodes.strong('', 'Guide:'), nodes.Text(' '),
                    _doc_link(guide, self.env.docname))
            block += _summary_nodes(self.document, self.env, here['pages'],
                                    _LINE_PX + _GAP_PX if guide else 0)
            top = self.document.next_node(nodes.section)
            first = None if top is None else next(
                (c for c in top.children if isinstance(c, nodes.section)),
                None)
            if here['lead'] and first is not None:
                here.parent.remove(here)
                top.insert(top.index(first), here)
            here.replace_self(block)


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
    app.connect('builder-inited', _check_shared)
    app.connect('source-read', _expand_api_page)
    app.add_directive('api-summary', _ApiSummary)
    app.add_post_transform(_WriteSummary)
    app.connect('autodoc-skip-member', _skip_data_member)
    app.connect('autodoc-process-docstring', _data_docstring,
                priority=90)
    app.connect('doctree-read', _relabel_citations, priority=600)
    app.connect('build-finished', _copy_mathjax)
    app.connect('build-finished', _report)
    app.add_post_transform(_LinksOutsideTheBuild)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
