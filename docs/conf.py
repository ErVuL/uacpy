"""Sphinx configuration of the uacpy documentation.

Build (the ``docs`` extra installed)::

    sphinx-build -W --keep-going -b html docs docs/_build/html

The API reference under ``reference/`` is generated from the docstrings
(numpydoc format) by the ``{api-page}`` directive of ``_ext/uacpy_docs.py``,
with the ``{api-summary}`` of the page's names at its top;
``api_map.py`` says which page documents each public name. The pages, guides
and theory are Markdown (MyST), with ``$...$`` / ``$$...$$`` math.
"""

import os
import sys
import tempfile

DOCS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(DOCS))
sys.path.insert(0, os.path.join(DOCS, '_ext'))

import uacpy  # noqa: E402
from uacpy_docs import validation_exclude  # noqa: E402

project = 'uacpy'
author = 'uacpy authors'
copyright = 'uacpy authors'
release = version = uacpy.__version__

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.mathjax',
    'numpydoc',
    'matplotlib.sphinxext.plot_directive',
    'myst_parser',
    'uacpy_docs',
]

# The pages of the site; a link to a page outside them renders as its text.
include_patterns = [
    'index.md',
    'examples.md',
    'reference/**.md',
    'guide/**.md',
]
exclude_patterns = ['_build', '_ext']
source_suffix = {'.md': 'markdown', '.rst': 'restructuredtext'}
root_doc = 'index'

# -- MyST ----------------------------------------------------------------------
myst_enable_extensions = ['dollarmath']
myst_heading_anchors = 4

# -- autodoc and numpydoc ------------------------------------------------------
autodoc_typehints = 'none'
autodoc_member_order = 'alphabetical'
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
# A docstring's Examples that import matplotlib are run by the build, and the
# figure they leave open is shown under their code: the figure of a plotter's
# example is what that code draws. They run in a scratch directory, so an
# example that writes a file leaves nothing in ``docs/``.
numpydoc_use_plots = True
plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [('png', 100)]
plot_working_directory = tempfile.mkdtemp(prefix='uacpy-docs-plots-')
# Every check but three: an extended summary is optional, and Examples and See
# Also are required of a page's entries only, not of each method or property
# (test_documentation.py holds the entries to them).
numpydoc_validation_checks = {'all', 'ES01', 'EX01', 'SA01'}
numpydoc_validation_exclude = validation_exclude()

# Every cross-reference resolves, or the build fails. A role naming a private
# helper (any dotted part starting with ``_``) renders as code: docstrings
# cite them for maintainers.
nitpicky = True
# A target holding a quote or an angle bracket is a default value's repr
# that Sphinx read as a type (``frozenset({<RunMode.MODES: 'modes'>})``).
nitpick_ignore_regex = [(r'py:.*', r'(.*\.)?_[^.]*(\..*)?'),
                        (r'py:class', r".*['<>].*")]

# -- HTML ----------------------------------------------------------------------
html_theme = 'pydata_sphinx_theme'
html_title = f'uacpy {version}'
html_theme_options = {
    'navigation_with_keys': False,
    'show_toc_level': 2,
}
html_show_sourcelink = False
html_copy_source = False
# Served from the site by _ext/uacpy_docs.py: no network needed to read it.
mathjax_path = 'mathjax/tex-svg.js'
