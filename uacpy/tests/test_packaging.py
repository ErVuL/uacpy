"""Packaging and project configuration: what ``pyproject.toml`` declares
and what the build makes of it.

Discovery finds the shipped packages and nothing else: without
``namespaces = false`` and the explicit ``include``/``exclude`` lists, a
flat-layout discovery with a bare ``uacpy*`` glob sweeps ``uacpy/bin``,
``uacpy/examples``, the whole of ``uacpy/third_party`` and even
``uacpy_venv`` into the wheel. The discovery test calls
``setuptools.find_packages`` with EXACTLY the settings parsed from
``[tool.setuptools.packages.find]`` — not a re-hardcoded copy — so any drift
in the config itself is what fails here; the wheel tests build the artifact
and read it.

Beside it, the rest of the declarations the config carries: the
version/licence/``py.typed`` declarations and the type contract ``py.typed``
promises (type-clean subpackages, TypedDict readers, ``None`` defaults), the
lint invocation CI uses, the ``filterwarnings`` policy and the registered
markers. The citation gates are in ``test_citations.py``, ``install.sh`` in
``test_install_script.py``, the dependency floors in ``test_dependencies.py``,
the source-shape and naming gates in ``test_architecture.py``."""

import ast
import subprocess
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

setuptools = pytest.importorskip(
    "setuptools", reason="packaging guard needs the build backend"
)

from uacpy.tests._doc_gate import package_python_files, _REPO_ROOT  # noqa: E402
from uacpy.tests import conftest  # noqa: E402

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention


# The complete importable surface the wheel ships. A new subpackage must be
# added here deliberately — discovery growing on its own is the regression
# this file exists to catch.
_EXPECTED_PACKAGES = [
    "uacpy",
    "uacpy.acoustic_signal",
    "uacpy.comms",
    "uacpy.core",
    "uacpy.core.acoustics",
    "uacpy.core.results",
    "uacpy.data",
    "uacpy.io",
    "uacpy.models",
    "uacpy.models.bellhop",
    "uacpy.models.bounce",
    "uacpy.models.kraken",
    "uacpy.models.oases",
    "uacpy.models.ram",
    "uacpy.models.scooter",
    "uacpy.models.sparc",
    "uacpy.noise",
    "uacpy.sonar",
    "uacpy.visualization",
    "uacpy.visualization.plots",
]

# Directory trees that live inside the repo (and inside uacpy/) but must
# never be discovered as packages.
_MUST_NOT_SHIP = ("uacpy_venv", "third_party", "bin", "examples", "tests")


def _find_config():
    pyproject = _REPO_ROOT / "pyproject.toml"
    with pyproject.open("rb") as fh:
        cfg = tomllib.load(fh)
    return cfg["tool"]["setuptools"]["packages"]["find"]


def _discover():
    cfg = _find_config()
    # ``namespaces`` selects the finder exactly as setuptools.build_meta
    # does: true (the setuptools default) walks every directory, false
    # requires an __init__.py chain.
    if cfg.get("namespaces", True):
        finder = setuptools.find_namespace_packages
    else:
        finder = setuptools.find_packages
    return sorted(finder(
        where=str(_REPO_ROOT),
        include=cfg.get("include", ("*",)),
        exclude=cfg.get("exclude", ()),
    ))


def test_discovery_yields_exactly_the_shipped_packages():
    assert _discover() == _EXPECTED_PACKAGES


def test_every_discovered_package_is_under_the_uacpy_root():
    for pkg in _discover():
        assert pkg == "uacpy" or pkg.startswith("uacpy."), pkg


def test_no_forbidden_tree_is_discovered():
    packages = _discover()
    for forbidden in _MUST_NOT_SHIP:
        hits = [p for p in packages
                if forbidden in p.split(".")]
        assert not hits, (
            f"discovery swept {forbidden!r} into the wheel: {hits}"
        )


def test_the_forbidden_trees_actually_exist():
    """The exclusion assertions above are only meaningful while the trees
    they guard against are present to be swept.

    Only git-tracked trees are asserted: ``uacpy_venv`` and ``uacpy/bin``
    exist where a developer or CI's build step has created them, a fresh
    clone has neither, and discovery has nothing to sweep in an absent
    tree — so their exclusions are exercised on every machine that has
    them and vacuous on the machines that do not."""
    for tracked in ("uacpy/third_party", "uacpy/examples", "uacpy/tests"):
        assert (_REPO_ROOT / tracked).is_dir(), tracked


def test_the_config_carries_the_load_bearing_keys():
    """``namespaces = false`` is what stops discovery at directories with
    no __init__.py; the include/exclude pair is what keeps uacpy_venv and
    uacpy.tests out. Losing any key silently reverts to setuptools
    defaults (namespaces=true, include everything)."""
    cfg = _find_config()
    assert cfg.get("namespaces") is False
    assert "include" in cfg and "exclude" in cfg
    assert "uacpy.tests" in cfg["exclude"]


def test_version_exists_and_matches_pyproject():
    """``uacpy.__version__`` is importable and is the same string the wheel
    declares: pyproject marks ``version`` dynamic and reads it from
    ``uacpy._version.__version__``, so this pins the whole chain — the
    public attribute, the single-source module, and the pyproject
    directive that ties them together. No build is performed."""
    import uacpy
    from uacpy._version import __version__ as source_version

    assert isinstance(uacpy.__version__, str) and uacpy.__version__
    assert uacpy.__version__ == source_version
    assert '__version__' in uacpy.__all__

    with (_REPO_ROOT / "pyproject.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    assert "version" in cfg["project"]["dynamic"]
    assert (cfg["tool"]["setuptools"]["dynamic"]["version"]["attr"]
            == "uacpy._version.__version__")


#: uacpy's own GPL text, then the BSD-3-Clause text and function list for the
#: arlpy-adapted code in ``uacpy/core/acoustics/``. ``third_party/`` is not in
#: the wheel, so ``license-files`` is what carries the notice into an install.
_LICENCE_FILES = [
    "LICENSE",
    "uacpy/third_party/arlpy/LICENSE",
    "uacpy/third_party/arlpy/NOTICE",
]


def test_the_licence_is_declared_as_an_spdx_expression():
    """PEP 639: ``license`` is a bare SPDX string with the licence text listed
    in ``license-files``. The old ``{ text = ... }`` table is deprecated with a
    removal date, and pairing an SPDX string with a ``License ::`` trove
    classifier is a hard ``InvalidConfigError`` — so the two move together."""
    with (_REPO_ROOT / "pyproject.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    project = cfg["project"]
    assert project["license"] == "GPL-3.0-or-later"
    assert project["license-files"] == _LICENCE_FILES
    assert all((_REPO_ROOT / name).is_file() for name in _LICENCE_FILES)
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]
    # PEP 639 support landed in setuptools 77; an older backend rejects both
    # fields, so the build requirement has to keep pace with them.
    requires = cfg["build-system"]["requires"]
    assert any(r.replace(" ", "").startswith("setuptools>=")
               and int(r.split(">=")[1].split(".")[0].strip()) >= 77
               for r in requires), requires


def test_the_config_setuptools_reads_matches_the_file():
    """The declaration has to survive setuptools' own parser, not just
    ``tomllib``: an SPDX ``license`` string that the installed backend cannot
    read fails at build time, long after this file is edited."""
    from setuptools.config.pyprojecttoml import read_configuration
    project = read_configuration(str(_REPO_ROOT / "pyproject.toml"))["project"]
    assert project["license"] == "GPL-3.0-or-later"
    assert project["license-files"] == _LICENCE_FILES


def test_the_py_typed_marker_ships():
    """PEP 561: without the marker a downstream type checker ignores every
    annotation in the package, however completely it is annotated.

    Two declarations, neither of which is the artifact:
    ``test_a_built_wheel_carries_the_py_typed_marker`` is what reads the zip.
    """
    import uacpy
    assert (Path(uacpy.__file__).parent / "py.typed").is_file()
    with (_REPO_ROOT / "pyproject.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    package_data = cfg["tool"]["setuptools"]["package-data"]
    assert "py.typed" in package_data["uacpy"]


# ── the artifact this config actually produces ──────────────────────────────

# Trees that exist in a real checkout and must stay out of the wheel, mapped
# to the files each one carries. Recreated as stubs in the staged copy below:
# copying the real ones is 1.2 GB, and a copy without them present cannot show
# the "222 packages instead of 12" regression coming back.
#
# Which guard rejects which tree is what the file lists reproduce. The first
# group has no ``__init__.py`` — ``namespaces = false`` is what keeps them
# out, and the setuptools default (true) is what swept them in. ``uacpy/tests``
# is an importable package, so only the ``exclude`` list keeps it out.
_STUBBED_TREES = {
    "uacpy/third_party": ("aliases.py",),
    "uacpy/third_party/Acoustics-Toolbox": ("misc.py",),
    "uacpy/bin": ("bellhopcuda",),
    "uacpy/examples": ("example_01_stub.py",),
    "uacpy_venv": ("activate_this.py",),
    "uacpy_venv/site_packages_stub": ("shim.py",),
    "uacpy/tests": ("__init__.py", "test_stub.py"),
    "uacpy/tests/sub": ("__init__.py", "test_stub.py"),
}


def _staged_tree(root):
    """A buildable copy of the repo under ``root``: the shipped package
    verbatim, the build config beside it, and a stub where each gitignored
    tree sits. Built here rather than in place because a build writes
    ``build/`` and ``uacpy.egg-info/`` next to the sources."""
    import shutil

    staged = root / "repo"
    staged.mkdir(parents=True)
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(_REPO_ROOT / name, staged / name)
    shutil.copytree(
        _REPO_ROOT / "uacpy", staged / "uacpy",
        ignore=shutil.ignore_patterns("third_party", "bin", "examples",
                                      "tests", "__pycache__"))
    for relative, files in _STUBBED_TREES.items():
        directory = staged / relative
        directory.mkdir(parents=True, exist_ok=True)
        for name in files:
            (directory / name).write_text("", encoding="utf-8")
    # The licence files the build reads, two of them inside the otherwise
    # stubbed third_party/ tree.
    for name in _LICENCE_FILES:
        (staged / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPO_ROOT / name, staged / name)
    return staged


def _build_wheel(staged, outdir):
    """Drive the project's own PEP 517 backend over ``staged``; return the
    wheel path. The backend is run in a subprocess so the build's own
    ``build/`` and ``uacpy.egg-info/`` land in the staged copy, and the
    result is read off ``outdir`` rather than off the call: the wheel name
    the backend returns is discarded by the ``SystemExit`` distutils raises
    on the way out of a successful build."""
    import sys

    outdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "import setuptools.build_meta as backend\n"
         "backend.build_wheel(sys.argv[1])\n",
         str(outdir)],
        cwd=str(staged), capture_output=True, text=True, timeout=600,
    )
    built = sorted(outdir.glob("*.whl"))
    assert proc.returncode == 0 and len(built) == 1, (
        f"the project's own build backend produced {len(built)} wheel(s) "
        f"(rc={proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")
    return built[0]


@pytest.fixture(scope="module")
def wheel_members(tmp_path_factory):
    """``ZipFile.namelist()`` of a freshly built wheel, plus its METADATA.

    Every gate above this one reads the config and stops there; this is the
    one that reads the artifact. Built once for the whole module."""
    import zipfile

    root = tmp_path_factory.mktemp("wheelgate")
    wheel = _build_wheel(_staged_tree(root), root / "out")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = archive.read(
            f"uacpy-{uacpy_version()}.dist-info/METADATA").decode("utf-8")
    return names, metadata


def uacpy_version():
    import uacpy
    return uacpy.__version__


def test_a_built_wheel_carries_the_py_typed_marker(wheel_members):
    """``test_the_py_typed_marker_ships`` reads the declaration; this reads
    the artifact, which is what a downstream checker sees.

    The two are further apart than they look: emptying
    ``[tool.setuptools.package-data]`` leaves ``uacpy/py.typed`` in the wheel
    anyway, because a pyproject-configured setuptools defaults
    ``include-package-data`` to true and sweeps the file in regardless.
    Deleting the marker itself is what empties it out of the zip, and only
    this gate sees that."""
    names, _ = wheel_members
    assert "uacpy/py.typed" in names, (
        "the built wheel has no uacpy/py.typed, so a downstream type checker "
        f"ignores every annotation in it; non-.py members: "
        f"{[n for n in names if not n.endswith('.py')]}")


def test_a_built_wheel_carries_every_licence_file(wheel_members):
    """The installed copy holds the arlpy BSD-3-Clause text and its function
    list next to uacpy's own licence: the source headers in
    ``uacpy/core/acoustics/`` point at them, and ``third_party/`` itself is
    not part of the wheel."""
    names, _ = wheel_members
    shipped = sorted(name.split(".dist-info/licenses/", 1)[1]
                     for name in names if ".dist-info/licenses/" in name)
    assert shipped == sorted(_LICENCE_FILES), shipped


def test_a_built_wheel_ships_exactly_the_expected_packages(wheel_members):
    """The "12 packages, not 222" pin, read off the artifact. The discovery
    test calls ``find_packages`` with the parsed settings; this one asks what
    the build actually put in the zip, which is the thing a user installs."""
    names, _ = wheel_members
    # Every directory the wheel puts a module in, not every ``__init__.py``:
    # ``namespaces = true`` sweeps directories that have no ``__init__.py``,
    # so keying on the marker file would miss exactly the regression.
    shipped = sorted({
        name.rsplit("/", 1)[0].replace("/", ".")
        for name in names if name.endswith(".py")})
    assert shipped == _EXPECTED_PACKAGES, (
        f"the built wheel ships {len(shipped)} packages, not the "
        f"{len(_EXPECTED_PACKAGES)} declared: "
        f"unexpected={sorted(set(shipped) - set(_EXPECTED_PACKAGES))} "
        f"missing={sorted(set(_EXPECTED_PACKAGES) - set(shipped))}")


def test_a_built_wheel_carries_nothing_from_a_gitignored_tree(wheel_members):
    """``uacpy/third_party`` is ~150 directories of vendored Fortran,
    ``uacpy/bin`` is machine-specific binaries, and both are gitignored: a
    member from either means discovery swept the checkout rather than the
    package. The licence texts ``license-files`` copies out of
    ``third_party/arlpy`` sit under ``.dist-info/licenses/``, outside the
    importable tree, and ``test_a_built_wheel_carries_every_licence_file``
    pins exactly those."""
    names, _ = wheel_members
    swept = sorted(n for n in names
                   if ".dist-info/" not in n
                   and any(f"/{tree}/" in f"/{n}" for tree in _MUST_NOT_SHIP))
    assert not swept, (
        f"the built wheel carries {len(swept)} member(s) from a gitignored "
        f"tree: {swept[:10]}")


def test_a_built_wheel_is_marked_private_so_it_cannot_be_uploaded(
        wheel_members):
    """No binary can ship in a wheel — they are machine-specific and OASES is
    non-redistributable — so an uploaded artifact would install cleanly and
    then raise ``ExecutableNotFoundError`` from every model, naming an
    ``./install.sh`` it does not contain. PyPI refuses an upload carrying an
    unregistered classifier, which is what this one is for."""
    _, metadata = wheel_members
    assert "Classifier: Private :: Do Not Upload" in metadata, (
        "the built wheel's METADATA has no `Private :: Do Not Upload` "
        "classifier, so `twine upload` of it would succeed")


# ── CI parity: the lint step ────────────────────────────────────────────────

_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _ci_flake8_argv():
    """The flake8 arguments CI runs, read out of the workflow itself.

    Read rather than re-declared for the same reason the discovery test parses
    ``pyproject.toml``: a copied argument list drifts from CI silently, and the
    whole value of the check is that it runs what CI runs. The workflow's step
    is a literal block scalar, so this joins its backslash continuations and
    splits on whitespace.
    """
    if not _WORKFLOW.is_file():
        pytest.skip(f"{_WORKFLOW} is not present (source checkout only)")
    lines = _WORKFLOW.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("- name: Lint"):
            break
    else:
        pytest.fail("ci.yml has no 'Lint' step — update this gate")
    body, indent = [], None
    for line in lines[i + 1:]:
        if not line.strip():
            continue
        current = len(line) - len(line.lstrip())
        if line.strip().startswith(("- name:", "#")) and current <= (indent or 0):
            break
        if line.strip() in ("run: |", "run:|"):
            indent = current
            continue
        if indent is None:
            continue
        if current <= indent:
            break
        body.append(line.strip())
    command = " ".join(body).replace("\\", " ")
    tokens = command.split()
    assert tokens and tokens[0] == "flake8", (
        f"the Lint step no longer starts with flake8: {command!r}")
    return tokens[1:]


def test_the_tree_passes_the_lint_ci_runs():
    """``flake8`` with CI's own select-list reports nothing.

    ``E9`` / ``F63`` / ``F7`` / ``F82`` are syntax and undefined-name errors;
    ``F401`` / ``F811`` are unused and redefined imports. Nothing else in the
    suite runs flake8, so without this gate the GitHub workflow is the only
    enforcement.
    """
    import subprocess
    import sys

    pytest.importorskip("flake8", reason="the lint gate needs flake8")
    argv = _ci_flake8_argv()
    proc = subprocess.run(
        [sys.executable, "-m", "flake8", *argv],
        cwd=str(_REPO_ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 0, (
        "flake8 (CI's select-list) reported problems:\n"
        + (proc.stdout or proc.stderr)
    )


# ── the `filterwarnings` policy declared in pyproject.toml ─────────────
#
# Every test below probes the *live* filter stack. Inside a pytest item that
# stack is exactly the ini's entries (pytest applies them over a
# `simplefilter('always')` base), so `warnings.warn_explicit` — which takes
# the attributed module name as an argument instead of deriving it from the
# calling frame — can ask "what would this filter set do to a warning raised
# *there*?" without having to make the real third-party call.
#
# Consequence: these fail if run against a different ini, and they are meant
# to. They are the only thing standing between a scoped filter and a future
# change quietly widening it back to a blanket ignore.


# The exact text NumPy 2.5 emits from the deprecated `ndarray.shape` setter;
# the pyproject entries match on its leading clause.
_SHAPE_MESSAGE = (
    'Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\n'
    'As an alternative, you can create a new view using np.reshape '
    '(with copy=False if needed).'
)


def _emit(category, module, message='probe'):
    """Raise ``category`` attributed to ``module`` and return what got out.

    Returns the list of recorded warnings — empty when the filter stack
    ignored it. Propagates the warning as an exception when the stack says
    ``error``. A private ``registry`` keeps the once/default bookkeeping out
    of any real module's ``__warningregistry__``.
    """
    with warnings.catch_warnings(record=True) as seen:
        warnings.warn_explicit(message, category, f'{module}.py', 1,
                               module=module, registry={})
    return seen


# ─── netCDF4 `.shape` deprecation: scope of the ignore ──────────────────────


def test_shape_deprecation_from_a_uacpy_test_module_is_ignored():
    # The exemption's whole purpose: uacpy's tests write synthetic .nc caches
    # through netCDF4's Cython writer, which NumPy attributes to the calling
    # test frame.
    assert _emit(DeprecationWarning, 'uacpy.tests.test_data_offline',
                 _SHAPE_MESSAGE) == []


def test_shape_deprecation_from_shipped_uacpy_code_is_an_error():
    # The hole the module scope closes. Shipped uacpy never assigns
    # `ndarray.shape`; if it starts, the deprecation gate must fire rather
    # than the netCDF4 exemption swallowing it.
    with pytest.raises(DeprecationWarning):
        _emit(DeprecationWarning, 'uacpy.core.ssp', _SHAPE_MESSAGE)


def test_shape_deprecation_from_the_numpy_masked_read_path_is_ignored():
    # Second emitter of the same NumPy deprecation: reading a masked netCDF
    # variable reaches `MaskedArray.shape.__set__` in numpy/ma/core.py, which
    # NumPy attributes to numpy's own frame. Not uacpy's to fix, and report
    # noise without its own entry.
    assert _emit(DeprecationWarning, 'numpy.ma.core', _SHAPE_MESSAGE) == []


# ─── VisibleDeprecationWarning: escaping the UserWarning ignore ─────────────


def test_visible_deprecation_warning_subclasses_user_warning():
    # The premise the explicit entry exists for. If NumPy ever reparents the
    # category, `ignore::UserWarning` stops covering it and the entry — plus
    # the comment explaining it — needs rewriting.
    assert issubclass(np.exceptions.VisibleDeprecationWarning, UserWarning)


def test_visible_deprecation_from_uacpy_is_an_error():
    # Later ini entries outrank earlier ones, so the explicit error entry
    # beats `ignore::UserWarning` for uacpy-attributed frames.
    with pytest.raises(np.exceptions.VisibleDeprecationWarning):
        _emit(np.exceptions.VisibleDeprecationWarning, 'uacpy.data.woa')


def test_visible_deprecation_from_a_dependency_stays_non_fatal():
    # Same scoping as the rest of the deprecation gate: a third-party
    # library's own visible deprecation is not uacpy's to fail CI over.
    assert _emit(np.exceptions.VisibleDeprecationWarning, 'scipy.signal') == []


# ── the py.typed promise, held where it is already kept ─────────────────────

#: Subpackages held at zero type-checker errors — the ratchet: bring a
#: subpackage to zero, add it here, and it can never regress. The heavy
#: numeric packages (models, core, io, acoustic_signal, data) are
#: deliberately ungated: a frozen count over them is a number nobody reads
#: and a rubber stamp on every bump, and their errors are mostly
#: numpy-union inference friction rather than wrong annotations. What the
#: contract actually promises is measured by the gates on the public
#: surface — the lazy-import static mirror (test_lazy_imports.py) and the
#: carrier field annotations (test_source_receiver.py) — not by a total.
_TYPE_CLEAN_SUBPACKAGES = (
    "uacpy/noise",
    "uacpy/parallel.py",
    "uacpy/sonar",
    "uacpy/comms",
    "uacpy/visualization",
)


@pytest.mark.parametrize("subpackage", _TYPE_CLEAN_SUBPACKAGES)
def test_a_type_clean_subpackage_stays_at_zero_checker_errors(subpackage,
                                                              tmp_path):
    """``py.typed`` tells a downstream checker to believe these annotations,
    and nothing in the suite or in ``ci.yml`` ran one — so the promise had
    never been measured from inside the project.

    ``--follow-imports=silent`` keeps the scope to this subpackage: its
    imports are analysed for types but their own errors are not reported,
    which is what makes a per-subpackage zero meaningful while the rest of
    the tree is ungated.
    """
    import sys

    pytest.importorskip(
        "mypy", reason="the type-contract gate needs mypy (the `dev` extra)")
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", "--no-incremental",
         "--cache-dir", str(tmp_path / "mypy-cache"),
         "--follow-imports=silent", subpackage],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=600)
    reported = [line for line in proc.stdout.splitlines()
                if line.startswith(f"{subpackage}/") and ": error:" in line]
    assert not reported, (
        f"{subpackage} no longer type-checks clean:\n" + "\n".join(reported))
    assert proc.returncode == 0, (
        f"mypy exited {proc.returncode} without naming a {subpackage} error:\n"
        f"{proc.stdout}\n{proc.stderr}")


# ── readers whose declared return type is a TypedDict ───────────────────────

#: Directories under ``uacpy/`` that are not shipped code.
_UNSHIPPED_DIRS = {'tests', 'examples', 'third_party', 'bin', '__pycache__'}

#: The lowest number of ``TypedDict``-annotated returns the sweep below has to
#: find. One parser carries one (``parse_oast_tl``); a sweep that found none
#: would report no mismatches and pass.
_MIN_TYPED_DICT_RETURNS = 1


def _typed_dict_returns():
    """``[(site, declared keys, returned keys)]`` for every ``return {...}``
    literal in a shipped function whose return annotation names a
    ``TypedDict`` defined in the same module."""
    package = _REPO_ROOT / "uacpy"
    found = []
    for path in package_python_files(package):
        if set(path.relative_to(package).parts) & _UNSHIPPED_DIRS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        declared = {
            node.name: [statement.target.id for statement in node.body
                        if isinstance(statement, ast.AnnAssign)]
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
            and any(getattr(base, 'id', '') == 'TypedDict'
                    or getattr(base, 'attr', '') == 'TypedDict'
                    for base in node.bases)}
        if not declared:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and isinstance(node.returns, ast.Name)
                    and node.returns.id in declared):
                continue
            for statement in ast.walk(node):
                if not (isinstance(statement, ast.Return)
                        and isinstance(statement.value, ast.Dict)):
                    continue
                keys = [key.value for key in statement.value.keys
                        if isinstance(key, ast.Constant)]
                found.append((
                    f"{path.relative_to(_REPO_ROOT)}:{statement.lineno} "
                    f"({node.name} -> {node.returns.id})",
                    declared[node.returns.id], keys))
    return found


_TYPED_DICT_RETURNS = _typed_dict_returns()


def test_the_typed_dict_return_sweep_finds_the_readers_it_checks():
    """The sweep itself, so an empty result cannot pass as agreement."""
    assert len(_TYPED_DICT_RETURNS) >= _MIN_TYPED_DICT_RETURNS, (
        f"the sweep found {len(_TYPED_DICT_RETURNS)} TypedDict-annotated "
        f"return literals, under the {_MIN_TYPED_DICT_RETURNS} this gate "
        f"requires: it is no longer reading the readers it checks")


def test_every_typed_dict_reader_returns_exactly_the_keys_it_declares():
    """``read_reflection_coefficient`` was declared ``Dict[str, np.ndarray]``
    and returns an ``int`` under ``"n_pts"``, so
    ``read_reflection_coefficient(f)["n_pts"] + 1`` is arithmetic on something
    the annotation calls an array. ``read_oast_tl`` was declared a 4-tuple and
    returns a dict, which its caller in ``uacpy/models/oases/oast.py``
    subscripts with ``'depths'`` and ``'metadata'``.

    A ``TypedDict`` states the keys and their value types, and this holds the
    declaration to the literal on both sides: a key added to the return and
    not to the class is invisible to a caller, and a key declared and not
    returned is a ``KeyError`` a checker says cannot happen.
    """
    mismatched = [
        f"{site}: declares {sorted(declared)}, returns {sorted(returned)}"
        for site, declared, returned in _TYPED_DICT_RETURNS
        if set(declared) != set(returned)]
    assert not mismatched, (
        "TypedDict return type(s) disagreeing with the dict the function "
        "builds:\n" + "\n".join(mismatched))


# ── parameters declared non-optional and defaulted to None ──────────────────

#: The lowest number of annotated parameters the sweep below has to reach for
#: its clean result to mean anything. A sweep that stopped reading after two
#: files would report zero offenders and pass.
_MIN_ANNOTATED_PARAMETERS_SWEPT = 2400


def _annotation_admits_none(node):
    """Whether an annotation AST node accepts ``None``.

    ``Optional[X]``, ``Union[X, None]``, ``X | None``, ``Any`` and ``object``
    all do. A string annotation (a forward reference) is parsed and asked the
    same question; one that will not parse is treated as accepting, because
    the gate is not a type checker and must not guess."""
    if node is None:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode='eval').body
        except SyntaxError:
            return True
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    name = (node.attr if isinstance(node, ast.Attribute)
            else node.id if isinstance(node, ast.Name) else '')
    if name in ('Any', 'object'):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (_annotation_admits_none(node.left)
                or _annotation_admits_none(node.right))
    if isinstance(node, ast.Subscript):
        base = node.value
        generic = (base.attr if isinstance(base, ast.Attribute)
                   else getattr(base, 'id', ''))
        if generic == 'Optional':
            return True
        if generic == 'Union':
            arguments = (node.slice.elts if isinstance(node.slice, ast.Tuple)
                         else [node.slice])
            return any(_annotation_admits_none(a) for a in arguments)
    return False


def _parameters_defaulted_to_none():
    """``(offenders, annotated parameters swept, files swept)`` over the
    shipped tree: every parameter that is annotated, defaults to ``None``,
    and whose annotation does not admit ``None``."""
    package = _REPO_ROOT / "uacpy"
    offenders, annotated, files = [], 0, 0
    for path in package_python_files(package):
        if set(path.relative_to(package).parts) & _UNSHIPPED_DIRS:
            continue
        files += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            positional = node.args.posonlyargs + node.args.args
            padding = [None] * (len(positional) - len(node.args.defaults))
            pairs = list(zip(positional, padding + list(node.args.defaults)))
            pairs += list(zip(node.args.kwonlyargs, node.args.kw_defaults))
            for argument, default in pairs:
                if argument.annotation is None:
                    continue
                annotated += 1
                if (isinstance(default, ast.Constant) and default.value is None
                        and not _annotation_admits_none(argument.annotation)):
                    offenders.append(
                        f"{path.relative_to(_REPO_ROOT)}:{argument.lineno}: "
                        f"{node.name}({argument.arg}: "
                        f"{ast.unparse(argument.annotation)} = None)")
    return offenders, annotated, files


_NONE_DEFAULTS, _ANNOTATED_PARAMETERS, _SWEPT_FILES = (
    _parameters_defaulted_to_none())


def test_the_none_default_sweep_reads_the_whole_shipped_package():
    """The sweep itself, so a clean result cannot come from reading nothing.

    ``_EXPECTED_PACKAGES`` fixes what ships; this fixes that the sweep saw it.
    """
    assert _SWEPT_FILES >= len(_EXPECTED_PACKAGES), _SWEPT_FILES
    assert _ANNOTATED_PARAMETERS >= _MIN_ANNOTATED_PARAMETERS_SWEPT, (
        f"the sweep reached only {_ANNOTATED_PARAMETERS} annotated parameters "
        f"across {_SWEPT_FILES} files, under the "
        f"{_MIN_ANNOTATED_PARAMETERS_SWEPT} this gate requires: it is reading "
        f"less than the package it claims to")


def test_no_parameter_defaults_to_none_under_an_annotation_that_refuses_it():
    """``def __init__(self, message: str, remediation: str = None)`` declares
    that ``remediation`` is a ``str`` and then hands it ``None`` — the
    declaration is wrong at the definition, before any caller is involved.

    It matters most where it sat: six of these were on the public exception
    hierarchy, whose ``remediation``/``stdout``/``stderr`` are ``None`` in the
    common case. Every caller passing the documented ``None`` was then
    reported as passing the wrong type, so the class showed up as a pile of
    call-site errors rather than as one wrong signature.
    """
    assert not _NONE_DEFAULTS, (
        f"{len(_NONE_DEFAULTS)} parameter(s) default to None under an "
        f"annotation that does not admit it:\n" + "\n".join(_NONE_DEFAULTS))


class _CollectedItem:
    """Stand-in for a collected pytest item: a bag of marker names exposing
    the two methods ``pytest_collection_modifyitems`` calls."""

    def __init__(self, *marker_names):
        self.marker_names = set(marker_names)

    def get_closest_marker(self, name):
        return name if name in self.marker_names else None

    def add_marker(self, marker):
        self.marker_names.add(marker.name)


def _registered_marker_names():
    cfg = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())
    markers = cfg["tool"]["pytest"]["ini_options"]["markers"]
    return {entry.split(":", 1)[0].strip() for entry in markers}


class TestConventionMarkerIsRegistered:
    """``convention`` is a registered marker, so ``-m convention`` /
    ``-m "not convention"`` select without ``--strict-markers`` warnings."""

    def test_convention_is_a_registered_marker(self):
        assert "convention" in _registered_marker_names()

    def test_the_prior_markers_are_registered_beside_it(self):
        assert {"slow", "requires_binary", "requires_oases",
                "requires_network", "benchmark"} <= _registered_marker_names()

    def test_style_is_a_registered_marker(self):
        assert "style" in _registered_marker_names()


class TestRequiresOasesImpliesRequiresBinary:
    """The conftest collection hook attaches ``requires_binary`` to every
    ``requires_oases`` item — the wiring that makes
    ``-m "not requires_binary and not slow and not requires_network"`` exclude OASES tests."""

    def test_an_oases_item_gains_the_binary_marker(self):
        item = _CollectedItem("requires_oases")
        conftest.pytest_collection_modifyitems([item])
        assert "requires_binary" in item.marker_names

    def test_an_unmarked_item_gains_no_markers(self):
        item = _CollectedItem()
        conftest.pytest_collection_modifyitems([item])
        assert item.marker_names == set()


@pytest.mark.style
class TestTheComposedDevTierIsDocumented:
    """README.md and docs/DEV.md both name the composed pure-Python tier
    command, and DEV.md names the gate reporting flags that keep skips
    identifiable."""

    def test_the_readme_names_the_composed_tier_command(self):
        text = (_REPO_ROOT / "README.md").read_text()
        assert '-m "not requires_binary and not slow and not requires_network"' in text

    def test_dev_md_names_the_composed_tier_command(self):
        text = (_REPO_ROOT / "docs" / "DEV.md").read_text()
        assert '-m "not requires_binary and not slow and not requires_network"' in text

    def test_dev_md_names_the_gate_reporting_flags(self):
        text = (_REPO_ROOT / "docs" / "DEV.md").read_text()
        assert "-rs --durations=50" in text


@pytest.mark.style
class TestDevMdStatesTheMatchAnchoringRule:
    """docs/DEV.md states the ``match=`` convention: patterns cover the
    load-bearing fragment of a message, not the full sentence."""

    def test_the_rule_names_the_load_bearing_fragment(self):
        text = (_REPO_ROOT / "docs" / "DEV.md").read_text()
        assert "load-bearing fragment" in text
