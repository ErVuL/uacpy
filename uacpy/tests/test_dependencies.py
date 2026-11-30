"""The dependencies ``pyproject.toml`` declares: the Python versions CI
names and runs, the recorded version floors and their wheels on every
advertised Python, and the optional extras imported only where they are used.
"""
import ast
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from uacpy.tests._doc_gate import package_python_files, _REPO_ROOT

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention


def test_ci_header_names_only_python_versions_the_project_supports():
    """The workflow header lists the configurations it does NOT cover but that
    are advertised as supported, and names only Pythons ``pyproject``'s
    ``requires-python`` supports."""
    workflow = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():
        pytest.skip(f"{workflow} is not present (source checkout only)")
    header = []
    for line in workflow.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        header.append(line)
    named = set(re.findall(r"\b3\.\d+\b", "\n".join(header)))
    with (_REPO_ROOT / "pyproject.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    supported = {c.rsplit(" :: ", 1)[1]
                 for c in cfg["project"]["classifiers"]
                 if c.startswith("Programming Language :: Python :: 3.")}
    assert named <= supported, (
        f"ci.yml names Python {sorted(named - supported)}, which pyproject "
        f"does not advertise (classifiers: {sorted(supported)})")


def test_ci_runs_every_python_version_the_classifiers_advertise():
    """A classifier is a claim that the package works on that Python, and the
    workflow is what checks the claim: one matrix job per advertised version,
    none cancelled because another failed."""
    workflow = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():
        pytest.skip(f"{workflow} is not present (source checkout only)")
    text = workflow.read_text(encoding="utf-8")
    matrix = re.search(r"^ +python-version: *\[([^\]\n]*)\] *$", text, re.M)
    assert matrix, "ci.yml declares no python-version matrix"
    entries = [entry.strip() for entry in matrix.group(1).split(",")]
    # Quoted, or YAML reads 3.10 as the float 3.1.
    unquoted = [entry for entry in entries
                if not re.fullmatch(r'"3\.\d+"', entry)]
    assert not unquoted, f"matrix entries that are not quoted: {unquoted}"
    advertised = {c.rsplit(" :: ", 1)[1]
                  for c in _pyproject()["project"]["classifiers"]
                  if c.startswith("Programming Language :: Python :: 3.")}
    assert {entry.strip('"') for entry in entries} == advertised
    assert "python-version: ${{ matrix.python-version }}" in text, (
        "setup-python does not install the matrix's version")
    assert re.search(r"^ +fail-fast: *false *$", text, re.M), (
        "a failure on one Python cancels the job of the other")


_PYPROJECT = _REPO_ROOT / "pyproject.toml"


def _pyproject():
    return tomllib.loads(_PYPROJECT.read_text(encoding='utf-8'))


def _floor(specs, name):
    """The ``>=`` floor declared for ``name`` as a version tuple."""
    for spec in specs:
        match = re.match(rf"{re.escape(name)}>=([0-9.]+)", spec)
        if match:
            return tuple(int(p) for p in match.group(1).split('.'))
    pytest.fail(f"{name} is not pinned in {specs}")


def test_the_xdist_floor_covers_the_scheduler_addopts_asks_for():
    """``--dist=worksteal`` is the scheduler pytest-xdist added in 3.2.0; a
    resolver landing on 3.0/3.1 fails on every single invocation."""
    config = _pyproject()
    addopts = config['tool']['pytest']['ini_options']['addopts']
    if '--dist=worksteal' not in addopts:
        pytest.skip("addopts no longer selects the worksteal scheduler")
    floor = _floor(config['project']['optional-dependencies']['test'],
                   'pytest-xdist')
    assert floor >= (3, 2)


def test_the_pytest_floor_can_run_on_the_supported_pythons():
    """pytest gained Python 3.12 support in 7.3.2, and requires-python is
    >= 3.12: a 6.x floor declares an environment that cannot run the suite."""
    config = _pyproject()
    assert config['project']['requires-python'] == '>=3.12'
    assert _floor(config['project']['optional-dependencies']['test'],
                  'pytest') >= (7, 4)


# Each family's first release whose wheels cover every interpreter in
# ``classifiers``, a band below it that does not, and why. Facts about
# published artifacts, so the table does not drift;
# ``test_the_recorded_wheel_floors_are_the_first_that_cover_every_python``
# re-derives both directions from PyPI when a run asks for the network.
_FIRST_WHEEL_ON_EVERY_ADVERTISED_PYTHON = {
    'pyproj': ((3, 7, 0), '>=3.6.1,<3.7',
               "pyproj publishes no cp312 wheel before 3.6.1 and no cp313 "
               "wheel before 3.7.0"),
    'pillow': ((10, 4), '>=10.1,<10.2',
               "pillow 9.5's only cp312 wheels are win32 and win_amd64 "
               "(10.0 is the first with a Linux cp312 wheel), and no release "
               "before 10.4 publishes a cp313 wheel"),
}


def test_every_recorded_floor_has_a_wheel_on_every_advertised_python():
    """A floor is a claim about a configuration someone can build. Two of them
    named releases that cannot be installed from wheels on *either*
    interpreter in ``classifiers``: pinning to the declared minimum to
    reproduce a result, or running a lower-bound CI job, falls back to a
    source build of a compiled geodesy/imaging library or fails outright.

    The bands still resolve — a resolver walks upward to a current release —
    so nothing about ``pip install uacpy`` reports this. Only the floor is
    wrong, and only a gate that reads it says so."""
    core = _pyproject()['project']['dependencies']
    for name, (first, _below, why) in (
            _FIRST_WHEEL_ON_EVERY_ADVERTISED_PYTHON.items()):
        declared = _floor(core, name)
        # Pad the declared floor to the reference's length rather than
        # truncating the reference to the declared one: ``pillow>=10`` is
        # ``(10,)``, and a truncated ``(10,)`` reference would admit it —
        # while pillow 10.0 through 10.3 publish no cp313 wheel at all.
        padded = declared + (0,) * (len(first) - len(declared))
        assert padded >= first, (
            f"{name} floor is {'.'.join(map(str, declared))}, below "
            f"{'.'.join(map(str, first))}: {why}")


def _advertised_pythons():
    """Every ``Programming Language :: Python :: 3.x`` in ``classifiers``, as
    version tuples, lowest first."""
    return sorted(
        tuple(int(part) for part in c.rsplit(" :: ", 1)[1].split("."))
        for c in _pyproject()['project']['classifiers']
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c))


def _resolves_from_wheels(band, python, tmp_path):
    """Whether pip can resolve ``band`` for ``python`` on manylinux, wheels
    only. pip owns the PEP 425 tag matching, abi3 and the glibc rules, so it
    is asked rather than reimplemented."""
    import shutil
    import sys

    target = tmp_path / f"{band}-{python}".replace("/", "_")
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps",
         "--only-binary=:all:", "--implementation", "cp",
         "--python-version", ".".join(map(str, python)),
         "--platform", "manylinux_2_17_x86_64", "-d", str(target), band],
        capture_output=True, text=True, timeout=600)
    shutil.rmtree(target, ignore_errors=True)
    return proc.returncode == 0


def _floor_band(spec, name):
    """``name>=floor,<next-minor`` — the floor's own minor series, which is
    what "pin to the declared minimum" resolves to."""
    floor = _floor([spec], name)
    return (f"{name}>={'.'.join(map(str, floor))},"
            f"<{floor[0]}.{floor[1] + 1}")


@pytest.mark.requires_network
@pytest.mark.slow
def test_every_declared_floor_resolves_from_wheels_on_the_lowest_python(
        tmp_path):
    """Every declared floor's own minor series must resolve from wheels on the
    lowest interpreter in ``classifiers``. A family that fails here declares a
    minimum environment nobody can build on the primary supported platform —
    which ``pip install uacpy`` never reports, because a resolver walks upward
    to a current release."""
    lowest = _advertised_pythons()[0]
    unbuildable = [
        band for band in (
            _floor_band(spec, re.split(r"[<>=!~\[]", spec, maxsplit=1)[0])
            for spec in _pyproject()['project']['dependencies'])
        if not _resolves_from_wheels(band, lowest, tmp_path)]
    assert not unbuildable, (
        f"declared floor band(s) with no wheel for Python "
        f"{'.'.join(map(str, lowest))} on manylinux: " + "; ".join(unbuildable))


@pytest.mark.requires_network
@pytest.mark.slow
def test_the_recorded_wheel_floors_are_the_first_that_cover_every_python(
        tmp_path):
    """The measurement behind ``_FIRST_WHEEL_ON_EVERY_ADVERTISED_PYTHON``,
    run against PyPI, in both directions.

    Upward: the recorded release resolves on **every** interpreter in
    ``classifiers``, not just the lowest — the table's claim is about all of
    them, and a gate that only asked about the lowest could not re-derive the
    half that made 3.7.0 and 10.4 the answer rather than 3.6.1 and 10.1.

    Downward: the recorded band below it fails on at least one of them, so a
    floor cannot be raised past what the evidence supports and still pass."""
    pythons = _advertised_pythons()
    assert len(pythons) >= 2, pythons
    problems = []
    for name, (first, below, why) in (
            _FIRST_WHEEL_ON_EVERY_ADVERTISED_PYTHON.items()):
        band = (f"{name}>={'.'.join(map(str, first))},"
                f"<{first[0]}.{first[1] + 1}")
        missing = [p for p in pythons
                   if not _resolves_from_wheels(band, p, tmp_path)]
        if missing:
            problems.append(
                f"{band} has no wheel for Python "
                f"{', '.join('.'.join(map(str, p)) for p in missing)} — "
                f"the recorded floor is too low")
        covered = [p for p in pythons
                   if _resolves_from_wheels(f"{name}{below}", p, tmp_path)]
        if len(covered) == len(pythons):
            problems.append(
                f"{name}{below} resolves on every advertised Python, so the "
                f"recorded floor {'.'.join(map(str, first))} is higher than "
                f"the evidence for it: {why}")
    assert not problems, "\n".join(problems)


def test_copernicusmarine_is_an_extra_not_a_core_dependency():
    """It is credential-gated, imported at the point of use, and drags
    xarray/dask/zarr/boto3 in behind it — so it is not paid for by an install
    that will never call a Copernicus fetcher."""
    config = _pyproject()
    core = config['project']['dependencies']
    assert not any(spec.startswith('copernicusmarine') for spec in core)
    extras = config['project']['optional-dependencies']
    assert any(spec.startswith('copernicusmarine')
               for spec in extras['copernicus'])


#: The labelled-data packages the ``xarray`` extra installs (xarray requires
#: pandas): a module that imports one at module level makes ``import uacpy``
#: need the extra.
_XARRAY_EXTRA_PACKAGES = ('pandas', 'xarray')


def _module_level_imports(tree, packages):
    """Line numbers of the imports of ``packages`` that run when the
    module is imported: every import outside a function or lambda body
    (a class body runs at import)."""
    lines = []
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or '']
        else:
            names = []
        if any(name.split('.')[0] in packages for name in names):
            lines.append(node.lineno)
        stack.extend(ast.iter_child_nodes(node))
    return sorted(lines)


def test_the_xarray_extra_packages_are_imported_at_the_point_of_use():
    """pandas and xarray arrive only through the ``xarray`` extra, so no
    shipped module imports either at module level: a DataFrame or
    labelled-array export imports it inside the call and refuses naming
    the extra, and ``import uacpy`` never needs it."""
    import uacpy
    package = Path(uacpy.__file__).resolve().parent
    config = _pyproject()
    assert not any(spec.startswith(_XARRAY_EXTRA_PACKAGES)
                   for spec in config['project']['dependencies'])
    assert any(spec.startswith('xarray')
               for spec in config['project']['optional-dependencies']
               ['xarray'])
    offenders = []
    for path in package_python_files(package):
        relative = path.relative_to(package).as_posix()
        if relative.split('/')[0] in ('third_party', 'tests'):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        offenders += [f'{relative}:{line}' for line in
                      _module_level_imports(tree, _XARRAY_EXTRA_PACKAGES)]
    assert not offenders, (
        f"module-level import of an xarray-extra package: {offenders}. "
        f"Import it inside the function that needs it.")


def test_the_point_of_use_sweep_separates_module_level_from_function_body():
    """Both sides: a module-level, class-body or guarded import is
    reported, one inside a function or lambda is not, and another package
    is not."""
    tree = ast.parse(
        'import pandas as pd\n'
        'try:\n'
        '    from xarray import DataArray\n'
        'except ImportError:\n'
        '    pass\n'
        'class A:\n'
        '    import pandas.api\n'
        'def f():\n'
        '    import pandas\n'
        'g = lambda: __import__("xarray")\n'
        'import numpy\n'
        'import pandasish\n')
    assert _module_level_imports(tree, _XARRAY_EXTRA_PACKAGES) == [1, 3, 7]
