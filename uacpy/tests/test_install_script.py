"""``install.sh``: its syntax, the bellhopcuda pin, the ``.git`` link fix-up,
the interpreter every ``uacpy.data`` probe runs, the build record, the
``--data`` selection, the download helper, the argument loop, the prompts on
a stdin with nothing to read, and what a build that failed installs and
reports — each function or step run on its own through ``bash``. Then the
GitHub workflow that runs the script: the concurrency group and the OASES
cache its matrix jobs share (the matrix itself is pinned in
``test_dependencies.py``).
"""
import datetime
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from uacpy.tests._doc_gate import _REPO_ROOT

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention


_INSTALL_SH = _REPO_ROOT / "install.sh"


def _source_function(name, extra=""):
    """Bash source text for one ``install.sh`` function plus the colour stubs
    every one of them writes through."""
    body = _INSTALL_SH.read_text()
    match = re.search(rf"^{name}\(\) \{{.*?^\}}", body, re.S | re.M)
    assert match, f"{name}() not found in install.sh"
    return (
        "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
        f"{extra}\n{match.group(0)}\n"
    )


def _run_bash(script):
    return subprocess.run(["bash", "-c", script], capture_output=True,
                          text=True, timeout=120)


def test_install_sh_is_syntactically_valid():
    result = subprocess.run(["bash", "-n", str(_INSTALL_SH)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


# --- the bellhopcuda pin: install.sh's SHA and the gitlink are one value ----

_BHC_SUBMODULE = "uacpy/third_party/bellhopcuda"


def _install_sh_bellhopcuda_sha():
    """The full commit SHA ``install.sh`` pins the bellhopcuda submodule to."""
    match = re.search(r'^BELLHOPCUDA_COMMIT_SHA="([0-9a-f]{40})"$',
                      _INSTALL_SH.read_text(), re.M)
    assert match, "install.sh carries no 40-hex BELLHOPCUDA_COMMIT_SHA"
    return match.group(1)


def _gitlink_sha(path):
    """The commit the superproject's HEAD records for submodule ``path``, or
    a skip when this tree cannot answer (no git, not a checkout)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "ls-tree", "HEAD", path],
            capture_output=True, text=True, timeout=60)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"git unavailable: {exc}")
    if proc.returncode != 0:
        pytest.skip(f"not a git checkout: {proc.stderr.strip()}")
    match = re.match(r"160000 commit ([0-9a-f]{40})\t", proc.stdout)
    if not match:
        pytest.skip(f"HEAD records no gitlink for {path}: {proc.stdout!r}")
    return match.group(1)


def test_the_submodule_gitlink_records_the_sha_install_sh_pins():
    """``install.sh`` checks the submodule out at ``BELLHOPCUDA_COMMIT_SHA``
    while a plain ``git submodule update`` checks out the gitlink HEAD
    records. Two values mean two different bellhopcuda sources depending on
    which command ran last, so the two must be the same commit. The SHA in
    ``install.sh`` is the pin; the gitlink follows it."""
    pinned = _install_sh_bellhopcuda_sha()
    recorded = _gitlink_sha(_BHC_SUBMODULE)
    assert recorded == pinned, (
        f"install.sh pins bellhopcuda to {pinned} but HEAD's gitlink records "
        f"{recorded}. Move the gitlink to the pin:\n"
        f"  git -C {_BHC_SUBMODULE} fetch origin && "
        f"git -C {_BHC_SUBMODULE} checkout {pinned} && "
        f"git add {_BHC_SUBMODULE}")


# --- the .git symlink fix-up survives a copied or moved checkout ----------

def _fake_superproject(root):
    """A superproject layout with the submodule's ``.git`` as git writes it:
    a ``gitdir:`` pointer file naming ``.git/modules/<path>`` relatively."""
    gitdir = root / ".git" / "modules" / _BHC_SUBMODULE
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n")
    bhc = root / _BHC_SUBMODULE
    bhc.mkdir(parents=True)
    (bhc / ".git").write_text(
        "gitdir: ../../../.git/modules/uacpy/third_party/bellhopcuda\n")
    return bhc


def _run_fixup(root):
    script = (
        "set -euo pipefail\n"
        f'SCRIPT_DIR="{root}"\nBHC_DIR="$SCRIPT_DIR/{_BHC_SUBMODULE}"\n'
        + _source_function("fixup_bhc_dotgit")
        + '\nfixup_bhc_dotgit\nreadlink "$BHC_DIR/.git"\n'
    )
    proc = _run_bash(script)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_the_dotgit_link_is_relative_and_resolves_after_the_checkout_moves(
        tmp_path):
    root = tmp_path / "super"
    bhc = _fake_superproject(root)
    target = _run_fixup(root)
    assert not target.startswith("/"), target
    assert (bhc / ".git" / "HEAD").is_file()
    moved = tmp_path / "moved"
    root.rename(moved)
    assert (moved / _BHC_SUBMODULE / ".git" / "HEAD").is_file(), (
        "the link dangles after the checkout moved")


def test_a_resolving_relative_dotgit_link_is_left_untouched(tmp_path):
    root = tmp_path / "super"
    bhc = _fake_superproject(root)
    first = _run_fixup(root)
    inode = (bhc / ".git").lstat().st_ino
    second = _run_fixup(root)
    assert second == first
    assert (bhc / ".git").lstat().st_ino == inode, "the link was rebuilt"


def test_an_absolute_dotgit_link_is_rebuilt_relative(tmp_path):
    root = tmp_path / "super"
    bhc = _fake_superproject(root)
    gitdir = root / ".git" / "modules" / _BHC_SUBMODULE
    (bhc / ".git").unlink()
    (bhc / ".git").symlink_to(gitdir)
    target = _run_fixup(root)
    assert not target.startswith("/"), target
    assert (bhc / ".git" / "HEAD").is_file()


def test_a_dangling_dotgit_link_is_repaired_from_the_modules_directory(
        tmp_path):
    root = tmp_path / "super"
    bhc = _fake_superproject(root)
    (bhc / ".git").unlink()
    (bhc / ".git").symlink_to("/nonexistent/uacpy/.git/modules/bellhopcuda")
    target = _run_fixup(root)
    assert not target.startswith("/"), target
    assert (bhc / ".git" / "HEAD").is_file()


# --- one interpreter for every uacpy.data probe ---------------------------

def _resolved_python(root, env_line):
    script = (
        "set -euo pipefail\n"
        f'SCRIPT_DIR="{root}"\n{env_line}\n'
        'UACPY_PYTHON="${UACPY_PYTHON:-}"\n'
        + _source_function("resolve_uacpy_python")
        + '\nresolve_uacpy_python\necho "$UACPY_PYTHON"\n'
    )
    proc = _run_bash(script)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_an_explicit_uacpy_python_wins_over_the_repo_venv(tmp_path):
    venv_py = tmp_path / "uacpy_venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n")
    venv_py.chmod(0o755)
    assert _resolved_python(tmp_path, 'UACPY_PYTHON="/opt/py/bin/python"') \
        == "/opt/py/bin/python"


def test_the_repo_venv_wins_over_the_active_virtualenv(tmp_path):
    venv_py = tmp_path / "uacpy_venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n")
    venv_py.chmod(0o755)
    other = tmp_path / "other" / "bin" / "python"
    other.parent.mkdir(parents=True)
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)
    assert _resolved_python(tmp_path, f'VIRTUAL_ENV="{tmp_path / "other"}"') \
        == str(venv_py)


def test_the_active_virtualenv_is_used_when_the_repo_has_no_venv(tmp_path):
    other = tmp_path / "other" / "bin" / "python"
    other.parent.mkdir(parents=True)
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)
    assert _resolved_python(tmp_path, f'VIRTUAL_ENV="{tmp_path / "other"}"') \
        == str(other)


def test_a_non_executable_repo_venv_python_is_skipped(tmp_path):
    venv_py = tmp_path / "uacpy_venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n")
    venv_py.chmod(0o644)
    assert _resolved_python(tmp_path, 'unset VIRTUAL_ENV') == "python3"


def test_path_python3_is_the_last_resort(tmp_path):
    assert _resolved_python(tmp_path, 'unset VIRTUAL_ENV') == "python3"


def test_every_uacpy_data_probe_runs_the_resolved_interpreter():
    """A bare ``python3 -c`` beside ``"$UACPY_PYTHON" -c`` would probe one
    interpreter and download with another."""
    body = _INSTALL_SH.read_text()
    bare = [line for line in body.splitlines()
            if re.search(r'(?<![\w"/$.-])python3 -c', line)]
    assert not bare, bare
    assert body.count('"$UACPY_PYTHON" -c "') >= 16
    assert 'echo -e "python: ${GREEN}${UACPY_PYTHON}${NC}"' in body
    assert 'not importable here' not in body


#: Printed by the harness below after install.sh's own call line. The script
#: reaches its summary block and ``exit 0`` from there, so a run that does not
#: print it is a run the build record aborted.
_SUMMARY_REACHED = "SUMMARY-REACHED"


def _build_record_harness(tmp_path, bin_root, extra=""):
    """install.sh's build-record writer, its helpers, and **its own call
    line**, under the script's own ``set -euo pipefail``. ``extra`` is shell
    text setting more of the run's state.

    The call line is extracted rather than retyped: dropping the guard on it
    is one of the two ways this comes back, and a harness that spelled the
    call itself could not see that."""
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "oalib_build.log").write_text("make output\n", encoding="utf-8")
    setup = (
        f'SCRIPT_DIR="{tmp_path}"\n'
        f'BIN_ROOT="{bin_root}"\n'
        f'BUILD_LOG_DIR="{logs}"\n'
        'BUILD_RECORD_WRITTEN=""; BUILD_LOGS_COPIED=""\n'
        'OVERALL=ok\n'
        'STATUS_OALIB=ok; STATUS_BELLHOPCUDA=ok; STATUS_MPIRAMS=ok\n'
        'STATUS_RAMSURF=ok; STATUS_RAMGEO=ok; STATUS_OASES=skipped\n'
        'STATUS_MULTIMODAL_PE=ok\nSTATUS_STAR=ok\n'
        'STATUS_DATA=skipped\n'
        + "".join(f'BIN_DIR_{name}="{bin_root}/{sub}"\n' for name, sub in (
            ("OALIB", "oalib"), ("BELLHOP", "bellhopcuda"),
            ("OASES", "oases"), ("MPIRAMS", "mpirams"),
            ("RAMSURF", "ramsurf"), ("RAMGEO", "ramgeo"),
            ("MULTIMODAL_PE", "multimodal_pe"), ("STAR", "star")))
        + _list("OALIB_REQUIRED_BASENAMES") + _list("POSSIBLE_OASES_BINS")
        + extra
    )
    return (
        "set -euo pipefail\n"
        + _helpers_block() + "\n"
        + _source_function("ensure_dir", extra=setup)
        + _extract(r"^tool_version\(\) \{.*?^\}") + "\n"
        + _extract(r"^write_build_record\(\) \{.*?^\}") + "\n"
        + _extract(r"^write_build_record(?!\()[^\n]*$") + "\n"
        + f'echo "{_SUMMARY_REACHED}"\n'
    )


def test_the_build_record_lands_next_to_the_binaries(tmp_path):
    """``uacpy/bin/`` is gitignored and machine-specific, and the per-run build
    logs live under a ``mktemp`` dir — deliberately, since a fixed ``/tmp``
    name collides between users on a shared machine and can be pre-created as
    a symlink (install.sh's own note) — which ``$TMPDIR`` clears on reboot.

    So the question a numerical result that will not reproduce on another
    machine asks first — which compiler, which flags, which commit built these
    binaries — needs an answer written where the binaries are. This drives the
    writer over a temporary ``BIN_ROOT`` and reads what it left.
    """
    bin_root = tmp_path / "bin"
    _earlier_install(bin_root / "oalib", ["kraken.exe"],
                     record="-O1 -ffast-math -funroll-loops  [GNU Fortran]")
    result = _run_bash(_build_record_harness(tmp_path, bin_root))
    assert result.returncode == 0, result.stderr

    record = bin_root / "BUILD_INFO.txt"
    assert record.is_file(), (
        f"install.sh wrote no BUILD_INFO.txt under BIN_ROOT; "
        f"{sorted(p.name for p in tmp_path.rglob('*'))}")
    text = record.read_text(encoding="utf-8")
    for expected in ("gfortran", "OALIB FFLAGS   : -O1 -ffast-math",
                     "outcome        : ok", "submodules:",
                     "MODIFICATIONS.md"):
        assert expected in text, (
            f"BUILD_INFO.txt does not record {expected!r}:\n{text}")

    copied = bin_root / "build_logs" / "oalib_build.log"
    assert copied.is_file() and copied.read_text() == "make output\n", (
        "the per-run build logs were not copied next to the binaries, so they "
        "live only under $TMPDIR and do not survive a reboot")


def test_the_build_record_dates_a_component_kept_from_an_earlier_build(
        tmp_path):
    """A component this run skipped whose binaries are on disk, which uacpy
    runs, is recorded as kept from an earlier build and dated by its newest
    executable; one this run built keeps this run's status."""
    bin_root = tmp_path / "bin"
    _earlier_install(bin_root / "oases", ["oast2"])
    _executable(bin_root / "oases" / "oasr2", _EARLIER, _BEFORE + 60)
    result = _run_bash(_build_record_harness(tmp_path, bin_root))
    assert result.returncode == 0, result.stderr
    text = (bin_root / "BUILD_INFO.txt").read_text(encoding="utf-8")
    newest = datetime.datetime.fromtimestamp(
        _BEFORE + 60, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    assert f"OASES          : kept from an earlier build ({newest})" in text, (
        text)
    assert "OALIB          : ok" in text, text


def test_an_unwritable_bin_root_leaves_a_successful_install_successful(
        tmp_path):
    """The record is strictly less important than the build it records.

    ``install.sh`` runs under ``set -euo pipefail`` and writes this after every
    component has been built, so an unwritable ``uacpy/bin/`` — root-owned by
    an earlier ``sudo ./install.sh``, a read-only checkout, a full disk —
    would abort the run there: no summary, no ``exit 0``, and a bare
    "Permission denied" as the only thing the user is told about a build that
    completely succeeded.

    Note the shape the guard has to take: ``if ! { … } > "$file"; then`` does
    **not** see a refused output redirect on a compound command (measured:
    the group reports the error and the ``if`` takes the false branch), so the
    status is captured with ``|| rc=$?`` instead.
    """
    bin_root = tmp_path / "bin"
    bin_root.mkdir()
    script = _build_record_harness(tmp_path, bin_root)
    bin_root.chmod(0o500)
    try:
        result = _run_bash(script)
    finally:
        bin_root.chmod(0o700)

    assert result.returncode == 0, (
        "an unwritable BIN_ROOT failed a run in which every component built:\n"
        f"rc={result.returncode}\n--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}")
    assert _SUMMARY_REACHED in result.stdout, (
        "the build record aborted before install.sh's summary block, so the "
        f"user sees no component table and no exit 0:\n{result.stdout}\n"
        f"{result.stderr}")
    assert not (bin_root / "BUILD_INFO.txt").exists()
    assert "denied" not in result.stderr.lower(), (
        "a bare shell error reached the user instead of the explanatory line; "
        f"stderr: {result.stderr!r}")


def _data_ids():
    """The dataset-id list install.sh validates ``--data`` against."""
    body = _INSTALL_SH.read_text()
    match = re.search(r'^DATA_IDS="([^"]+)"', body, re.M)
    assert match, "DATA_IDS not found in install.sh"
    return match.group(1).split()


def _validate_data(selection):
    """Run ``validate_data_selection`` on one ``--data`` value.

    Returns ``(rc, INSTALL_DATA, STATUS_DATA)`` as the script would leave them.
    """
    script = _source_function(
        "validate_data_selection",
        extra=(f'DATA_IDS="{" ".join(_data_ids())}"\n'
               f'INSTALL_DATA="{selection}"\n'
               'STATUS_DATA="skipped"\nNOTE_DATA=""\n'),
    ) + (
        "validate_data_selection; rc=$?\n"
        'echo "RC=$rc DATA=$INSTALL_DATA STATUS=$STATUS_DATA"\n'
    )
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    line = [ln for ln in result.stdout.splitlines() if ln.startswith("RC=")][-1]
    rc, data, status = re.match(
        r"RC=(\d+) DATA=(\S*) STATUS=(\S+)", line).groups()
    return int(rc), data, status


def test_every_download_function_has_a_dataset_id():
    """``DATA_IDS`` is what ``--data`` is validated against and what ``--data
    all`` expands to, so a dataset whose id is missing from it can never be
    requested."""
    body = _INSTALL_SH.read_text()
    implemented = set(re.findall(r"^download_(\w+)\(\) \{", body, re.M))
    assert implemented, "no download_* functions found"
    assert implemented == set(_data_ids())


def test_a_typo_in_data_is_rejected_rather_than_reported_installed():
    """Unvalidated, ``--data gebko`` matched no ``data_requested`` test, left
    every download short-circuited, and still printed a green 'installed' row
    for a cache it had never filled."""
    rc, data, status = _validate_data("gebko")
    assert rc != 0
    assert data == "no", "an unknown id must not reach the download loop"
    assert status == "failed"


def test_a_valid_list_passes_through_untouched():
    rc, data, status = _validate_data("gebco,woa23")
    assert (rc, data, status) == (0, "gebco,woa23", "skipped")


def test_a_partly_valid_list_keeps_the_known_ids():
    rc, data, _ = _validate_data("gebco,gebko,woa23")
    assert rc == 0
    assert data == "gebco,woa23"


def test_the_gebco_digest_is_checked_before_the_grid_is_installed():
    """``-C -`` resumes onto whatever ``.part`` a previous run left, so a
    remote file that changed between runs would otherwise be spliced from two
    versions and moved in as a valid cached grid. The OASES tarball has been
    pinned this way all along."""
    body = _INSTALL_SH.read_text()
    assert re.search(r'^GEBCO_MD5="[0-9a-f]{32}"', body, re.M)
    gebco = re.search(r"^download_gebco\(\) \{.*?^\}", body, re.S | re.M).group(0)
    check = gebco.index("GEBCO_MD5")
    promote = gebco.index('promote_netcdf "$tmp"')
    assert check < promote, "the digest is checked after the file is promoted"
    # A mismatch must drop the .part: resuming it again can only rebuild the
    # same bad file.
    assert 'rm -f "$tmp"' in gebco


def test_robust_curl_stops_on_a_permanent_http_error():
    """curl exit 22 with ``-f`` means the server answered >= 400.

    Those are permanent apart from the rate-limit codes, so the 20-iteration
    outer loop would turn one dead URL into 20 requests and 100 s of sleeps —
    and ``download_woa23`` loops 26 files."""
    body = _INSTALL_SH.read_text()
    fn = re.search(r"^robust_curl\(\) \{.*?^\}", body, re.S | re.M).group(0)
    assert "-w '%{http_code}'" in fn, "the HTTP status is never captured"
    assert re.search(r"rc == 22", fn), "curl's HTTP-error exit is not tested"
    # Rate limiting is transient and must still go round the outer loop.
    assert '"429"' in fn and '"408"' in fn


def test_oases_is_built_through_a_path_without_spaces():
    """``make`` cannot express a target whose path contains a space.

    OASES's vendored makefiles carry the root-derived path at 48 sites across
    two files, and many of them are targets — ``$(BIN)/oast`` is one. Quoting
    cannot fix a target, because make splits targets on whitespace before any
    shell sees them. A parenthesis in the name breaks the shell as well: from a
    checkout under a path like ``/srv/My Tools (v2)/uacpy``, ``Makefile:275``'s
    ``mkdir -p ${BIN} ${LIB}`` fails with
    ``/bin/sh: 1: Syntax error: "(" unexpected`` before a single file compiles.

    So the build runs through a private symlink whose own path is plain, and
    the writes land in the real tree because that is where the link points.
    What this pins is that the path handed to make is the LINK's, not the
    workspace's — passing ``$OASES_DIR`` would put the space back.
    """
    body = _INSTALL_SH.read_text(encoding="utf-8")
    start = body.index("OASES_LINK_DIR=")
    block = body[start:body.index("OASES_STATUS=", start)]
    assert "mktemp -d" in block, "no private directory is made for the link"
    assert 'ln -s "$OASES_DIR"' in block, "the real tree is never linked"
    for name in ("OASES_ROOT", "OASES_BIN", "OASES_LIB"):
        assert f'export {name}="$OASES_BUILD_DIR' in block, (
            f"{name} is not derived from the space-free link")
    assert 'OASES_ROOT="$OASES_BUILD_DIR"' in block, (
        "make is handed the workspace path, so a space in it comes back")
    assert 'OASES_ROOT="$OASES_DIR"' not in block, (
        "the workspace path is still passed to make somewhere in the block")
    assert 'cd "$OASES_BUILD_DIR"' in block, (
        "the build does not run from the link, so $(PWD) still has the space")
    assert 'rm -rf "$OASES_LINK_DIR"' in body, "the link directory leaks"
    # The copy step that follows reads $OASES_BIN, so the variables point back
    # at the real tree before the link goes: removing it first leaves the
    # build succeeding and the install reporting "No OASES executables
    # installed".
    restored = body.index('export OASES_BIN="$OASES_DIR')
    removed = body.index('rm -rf "$OASES_LINK_DIR"')
    copied = body.index('"$OASES_BIN" "$BIN_DIR_OASES"')
    assert restored < removed < copied, (
        "the link is removed before $OASES_BIN is pointed back at the real "
        "tree, so the copy step searches a deleted directory")


@pytest.mark.slow
def test_robust_curl_resumes_a_broken_transfer_rather_than_restarting_it():
    """The retry has to resume, and only an outer retry can.

    curl fixes the ``-C -`` offset when it STARTS, so an internal ``--retry``
    restarts the transfer at that offset and discards every byte the failed
    attempt wrote. With ``--retry 3`` on the 7.5 GB GEBCO grid that showed as:
    2.5 GB, dropped, restarted from zero, 6.6 GB, dropped, restarted from zero
    — 9 GB transferred, 2 GB kept. Retrying belongs to the outer loop, where
    each pass is a fresh curl that re-reads the partial file.

    A local server hangs up halfway through the first response and honours the
    Range header on the second. A restart would also end with a complete file,
    so the assertion that carries the meaning is that a range was ASKED for.
    """
    import http.server
    import socketserver
    import threading

    payload = bytes(range(256)) * 4096          # 1 MiB, content-checkable
    seen_ranges = []
    seen_restarts = []                          # GETs carrying no Range

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng:
                seen_ranges.append(rng)
                start = int(rng.split("=")[1].split("-")[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range",
                                 f"bytes {start}-{len(payload) - 1}"
                                 f"/{len(payload)}")
                self.end_headers()
                self.wfile.write(body)
                return
            # First pass: promise the whole file, send half, hang up. That is
            # curl exit 18, "end of response with N bytes missing" — the
            # failure the GEBCO download actually hit.
            seen_restarts.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(payload[:len(payload) // 2])
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *args):
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "grid.bin"
                script = _source_function("robust_curl") + (
                    f'robust_curl "http://127.0.0.1:{port}/grid.bin" '
                    f'"{out}"; echo "rc=$?"')
                result = _run_bash(script)
                assert "rc=0" in result.stdout, (result.stdout, result.stderr)
                assert out.read_bytes() == payload, "the grid arrived corrupt"
        finally:
            httpd.shutdown()

    assert seen_ranges, (
        "no attempt sent a Range header: the transfer was restarted, not "
        "resumed")
    assert seen_ranges[0].startswith(f"bytes={len(payload) // 2}"), (
        f"resumed from the wrong offset: {seen_ranges[0]}")
    # The assertion that separates a resume from a retry-then-resume. Both end
    # with a complete file and both eventually send a Range, so neither of the
    # checks above can tell them apart -- a mutation putting ``--retry 3`` back
    # passed all of them. What changes is how many times the server is asked
    # for the file FROM THE BEGINNING: once when the outer loop owns the retry,
    # four times when curl retries internally (the original request plus three
    # inner retries), each one discarding what the last had written.
    assert len(seen_restarts) == 1, (
        f"{len(seen_restarts)} transfers started from byte zero; a resuming "
        f"download starts from zero exactly once. Is ``--retry`` back on the "
        f"curl line?")


@pytest.mark.slow
def test_robust_curl_returns_immediately_on_a_404():
    """Executed, not just read: a local server answers 404 and the call must
    come back without spending the outer retry budget."""
    import http.server
    import socketserver
    import threading
    import time

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def log_message(self, *args):
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as srv:
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            script = _source_function("robust_curl") + (
                f'robust_curl "http://127.0.0.1:{port}/missing" /dev/null; '
                'echo "RC=$?"\n'
            )
            started = time.monotonic()
            result = _run_bash(script)
            elapsed = time.monotonic() - started
        finally:
            srv.shutdown()
            thread.join(timeout=5)
    assert "RC=1" in result.stdout
    # curl's own --retry 3 --retry-delay 5 costs ~15 s; a single outer
    # iteration adds 5 more, and the full 20-iteration budget ~400 s.
    assert elapsed < 60, f"the outer retry loop ran anyway ({elapsed:.0f}s)"


def _extract(pattern):
    match = re.search(pattern, _INSTALL_SH.read_text(), re.S | re.M)
    assert match, f"{pattern} not found in install.sh"
    return match.group(0)


def _parse_args(*args):
    """Run install.sh's argument loop alone; return ``(rc, settings)``."""
    script = (
        "set -euo pipefail\n"
        "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
        "AUTO_YES=0; FORCE=0; BUILD_MODELS=1\n"
        "BELLHOP_VERSION=fortran; INSTALL_OASES=ask; INSTALL_DATA=no\n"
        "print_help() { echo '(help)'; }\n"
        + _extract(r"^require_value\(\) \{.*?^\}") + "\n"
        + _extract(r"^while \[\[ \$# -gt 0 \]\]; do.*?^done$") + "\n"
        'echo "YES=$AUTO_YES BELLHOP=$BELLHOP_VERSION OASES=$INSTALL_OASES '
        'DATA=$INSTALL_DATA MODELS=$BUILD_MODELS"\n'
    )
    result = subprocess.run(["bash", "-c", script, "install.sh", *args],
                            capture_output=True, text=True, timeout=120)
    settings = dict(
        pair.split('=', 1)
        for line in result.stdout.splitlines() if line.startswith('YES=')
        for pair in line.split()
    )
    return result.returncode, settings


def test_a_flag_shaped_token_is_not_swallowed_as_a_value():
    """``--data`` consumed the next token unconditionally, so ``--data --yes``
    set INSTALL_DATA='--yes' and silently dropped the -y — committing a
    multi-hour run to choices the user never made."""
    rc, _ = _parse_args("--data", "--yes")
    assert rc != 0


def test_an_unknown_flag_stops_the_run():
    """It only warned and carried on into a build measured in hours."""
    rc, _ = _parse_args("--recompile-everythng")
    assert rc != 0


def test_the_documented_invocations_parse():
    rc, settings = _parse_args("-y", "--data", "all", "--bellhop", "cuda")
    assert rc == 0
    assert settings['YES'] == '1'
    assert settings['DATA'] == 'all'
    assert settings['BELLHOP'] == 'cuda'

    rc, settings = _parse_args("--no-models", "--oases", "no")
    assert rc == 0
    assert (settings['MODELS'], settings['OASES']) == ('0', 'no')


def _overall(*statuses):
    """The verdict install.sh reaches for nine component statuses."""
    assignments = "\n".join(
        f'{name}="{value}"' for name, value in zip(
            ("STATUS_OALIB", "STATUS_BELLHOPCUDA", "STATUS_OASES",
             "STATUS_MPIRAMS", "STATUS_RAMSURF", "STATUS_RAMGEO",
             "STATUS_DATA", "STATUS_MULTIMODAL_PE",
             "STATUS_STAR"), statuses))
    script = (
        "RED=''; YELLOW=''; GREEN=''; NC=''\n" + assignments + "\n"
        + _extract(r'^OVERALL="ok"\n.*?^fi$') + "\n"
        'echo "OVERALL=$OVERALL"\n'
    )
    result = subprocess.run(["bash", "-c", script], capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    banner = [ln for ln in result.stdout.splitlines() if 'UACPY' in ln]
    overall = [ln for ln in result.stdout.splitlines()
               if ln.startswith('OVERALL=')][-1]
    return overall.split('=', 1)[1], banner[0]


def test_a_hard_failure_is_not_reported_as_a_warning():
    """The verdict assigned "partial" for a failed row too, so a component that
    never built printed 'finished with warnings'."""
    verdict, banner = _overall("failed", "ok", "ok", "ok", "ok", "ok", "ok")
    assert verdict == "failed"
    assert "FAILED" in banner


def test_a_partial_row_is_a_warning():
    verdict, banner = _overall("ok", "partial", "ok", "ok", "ok", "ok", "ok")
    assert verdict == "partial"
    assert "finished with warnings" in banner


def test_a_failure_outranks_a_partial():
    verdict, _ = _overall("partial", "failed", "ok", "ok", "ok", "ok", "ok")
    assert verdict == "failed"


def test_a_clean_run_is_reported_clean():
    verdict, banner = _overall(*["ok"] * 6, "skipped")
    assert verdict == "ok"
    assert "completed" in banner


def test_every_function_keeps_its_locals_to_itself():
    """A bare assignment in a function writes the caller's scope; the script
    runs under ``set -u`` with dozens of globals named for what they hold."""
    body = _INSTALL_SH.read_text()
    leaked = []
    for match in re.finditer(r"^(\w+)\(\) \{\n(.*?)^\}", body, re.S | re.M):
        name, fn_body = match.group(1), match.group(2)
        for line in fn_body.splitlines():
            assignment = re.match(r"    (\w+)=\"\$[1-9]\"", line)
            if assignment:
                leaked.append(f"{name}: {line.strip()}")
    assert not leaked, f"positional args assigned without local: {leaked}"


def test_the_shared_download_helper_is_defined_before_any_flow():
    """``robust_curl`` serves both install paths, so its definition must
    precede the first top-level conditional: a data-only run
    (``--no-models``) executes none of the model branch, and a definition
    inside it leaves every curl-backed dataset failing with
    ``command not found`` — which is how a data-only install actually
    broke while every models-build install passed."""
    text = (Path(_REPO_ROOT) / "install.sh").read_text(encoding="utf-8")
    lines = text.splitlines()
    define = next(i for i, l in enumerate(lines)
                  if l.startswith("robust_curl()"))
    first_flow = next(i for i, l in enumerate(lines) if l.startswith("if "))
    assert define < first_flow, (
        f"robust_curl() is defined at line {define + 1}, after top-level "
        f"flow begins at line {first_flow + 1}; a branch skipped by one "
        f"install mode would skip the definition too."
    )


def test_the_shared_download_helper_fails_fast_on_a_refused_connection():
    """``robust_curl`` gives curl exit 7 (could not connect) two extra
    invocations and then stops, mirroring the python fetchers' quick-retry
    policy for ECONNREFUSED: a refusing host answers instantly, so every
    further round only multiplies sleeps — 20 outer attempts cost ~6 minutes
    per file against a down server.

    Two rather than one because the curl line carries no ``--retry``: curl
    re-sending a refused connection internally would restart the transfer at
    the ``-C -`` offset it fixed at startup, so the outer loop owns every
    retry and covers the balancer blip itself."""
    text = (Path(_REPO_ROOT) / "install.sh").read_text(encoding="utf-8")
    fn = text[text.index("robust_curl()"):]
    fn = fn[:fn.index("\n}\n")]
    assert "(( rc == 7 ))" in fn, "the exit-7 branch is gone"
    branch = fn[fn.index("(( rc == 7 ))"):]
    assert "attempt >= 2" in branch.split("attempt=$((attempt + 1))")[0], (
        "exit 7 no longer stops after the third invocation"
    )
    # The other half of the same decision: an inner --retry would make every
    # one of those invocations restart the transfer from byte zero. Read the
    # CODE, not the comment that explains why the flag is absent -- checking
    # the whole function text fires on that comment.
    code = "\n".join(line for line in fn.splitlines()
                     if not line.lstrip().startswith("#"))
    assert "--retry" not in code, (
        "--retry is back on the curl line: curl fixes the -C - offset at "
        "startup, so an internal retry discards the partial file"
    )
    assert "-C -" in code, "the resume flag is gone"


# --- a prompt that finds no input stops the run ----------------------------

def _helpers_block():
    """install.sh's helper functions: everything between its ``Helpers`` and
    ``Parse CLI args`` banners. The prompt tests take the block whole, so
    whatever helper a prompt calls comes with it."""
    return _extract(r"^# Helpers\n# -+\n.*?(?=^# -+\n# Parse CLI args$)")


#: Printed by the prompt harness after the call under test: a run that prints
#: it is a run install.sh would have carried on with.
_CARRIED_ON = "CARRIED-ON"


def _prompted(call, stdin, *functions, setup=""):
    """Run ``call`` — one prompting function of install.sh — on ``stdin``
    under the script's own ``set -euo pipefail``, with ``-y`` absent."""
    script = (
        "set -euo pipefail\n"
        "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
        f"AUTO_YES=0\n{setup}\n"
        + _helpers_block() + "\n"
        + "\n".join(_extract(rf"^{name}\(\) \{{.*?^\}}") for name in functions)
        + f"\n{call}\n"
        f'echo "{_CARRIED_ON}"\n'
    )
    return subprocess.run(["bash", "-c", script, "install.sh"], input=stdin,
                          capture_output=True, text=True, timeout=120)


#: The ways a run has nothing to read: ``</dev/null``, a descriptor closed
#: outright (``<&-``), and a pipe whose writer wrote nothing.
_NO_INPUT = pytest.mark.parametrize(
    "redirect", ["exec </dev/null", "exec <&-", ""],
    ids=["dev-null", "closed-descriptor", "empty-pipe"])


@_NO_INPUT
def test_no_input_is_not_an_answer_to_the_models_prompt(redirect):
    """``RUN ./install.sh`` in a Dockerfile has no stdin. ``read`` failing at
    end-of-file left the answer empty, the empty answer meant "No", and "No"
    to *Build propagation models?* is a data-only install: nothing was built,
    the banner said "UACPY installation completed" and the exit status was 0.

    The run has to stop there instead, saying which flags answer the
    question."""
    result = _prompted(
        'choose_models; echo "MODELS=$BUILD_MODELS"', "", "choose_models",
        setup=('BUILD_MODELS=1; BELLHOP_VERSION=""; INSTALL_OASES=""\n'
               f"{redirect}"))
    assert result.returncode != 0, (
        "a prompt with nothing to read was answered for the user:\n"
        f"{result.stdout}")
    assert "MODELS=" not in result.stdout
    assert _CARRIED_ON not in result.stdout
    assert "Build propagation models?" in result.stderr
    for flag in ("-y", "--yes", "--no-models"):
        assert flag in result.stderr, (
            f"the refusal does not name {flag}:\n{result.stderr}")


def _yes_no(stdin):
    result = _prompted(
        'if prompt_yes_no "Download and install OASES?"; '
        'then echo "ANSWER=yes"; else echo "ANSWER=no"; fi', stdin)
    assert result.returncode == 0, result.stderr
    assert _CARRIED_ON in result.stdout
    return re.search(r"ANSWER=(\w+)", result.stdout).group(1)


def test_enter_alone_means_no():
    """The default the prompt prints, ``[y/N]``: a line was read, it was
    empty. That is an answer, unlike no line at all."""
    assert _yes_no("\n") == "no"


def test_a_typed_answer_is_read_from_its_first_letter():
    assert _yes_no("y\n") == "yes"
    assert _yes_no("Yes\n") == "yes"
    assert _yes_no("n\n") == "no"
    assert _yes_no("maybe\ny\n") == "yes", "an unreadable answer is re-asked"


def test_a_last_answer_without_its_newline_is_an_answer():
    """``printf y | ./install.sh``: ``read`` reports end-of-file and has read
    the ``y``. The status alone would throw the answer away."""
    assert _yes_no("y") == "yes"
    assert _yes_no("n") == "no"
    result = _bellhop_choice("3")
    assert result.returncode == 0, result.stderr
    assert "BELLHOP=cuda" in result.stdout


def test_a_pipe_that_keeps_answering_answers_every_prompt():
    """``yes | ./install.sh`` is not a terminal and has to keep working, so
    the rule is ``read``'s status and not a TTY test."""
    result = _prompted(
        'choose_data; echo "DATA=$INSTALL_DATA"', "y\n" * 40, "choose_data",
        setup='INSTALL_DATA=""')
    assert result.returncode == 0, result.stderr
    chosen = re.search(r"DATA=(\S*)", result.stdout).group(1).split(",")
    assert sorted(chosen) == sorted(_data_ids())


def test_a_pipe_that_runs_dry_midway_stops_the_run():
    """One answer piped to a run that asks several: the rest are not "No"."""
    result = _prompted(
        'choose_data; echo "DATA=$INSTALL_DATA"', "y\n", "choose_data",
        setup='INSTALL_DATA=""')
    assert result.returncode != 0, result.stdout
    assert "DATA=" not in result.stdout
    assert "--data" in result.stderr


def _bellhop_choice(stdin, redirect=""):
    return _prompted(
        'choose_bellhop; echo "BELLHOP=$BELLHOP_VERSION"', stdin,
        "choose_bellhop", setup=f'BELLHOP_VERSION=""\n{redirect}')


@_NO_INPUT
def test_no_input_is_not_an_answer_to_the_bellhop_menu(redirect):
    """The menu's own ``read`` ran outside any ``if``, so at end-of-file
    ``set -e`` ended the script there with status 1 and not one word."""
    result = _bellhop_choice("", redirect)
    assert result.returncode != 0
    assert "BELLHOP=" not in result.stdout
    assert "--bellhop" in result.stderr and "--yes" in result.stderr, (
        f"the run stopped without saying why:\n{result.stderr!r}")


def test_the_bellhop_menu_maps_each_choice_to_its_variant():
    for stdin, variant in (("\n", "fortran"), ("1\n", "fortran"),
                           ("2\n", "cxx"), ("3\n", "cuda"),
                           ("9\n", "fortran")):
        result = _bellhop_choice(stdin)
        assert result.returncode == 0, result.stderr
        assert f"BELLHOP={variant}" in result.stdout, (stdin, result.stdout)


def test_every_prompt_reads_through_the_one_helper():
    """A ``read -p`` of its own is how a new prompt brings the silent default
    back: the end-of-file rule lives in one function, and that function holds
    the script's only prompting ``read``."""
    body = _INSTALL_SH.read_text()
    prompting = [
        (match.start(), match.group(0).strip())
        for match in re.finditer(r"^[^#\n]*\bread\b[^\n]*\s-p\b[^\n]*$",
                                 body, re.M)]
    assert len(prompting) == 1, [line for _, line in prompting]
    helper = re.search(r"^read_answer\(\) \{.*?^\}", body, re.S | re.M)
    assert helper, "read_answer() not found in install.sh"
    assert helper.start() < prompting[0][0] < helper.end(), prompting


# --- a flag that names something to build answers the models prompt --------

def _selection(*args, stdin=""):
    """install.sh from its own defaults through its argument loop and every
    choice it makes before it builds — the models, the Bellhop variant,
    OASES, the datasets — given ``args`` and ``stdin`` (empty: nothing to
    read)."""
    script = (
        "set -euo pipefail\n"
        "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
        'NOTE_DATA=""; STATUS_DATA="skipped"\n'
        "print_help() { echo '(help)'; }\n"
        + _extract(r"^AUTO_YES=0.*?^BUILD_MODELS=1[^\n]*$") + "\n"
        + _helpers_block() + "\n"
        + _extract(r"^require_value\(\) \{.*?^\}") + "\n"
        + _extract(r"^while \[\[ \$# -gt 0 \]\]; do.*?^done$") + "\n"
        + _extract(r"^choose_models\(\) \{.*?^choose_data$") + "\n"
        + 'echo "MODELS=$BUILD_MODELS BELLHOP=$BELLHOP_VERSION '
        'OASES=$INSTALL_OASES DATA=$INSTALL_DATA"\n'
    )
    return subprocess.run(["bash", "-c", script, "install.sh", *args],
                          input=stdin, capture_output=True, text=True,
                          timeout=120)


def _chosen(*args, stdin=""):
    """The choices a run that asked nothing it could not answer ends with."""
    result = _selection(*args, stdin=stdin)
    assert result.returncode == 0, result.stderr
    line = [ln for ln in result.stdout.splitlines()
            if ln.startswith("MODELS=")][-1]
    return dict(pair.split("=", 1) for pair in line.split()), result.stdout


_MODELS_PROMPT = "Build propagation models?"


def test_build_flags_for_every_choice_build_without_a_prompt():
    """``./install.sh --bellhop cxx --oases yes`` names two things to build,
    which is the answer to "Build propagation models?". With ``--data`` given
    as well no question is left, so the run needs neither ``-y`` nor a
    stdin."""
    chosen, stdout = _chosen("--bellhop", "cxx", "--oases", "yes",
                             "--data", "no")
    assert chosen == {"MODELS": "1", "BELLHOP": "cxx", "OASES": "yes",
                      "DATA": "no"}
    assert "Build native propagation models" not in stdout


@pytest.mark.parametrize("flags, stdin, expected", [
    (("--bellhop", "fortran"), "n\n", {"BELLHOP": "fortran", "OASES": "no"}),
    (("--bellhop", "cxx"), "n\n", {"BELLHOP": "cxx", "OASES": "no"}),
    (("--bellhop", "cuda"), "n\n", {"BELLHOP": "cuda", "OASES": "no"}),
    (("--oases", "yes"), "2\n", {"BELLHOP": "cxx", "OASES": "yes"}),
], ids=lambda value: " ".join(value) if isinstance(value, tuple) else "")
def test_a_flag_that_names_a_build_is_a_yes_to_the_models_prompt(
        flags, stdin, expected):
    """Each flag on its own. The one line on stdin answers the question that
    comes next — OASES after ``--bellhop``, the Bellhop menu after ``--oases
    yes`` — so a models prompt asked first would take it instead: the ``n``
    would make the run data-only, and the ``2`` would be no answer at all."""
    chosen, stdout = _chosen(*flags, "--data", "no", stdin=stdin)
    assert chosen["MODELS"] == "1"
    assert {key: chosen[key] for key in expected} == expected
    assert "Build native propagation models" not in stdout


def test_a_build_flag_answers_the_models_prompt_on_a_terminal_too():
    """With input available the question is not asked either: the ``n``
    waiting on stdin is not read as its answer."""
    chosen, stdout = _chosen("--bellhop", "cxx", "--oases", "no",
                             "--data", "no", stdin="n\n")
    assert chosen["MODELS"] == "1"
    assert "Build native propagation models" not in stdout


@pytest.mark.parametrize("flags", [
    ("--oases", "no"), ("--data", "sediment"), ("--force",), ()],
    ids=lambda flags: " ".join(flags) or "no-flag")
def test_a_flag_that_names_no_build_leaves_the_models_prompt(flags):
    """``--oases no`` and ``--data`` say nothing about building the models,
    so the question is still asked: answered from stdin when there is one,
    and the end of the run when there is not."""
    result = _selection(*flags)
    assert result.returncode != 0, result.stdout
    assert _MODELS_PROMPT in result.stderr
    assert "MODELS=" not in result.stdout

    declined = _selection(*flags, "--data", "no", stdin="\n")
    assert declined.returncode == 0, declined.stderr
    assert "MODELS=0" in declined.stdout


def test_a_choice_no_flag_gives_is_asked_for_after_a_build_flag():
    """``--bellhop`` answers the models prompt and the Bellhop menu, not the
    OASES question nor the datasets one: each is still asked, and each still
    ends a run that has nothing to read."""
    oases = _selection("--bellhop", "cxx")
    assert oases.returncode != 0
    assert "Download and install OASES?" in oases.stderr
    assert _MODELS_PROMPT not in oases.stderr

    data = _selection("--bellhop", "cxx", "--oases", "no")
    assert data.returncode != 0
    assert "Configure offline datasets now?" in data.stderr

    menu = _selection("--oases", "yes")
    assert menu.returncode != 0
    assert "Enter choice" in menu.stderr

    answered, _ = _chosen("--bellhop", "cxx", stdin="y\nn\n")
    assert answered == {"MODELS": "1", "BELLHOP": "cxx", "OASES": "yes",
                        "DATA": "no"}


def test_a_misspelt_bellhop_value_is_refused_not_asked_about():
    """An explicit ``--bellhop`` reaches the check of its value whatever the
    value is, instead of stopping first on a prompt nothing can answer."""
    result = _selection("--bellhop", "CXX")
    assert result.returncode != 0
    assert "Invalid --bellhop argument: CXX" in result.stderr
    assert _MODELS_PROMPT not in result.stderr


@pytest.mark.parametrize("args", [
    ("--no-models", "--bellhop", "cxx"), ("--bellhop", "cxx", "--no-models"),
    ("--data-only", "--oases", "yes"),
    ("--no-models", "--bellhop", "cuda", "--oases", "yes")], ids=" ".join)
def test_no_models_wins_over_a_build_flag(args):
    """The two contradict each other, and the run is the data-only one in
    either order: nothing is built, and the build flag does not bring the
    models back."""
    chosen, stdout = _chosen(*args, "--data", "no")
    assert chosen == {"MODELS": "0", "BELLHOP": "fortran", "OASES": "no",
                      "DATA": "no"}
    assert "--no-models: skipping native propagation-model builds" in stdout


def test_yes_and_no_models_alone_ask_nothing():
    chosen, _ = _chosen("-y")
    assert (chosen["MODELS"], chosen["OASES"], chosen["DATA"]) == (
        "1", "yes", "no")
    chosen, _ = _chosen("--no-models", "--data", "no")
    assert chosen["MODELS"] == "0"


def test_the_refusal_names_every_way_to_answer_without_a_stdin():
    """What ends a run with nothing to read lists the three ways out: ``-y``,
    a flag for every choice, and the data-only pair."""
    refusal = _selection().stderr
    for flag in ("-y", "--yes", "--bellhop", "--oases", "--data",
                 "--no-models"):
        assert flag in refusal, f"{flag} is not named:\n{refusal}"
    assert re.search(r"--bellhop \S+ --oases \S+ --data \S+", refusal), (
        f"the flags that answer every question are not given as one set:\n"
        f"{refusal}")


# --- a row says "installed" only for what this run built -------------------

#: What an executable left by an earlier install holds in these tests, and
#: what one in a build tree holds: a copy shows as a change of content.
_EARLIER = "installed by an earlier run\n"
_IN_TREE = "found in the build tree\n"

#: When the builds of the simulated run started, and the two sides of that
#: moment a file can be on: written by an earlier run, or by this one.
_STARTED = 1_700_000_000
_BEFORE, _SINCE = _STARTED - 600, _STARTED + 600

#: What the earlier run and this one built with, as the records beside the
#: installed executables state it.
_BUILT_EARLIER = "-O0 flags of the earlier run  [GNU Fortran 1.0]"
_BUILT_NOW = "-O2 flags of this run  [GNU Fortran 2.0]"


def _executable(path, text=_IN_TREE, mtime=_SINCE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    os.utime(path, (mtime, mtime))


def _earlier_install(bin_dir, names, record=_BUILT_EARLIER):
    """Executables an earlier run installed in ``bin_dir``, each with the
    note of what it was built with (``record=None``: installed before such
    notes were kept)."""
    for name in names:
        _executable(bin_dir / name, _EARLIER, _BEFORE)
        if record is not None:
            (bin_dir / ".build-flags").mkdir(exist_ok=True)
            (bin_dir / ".build-flags" / name).write_text(record + "\n")


def _installed(bin_dir):
    """``{name: content}`` of the regular files in ``bin_dir`` (the OASES
    compatibility links are left out)."""
    return {path.name: path.read_text() for path in sorted(bin_dir.iterdir())
            if path.is_file() and not path.is_symlink()}


def _built_with(bin_dir):
    """``{name: note}`` of what each executable of ``bin_dir`` is recorded as
    built with."""
    notes = bin_dir / ".build-flags"
    if not notes.is_dir():
        return {}
    return {path.name: path.read_text().strip()
            for path in sorted(notes.iterdir()) if path.name != "_tree"}


def _list(name):
    """The definition line of one bash array of install.sh."""
    return _extract(rf"^\s*{name}=\([^)]*\)$").strip() + "\n"


def _installed_now_state():
    """install.sh's own initial values for what each component installed in
    this run."""
    return "\n".join(re.findall(r'^INSTALLED_NOW_\w+=" "$',
                                _INSTALL_SH.read_text(), re.M)) + "\n"


def _step_preamble(tmp_path, marker_kept=True):
    """What every step harness starts from: the script's shell options, its
    helpers, its lists, and the marker of when this run's builds started —
    named but no longer there with ``marker_kept=False``."""
    marker = tmp_path / "build-started"
    if marker_kept:
        marker.write_text("")
        os.utime(marker, (_STARTED, _STARTED))
    return (
        "set -euo pipefail\n"
        "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
        + _helpers_block() + "\n"
        + f'BUILD_LOG_DIR="{tmp_path}/logs"\nBUILD_STARTED="{marker}"\n'
        + _list("OALIB_REQUIRED_BASENAMES") + _list("POSSIBLE_OASES_BINS")
        + _installed_now_state()
    )


def _row(result, name):
    """``(status, note)`` a step harness printed for component ``name``."""
    status = re.search(rf"^STATUS_{name}=(.*)$", result.stdout, re.M)
    note = re.search(rf"^NOTE_{name}=(.*)$", result.stdout, re.M)
    assert status and note, (result.stdout, result.stderr)
    return status.group(1), note.group(1)


def _row_note_line(name):
    """install.sh's own line completing the summary note of ``name``."""
    return _extract(rf'^NOTE_{name}="\$\(row_note [^\n]*$') + "\n"


def _status_line(name):
    """install.sh's own line setting the row of ``name`` after its step, when
    that line stands outside the step."""
    return "".join(re.findall(
        rf'^STATUS_{name}="\$\(component_status [^\n]*\n',
        _INSTALL_SH.read_text(), re.M))


@pytest.mark.parametrize("make_status, installed_now, on_disk, expected", [
    (0, ("a", "b"), ("a", "b"), "ok"),
    (0, ("a",), ("a", "b"), "partial"),
    (0, ("a",), ("a",), "partial"),
    (2, ("a", "b"), ("a", "b"), "partial"),
    (2, (), ("a", "b"), "partial"),
    (2, (), ("b",), "partial"),
    (2, (), (), "failed"),
    (0, (), (), "failed"),
])
def test_one_rule_gives_every_component_its_status(
        tmp_path, make_status, installed_now, on_disk, expected):
    """ok: the build returned 0 and this run installed every executable.
    partial: it did not, and at least one is installed — by this run or an
    earlier one. failed: none is. One build outcome reads the same for the RAM
    family, the Toolbox and OASES."""
    for name in on_disk:
        _executable(tmp_path / name)
    now = " " + "".join(f"{name} " for name in installed_now)
    script = (_step_preamble(tmp_path)
              + f'component_status {make_status} "{tmp_path}" "{now}" a b\n')
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


_OASES_PROGRAMS = ("oast2", "oasn2_bin", "oasr2", "oasp2", "oass2", "oassp2")


def _oases_step(tmp_path, make_status, built, earlier=(), stale=(),
                summary=False):
    """install.sh's OASES install step — the copy, the compatibility links
    and the row it sets — after a ``make`` that returned ``make_status``.
    ``built`` are the programs this run's make wrote into its tree, ``stale``
    the ones an earlier build left there, ``earlier`` what the bin directory
    already holds. Returns ``(status, note, bin_dir)``."""
    tree, bin_dir = tmp_path / "oases-tree", tmp_path / "bin" / "oases"
    tree.mkdir()
    bin_dir.mkdir(parents=True)
    for name in built:
        _executable(tree / name)
    for name in stale:
        _executable(tree / name, mtime=_BEFORE)
    _earlier_install(bin_dir, earlier, record=None)
    script = (
        _step_preamble(tmp_path)
        + f'OASES_BIN="{tree}"\nBIN_DIR_OASES="{bin_dir}"\n'
        + 'STATUS_OASES="skipped"; NOTE_OASES=""\n'
        + f'OASES_STATUS={make_status}\n'
        + _extract(r'^    if \[\[ \$OASES_STATUS -eq 0 \]\]; then\n'
                   r'        echo -e "\$\{GREEN\}✓ OASES build completed'
                   r'.*?^    fi\n(?=fi\n)')
        + _status_line("OASES")
        + (_row_note_line("OASES") if summary else "")
        + 'echo "STATUS_OASES=$STATUS_OASES"\necho "NOTE_OASES=$NOTE_OASES"\n'
    )
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    return (*_row(result, "OASES"), bin_dir)


def test_a_complete_oases_install_holds_every_binary_the_package_launches(
        tmp_path):
    """The row is ok only when every listed program is installed, so the
    list and the compatibility links together have to be what the six OASES
    engines look for."""
    from uacpy.models import engine_status

    listed = re.search(r"\(([^)]*)\)",
                       _list("POSSIBLE_OASES_BINS")).group(1).split()
    assert sorted(listed) == sorted(_OASES_PROGRAMS)
    status, _, bin_dir = _oases_step(tmp_path, 0, built=listed)
    assert status == "ok"
    table = engine_status()
    launched = [binary for binary, install
                in zip(table.binary, table.install) if install == "oases"]
    assert len(launched) == 6, launched
    absent = [name for name in launched if not (bin_dir / name).exists()]
    assert not absent, (
        f"a complete OASES install lacks {absent}, which uacpy launches")


def test_a_failed_oases_make_is_not_reported_installed(tmp_path):
    """The row came from the count of executables found in the build tree
    alone, so a ``make`` that failed over the leftovers of an earlier build —
    or of a restored CI cache — printed "installed" and the script exited
    0."""
    status, _, bin_dir = _oases_step(tmp_path, 2, built=(),
                                     stale=_OASES_PROGRAMS)
    assert status == "failed"
    assert _installed(bin_dir) == {}, (
        "executables an earlier build left in the tree were installed as "
        "this run's")


def test_a_failed_oases_make_keeps_the_earlier_install_and_says_so(tmp_path):
    status, note, bin_dir = _oases_step(
        tmp_path, 2, built=(), stale=_OASES_PROGRAMS,
        earlier=_OASES_PROGRAMS, summary=True)
    assert status == "partial"
    assert set(_installed(bin_dir).values()) == {_EARLIER}, (
        "the earlier install was overwritten from a failed build's tree")
    assert "make exited 2" in note
    assert "kept from an earlier build" in note
    for name in _OASES_PROGRAMS:
        assert name in note


def test_a_failed_oases_make_installs_the_programs_it_did_build(tmp_path):
    """What tells this run's programs from an earlier build's is their date
    against the start of the build: four were written since, one was not,
    one is not there."""
    built = ("oast2", "oasn2_bin", "oasr2", "oasp2")
    status, note, bin_dir = _oases_step(
        tmp_path, 2, built=built, stale=("oass2",), earlier=("oass2",),
        summary=True)
    installed = _installed(bin_dir)
    assert {name: installed[name] for name in built} == dict.fromkeys(
        built, _IN_TREE)
    assert installed["oass2"] == _EARLIER
    assert "oassp2" not in installed
    assert status == "partial"
    assert "kept from an earlier build: oass2" in note
    assert "missing: oassp2" in note


def test_an_oases_build_short_of_a_program_is_partial_and_names_it(tmp_path):
    built = [name for name in _OASES_PROGRAMS if name != "oassp2"]
    status, note, bin_dir = _oases_step(tmp_path, 0, built=built,
                                        summary=True)
    assert status == "partial"
    assert sorted(_installed(bin_dir)) == sorted(built)
    assert "missing: oassp2" in note


def test_a_program_this_oases_build_did_not_make_is_not_counted_as_built(
        tmp_path):
    """An older ``oassp2`` in the bin directory does not complete a build
    that made five programs."""
    built = [name for name in _OASES_PROGRAMS if name != "oassp2"]
    status, note, bin_dir = _oases_step(tmp_path, 0, built=built,
                                        earlier=["oassp2"], summary=True)
    assert status == "partial"
    assert _installed(bin_dir)["oassp2"] == _EARLIER
    assert "kept from an earlier build: oassp2" in note


def test_an_oases_build_that_made_nothing_is_failed(tmp_path):
    status, note, _ = _oases_step(tmp_path, 0, built=(), summary=True)
    assert status == "failed"
    for name in _OASES_PROGRAMS:
        assert name in note.split("missing: ")[1]


def test_a_complete_oases_build_is_ok_on_a_first_run_and_on_a_rerun(tmp_path):
    """An idempotent re-run — ``make`` finds nothing to rebuild and returns
    0 — installs the same six programs and is as ok as the first, although
    not one of them was written since the build started: after a ``make``
    that returned 0 the whole tree is this run's."""
    for case, kwargs in (
            ("first", dict(built=_OASES_PROGRAMS)),
            ("rebuilt", dict(built=_OASES_PROGRAMS,
                             earlier=_OASES_PROGRAMS)),
            ("up-to-date", dict(built=(), stale=_OASES_PROGRAMS,
                                earlier=_OASES_PROGRAMS))):
        scratch = tmp_path / case
        scratch.mkdir()
        status, note, bin_dir = _oases_step(scratch, 0, summary=True,
                                            **kwargs)
        assert status == "ok", case
        assert set(_installed(bin_dir).values()) == {_IN_TREE}, case
        assert "earlier build" not in note and "missing" not in note
        for link in ("oast", "oasp", "oasr", "oasn"):
            assert (bin_dir / link).is_symlink()


_BHC_CXX = ("bellhopcxx", "bellhopcxx2d", "bellhopcxx3d", "bellhopcxxnx2d")
_BHC_CUDA = ("bellhopcuda", "bellhopcuda2d", "bellhopcuda3d",
             "bellhopcudanx2d")


def _oalib_paths():
    """``{basename: path under the Acoustics-Toolbox tree}`` of the
    executables install.sh copies."""
    paths = re.findall(r'"(\w+/[\w.]+\.exe)"', _INSTALL_SH.read_text())
    assert len(paths) == 8, paths
    return {path.rsplit("/", 1)[1]: path for path in paths}


_OALIB_PROGRAMS = tuple(sorted(_oalib_paths()))


class _Install:
    """One run of install.sh's install-and-summary flow over scratch
    directories: the Bellhop and OALIB install steps when the models are
    built, then the pass that completes the summary notes — each extracted
    from the script, in the script's order, under its ``set -euo pipefail``.

    ``bellhop`` is the ``--bellhop`` value and ``bellhop_built`` whether its
    cmake build succeeded; ``oalib_make`` is the exit status of the OALIB
    ``make``. ``bhc_tree`` and ``oalib_tree`` name what this run's builds
    wrote into their trees, ``oalib_stale`` what an earlier build left in
    the Toolbox tree, and ``earlier`` what an earlier run left in the bin
    directories (``{component: names}``). ``status`` overrides the rows the
    build phase would have set."""

    def __init__(self, tmp_path, *, bellhop="fortran", bellhop_built=True,
                 bhc_tree=(), oalib_make=0, oalib_tree=_OALIB_PROGRAMS,
                 oalib_stale=(), earlier=None, models=True, status=None,
                 marker_kept=True):
        self.bin = tmp_path / "bin"
        bhc_dir, oalib_dir = tmp_path / "bellhopcuda", tmp_path / "at"
        for sub in ("oalib", "bellhopcuda", "oases", "mpirams", "ramsurf",
                    "ramgeo", "multimodal_pe", "star"):
            (self.bin / sub).mkdir(parents=True)
        (bhc_dir / "bin").mkdir(parents=True)
        for name in bhc_tree:
            _executable(bhc_dir / "bin" / name)
        for name in oalib_tree:
            _executable(oalib_dir / _oalib_paths()[name])
        for name in oalib_stale:
            _executable(oalib_dir / _oalib_paths()[name], mtime=_BEFORE)
        for component, names in (earlier or {}).items():
            _earlier_install(self.bin / component, names)

        rows = {"OALIB": "ok" if oalib_make == 0 else "partial",
                "BELLHOPCUDA": ("skipped" if bellhop == "fortran" else
                                "ok" if bellhop_built else "failed"),
                "OASES": "skipped", "MPIRAMS": "skipped",
                "RAMSURF": "skipped", "RAMGEO": "skipped",
                "MULTIMODAL_PE": "skipped", "STAR": "skipped"}
        if not models:
            rows = dict.fromkeys(rows, "skipped")
        rows.update(status or {})
        note = "skipped (--no-models)" if not models else "(build note)"
        setup = "".join(f'STATUS_{name}="{value}"; NOTE_{name}="{note}"\n'
                        for name, value in rows.items())
        setup += "".join(
            f'BIN_DIR_{name}="{self.bin / sub}"\n' for name, sub in (
                ("OALIB", "oalib"), ("BELLHOP", "bellhopcuda"),
                ("OASES", "oases"), ("MPIRAMS", "mpirams"),
                ("RAMSURF", "ramsurf"), ("RAMGEO", "ramgeo"),
                ("MULTIMODAL_PE", "multimodal_pe"), ("STAR", "star")))
        setup += (
            f'BUILD_MODELS={1 if models else 0}\n'
            f'BELLHOP_VERSION="{bellhop}"\n'
            f'BHC_DIR="{bhc_dir}"\nOALIB_DIR="{oalib_dir}"\n'
            f'BHC_CONFIGURE_RC=0; BHC_BUILD_RC={0 if bellhop_built else 2}\n'
            f'OALIB_STATUS={oalib_make}\nOALIB_BUILT_WITH="{_BUILT_NOW}"\n')
        steps = ""
        if models:
            steps = (
                _extract(r"^# Install bellhopcxx/bellhopcuda artifacts"
                         r".*?^fi$") + "\n"
                + _extract(r"^OALIB_EXECUTABLES=\(.*?"
                           r"(?=^# -+\n# Sanity tests)") + "\n")
        script = (
            _step_preamble(tmp_path, marker_kept) + setup + steps
            + f'echo "{_CARRIED_ON}"\n'
            + _extract(r'^if \[\[ "\$BUILD_MODELS" == "1" && '
                       r'"\$BELLHOP_VERSION" == "fortran" \]\]; then'
                       r'.*?(?=^# Decide overall outcome)')
            + "".join(f'echo "STATUS_{name}=$STATUS_{name}"\n'
                      f'echo "NOTE_{name}=$NOTE_{name}"\n' for name in rows)
        )
        self.result = _run_bash(script)
        self.reached_the_summary = _CARRIED_ON in self.result.stdout

    def row(self, name):
        assert self.result.returncode == 0, self.result.stderr
        return _row(self.result, name)

    def installed(self, component):
        return _installed(self.bin / component)


def test_a_failed_bellhop_build_installs_nothing_from_its_tree(tmp_path):
    """The copy ran for any ``--bellhop cxx|cuda``, so after a failed cmake
    build whatever an earlier build had left in the tree was installed as
    this run's binary — and became the default engine."""
    run = _Install(tmp_path, bellhop="cxx", bellhop_built=False,
                   bhc_tree=_BHC_CXX)
    status, note = run.row("BELLHOPCUDA")
    assert run.installed("bellhopcuda") == {}
    assert status == "failed"
    assert "missing: bellhopcxx" in note
    assert "default Bellhop backend: Fortran (bellhop.exe)" in note


def test_a_failed_bellhop_build_names_the_earlier_binary_as_the_default(
        tmp_path):
    run = _Install(tmp_path, bellhop="cxx", bellhop_built=False,
                   bhc_tree=_BHC_CXX, earlier={"bellhopcuda": _BHC_CXX})
    status, note = run.row("BELLHOPCUDA")
    assert set(run.installed("bellhopcuda").values()) == {_EARLIER}, (
        "the earlier install was overwritten from a failed build's tree")
    assert status == "partial", (
        "a port that is installed, from an earlier build, reads as failed")
    assert "kept from an earlier build: bellhopcxx" in note
    assert ("default Bellhop backend: C++ (bellhopcxx, kept from an earlier "
            "build)") in note


def test_a_cxx_build_leaves_the_cuda_binaries_of_its_tree_alone(tmp_path):
    """``--bellhop cxx`` configures with CUDA off, so a ``bellhopcuda`` in
    the build tree is an earlier ``--bellhop cuda`` build's. Copied along, it
    is what uacpy would run by default in place of the build just made."""
    run = _Install(tmp_path, bellhop="cxx", bhc_tree=_BHC_CXX + _BHC_CUDA)
    status, note = run.row("BELLHOPCUDA")
    assert sorted(run.installed("bellhopcuda")) == sorted(_BHC_CXX)
    assert status == "ok"
    assert note.endswith("default Bellhop backend: C++ (bellhopcxx)")


def test_a_cuda_build_installs_both_ports(tmp_path):
    """bellhopcuda's CMake builds the CUDA port in addition to the C++ one."""
    run = _Install(tmp_path, bellhop="cuda", bhc_tree=_BHC_CXX + _BHC_CUDA)
    status, note = run.row("BELLHOPCUDA")
    assert sorted(run.installed("bellhopcuda")) == sorted(_BHC_CXX + _BHC_CUDA)
    assert status == "ok"
    assert note.endswith("default Bellhop backend: CUDA (bellhopcuda)")
    assert "earlier build" not in note and "missing" not in note


def test_a_bellhop_build_that_left_no_binary_is_not_reported_installed(
        tmp_path):
    run = _Install(tmp_path, bellhop="cxx", bhc_tree=())
    status, note = run.row("BELLHOPCUDA")
    assert status == "failed"
    assert "missing: bellhopcxx" in note


def test_a_cuda_binary_kept_from_an_earlier_build_outranks_a_fresh_cxx(
        tmp_path):
    """The runtime picks CUDA > C++ > Fortran among the binaries present,
    whichever run made them, and nothing here deletes a binary the user did
    not ask to rebuild. The row has to say which one runs."""
    run = _Install(tmp_path, bellhop="cxx", bhc_tree=_BHC_CXX,
                   earlier={"bellhopcuda": _BHC_CUDA})
    status, note = run.row("BELLHOPCUDA")
    assert status == "ok"
    assert run.installed("bellhopcuda")["bellhopcuda"] == _EARLIER
    assert ("default Bellhop backend: CUDA (bellhopcuda, kept from an earlier "
            "build)") in note


def test_bellhop_fortran_names_the_earlier_port_that_stays_the_default(
        tmp_path):
    """``--bellhop fortran`` printed a bare "skipped" for the C++/CUDA row
    while the bellhopcuda of an earlier install stayed in place and stayed
    the engine every ``Bellhop()`` run used."""
    run = _Install(tmp_path, bellhop="fortran",
                   earlier={"bellhopcuda": _BHC_CXX + _BHC_CUDA})
    status, note = run.row("BELLHOPCUDA")
    assert status == "skipped"
    assert sorted(run.installed("bellhopcuda")) == sorted(
        _BHC_CXX + _BHC_CUDA), "binaries of an unselected port were removed"
    assert "not selected" in note
    assert "kept from an earlier build: bellhopcuda, bellhopcxx" in note
    assert ("default Bellhop backend: CUDA (bellhopcuda, kept from an earlier "
            "build)") in note


def test_bellhop_fortran_on_a_clean_tree_names_fortran_as_the_default(
        tmp_path):
    run = _Install(tmp_path, bellhop="fortran")
    status, note = run.row("BELLHOPCUDA")
    assert status == "skipped"
    assert "earlier build" not in note and "missing" not in note
    assert note.endswith("default Bellhop backend: Fortran (bellhop.exe)")


def test_the_default_the_row_names_is_the_runtime_s_selection_order(tmp_path):
    """The sentence restates ``BELLHOP_BINARIES`` — the order
    ``find_bellhop_executable`` searches for ``backend=None`` — so the two
    must agree for every set of binaries that can be installed."""
    import itertools

    from uacpy.models.bellhop._backend import BELLHOP_BINARIES

    where = {"cuda": ("bellhopcuda", "bellhopcuda", "CUDA"),
             "cxx": ("bellhopcuda", "bellhopcxx", "C++"),
             "fortran": ("oalib", "bellhop.exe", "Fortran")}
    order = list(BELLHOP_BINARIES)
    assert sorted(order) == sorted(where)
    for backend, (subdir, name, _) in where.items():
        search = BELLHOP_BINARIES[backend]
        assert subdir in search.bin_subdirs
        assert name in (search.names[0], search.names[0] + ".exe")
    for count in range(1, len(order) + 1):
        for present in itertools.combinations(order, count):
            scratch = tmp_path / "-".join(present)
            scratch.mkdir()
            earlier = {}
            for backend in present:
                subdir, name, _ = where[backend]
                earlier.setdefault(subdir, []).append(name)
            run = _Install(scratch, models=False, earlier=earlier)
            _, note = run.row("BELLHOPCUDA")
            label = where[next(b for b in order if b in present)][2]
            assert f"default Bellhop backend: {label} (" in note, (
                present, note)
    run = _Install(tmp_path, models=False)
    assert "no Bellhop binary installed" in run.row("BELLHOPCUDA")[1]


def test_a_failed_oalib_make_keeps_the_earlier_install_and_says_so(tmp_path):
    """``make`` failed, and the executables an earlier build left in the
    tree were copied over the installed ones all the same; the row then read
    "partial — see the log" with nothing to say the binaries were old."""
    run = _Install(tmp_path, oalib_make=2, oalib_tree=(),
                   oalib_stale=_OALIB_PROGRAMS,
                   earlier={"oalib": _OALIB_PROGRAMS})
    status, note = run.row("OALIB")
    assert set(run.installed("oalib").values()) == {_EARLIER}, (
        "the earlier install was overwritten from a failed build's tree")
    assert status == "partial"
    assert "kept from an earlier build: " in note
    for name in _OALIB_PROGRAMS:
        assert name in note
    assert "missing" not in note
    assert ("default Bellhop backend: Fortran (bellhop.exe, kept from an "
            "earlier build)") in run.row("BELLHOPCUDA")[1]


def test_a_failed_oalib_make_installs_the_programs_it_did_build(tmp_path):
    """One program of eight fails to build. The seven this run made are
    installed — their date is the build's — and the older binary of the
    eighth stays where it is, named as such."""
    built = [name for name in _OALIB_PROGRAMS if name != "sparc.exe"]
    run = _Install(tmp_path, oalib_make=2, oalib_tree=built,
                   oalib_stale=["sparc.exe"],
                   earlier={"oalib": _OALIB_PROGRAMS})
    status, note = run.row("OALIB")
    installed = run.installed("oalib")
    assert {name: installed[name] for name in built} == dict.fromkeys(
        built, _IN_TREE)
    assert installed["sparc.exe"] == _EARLIER
    assert status == "partial"
    assert "kept from an earlier build: sparc.exe" in note
    assert "missing" not in note
    recorded = _built_with(run.bin / "oalib")
    assert recorded["kraken.exe"] == _BUILT_NOW
    assert recorded["sparc.exe"] == _BUILT_EARLIER, (
        "a binary this run did not build is recorded with this run's flags")


def test_a_failed_toolbox_build_does_not_end_the_run(tmp_path):
    """On a fresh tree with Fortran-only Bellhop a failed Toolbox build left
    nothing counted as installed, and the script exited there: after the RAM
    and OASES builds, before the data downloads, the summary and the build
    record. The failed row is what makes the exit status non-zero, at the
    end."""
    nothing = tmp_path / "nothing"
    nothing.mkdir()
    run = _Install(nothing, oalib_make=2, oalib_tree=())
    assert run.reached_the_summary, run.result.stderr
    status, note = run.row("OALIB")
    assert run.installed("oalib") == {}
    assert status == "failed"
    for name in _OALIB_PROGRAMS:
        assert name in note.split("missing: ")[1]
    assert "no Bellhop binary installed" in run.row("BELLHOPCUDA")[1]

    seven = tmp_path / "seven"
    seven.mkdir()
    built = [name for name in _OALIB_PROGRAMS if name != "sparc.exe"]
    run = _Install(seven, oalib_make=2, oalib_tree=built)
    assert run.reached_the_summary, run.result.stderr
    status, note = run.row("OALIB")
    assert sorted(run.installed("oalib")) == sorted(built)
    assert status == "partial"
    assert "missing: sparc.exe" in note
    verdict, _ = _overall(status, "skipped", "skipped", "skipped", "skipped",
                          "skipped", "skipped")
    assert verdict == "partial", "the run would exit 0"


def test_a_complete_oalib_build_is_ok_on_a_first_run_and_on_a_rerun(tmp_path):
    """As for OASES: a ``make`` that returned 0 and rebuilt nothing leaves a
    tree that is this run's, whatever the date of its executables."""
    for case, kwargs in (
            ("first", {}),
            ("rebuilt", dict(earlier={"oalib": _OALIB_PROGRAMS})),
            ("up-to-date", dict(oalib_tree=(), oalib_stale=_OALIB_PROGRAMS,
                                earlier={"oalib": _OALIB_PROGRAMS}))):
        scratch = tmp_path / case
        scratch.mkdir()
        run = _Install(scratch, **kwargs)
        status, note = run.row("OALIB")
        assert status == "ok", case
        assert set(run.installed("oalib").values()) == {_IN_TREE}, case
        assert sorted(run.installed("oalib")) == list(_OALIB_PROGRAMS)
        assert "earlier build" not in note and "missing" not in note
        assert set(_built_with(run.bin / "oalib").values()) == {_BUILT_NOW}


def test_an_oalib_binary_this_build_did_not_make_is_named(tmp_path):
    built = [name for name in _OALIB_PROGRAMS if name != "bounce.exe"]
    kept = tmp_path / "kept"
    kept.mkdir()
    run = _Install(kept, oalib_tree=built, earlier={"oalib": ["bounce.exe"]})
    status, note = run.row("OALIB")
    assert status == "partial", "an older bounce.exe completed the row"
    assert "kept from an earlier build: bounce.exe" in note

    absent = tmp_path / "absent"
    absent.mkdir()
    run = _Install(absent, oalib_tree=built)
    status, note = run.row("OALIB")
    assert status == "partial"
    assert "missing: bounce.exe" in note


def test_a_data_only_run_names_the_binaries_it_leaves_in_place(tmp_path):
    """``--no-models`` builds nothing and deletes nothing; its rows say what
    an earlier install left for uacpy to run."""
    run = _Install(tmp_path, models=False, earlier={
        "oalib": _OALIB_PROGRAMS, "oases": _OASES_PROGRAMS,
        "mpirams": ["s_mpiram"], "ramsurf": ["rams0.5", "ramsurf1.5"],
        "ramgeo": ["ramgeo"], "multimodal_pe": ["multimodal_pe"],
        "star": ["star"]})
    for name, binary in (("OALIB", "kraken.exe"), ("OASES", "oassp2"),
                         ("MPIRAMS", "s_mpiram"), ("RAMSURF", "ramsurf1.5"),
                         ("RAMGEO", "ramgeo"),
                         ("MULTIMODAL_PE", "multimodal_pe"),
                         ("STAR", "star")):
        status, note = run.row(name)
        assert status == "skipped"
        assert note.startswith("skipped (--no-models); kept from an earlier "
                               "build: "), (name, note)
        assert binary in note
        assert "missing" not in note

    clean = tmp_path / "clean"
    clean.mkdir()
    run = _Install(clean, models=False)
    assert run.row("OALIB") == ("skipped", "skipped (--no-models)")


def test_a_row_that_is_not_ok_says_what_its_bin_directory_holds(tmp_path):
    """Whatever stopped the component — its build, its download — the note
    ends with the binaries an earlier run left and the ones that are
    missing."""
    stopped = {"MPIRAMS": "partial", "RAMSURF": "partial",
               "RAMGEO": "partial", "OASES": "partial"}
    kept = tmp_path / "kept"
    kept.mkdir()
    run = _Install(kept, status=stopped, earlier={
        "mpirams": ["s_mpiram"], "ramsurf": ["rams0.5"], "ramgeo": ["ramgeo"],
        "oases": ["oast2"]})
    assert "kept from an earlier build: s_mpiram" in run.row("MPIRAMS")[1]
    assert "kept from an earlier build: ramgeo" in run.row("RAMGEO")[1]
    ramsurf = run.row("RAMSURF")[1]
    assert "kept from an earlier build: rams0.5" in ramsurf
    assert "missing: ramsurf1.5" in ramsurf
    oases = run.row("OASES")[1]
    assert "kept from an earlier build: oast2" in oases
    assert "missing: oasn2_bin, oasr2, oasp2, oass2, oassp2" in oases

    none = tmp_path / "none"
    none.mkdir()
    run = _Install(none, status=dict.fromkeys(stopped, "failed"))
    assert "missing: s_mpiram" in run.row("MPIRAMS")[1]
    assert "missing: rams0.5, ramsurf1.5" in run.row("RAMSURF")[1]
    assert "missing: ramgeo" in run.row("RAMGEO")[1]


#: The PE solvers: the component name in install.sh, the directory under
#: ``uacpy/bin`` it installs into, and its executables.
_RAM_COMPONENTS = pytest.mark.parametrize("component, programs", [
    ("MPIRAMS", ("s_mpiram",)), ("RAMSURF", ("rams0.5", "ramsurf1.5")),
    ("RAMGEO", ("ramgeo",)), ("MULTIMODAL_PE", ("multimodal_pe",)),
    ("STAR", ("star",))])


def _ram_step(tmp_path, component, make_status, built=(), stale=(),
              earlier=(), marker_kept=True):
    """The install step of one RAM-family component — what follows its
    ``make`` — after a build that returned ``make_status``. Returns
    ``(status, note, bin_dir)``."""
    tree, bin_dir = tmp_path / "tree", tmp_path / "bin"
    tree.mkdir()
    bin_dir.mkdir()
    for name in built:
        _executable(tree / name)
    for name in stale:
        _executable(tree / name, mtime=_BEFORE)
    _earlier_install(bin_dir, earlier)
    step = re.search(
        rf"^    {component}_STATUS=\$\{{PIPESTATUS\[0\]:-1\}}\n    set -e\n\n"
        r"(.*?^    fi)$", _INSTALL_SH.read_text(), re.S | re.M)
    assert step, f"the install step of {component} was not found"
    script = (
        _step_preamble(tmp_path, marker_kept)
        + f'{component}_DIR="{tree}"\nBIN_DIR_{component}="{bin_dir}"\n'
        + f'{component}_STATUS={make_status}\n'
        + f'{component}_BUILT_WITH="{_BUILT_NOW}"\n'
        + f'STATUS_{component}="skipped"; NOTE_{component}=""\n'
        + step.group(1) + "\n"
        + _row_note_line(component)
        + f'echo "STATUS_{component}=$STATUS_{component}"\n'
        + f'echo "NOTE_{component}=$NOTE_{component}"\n'
    )
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    return (*_row(result, component), bin_dir)


@_RAM_COMPONENTS
def test_a_failed_ram_build_over_an_earlier_install_is_partial(
        tmp_path, component, programs):
    """The same outcome as a failed Toolbox or OASES build over an earlier
    install, and the same label: the binaries are installed, from an earlier
    build, and the note says so."""
    status, note, bin_dir = _ram_step(tmp_path, component, 2, stale=programs,
                                      earlier=programs)
    assert status == "partial"
    assert set(_installed(bin_dir).values()) == {_EARLIER}
    assert f"kept from an earlier build: {', '.join(programs)}" in note
    assert set(_built_with(bin_dir).values()) == {_BUILT_EARLIER}


@_RAM_COMPONENTS
def test_a_failed_ram_build_with_nothing_installed_is_failed(
        tmp_path, component, programs):
    status, note, bin_dir = _ram_step(tmp_path, component, 2, stale=programs)
    assert status == "failed"
    assert _installed(bin_dir) == {}
    assert f"missing: {', '.join(programs)}" in note


@_RAM_COMPONENTS
def test_a_complete_ram_build_is_ok_and_records_its_flags(
        tmp_path, component, programs):
    status, note, bin_dir = _ram_step(tmp_path, component, 0, built=programs,
                                      earlier=programs)
    assert status == "ok"
    assert set(_installed(bin_dir).values()) == {_IN_TREE}
    assert "earlier build" not in note and "missing" not in note
    assert _built_with(bin_dir) == dict.fromkeys(programs, _BUILT_NOW)


def test_a_collins_build_that_made_one_program_installs_that_one(tmp_path):
    """``rams0.5`` and ``ramsurf1.5`` are two sources and two commands: one
    can compile when the other does not."""
    status, note, bin_dir = _ram_step(
        tmp_path, "RAMSURF", 2, built=("rams0.5",), stale=("ramsurf1.5",),
        earlier=("ramsurf1.5",))
    assert status == "partial"
    assert _installed(bin_dir) == {"rams0.5": _IN_TREE,
                                   "ramsurf1.5": _EARLIER}
    assert "kept from an earlier build: ramsurf1.5" in note
    assert _built_with(bin_dir) == {"rams0.5": _BUILT_NOW,
                                    "ramsurf1.5": _BUILT_EARLIER}


@_RAM_COMPONENTS
def test_without_the_start_marker_a_failed_build_installs_nothing(
        tmp_path, component, programs):
    """What tells this run's programs from an earlier build's is their date
    against the marker. With the marker gone nothing can be shown to be this
    run's, and a comparison against a missing file reads as "not older":
    every leftover of the tree would be installed as fresh. The row says
    why nothing was."""
    status, note, bin_dir = _ram_step(
        tmp_path, component, 2, built=programs, earlier=programs,
        marker_kept=False)
    assert set(_installed(bin_dir).values()) == {_EARLIER}
    assert set(_built_with(bin_dir).values()) == {_BUILT_EARLIER}
    assert status == "partial"
    assert "the marker of when the builds started is gone" in note
    assert f"kept from an earlier build: {', '.join(programs)}" in note


def test_without_the_start_marker_a_failed_toolbox_build_installs_nothing(
        tmp_path):
    run = _Install(tmp_path, oalib_make=2, marker_kept=False)
    status, note = run.row("OALIB")
    assert run.installed("oalib") == {}
    assert status == "failed"
    assert "the marker of when the builds started is gone" in note


def test_a_build_that_succeeded_needs_no_start_marker(tmp_path):
    """After a ``make`` that returned 0 the whole tree is this run's, and no
    date is consulted."""
    status, note, bin_dir = _ram_step(
        tmp_path, "RAMSURF", 0, built=("rams0.5", "ramsurf1.5"),
        marker_kept=False)
    assert status == "ok"
    assert sorted(_installed(bin_dir)) == ["rams0.5", "ramsurf1.5"]
    assert "marker" not in note


# --- flags that changed reach a tree that is already built -----------------

#: The components make builds with flags install.sh passes on its command
#: line: the name the script uses, the variable holding its tree, and the
#: lines from entering that tree to the end of its ``make``.
_MAKE_BUILDS = {
    "OALIB": r'^cd "\$OALIB_DIR"\n.*?^OALIB_STATUS=[^\n]*\n',
    "MPIRAMS": r'^    cd "\$MPIRAMS_DIR"\n.*?^    MPIRAMS_STATUS=[^\n]*\n',
    "RAMSURF": r'^    cd "\$RAMSURF_DIR"\n.*?^    RAMSURF_STATUS=[^\n]*\n',
    "RAMGEO": r'^    cd "\$RAMGEO_DIR"\n.*?^    RAMGEO_STATUS=[^\n]*\n',
    "MULTIMODAL_PE": (r'^    cd "\$MULTIMODAL_PE_DIR"\n'
                      r'.*?^    MULTIMODAL_PE_STATUS=[^\n]*\n'),
    "STAR": r'^    cd "\$STAR_DIR"\n.*?^    STAR_STATUS=[^\n]*\n',
}
_EVERY_MAKE_BUILD = pytest.mark.parametrize("component", sorted(_MAKE_BUILDS))


#: Where the Toolbox build writes, and one file of each kind it writes there.
_TOOLBOX_PRODUCTS = ("misc/libmisc.a", "misc/sspmod.mod", "tslib/libts.a",
                     "Bellhop/bellhop.o", "Bellhop/bellhop.exe",
                     "Kraken/kraken.o", "Kraken/krakenmod.mod",
                     "KrakenField/field.exe", "Scooter/sparc.o")

#: Files a user's own runs leave in the Toolbox tree, of the kinds its
#: ``make clean`` deletes along with the build.
_TOOLBOX_OUTPUTS = ("Bellhop/MunkB.png", "Kraken/pekeris.prt",
                    "tests/Munk/MunkB.shd", "tests/Munk/MunkK.grn",
                    "tests/Munk/MunkB.eps", "tests/Munk/MunkK.mod",
                    "doc/figure.png")


class _Build:
    """The build phase of one component in scratch directories, with ``make``
    replaced by a function that logs its arguments: what the script cleans
    and builds, in order, without compiling anything. Each run starts over a
    Toolbox tree holding build products and a user's output files."""

    def __init__(self, tmp_path, component):
        self.component = component
        self.tree = tmp_path / "tree"
        self.bin_dir = tmp_path / "bin"
        self.logs = tmp_path / "logs"
        for path in (self.tree, self.bin_dir, self.logs):
            path.mkdir()
        self.calls = tmp_path / "make-calls"

    def run(self, *, arch="-march=native", compiler="GNU Fortran 14.2.0",
            force=0):
        """Run the phase once; return ``(make calls, stdout)``."""
        self.calls.write_text("")
        if self.component == "OALIB":
            for name in _TOOLBOX_PRODUCTS + _TOOLBOX_OUTPUTS:
                (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
                (self.tree / name).write_text("")
        script = (
            "set -euo pipefail\n"
            "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
            + _helpers_block() + "\n"
            + f'make() {{ echo "make $*" >> "{self.calls}"; }}\n'
            + f'{self.component}_DIR="{self.tree}"\n'
            + f'BIN_DIR_{self.component}="{self.bin_dir}"\n'
            + f'BUILD_LOG_DIR="{self.logs}"\nFORCE={force}\n'
            + f'FORTRAN_ARCH_FLAGS="{arch}"\nFC_ID="{compiler}"\n'
            + 'LAPACK_LIBS="-lopenblas"\n'
            + 'EIGEN_CFLAGS=-I/eigen3; STAR_CXX=g++; STAR_OPENMP=-fopenmp\n'
            + f'STAR_CXX_ID="{compiler}"\nSTAR_NVCC=nvcc\n'
            + _extract(_MAKE_BUILDS[self.component]) + "\n"
        )
        result = _run_bash(script)
        assert result.returncode == 0, result.stderr
        calls = self.calls.read_text().splitlines()
        assert calls and not calls[-1].startswith("make clean"), calls
        self.made_clean = calls[0] == "make clean"
        assert len(calls) == 1 + self.made_clean, calls
        return calls, result.stdout

    def left(self, names):
        """Which of ``names`` the tree still holds."""
        return [name for name in names if (self.tree / name).exists()]

    @property
    def cleaned(self):
        """Whether the last run cleaned the tree before building: by the
        component's ``make clean``, or — the Toolbox, short of ``--force`` —
        by the script removing the build products itself."""
        if self.component == "OALIB" and not self.made_clean:
            return not self.left(_TOOLBOX_PRODUCTS)
        return self.made_clean

    def record(self):
        """What the script recorded the tree's objects as built with."""
        path = self.bin_dir / ".build-flags" / "_tree"
        return path.read_text().strip() if path.is_file() else None


@_EVERY_MAKE_BUILD
def test_a_tree_with_no_record_of_its_flags_is_built_from_clean(
        tmp_path, component):
    """``make`` rebuilds a file when its source changed, not when the flags
    did: over a tree built before a flag was added it finds nothing to do,
    the binary keeps the old flags, and the build record states the new
    ones. A tree whose flags nothing vouches for is cleaned first."""
    build = _Build(tmp_path, component)
    _, stdout = build.run()
    assert build.cleaned
    assert "building from clean" in stdout
    recorded = build.record()
    assert recorded and "GNU Fortran 14.2.0" in recorded
    name = f"{component}_{'CXX' if component == 'STAR' else 'F'}FLAGS"
    flags = _flag_sets(name)[name]
    assert flags.replace("${FORTRAN_ARCH_FLAGS}", "-march=native") in recorded


@_EVERY_MAKE_BUILD
def test_a_tree_built_with_these_flags_is_not_cleaned(tmp_path, component):
    """The incremental rebuild stays: a second run with the same compiler and
    flags goes straight to ``make``."""
    build = _Build(tmp_path, component)
    build.run()
    recorded = build.record()
    _, stdout = build.run()
    assert not build.cleaned
    assert "clean" not in stdout
    assert build.record() == recorded


@_EVERY_MAKE_BUILD
@pytest.mark.parametrize("change", [
    {"arch": "-march=x86-64-v3"}, {"compiler": "GNU Fortran 15.1.0"}],
    ids=["flags", "compiler"])
def test_changed_flags_or_compiler_clean_the_tree_first(
        tmp_path, component, change):
    build = _Build(tmp_path, component)
    build.run()
    before = build.record()
    _, stdout = build.run(**change)
    assert build.cleaned
    assert "changed since the last build" in stdout
    assert build.record() != before
    assert list(change.values())[0] in build.record()
    build.run(**change)
    assert not build.cleaned, "the new flags were not recorded"


@_EVERY_MAKE_BUILD
def test_force_cleans_a_tree_whatever_its_record_says(tmp_path, component):
    build = _Build(tmp_path, component)
    build.run()
    _, stdout = build.run(force=1)
    assert build.made_clean, "--force did not run the component's make clean"
    assert "--force" in stdout


@_EVERY_MAKE_BUILD
def test_the_record_of_a_tree_s_flags_is_kept_out_of_the_tree(
        tmp_path, component):
    """Under ``uacpy/bin``, which is gitignored and which ``make clean`` does
    not reach; a file in the vendored tree would show up in ``git status``
    and could go with the objects it describes."""
    build = _Build(tmp_path, component)
    build.run(force=1)
    written = {path.relative_to(build.tree).as_posix()
               for path in build.tree.rglob("*") if path.is_file()}
    assert written <= set(_TOOLBOX_PRODUCTS + _TOOLBOX_OUTPUTS), (
        f"the script wrote {sorted(written)} into the tree")
    assert (build.bin_dir / ".build-flags" / "_tree").is_file()
    ignored = (_REPO_ROOT / ".gitignore").read_text().splitlines()
    assert "uacpy/bin/" in ignored


def test_a_flag_change_clean_of_the_toolbox_removes_build_products_only(
        tmp_path):
    """The Toolbox's own ``make clean`` also deletes every ``*.png``,
    ``*.eps``, ``*.grn``, ``*.shd`` and ``*.prt`` under its tree, and the
    outputs of its test cases. A clean the user did not ask for — the flags
    changed — removes what the build wrote, where the build wrote it, and
    leaves the rest."""
    build = _Build(tmp_path, "OALIB")
    build.run()
    assert not build.made_clean, "the automatic clean ran `make clean`"
    assert build.left(_TOOLBOX_PRODUCTS) == []
    assert build.left(_TOOLBOX_OUTPUTS) == list(_TOOLBOX_OUTPUTS)

    build.run(arch="-march=x86-64-v3")
    assert not build.made_clean
    assert build.left(_TOOLBOX_PRODUCTS) == []
    assert build.left(_TOOLBOX_OUTPUTS) == list(_TOOLBOX_OUTPUTS)

    build.run(arch="-march=x86-64-v3")
    assert build.left(_TOOLBOX_PRODUCTS) == list(_TOOLBOX_PRODUCTS), (
        "a tree built with this run's flags lost its objects")


def test_the_toolbox_build_writes_only_where_the_script_cleans():
    """The script's own clean covers the directories the root Makefile's
    ``all`` recipe builds in, and the kinds of file their clean recipes
    remove — so it leaves nothing behind that ``make clean`` would have
    taken from a build."""
    toolbox = _REPO_ROOT / "uacpy" / "third_party" / "Acoustics-Toolbox"
    root = (toolbox / "Makefile").read_text(encoding="utf-8", errors="replace")
    recipe = re.search(r"^all:\n((?:\t.*\n)+)", root, re.M).group(1)
    built_in = re.findall(r"^\t\(cd (\w+);", recipe, re.M)
    assert built_in, recipe
    call = _extract(r'^prepare_build_tree "OALIB" [^\n]*$')
    cleaned = call.split('"$OALIB_BUILT_WITH"', 1)[1].split()
    assert sorted(cleaned) == sorted(built_in)
    removed = set()
    for name in built_in:
        makefile = (toolbox / name / "Makefile").read_text(
            encoding="utf-8", errors="replace")
        rule = re.search(r"^clean:\n\t-?rm -f ([^\n]*)\n", makefile, re.M)
        assert rule, f"{name}/Makefile has no one-line clean recipe"
        removed |= set(rule.group(1).split())
    # *_genmod.f90 is what the Intel compiler writes; gfortran does not.
    assert removed - {"*_genmod.f90"} == {"*.o", "*.mod", "*.a", "*.exe"}
    helper = _extract(r"^prepare_build_tree\(\) \{.*?^\}")
    for pattern in sorted(removed - {"*_genmod.f90"}):
        assert f"-name '{pattern}'" in helper, pattern


@pytest.mark.parametrize("component, name, removes", [
    ("mpiramS", "mpiramS", {"obj/peramx_mpi.o", "$(OBJ)", "$(MOD)"}),
    ("ramsurf", "ramsurf", {"$(BINS)"}), ("ramgeo", "RAMGEO", {"$(BINS)"})])
def test_the_ram_trees_own_clean_removes_build_products_only(
        component, name, removes):
    """These three are cleaned with their Makefile's ``clean`` on a flag
    change as under ``--force``: its recipe names the objects, the module
    files and the binaries the build writes, and nothing a user's run
    leaves."""
    makefile = (_REPO_ROOT / "uacpy" / "third_party" / component
                / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"^clean:[ \t]*\n((?:\t.*\n)+)", makefile, re.M)
    assert recipe, f"{component}/Makefile has no clean recipe"
    removed = set()
    for line in recipe.group(1).splitlines():
        assert line.startswith("\trm -f "), line
        removed |= set(line[len("\trm -f "):].split())
    assert removed == removes
    call = _extract(rf'^    prepare_build_tree "{name}"[^\n]*$')
    assert call.rstrip().endswith('_BUILT_WITH"'), (
        f"{component} is no longer cleaned by its own make clean: {call}")


def _recorded_flags(tmp_path, bin_root, **this_run):
    """The ``[flags]`` section of the build record install.sh writes over
    ``bin_root``, for a run whose own flag variables are ``this_run``."""
    extra = "".join(f'{name}="{value}"\n' for name, value in this_run.items())
    result = _run_bash(_build_record_harness(tmp_path, bin_root, extra=extra))
    assert result.returncode == 0, result.stderr
    text = (bin_root / "BUILD_INFO.txt").read_text(encoding="utf-8")
    return text.split("[flags]\n", 1)[1].split("\n[components]", 1)[0]


def test_the_build_record_states_what_each_installed_binary_was_built_with(
        tmp_path):
    """The record reads the note kept beside each installed executable —
    this run's flags for what this run installed, the earlier ones for what
    it kept — so after a run that rebuilt nothing it does not give flags the
    binaries do not have."""
    bin_root = tmp_path / "bin"
    _earlier_install(bin_root / "oalib", _OALIB_PROGRAMS)
    _earlier_install(bin_root / "mpirams", ["s_mpiram"], record=_BUILT_NOW)
    _earlier_install(bin_root / "ramsurf", ["rams0.5"], record=_BUILT_NOW)
    _earlier_install(bin_root / "ramsurf", ["ramsurf1.5"])
    _earlier_install(bin_root / "ramgeo", ["ramgeo"], record=None)
    flags = _recorded_flags(
        tmp_path, bin_root, OALIB_FFLAGS="-O1 this run's, built nothing",
        RAMGEO_FFLAGS="-O2 this run's, built nothing")
    assert f"OALIB FFLAGS   : {_BUILT_EARLIER}\n" in flags
    assert f"mpiramS FFLAGS : {_BUILT_NOW}\n" in flags
    assert "ramgeo FFLAGS  : unknown — built before flag stamps\n" in flags
    assert "this run's, built nothing" not in flags
    ramsurf = flags.split("ramsurf FFLAGS : ", 1)[1].split("ramgeo", 1)[0]
    assert f"rams0.5: {_BUILT_NOW}" in ramsurf
    assert f"ramsurf1.5: {_BUILT_EARLIER}" in ramsurf


def test_the_build_record_says_when_a_component_is_not_installed(tmp_path):
    bin_root = tmp_path / "bin"
    bin_root.mkdir()
    flags = _recorded_flags(tmp_path, bin_root,
                            MPIRAMS_FFLAGS="-O2 this run's, build failed")
    for label in ("OALIB FFLAGS   ", "mpiramS FFLAGS ", "ramsurf FFLAGS ",
                  "ramgeo FFLAGS  ", "multimodal_pe FFLAGS ",
                  "star CXXFLAGS        "):
        assert f"{label}: <not installed>\n" in flags, flags


# --- a download is the dataset before it goes into the cache ---------------

#: The eight bytes every HDF5 file — and so every NetCDF-4 one — starts with.
_HDF5 = b"\x89HDF\r\n\x1a\n" + bytes(56)
_HTML = (b"<!DOCTYPE html>\n<html><head><title>503 Service Unavailable"
         b"</title></head><body>Try again later.</body></html>\n")


def _netcdf_classic(path, version=1):
    """A genuine NetCDF file in the classic (1) or 64-bit offset (2) format,
    as small as the library writes one."""
    from scipy.io import netcdf_file

    with netcdf_file(str(path), "w", version=version) as dataset:
        dataset.createDimension("x", 2)
    return path.read_bytes()


def _data_script(*lines):
    """A script over install.sh's helpers, under its ``set -euo pipefail``."""
    return ("set -euo pipefail\n"
            "RED=''; YELLOW=''; GREEN=''; BLUE=''; NC=''\n"
            + _helpers_block() + "\n" + "\n".join(lines) + "\n")


def test_a_netcdf_file_is_known_by_its_first_bytes(tmp_path):
    """curl exits 0 on any ``200``, whatever the body is: an error page, a
    login page, a JSON refusal. The grids these downloads fetch are NetCDF,
    which starts with ``CDF`` and a version byte, or — NetCDF-4 — with the
    HDF5 signature; nothing a web server says in words does."""
    files = {
        "classic.nc": _netcdf_classic(tmp_path / "c1", 1),
        "offset64.nc": _netcdf_classic(tmp_path / "c2", 2),
        "data64.nc": b"CDF\x05" + bytes(28),
        "netcdf4.nc": _HDF5,
        "page.nc": _HTML,
        "refusal.nc": b'{"status": 429, "message": "rate limited"}\n',
        "empty.nc": b"",
        "words.nc": b"CDF report for the month\n",
        "short.nc": b"CD",
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    script = _data_script(*(
        f'if is_netcdf "{tmp_path / name}"; then echo "{name}=yes"; '
        f'else echo "{name}=no"; fi' for name in files),
        f'if is_netcdf "{tmp_path}/absent.nc"; then echo "absent=yes"; '
        'else echo "absent=no"; fi')
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    verdict = dict(line.split("=") for line in result.stdout.split())
    assert verdict == {
        "classic.nc": "yes", "offset64.nc": "yes", "data64.nc": "yes",
        "netcdf4.nc": "yes", "page.nc": "no", "refusal.nc": "no",
        "empty.nc": "no", "words.nc": "no", "short.nc": "no",
        "absent": "no"}


def test_a_download_that_is_not_netcdf_is_not_moved_into_the_cache(tmp_path):
    """The move from the staging name is where a download becomes a cached
    grid. A page stops there: the staging file goes, nothing takes the final
    name, and the line says what was expected and what arrived."""
    staged, final = tmp_path / "grid.nc.part", tmp_path / "grid.nc"
    staged.write_bytes(_HTML)
    result = _run_bash(_data_script(
        f'promote_netcdf "{staged}" "{final}" '
        '&& echo PROMOTED || echo REFUSED'))
    assert result.returncode == 0, result.stderr
    assert "REFUSED" in result.stdout
    assert not staged.exists() and not final.exists()
    said = result.stdout + result.stderr
    assert "expected" in said and "CDF" in said and "HDF" in said
    assert "<!DOCTYPE html>" in said, "what arrived is not shown"

    staged.write_bytes(_HDF5)
    result = _run_bash(_data_script(
        f'promote_netcdf "{staged}" "{final}" '
        '&& echo PROMOTED || echo REFUSED'))
    assert "PROMOTED" in result.stdout
    assert not staged.exists() and final.read_bytes() == _HDF5


def test_a_cached_file_that_is_not_netcdf_is_dropped_not_trusted(tmp_path):
    """The "already cached" guards asked only whether the file was non-empty,
    so the page an earlier run had installed was kept for good."""
    cached = tmp_path / "grid.nc"
    cached.write_bytes(_HTML)
    result = _run_bash(_data_script(
        f'cached_netcdf "{cached}" && echo CACHED || echo FETCH'))
    assert result.returncode == 0, result.stderr
    assert "FETCH" in result.stdout
    assert not cached.exists(), "the page is still under the grid's name"
    assert "not a NetCDF file" in result.stdout + result.stderr

    cached.write_bytes(_HDF5)
    result = _run_bash(_data_script(
        f'cached_netcdf "{cached}" && echo CACHED || echo FETCH'))
    assert "CACHED" in result.stdout and cached.read_bytes() == _HDF5

    result = _run_bash(_data_script(
        f'cached_netcdf "{tmp_path}/absent.nc" && echo CACHED || echo FETCH'))
    assert result.stdout.strip() == "FETCH" and result.stderr == ""


#: The datasets install.sh fetches with curl: its id, and the files it puts
#: in the cache under ``<id>/``.
_WOA23_GRIDS = tuple(f"woa23_decav_{var}{period:02d}_01.nc"
                     for var in "ts" for period in range(13))
_CURL_DATASETS = {
    "gebco": ("GEBCO_2025.nc",),
    "woa23": _WOA23_GRIDS,
    "globsed": ("GlobSed-v3.nc",),
    "graw": ("Dataset_S2.nc",),
}
_EVERY_CURL_DATASET = pytest.mark.parametrize("dataset",
                                              sorted(_CURL_DATASETS))


class _Fetch:
    """install.sh's data-cache block — its dataset functions and the lines
    that run the requested ones and set the row — over a scratch cache, with
    ``curl`` replaced by a function that answers ``200`` with the content of
    one file and logs the call. No request leaves the machine."""

    def __init__(self, tmp_path):
        self.cache = tmp_path / "cache"
        self.cache.mkdir()
        self.served = tmp_path / "served"
        self.calls = tmp_path / "curl-calls"

    def path(self, dataset, name):
        return self.cache / dataset / name

    def run(self, datasets, serves, force=0, refuses=(), od_fails=False):
        """Request ``datasets`` (comma list) from a server that answers every
        URL with ``serves`` — and the files named in ``refuses`` with a 404;
        return the completed process. ``od_fails`` takes away the tool the
        script reads a file's first bytes with."""
        self.served.write_bytes(serves)
        self.calls.write_text("")
        body = _INSTALL_SH.read_text()
        settings = "\n".join(re.findall(
            r'^(?:WOA_\w+|GLOBSED_NC_URL|GEBCO_NC_URL|DATA_IDS)="[^"\n]*"',
            body, re.M))
        script = _data_script(
            'curl() {',
            '    local out=""',
            '    while [ $# -gt 0 ]; do',
            '        if [ "$1" = "-o" ]; then out="$2"; fi',
            '        shift',
            '    done',
            f'    echo "$out" >> "{self.calls}"',
            '    case " $REFUSED " in',
            '        *" ${out##*/} "*) printf "404"; return 22 ;;',
            '    esac',
            f'    cat "{self.served}" > "$out"',
            "    printf '200'",
            '}',
            'REFUSED="' + " ".join(f"{name}.part" for name in refuses) + '"',
            'od() { return 1; }' if od_fails else '',
            settings,
            'GEBCO_MD5=""',
            f'DATA_CACHE_DIR="{self.cache}"',
            f'FORCE={force}; INSTALL_DATA="{datasets}"',
            'STATUS_DATA="skipped"; NOTE_DATA=""',
            _extract(r"^data_requested\(\) \{.*?^\}"),
            *(_extract(rf"^download_{name}\(\) \{{.*?^\}}")
              for name in sorted(_CURL_DATASETS)),
            _extract(r'^case "\$INSTALL_DATA" in\n.*?'
                     r'(?=^# -+\n# Final harmonized summary)'),
            'echo "STATUS_DATA=$STATUS_DATA"',
            'echo "NOTE_DATA=$NOTE_DATA"')
        self.result = _run_bash(script)
        assert self.result.returncode == 0, self.result.stderr
        self.status, self.note = _row(self.result, "DATA")
        self.fetched = self.calls.read_text().splitlines()
        return self.result

    def cached(self, dataset):
        """``{name: content}`` of what the cache holds for ``dataset``,
        staging files included."""
        directory = self.cache / dataset
        if not directory.is_dir():
            return {}
        return {path.name: path.read_bytes()
                for path in sorted(directory.iterdir())}


@_EVERY_CURL_DATASET
def test_a_page_served_for_a_grid_is_not_installed(tmp_path, dataset):
    """A ``200`` carrying an error page: curl's exit status is 0, and that
    was all the move into the cache asked. The page then answered the
    non-empty test of every later run and was never fetched again."""
    fetch = _Fetch(tmp_path)
    fetch.run(dataset, serves=_HTML)
    assert fetch.cached(dataset) == {}, (
        "the cache holds what the server sent in place of the grid")
    assert fetch.status == "failed"
    assert f"{dataset}:not-netcdf" in fetch.note
    said = fetch.result.stdout + fetch.result.stderr
    assert "expected" in said and "<!DOCTYPE html>" in said


@_EVERY_CURL_DATASET
def test_a_grid_served_for_a_grid_is_installed(tmp_path, dataset):
    fetch = _Fetch(tmp_path)
    fetch.run(dataset, serves=_HDF5)
    assert fetch.cached(dataset) == dict.fromkeys(_CURL_DATASETS[dataset],
                                                  _HDF5)
    assert (fetch.status, fetch.note.strip()) == ("ok", "")

    fetch.run(dataset, serves=_HTML)
    assert fetch.fetched == [], "a grid already in the cache was asked for"
    assert fetch.status == "ok"
    assert set(fetch.cached(dataset).values()) == {_HDF5}


@_EVERY_CURL_DATASET
def test_a_page_an_earlier_run_cached_is_replaced_by_the_grid(
        tmp_path, dataset):
    fetch = _Fetch(tmp_path)
    for name in _CURL_DATASETS[dataset]:
        fetch.path(dataset, name).parent.mkdir(exist_ok=True)
        fetch.path(dataset, name).write_bytes(_HTML)
    fetch.run(dataset, serves=_HDF5)
    assert len(fetch.fetched) == len(_CURL_DATASETS[dataset]), fetch.fetched
    assert fetch.cached(dataset) == dict.fromkeys(_CURL_DATASETS[dataset],
                                                  _HDF5)
    assert fetch.status == "ok"
    assert "not a NetCDF file" in fetch.result.stdout + fetch.result.stderr


@_EVERY_CURL_DATASET
def test_a_cached_page_is_gone_even_when_the_new_download_is_one_too(
        tmp_path, dataset):
    """Nothing is left under the grid's name for a reader to open."""
    fetch = _Fetch(tmp_path)
    first = _CURL_DATASETS[dataset][0]
    fetch.path(dataset, first).parent.mkdir()
    fetch.path(dataset, first).write_bytes(_HTML)
    fetch.run(dataset, serves=_HTML)
    assert fetch.cached(dataset) == {}
    assert fetch.status == "failed"
    assert f"{dataset}:not-netcdf" in fetch.note


def test_a_forced_refetch_that_brings_a_page_keeps_the_good_grid(tmp_path):
    """``--force`` asks for the grid again, not for the cached one to be
    thrown away before its replacement is in hand."""
    fetch = _Fetch(tmp_path)
    fetch.run("globsed", serves=_HDF5)
    fetch.run("globsed", serves=_HTML, force=1)
    assert len(fetch.fetched) == 1
    assert fetch.cached("globsed") == {"GlobSed-v3.nc": _HDF5}
    assert fetch.status == "partial", "the grid is in the cache all the same"
    assert "globsed:not-netcdf" in fetch.note


def _unreadable(path):
    """Take every permission off ``path``; skip where that stops no read."""
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    path.chmod(0)


def _check_of_cached(tmp_path, cached, setup=""):
    """``cached_netcdf`` on one file; returns ``(status, what it said)``."""
    result = _run_bash(_data_script(
        setup, "status=0", f'cached_netcdf "{cached}" || status=$?',
        'echo "STATUS=$status"'))
    assert result.returncode == 0, result.stderr
    status = re.search(r"STATUS=(\d)", result.stdout).group(1)
    return int(status), result.stdout + result.stderr


def test_a_cached_file_nobody_could_read_is_left_as_it_is(tmp_path):
    """Not being able to read a file says nothing about what it holds. A good
    grid without read permission — a colleague's, in a shared cache — was
    sorted with the error pages and deleted; so was every grid on a machine
    where ``od`` was not on the path. Only a file whose first four bytes were
    read, and are something else, is removed."""
    grid = tmp_path / "GEBCO_2025.nc"
    grid.write_bytes(_HDF5)
    try:
        _unreadable(grid)
        status, said = _check_of_cached(tmp_path, grid)
    finally:
        grid.chmod(0o644)
    assert grid.read_bytes() == _HDF5, "an unreadable grid was deleted"
    assert status == 2
    assert "could not be checked" in said


def test_a_cached_file_is_left_as_it_is_without_od(tmp_path):
    grid = tmp_path / "grid.nc"
    empty = tmp_path / "no-tools"
    empty.mkdir()
    for content in (_HDF5, _HTML):
        grid.write_bytes(content)
        status, said = _check_of_cached(tmp_path, grid,
                                        setup=f'PATH="{empty}"')
        assert grid.read_bytes() == content, "deleted without being read"
        assert status == 2
        assert "could not be checked" in said
        assert "od, which reads its first bytes, is not installed" in said


def test_a_directory_under_a_grid_s_name_is_left_as_it_is(tmp_path):
    grid = tmp_path / "grid.nc"
    grid.mkdir()
    (grid / "inside").write_text("")
    status, said = _check_of_cached(tmp_path, grid)
    assert (grid / "inside").exists()
    assert status == 2 and "could not be checked" in said


def test_a_file_shorter_than_four_bytes_is_fetched_over_not_deleted(
        tmp_path):
    """Too short to be a grid, and nothing was read that says what it is:
    the download replaces it, and until one succeeds it stays."""
    grid = tmp_path / "grid.nc"
    for content in (b"", b"CD"):
        grid.write_bytes(content)
        status, _ = _check_of_cached(tmp_path, grid)
        assert status == 1
        assert grid.read_bytes() == content


def test_a_download_that_cannot_be_checked_is_neither_installed_nor_removed(
        tmp_path):
    """The staging file may be the grid. It is left where curl wrote it, for
    the user to look at, and nothing takes the final name."""
    staged, final = tmp_path / "grid.nc.part", tmp_path / "grid.nc"
    staged.write_bytes(_HDF5)
    result = _run_bash(_data_script(
        "od() { return 1; }", "status=0",
        f'promote_netcdf "{staged}" "{final}" || status=$?',
        'echo "STATUS=$status"'))
    assert result.returncode == 0, result.stderr
    assert "STATUS=2" in result.stdout
    assert staged.read_bytes() == _HDF5 and not final.exists()
    assert "could not be checked" in result.stdout
    assert str(staged) in result.stdout, "the line does not say where it is"


@_EVERY_CURL_DATASET
def test_a_cached_grid_that_cannot_be_read_is_not_fetched_over(
        tmp_path, dataset):
    """Present, unverified: the row says so, and the download that would
    replace the file does not run — with ``--force`` or without."""
    fetch = _Fetch(tmp_path)
    grids = [fetch.path(dataset, name) for name in _CURL_DATASETS[dataset]]
    grids[0].parent.mkdir()
    for grid in grids:
        grid.write_bytes(_HDF5)
    try:
        _unreadable(grids[0])
        for force in (0, 1):
            fetch.run(dataset, serves=_HTML, force=force)
            assert fetch.path(dataset, grids[0].name) not in [
                Path(call[:-len(".part")]) for call in fetch.fetched], (
                "a download was started over a file nobody could read")
            assert fetch.status == "partial"
            assert f"{dataset}:unverified" in fetch.note
            if force == 0:
                assert fetch.fetched == []
    finally:
        grids[0].chmod(0o644)
    assert grids[0].read_bytes() == _HDF5


@_EVERY_CURL_DATASET
def test_without_od_a_cached_grid_is_kept_and_reported_unverified(
        tmp_path, dataset):
    fetch = _Fetch(tmp_path)
    fetch.run(dataset, serves=_HDF5)
    before = fetch.cached(dataset)
    fetch.run(dataset, serves=_HTML, od_fails=True)
    assert fetch.fetched == []
    assert fetch.cached(dataset) == before
    assert fetch.status == "partial"
    assert f"{dataset}:unverified" in fetch.note
    assert "could not be checked" in fetch.result.stdout


@_EVERY_CURL_DATASET
def test_without_od_a_download_is_not_installed(tmp_path, dataset):
    fetch = _Fetch(tmp_path)
    fetch.run(dataset, serves=_HDF5, od_fails=True)
    left = fetch.cached(dataset)
    assert left and all(name.endswith(".part") for name in left), (
        f"an unchecked download was installed or thrown away: {sorted(left)}")
    assert fetch.status == "failed"
    assert f"{dataset}:unchecked" in fetch.note


def _woa23_cache(fetch, names):
    for name in names:
        fetch.path("woa23", name).parent.mkdir(exist_ok=True)
        fetch.path("woa23", name).write_bytes(_HDF5)


def test_one_woa23_grid_the_server_does_not_have_leaves_the_set_partial(
        tmp_path):
    """Twenty-five of the twenty-six grids cached and a 404 for the last
    read "the server looks unreachable" and a failed row. The cache holds
    what it holds: the row is partial and says how many are missing."""
    fetch = _Fetch(tmp_path)
    absent = "woa23_decav_s07_01.nc"
    _woa23_cache(fetch, [name for name in _WOA23_GRIDS if name != absent])
    fetch.run("woa23", serves=_HDF5, refuses=[absent])
    assert len(fetch.fetched) == 1
    assert fetch.status == "partial"
    assert "woa23:partial(1/26 missing)" in fetch.note
    said = fetch.result.stdout + fetch.result.stderr
    assert "unreachable" not in said + fetch.note
    assert "25 of 26" in said


def test_cached_woa23_grids_after_the_one_that_failed_are_counted(tmp_path):
    """The run stops asking after the first grid that does not come; the
    grids later in the list that are already cached are in the cache all the
    same."""
    fetch = _Fetch(tmp_path)
    absent = ("woa23_decav_t03_01.nc", "woa23_decav_t09_01.nc",
              "woa23_decav_s11_01.nc")
    _woa23_cache(fetch, [name for name in _WOA23_GRIDS if name not in absent])
    fetch.run("woa23", serves=_HDF5, refuses=absent)
    assert len(fetch.fetched) == 1, "the server was asked again after a miss"
    assert fetch.status == "partial"
    assert "woa23:partial(3/26 missing)" in fetch.note


def test_woa23_is_unreachable_only_with_nothing_fetched_and_nothing_cached(
        tmp_path):
    fetch = _Fetch(tmp_path)
    fetch.run("woa23", serves=_HDF5, refuses=_WOA23_GRIDS)
    assert len(fetch.fetched) == 1
    assert fetch.status == "failed"
    assert "woa23:unreachable" in fetch.note
    assert fetch.cached("woa23") == {}

    later = tmp_path / "later"
    later.mkdir()
    fetch = _Fetch(later)
    fetch.run("woa23", serves=_HDF5, refuses=_WOA23_GRIDS[5:])
    # A server that has just served five grids is up: each of the others is
    # asked for.
    assert len(fetch.fetched) == 26
    assert fetch.status == "partial"
    assert "woa23:partial(21/26 missing)" in fetch.note
    assert "unreachable" not in fetch.note


@pytest.mark.parametrize("serves, refuses, kept, why", [
    (_HDF5, _WOA23_GRIDS, 26, None),
    (_HDF5, ("woa23_decav_s07_01.nc",), 1, None),
    (_HTML, (), 26, "woa23:not-netcdf"),
], ids=["server-down", "one-404", "error-pages"])
def test_a_forced_woa23_refetch_that_fails_is_not_reported_ready(
        tmp_path, serves, refuses, kept, why):
    """``--force`` over a full cache, and the server down, or missing one
    grid, or answering with pages: each grid that did not come keeps its
    cached copy, so the count of what the cache holds was complete and the
    run printed the failures and then "grids ready", with an ok row. The row
    is partial and counts the grids that were not refreshed."""
    fetch = _Fetch(tmp_path)
    _woa23_cache(fetch, _WOA23_GRIDS)
    old = {name: (b"an earlier download of " + name.encode()).ljust(64)
           for name in _WOA23_GRIDS}
    for name, content in old.items():
        fetch.path("woa23", name).write_bytes(_HDF5[:8] + content)
    before = fetch.cached("woa23")
    fetch.run("woa23", serves=serves, force=1, refuses=refuses)
    after = fetch.cached("woa23")
    assert sorted(after) == sorted(_WOA23_GRIDS)
    unchanged = [name for name in after if after[name] == before[name]]
    assert len(unchanged) == kept, "a cached copy was lost or replaced"
    assert fetch.status == "partial"
    assert f"woa23:not-refreshed({kept}/26)" in fetch.note
    if why:
        assert why in fetch.note
    said = fetch.result.stdout
    assert "grids ready" not in said and "already cached" not in said
    assert "unreachable" not in said + fetch.note


def test_a_forced_woa23_refetch_that_succeeds_is_ready(tmp_path):
    fetch = _Fetch(tmp_path)
    _woa23_cache(fetch, _WOA23_GRIDS)
    fetch.run("woa23", serves=_HDF5, force=1)
    assert len(fetch.fetched) == 26
    assert (fetch.status, fetch.note.strip()) == ("ok", "")
    assert "grids ready" in fetch.result.stdout


def test_gebco_is_not_fetched_over_a_grid_nobody_could_read(tmp_path):
    """An unreadable ``GEBCO_2025.nc`` beside another grid that reads fine:
    the other grid makes the dataset present, and ``--force`` then fetched a
    new ``GEBCO_2025.nc`` over the one that could not be checked."""
    fetch = _Fetch(tmp_path)
    own = fetch.path("gebco", "GEBCO_2025.nc")
    other = fetch.path("gebco", "GEBCO_2024_sub_ice.nc")
    own.parent.mkdir()
    own.write_bytes(_HDF5 + b"someone's grid")
    other.write_bytes(_HDF5)
    try:
        _unreadable(own)
        fetch.run("gebco", serves=_HDF5, force=1)
        assert fetch.fetched == [], "a download was started over it"
        assert fetch.status == "partial"
        assert "gebco:unverified" in fetch.note

        fetch.run("gebco", serves=_HDF5)
        assert fetch.fetched == []
        assert fetch.status == "ok", "the readable grid is the cached one"
    finally:
        own.chmod(0o644)
    assert own.read_bytes() == _HDF5 + b"someone's grid"


def test_the_data_row_follows_the_rule_of_the_other_rows(tmp_path):
    """ok when every requested dataset is in the cache, failed when none is,
    partial in between."""
    fetch = _Fetch(tmp_path)
    fetch.run("globsed", serves=_HDF5)
    assert fetch.status == "ok"
    fetch.run("globsed,graw", serves=_HTML)
    assert fetch.status == "partial"
    assert "graw:not-netcdf" in fetch.note and "globsed" not in fetch.note
    fetch.run("graw,woa23", serves=_HTML)
    assert fetch.status == "failed"


def test_every_curl_fetch_of_a_dataset_goes_through_the_check():
    """A fifth curl-fetched dataset moved into the cache with a bare ``mv``
    would bring the unchecked install back."""
    body = _INSTALL_SH.read_text()
    fetching = {}
    for match in re.finditer(r"^download_(\w+)\(\) \{\n(.*?)^\}", body,
                             re.S | re.M):
        if "robust_curl" in match.group(2):
            fetching[match.group(1)] = match.group(2)
    assert sorted(fetching) == sorted(_CURL_DATASETS)
    for name, code in fetching.items():
        lines = [line for line in code.splitlines()
                 if not line.lstrip().startswith("#")]
        moves = [line.strip() for line in lines if re.search(r"\bmv\b", line)]
        assert not moves, f"download_{name} moves a file itself: {moves}"
        assert any("promote_netcdf" in line for line in lines), name
        assert any("cached_netcdf" in line for line in lines), name
        assert not any(re.search(r"-s \"", line) for line in lines), (
            f"download_{name} still trusts a cached file for being non-empty")


def _curl_arguments(*extra):
    """The arguments ``robust_curl`` hands curl for one URL."""
    script = _data_script(
        'curl() { printf "%s\\n" "$@" >&2; printf "200"; }',
        'robust_curl "https://example.org/grid.nc" /dev/null '
        + " ".join(extra))
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    return result.stderr.splitlines()


def test_a_redirect_may_only_lead_to_https():
    """``-L`` follows a redirect to wherever it points; the pin keeps a
    hijacked or misconfigured host from sending the transfer on over plain
    http. The option has been in curl since 7.20.2."""
    arguments = _curl_arguments()
    assert "-fL" in arguments
    where = arguments.index("--proto-redir")
    assert arguments[where + 1] == "=https"
    assert arguments[-1] == "https://example.org/grid.nc"

    arguments = _curl_arguments("--tlsv1.2")
    assert arguments[-2:] == ["--tlsv1.2", "https://example.org/grid.nc"]
    assert arguments.index("--proto-redir") < arguments.index("--tlsv1.2")


def test_a_redirect_to_plain_http_ends_the_download_at_once():
    """Run for real against a local server: the first answer redirects to an
    ``http://`` address, curl refuses it (exit 1), and the helper stops there
    — a refusal is not a broken transfer to resume twenty times."""
    import http.server
    import socketserver
    import threading
    import time

    asked = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            if self.path == "/grid.nc":
                self.send_response(302)
                self.send_header(
                    "Location",
                    f"http://127.0.0.1:{self.server.server_address[1]}"
                    "/elsewhere.nc")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(_HDF5)))
                self.end_headers()
                self.wfile.write(_HDF5)

        def log_message(self, *args):
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as server:
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "grid.nc.part"
                started = time.monotonic()
                result = _run_bash(_data_script(
                    f'robust_curl "http://127.0.0.1:{port}/grid.nc" "{out}" '
                    '&& echo "RC=0" || echo "RC=$?"'))
                elapsed = time.monotonic() - started
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert "RC=1" in result.stdout, (result.stdout, result.stderr)
    assert asked == ["/grid.nc"], f"the redirect was followed: {asked}"
    assert elapsed < 4, f"the refusal was retried ({elapsed:.0f}s)"


# --- the floating-point flags of the Fortran builds -------------------------

def _flag_sets(names):
    """``{variable: value}`` of the flag variables of install.sh whose name
    matches ``names``."""
    return dict(re.findall(rf'^\s*({names})="([^"]*)"$',
                           _INSTALL_SH.read_text(), re.M))


#: The flag variables of the PE builds: mpiramS compiles with one and links
#: with the other; the others compile and link in one command.
_RAM_FLAG_SETS = ("MPIRAMS_FFLAGS", "MPIRAMS_LDFLAGS", "RAMSURF_FFLAGS",
                  "RAMGEO_FFLAGS", "MULTIMODAL_PE_FFLAGS", "STAR_CXXFLAGS")


def test_fast_math_is_never_passed_without_keeping_nan_and_inf():
    """``-ffast-math`` (and ``-Ofast``, which implies it) turns on
    ``-ffinite-math-only``: the compiler may assume no value is ever NaN or
    Inf and folds every NaN test to false. The four ``ISNAN`` checks on the
    boundary coordinates in ``Bellhop/bdry3DMod.f90`` are then compiled away
    and a NaN goes through unreported.

    ``-fno-finite-math-only`` withdraws that one assumption, and only from a
    position after ``-ffast-math``: gfortran applies the two in command-line
    order, so a ``-ffast-math`` that comes later turns it back on."""
    assert "OALIB_FFLAGS" in _flag_sets("OALIB_FFLAGS"), (
        "the Acoustics Toolbox flags are no longer set as OALIB_FFLAGS")
    code = [line for line in _INSTALL_SH.read_text().splitlines()
            if not line.lstrip().startswith("#")]
    for line in code:
        fast = max(line.rfind("-ffast-math"), line.rfind("-Ofast"))
        if fast < 0:
            continue
        assert line.find("-fno-finite-math-only", fast) > fast, (
            "fast math is passed with nothing after it that keeps NaN and "
            f"Inf: {line.strip()}")


def test_every_ram_flag_set_turns_floating_point_contraction_off():
    """Contraction fuses ``a*b + c`` into one FMA instruction, which rounds
    once where the separate multiply and add round twice. gfortran contracts
    by default and only where the target CPU has the instruction, which
    ``-march=native`` makes the build host's: the PE field then depends on
    the machine that compiled the binary.

    The flag comes after the architecture flags, so it holds whatever
    ``UACPY_FORTRAN_ARCH_FLAGS`` carries, and every set is one ``make``
    receives — the vendored Makefiles' own defaults do not have it."""
    sets = _flag_sets(r"(?:MPIRAMS|RAMSURF|RAMGEO|MULTIMODAL_PE|STAR)_\w*FLAGS")
    assert sorted(sets) == sorted(_RAM_FLAG_SETS), sorted(sets)
    body = _INSTALL_SH.read_text()
    for name, value in sets.items():
        flags = value.split()
        assert "-ffp-contract=off" in flags, (name, value)
        assert (flags.index("-ffp-contract=off")
                > flags.index("${FORTRAN_ARCH_FLAGS}")), (name, value)
        unsafe = {"-ffast-math", "-Ofast", "-funsafe-math-optimizations"}
        assert not unsafe & set(flags), (name, value)
        assert f'FLAGS="${name}"' in body, (
            f"{name} is set and never handed to make")


def _gfortran_reports(value):
    """What gfortran itself says the flag set ``value`` enables
    (``-Q --help=optimizers``), with the two parts no query needs left out:
    the architecture flags and the include paths."""
    flags, tokens = [], iter(value.split())
    for token in tokens:
        if token == "-I":
            next(tokens)
        elif not token.startswith(("-I", "${FORTRAN_ARCH_FLAGS}")):
            flags.append(token)
    try:
        result = subprocess.run(
            ["gfortran", "-Q", "--help=optimizers", *flags],
            capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        pytest.skip("gfortran is not installed")
    if result.returncode != 0:
        pytest.skip(f"gfortran does not answer the query: {result.stderr}")
    return result.stdout


def test_gfortran_keeps_nan_and_inf_under_the_toolbox_flags():
    """The order rule above, asked of the compiler rather than read off the
    line."""
    report = _gfortran_reports(_flag_sets("OALIB_FFLAGS")["OALIB_FFLAGS"])
    state = re.search(r"^\s*-ffinite-math-only\s+\[(\w+)\]", report, re.M)
    if not state:
        pytest.skip("this gfortran does not report -ffinite-math-only")
    assert state.group(1) == "disabled", state.group(0)


@pytest.mark.parametrize("name", _RAM_FLAG_SETS)
def test_gfortran_contracts_nothing_under_the_ram_flags(name):
    report = _gfortran_reports(_flag_sets(name)[name])
    state = re.search(r"^\s*-ffp-contract=\S*\s+(\w+)\s*$", report, re.M)
    if not state:
        pytest.skip("this gfortran does not report -ffp-contract")
    assert state.group(1) == "off", state.group(0)


# --- the workflow that runs install.sh on every push ------------------------

_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _workflow():
    if not _WORKFLOW.is_file():
        pytest.skip(f"{_WORKFLOW} is not present (source checkout only)")
    return _WORKFLOW.read_text(encoding="utf-8")


def test_the_matrix_jobs_of_one_run_do_not_cancel_each_other():
    """``cancel-in-progress`` cancels every job that shares the group but the
    newest. The group is the workflow's — one per ref, so a new push cancels
    the superseded run whole — and a job-level group would have to name the
    matrix value to keep the versions apart."""
    text = _workflow()
    assert re.search(r"^concurrency:\n  group: ci-\$\{\{ github\.ref \}\}$",
                     text, re.M), "the workflow-level group is gone"
    for block in re.finditer(r"^( +)concurrency:\n((?:\1 +.*\n)+)", text,
                             re.M):
        assert "matrix." in block.group(2), (
            f"a job-level concurrency group shared by every matrix job:\n"
            f"{block.group(0)}")


def test_the_oases_cache_is_one_for_every_matrix_job():
    """The cache holds the OASES sources and binaries, which do not depend on
    the Python running the tests. A key naming the matrix would download from
    acoustics.mit.edu and build OASES once per version."""
    key = re.search(r"^ +key: *(oases-.*)$", _workflow(), re.M)
    assert key, "the OASES cache step has no key"
    assert "steps.oases-key.outputs.key" in key.group(1)
    assert "matrix." not in key.group(1), key.group(1)


def test_the_oases_cache_key_hashes_the_oases_section_of_install_sh():
    """The key is the digest of what an awk range prints from ``install.sh``:
    from the URL and checksum pins to the divider that opens the next section.
    The range is found by text, so an edit to ``install.sh`` can empty it or
    cut it short without anything failing — and a key that hashes nothing
    never rotates the cache again."""
    program = re.search(r"key=\$\(awk '([^']+)' install\.sh \| sha256sum",
                        _workflow())
    assert program, "ci.yml no longer derives the key with awk from install.sh"
    try:
        result = subprocess.run(["awk", program.group(1), str(_INSTALL_SH)],
                                capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        pytest.skip("awk is not installed")
    assert result.returncode == 0, result.stderr
    section = result.stdout
    lines = section.splitlines()
    assert lines and lines[0].startswith("OASES_URL="), lines[:1]
    assert lines[-1] == "# -------------------------", lines[-1:]
    for fragment in ("OASES_EXPECTED_SHA256=", "oases 2>&1 | tee",
                     'install_built "$OASES_STATUS"',
                     "# end of INSTALL_OASES gate"):
        assert fragment in section, (
            f"the hashed range no longer covers {fragment!r}")
    body = _INSTALL_SH.read_text(encoding="utf-8")
    after = body[body.index(section) + len(section):]
    assert after.startswith("# Build mpiramS"), (
        "the hashed range does not stop where the next component starts: "
        f"{after[:60]!r}")
