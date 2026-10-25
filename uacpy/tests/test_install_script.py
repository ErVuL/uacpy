"""``install.sh``: its syntax, the bellhopcuda pin, the ``.git`` link fix-up,
the interpreter every ``uacpy.data`` probe runs, the build record, the
``--data`` selection, the download helper and the argument loop — each
function run on its own through ``bash``.
"""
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


def _build_record_harness(tmp_path, bin_root):
    """install.sh's build-record writer, its two helpers, and **its own call
    line**, under the script's own ``set -euo pipefail``.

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
        'STATUS_DATA=skipped\n'
        'OALIB_FFLAGS="-O1 -ffast-math -funroll-loops"\n'
        'command_exists() { command -v "$1" >/dev/null 2>&1; }\n'
    )
    return (
        "set -euo pipefail\n"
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
    promote = gebco.index('mv -f "$tmp"')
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
    copied = body.index('cp "$OASES_BIN/$b"')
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
    """The verdict install.sh reaches for seven component statuses."""
    assignments = "\n".join(
        f'{name}="{value}"' for name, value in zip(
            ("STATUS_OALIB", "STATUS_BELLHOPCUDA", "STATUS_OASES",
             "STATUS_MPIRAMS", "STATUS_RAMSURF", "STATUS_RAMGEO",
             "STATUS_DATA"), statuses))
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
