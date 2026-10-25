"""Shared HTTP layer for the on-demand external-data toolkit.

Stdlib-only (``urllib``) GET with uniform :class:`DataFetchError` wrapping,
so each data source (bathymetry, sound speed, …) parses bytes without
re-implementing network error handling. No third-party HTTP dependency.
"""

import errno
import http.client
import os
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple, Optional, Union

import numpy as np

from uacpy.core.exceptions import DataFetchError
from uacpy.data import _cache
from uacpy.data._cache import staging_path
from uacpy._log import log_message

__all__ = ['http_get', 'curl_download', 'fetch_file', 'download_grid_file',
           'download_member', 'extract_member', 'erddap_griddap_url',
           'ErddapPoint', 'erddap_point', 'checked_member_size',
           'MAX_MEMBER_BYTES', 'ServiceUnreachableError', 'USER_AGENT']

#: The User-Agent the live services are asked with (one for every module).
USER_AGENT = 'uacpy (+https://github.com/ErVuL/uacpy)'


# HTTP status codes worth retrying (transient rate-limit / availability /
# gateway hiccups — the urllib3/requests default transient set).
_RETRY_CODES = (429, 500, 502, 503, 504)
# Transport-level flakes worth retrying with backoff: connection reset, DNS/
# socket timeout, a truncated body, a remote disconnect — the Python-side
# equivalent of the HTTP/2 stream cancels that bite long curl downloads.
_TRANSIENT_EXC = (
    urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout,
    http.client.IncompleteRead, http.client.RemoteDisconnected,
)
_MAX_RETRIES = 4
#: A refused TCP connection is the remote answering instantly with a
#: rejection, so the exponential ladder buys nothing over one quick second
#: attempt — and against a down host every sleep multiplies across every
#: grid of a multi-file build. A temporary resolver failure (``EAI_AGAIN``)
#: is the resolver answering at once that it reached no name server — the
#: answer every lookup gets on a host without a network — so it takes the
#: same single quick retry: a passing resolver hiccup is ridden out, and an
#: offline ``'auto'`` chain reaches its installed cache after about one
#: second per live URL instead of the ladder's 18.5 s.
_QUICK_RETRIES = 1
_QUICK_WAIT_S = 1.0
#: A connection that did not open within ``timeout`` is not retried: the
#: kernel already retransmits the SYN inside that wait, and a host that drops
#: packets (a firewall) would otherwise cost ``5·timeout + 18.5 s`` per URL on
#: the ladder. A timeout after the connection opened (a slow read) keeps the
#: ladder.
_CONNECT_TIMEOUT_RETRIES = 0


class ServiceUnreachableError(DataFetchError):
    """The live service could not be reached at all: the connection was
    refused or timed out through every retry, or the host name does not
    resolve.

    A :class:`DataFetchError` to every caller. It is a transport failure, not
    an answer about the data, so a source chain that also found the installed
    copy missing adds that install remedy to it
    (:func:`uacpy.data._chain.raise_substantive`).
    """


def download_grid_file(name: str, url: str, filename: str, banner: str,
                       done: str, *, cache_dir=None, timeout: float = 300.0,
                       verbose=False):
    """Fetch one self-contained grid file into a dataset's cache directory.

    Returns the written path. Raises ``DataFetchError`` when neither transport
    reaches the host. ``banner`` is logged before the fetch and ``done`` after
    it, with the path appended — both the caller's own wording.
    """
    dest = _cache.prepare_download(name, banner, cache_dir=cache_dir,
                                   verbose=verbose)
    out = dest / filename
    fetch_file(url, out, source=name, timeout=timeout, verbose=verbose)
    _cache.invalidate_grids()          # the next read picks up the new file
    log_message(name, f"{done} → {out}", verbose=verbose)
    return out


def fetch_file(url: str, out, *, source: str, timeout: float = 300.0,
               verbose=False) -> Path:
    """Fetch ``url`` into the file ``out`` and return its path.

    curl first, because NCEI, Zenodo and PANGAEA throttle Python's urllib;
    urllib where curl is absent or fails. Both stage beside ``out``, so an
    interrupt leaves no truncated file there. ``source`` names the dataset
    in the log and in a ``DataFetchError``.
    """
    out = Path(out)
    if not curl_download(url, out, timeout=timeout, verbose=verbose):
        with _cache.atomic_write(out) as part:
            part.write_bytes(http_get(url, timeout=timeout, verbose=verbose,
                                      source=source))
    return out


def extract_member(archive, member: str, out, *, name: str) -> Path:
    """Write the member of ``archive`` whose base name is ``member`` to
    ``out`` and return its path.

    ``archive`` is a zip, or a tar in any compression :mod:`tarfile` reads.
    The member's declared size passes :func:`checked_member_size` before any
    of its bytes is read (a tar is walked lazily), and it is written through
    :func:`uacpy.data._cache.atomic_write`. ``name`` is the dataset the
    archive belongs to, named in the ``DataFetchError`` of an archive that
    lacks the member or holds it as something other than a regular file.
    """
    missing = DataFetchError(
        f"The {name} archive has no {member} member; its layout may have "
        f"changed.",
        remediation=(f"Retry, or pass url= for a copy of the archive that "
                     f"carries {member}."),
    )
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            info = next((i for i in zf.infolist()
                         if Path(i.filename).name == member
                         and not i.is_dir()), None)
            if info is None:
                raise missing
            checked_member_size(info.file_size, info.filename)
            body = zf.read(info)
    else:
        with tarfile.open(archive, 'r:*') as tar:
            info = next((m for m in tar if Path(m.name).name == member),
                        None)
            if info is None:
                raise missing
            checked_member_size(info.size, info.name)
            src = tar.extractfile(info)
            if src is None:
                raise DataFetchError(
                    f"The {name} archive member {info.name!r} is not a "
                    f"regular file.",
                    remediation=(f"Retry, or pass url= for a copy of the "
                                 f"archive that carries {member}."),
                )
            body = src.read()
    with _cache.atomic_write(out) as part:
        part.write_bytes(body)
    return Path(out)


def download_member(name: str, url: str, member: str, out, *,
                    timeout: float = 300.0, verbose=False) -> Path:
    """Fetch the archive at ``url`` and write its member ``member`` to
    ``out`` (:func:`extract_member`); return ``out``.

    The archive goes through :func:`fetch_file` into a temporary directory
    beside ``out`` — a large one must not land in a tmpfs ``/tmp`` — and is
    deleted with it. ``name`` is the dataset.
    """
    out = Path(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = fetch_file(url, Path(tmp) / 'archive', source=name,
                             timeout=timeout, verbose=verbose)
        return extract_member(archive, member, out, name=name)


def _chain_any(exc, predicate) -> bool:
    """True when ``predicate`` holds for any link of an exception chain.

    A transport failure arrives wrapped: ``URLError.reason`` holds the socket
    error, and ``__cause__`` holds whatever raised it. The walk follows both,
    and ``seen`` guards the cycle a self-referential ``__cause__`` would make.
    The two classifiers below differ only in their predicate.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if predicate(exc):
            return True
        exc = getattr(exc, 'reason', None) or exc.__cause__
    return False


#: Resolver codes that mean the name will not resolve however long you wait.
#: ``EAI_AGAIN`` is deliberately absent — a temporary resolver failure stays
#: transient and gets one quick retry (``_QUICK_RETRIES``).
_PERMANENT_DNS_ERRNOS = frozenset(
    {getattr(socket, 'EAI_NONAME', -2), getattr(socket, 'EAI_FAIL', -4)})
_TEMPORARY_DNS_ERRNO = getattr(socket, 'EAI_AGAIN', -3)


def _is_permanent_dns_failure(exc) -> bool:
    """True when the failure chain ends in a resolver saying the name does
    not exist (``EAI_NONAME``) or failed for good (``EAI_FAIL``) — a typo in
    ``base_url`` or an offline host, which no retry ladder cures. A
    temporary resolver failure (``EAI_AGAIN``) stays transient."""
    return _chain_any(exc, lambda e: (isinstance(e, socket.gaierror)
                                      and e.errno in _PERMANENT_DNS_ERRNOS))


def _is_temporary_dns_failure(exc) -> bool:
    """True when the failure chain ends in the resolver's temporary failure
    (``EAI_AGAIN``)."""
    return _chain_any(exc, lambda e: (isinstance(e, socket.gaierror)
                                      and e.errno == _TEMPORARY_DNS_ERRNO))


def _is_connection_refused(exc) -> bool:
    """True when the transport failure chain ends in ECONNREFUSED."""
    return _chain_any(exc, lambda e: (
        isinstance(e, ConnectionRefusedError)
        or getattr(e, 'errno', None) == errno.ECONNREFUSED))


def _is_connect_timeout(exc) -> bool:
    """True when the connection itself timed out. ``urlopen`` wraps a
    failure while opening and sending in ``URLError``; a timeout waiting for
    or reading the response arrives unwrapped, so only the wrapped one is the
    connect phase."""
    return isinstance(exc, urllib.error.URLError) and _chain_any(
        exc.reason, lambda e: (isinstance(e, TimeoutError)
                               or getattr(e, 'errno', None) == errno.ETIMEDOUT))


#: Longest wait (s) between retries of a transient transport failure, the cap
#: of the exponential backoff (uacpy guidance).
_MAX_BACKOFF_S = 8.0
# Only network schemes — never ``file://`` / ``ftp://`` (which urlopen and curl
# both honour), so a user-supplied ``url=`` / ``base_url=`` cannot turn into
# local-file disclosure / SSRF. Where a redirect LANDS is checked too, because
# a 302 into ftp:// would otherwise walk around this: curl is told up front
# (``--proto-redir``, since it allows ftp on a redirect by default) and the
# urllib path checks the final URL before returning any bytes.
_ALLOWED_SCHEMES = ('http', 'https')


def _require_http_scheme(url: str) -> None:
    """Raise unless ``url`` is http(s).

    Both transports enforce it, because every address override reaches one of
    them: ``curl -fL`` reads ``file://`` and speaks ftp/scp/smb as happily as
    ``urlopen`` does, so a guard on the urllib path alone would be a guard on
    the path that is not taken for the large grids.
    """
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise DataFetchError(
            f"Refusing to fetch {url!r}: only http/https are allowed "
            f"(got scheme {scheme or '<none>'!r}).",
            remediation="Pass an http(s) url= / base_url=; file://, ftp:// "
                        "and other schemes are blocked to avoid local-file "
                        "disclosure.",
        )


# Ceiling on a single response body, so a malicious / misdirected host cannot
# drive an unbounded allocation before the bytes ever reach a parser.
_DEFAULT_MAX_BYTES = 512 * 1024 * 1024   # 512 MiB
# Ceiling on a single uncompressed archive member, so a tar/zip "decompression
# bomb" cannot exhaust memory when an install-time download extracts a member
# into memory. The largest legitimate member is the GLODAP pH grid (~100 MB
# uncompressed); the cap is generous but bounded.
MAX_MEMBER_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB


def http_get(
    url: str,
    *,
    timeout: float = 30.0,
    verbose: Union[bool, str] = False,
    source: str = 'data',
    user_agent: str = USER_AGENT,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> bytes:
    """GET ``url`` and return the raw response body.

    Only ``http``/``https`` URLs are accepted (a non-network scheme such as
    ``file://`` raises rather than disclosing a local file), and the body is
    capped at ``max_bytes`` so a hostile or misdirected host cannot drive an
    unbounded allocation before the bytes reach a parser.

    Retries a bounded number of times (``_MAX_RETRIES``) on **both** transient
    HTTP responses (429 / 500 / 502 / 503 / 504 — honouring a ``Retry-After``
    header) and transient **transport** failures (connection reset, socket
    timeout, truncated body, remote disconnect — with exponential backoff). So a
    public host's rate limit (e.g. OpenTopoData ≤1 req/s) or a mid-stream network
    hiccup is ridden out rather than failing the whole fetch. Permanent failures
    (4xx other than 429, an over-size body, a blocked scheme, a host name the
    resolver says does not exist) are not retried; a refused connection and a
    temporary resolver failure (what a host without a network answers) get
    one quick retry, and a connection that does not open within ``timeout`` (a
    host that drops packets) none, so it costs one ``timeout``.

    Parameters
    ----------
    url : str
        Fully-formed request URL (caller is responsible for encoding).
    timeout : float, optional
        Network timeout in seconds, per attempt.
    verbose : bool or str, optional
        Logging gate forwarded to ``log_message``.
    source : str, optional
        Short tag used in log lines.

    Raises
    ------
    DataFetchError
        On any HTTP or transport-level failure (after retries are exhausted),
        including one raised while the response is read (a TLS error, a
        malformed status line), which is not retried.
    """
    _require_http_scheme(url)
    request = urllib.request.Request(url, headers={'User-Agent': user_agent})
    for attempt in range(_MAX_RETRIES + 1):
        log_message(source, f"GET {url}", verbose=verbose, level='debug')
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                # Where we ENDED UP is an address too. urllib's own redirect
                # handler already refuses file://, so local-file disclosure
                # cannot happen; it does follow ftp://, which this catches
                # before a single byte reaches the caller. (The connection is
                # made either way — curl, which carries the large grids, is
                # constrained up front instead, by --proto-redir.)
                _require_http_scheme(getattr(response, "url", None)
                                     or getattr(response, "geturl",
                                                lambda: url)())
                return _read_capped(response, url, max_bytes)
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRY_CODES and attempt < _MAX_RETRIES:
                wait = _retry_after(exc)
                log_message(source, f"HTTP {exc.code}; retrying in {wait:.1f}s "
                            f"(attempt {attempt + 1}/{_MAX_RETRIES})",
                            verbose=verbose, level='warning')
                time.sleep(wait)
                continue
            raise DataFetchError(
                f"Request to {url} failed: HTTP {exc.code} {exc.reason}.",
                remediation="Check the dataset/coordinate request. Public "
                            "hosts may be rate-limited, and a personal "
                            "academic page can be withdrawn without notice — "
                            "retry later, or fetch the file yourself and drop "
                            "it in this dataset's cache directory, which is "
                            "where the reader looks. Every download_*_db "
                            "fetcher takes an address override (url=, or "
                            "base_url= where it builds many requests: "
                            "emodnet, seaice), as do the live Argo, WOA23, "
                            "bathymetry (OpenTopoData, GMRT, EMODnet DTM), "
                            "EMODnet, MARS, NBS wind and WaveWatch III "
                            "fetchers (base_url=).",
            ) from exc
        except _TRANSIENT_EXC as exc:
            # Connection reset / timeout / truncated body / remote disconnect —
            # transient transport flakes (the Python-side analogue of an HTTP/2
            # stream cancel). Retry with exponential backoff before giving up.
            reason = getattr(exc, 'reason', None) or exc
            if _is_permanent_dns_failure(exc):
                raise ServiceUnreachableError(
                    f"Could not resolve the host of {url}: {reason}. The name "
                    f"does not exist to this machine's resolver, so retrying "
                    f"cannot help.",
                    remediation="Check base_url= for a typo, or the network "
                                "(offline hosts resolve nothing).",
                ) from exc
            quick = (_is_connection_refused(exc)
                     or _is_temporary_dns_failure(exc))
            retries = (_QUICK_RETRIES if quick
                       else _CONNECT_TIMEOUT_RETRIES if _is_connect_timeout(exc)
                       else _MAX_RETRIES)
            if attempt < retries:
                wait = (_QUICK_WAIT_S if quick
                        else min(_MAX_BACKOFF_S, 1.5 * (2 ** attempt)))
                log_message(source, f"transport error ({reason}); retrying in "
                            f"{wait:.1f}s (attempt {attempt + 1}/{retries})",
                            verbose=verbose, level='warning')
                time.sleep(wait)
                continue
            raise ServiceUnreachableError(
                f"Could not reach {url}: {reason} (after {retries} retries).",
                remediation="Check network connectivity, or point the fetcher "
                            "at a reachable service instance (base_url=).",
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # Raised by getresponse()/read() after the request went out, which
            # urllib does not wrap in URLError: a TLS failure mid-body
            # (ssl.SSLError), a malformed status line or header (BadStatusLine,
            # LineTooLong). Typed so a source chain moves to its next source;
            # a protocol error is not retried.
            raise DataFetchError(
                f"Could not read the response from {url}: "
                f"{type(exc).__name__}: {exc}.",
                remediation="Retry later; if it repeats, check the network "
                            "path (a TLS-intercepting proxy), or pass "
                            "base_url= for another service instance.",
            ) from exc


def _read_capped(response, url: str, max_bytes: int) -> bytes:
    """Read the response body, refusing anything larger than ``max_bytes``."""
    headers = getattr(response, 'headers', None)
    clen = headers.get('Content-Length') if headers else None
    try:
        if clen is not None and int(clen) > max_bytes:
            raise DataFetchError(
                f"Response from {url} is {int(clen)} bytes, over the "
                f"{max_bytes}-byte cap.",
                remediation="Narrow the request, or point base_url= at a "
                            "mirror.",
            )
    except ValueError:
        pass                                    # unparseable Content-Length
    # Read one byte past the cap so an over-size body is detected without
    # buffering the whole thing.
    data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise DataFetchError(
            f"Response from {url} exceeds the {max_bytes}-byte cap.",
            remediation="Narrow the request, or point base_url= at a mirror.",
        )
    # http.client returns a short body on a mid-transfer disconnect without
    # raising ("might break compatibility"); surface it as the stdlib's own
    # IncompleteRead, which _TRANSIENT_EXC already lists, so the retry loop
    # re-fetches instead of a truncated file being cached as complete.
    try:
        expected = int(clen) if clen is not None else None
    except ValueError:
        expected = None
    if expected is not None and len(data) < expected:
        raise http.client.IncompleteRead(data, expected - len(data))
    return data


#: How many times :func:`curl_download` will resume one transfer. ``timeout``
#: is the budget for each attempt, not for the file, so a grid that needs
#: longer than one attempt is finished by the next rather than abandoned.
_CURL_ATTEMPTS = 4
#: Bytes per second under which a transfer counts as stalled rather than slow.
_CURL_MIN_BYTES_PER_SECOND = 1024
#: curl's "the server will not resume" exits: 33 is a host that does not serve
#: byte ranges, 36 a resume the host accepted and then could not satisfy.
_CURL_RESUME_REFUSED = frozenset({33, 36})


def curl_download(url: str, out, *, timeout: float, verbose: bool) -> bool:
    """Fetch ``url`` → ``out`` with curl; ``True`` on success.

    ``False`` when curl is absent or fails, so the caller can fall back to
    :func:`http_get`. The large static grid hosts (NCEI/Akamai, Zenodo, GLODAP)
    throttle Python urllib to a trickle but serve curl at full speed, so this
    is the preferred path for them. Downloads to a staging sibling and moves it
    into place only on success, so an interrupted transfer never leaves a
    truncated ``out`` for the cache to accept.

    **A broken transfer is resumed, not restarted.** ``timeout`` is the budget
    for one attempt; a transfer that breaks or stalls is picked up by the next
    attempt with ``-C -``, up to :data:`_CURL_ATTEMPTS`, and the staging file
    is kept in between. Two things this deliberately does NOT do. It does not
    pass ``--retry``: curl fixes the ``-C -`` offset when it starts, so an
    *internal* retry restarts at that offset and throws away everything the
    failed attempt wrote — on a multi-gigabyte grid that is the difference
    between resuming and downloading it twice. And it does not resume across
    calls, because :func:`staging_path` gives the partial an unguessable name
    on purpose (see its docstring): there is no name for a later run to find,
    which is the price of the symlink-pre-placement defence.

    The staging file is :func:`uacpy.data._cache.staging_path`'s, so the name
    is unguessable: a predictable name such as ``<out>.part`` lets a symlink be
    pre-placed there, and ``curl -o`` then writes through it before
    ``os.replace`` moves the link itself onto ``out``. It shares that helper
    rather than the whole ``atomic_write`` context manager because a curl
    failure is a ``False`` return, not an exception, and so must drop the
    staging file on a path that context manager treats as success.
    """
    _require_http_scheme(url)
    curl = shutil.which('curl')
    if not curl:
        return False
    part = staging_path(out)
    stalled = 0
    for attempt in range(1, _CURL_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        command = [curl, '-fL',
               # The scheme guard above is on the ADDRESS; these are on
               # the redirects. curl allows http, https, ftp and ftps on
               # a redirect by default, so a host could 302 a fetch onto
               # ftp:// — past the very check _require_http_scheme runs.
               '--proto', '=http,https', '--proto-redir', '=http,https',
               '--connect-timeout', '30',
                   # End a stalled transfer instead of letting it hold the
                   # connection at 0 B/s until ``--max-time`` expires: the
                   # attempt that follows resumes where it stopped.
                   '--speed-limit', str(_CURL_MIN_BYTES_PER_SECOND),
                   '--speed-time', '30',
                   '--max-time', str(int(timeout))]
        if have:
            command += ['-C', '-']
        command += ['-o', str(part), url]
        try:
            subprocess.run(command, check=True, capture_output=not verbose)
            break
        except subprocess.CalledProcessError as exc:
            grew = (part.stat().st_size if part.exists() else 0) > have
            if exc.returncode in _CURL_RESUME_REFUSED:
                # The host will not serve ranges, so there is nothing to
                # resume onto. Start the file again rather than retrying a
                # resume it has already declined.
                part.write_bytes(b'')
                grew = True
            stalled = 0 if grew else stalled + 1
            if attempt == _CURL_ATTEMPTS or stalled >= 2:
                part.unlink(missing_ok=True)
                return False
        except (subprocess.SubprocessError, OSError):
            part.unlink(missing_ok=True)
            return False
    if not (part.exists() and part.stat().st_size > 0):
        part.unlink(missing_ok=True)
        return False
    os.replace(part, out)
    return True


class ErddapPoint(NamedTuple):
    """One ERDDAP griddap ``.csv`` point response: the node the nearest-node
    selectors landed on (``lat``/``lon``, ``None`` when the body names no
    such column), the time step read (``time``, its ISO 8601 UTC stamp, e.g.
    ``'2020-01-01T00:00:00Z'``; ``None`` for a grid with no time axis), and
    the requested variable there (``value``, the last column; ``NaN`` when
    missing or when the service returned no data row)."""

    lat: Optional[float]
    lon: Optional[float]
    time: Optional[str]
    value: float


def erddap_point(body: str) -> ErddapPoint:
    """Parse an ERDDAP griddap ``.csv`` point response (a header row, a units
    row, then one data row) into an :class:`ErddapPoint`."""
    rows = [ln for ln in body.splitlines() if ln.strip()]
    if len(rows) < 3:
        return ErddapPoint(None, None, None, np.nan)
    head = [h.strip().lower() for h in rows[0].split(',')]
    cells = [c.strip() for c in rows[-1].split(',')]
    try:
        value = float(cells[-1])
    except (ValueError, IndexError):
        value = np.nan
    time = (cells[head.index('time')] or None
            if 'time' in head and head.index('time') < len(cells) else None)
    try:
        lat = float(cells[head.index('latitude')])
        lon = float(cells[head.index('longitude')])
    except (ValueError, IndexError):
        return ErddapPoint(None, None, time, value)
    return ErddapPoint(lat, ((lon + 180.0) % 360.0) - 180.0, time, value)


def checked_member_size(
    declared_size: int, name: str, *, max_bytes: int = MAX_MEMBER_BYTES,
) -> int:
    """Validate an archive member's declared uncompressed size against a cap.

    Tar/zip headers carry the uncompressed size, so a decompression bomb can be
    rejected *before* it is read into memory. Returns the size on success;
    raises :class:`DataFetchError` if it exceeds ``max_bytes`` or is negative.
    """
    if declared_size is None or declared_size < 0 or declared_size > max_bytes:
        raise DataFetchError(
            f"Archive member {name!r} declares {declared_size} uncompressed "
            f"bytes, over the {max_bytes}-byte cap (possible decompression bomb).",
            remediation="The upstream archive may be corrupt or hostile; verify "
                        "the download source, or raise the cap if it is trusted.",
        )
    return declared_size


def _retry_after(exc: urllib.error.HTTPError) -> float:
    """Seconds to wait before a retry, from the ``Retry-After`` header.

    A missing or non-numeric header (it may also be an HTTP-date) falls back to
    1.5 s. The result is clamped into ``[1, _MAX_BACKOFF_S]``: the floor keeps a
    ``Retry-After: 0`` from becoming a hot retry loop, and the ceiling keeps a
    host's multi-hour cool-off from hanging the fetch.
    """
    header = exc.headers.get('Retry-After') if exc.headers else None
    try:
        wait = float(header)
    except (TypeError, ValueError):
        wait = 1.5
    return min(max(wait, 1.0), _MAX_BACKOFF_S)


def erddap_griddap_url(base_url: str, dataset: str, var: str, when,
                       lat: float, lon: float, *, level: float) -> str:
    """ERDDAP griddap CSV URL for ``var`` at the nearest time/level/lat/lon cell.

    Both served grids uacpy reads carry a singleton vertical axis between time
    and latitude — NBS winds at 10 m, WW3 at the 0 m surface — so ``level``
    names that node. The ``[(...)]`` value selectors snap each axis to its
    nearest node, and the longitude axis is [0, 360).
    """
    from uacpy.core.geo import parse_date
    constraint = (f"{var}[({parse_date(when)}T00:00:00Z)][({level})]"
                  f"[({lat})][({lon % 360.0})]")
    query = urllib.parse.quote(constraint, safe='[]():.,-TZ')
    return f"{base_url}/{dataset}.csv?{query}"
