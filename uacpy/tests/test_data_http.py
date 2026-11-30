"""Tests for the shared HTTP layer retry/backoff (uacpy.data._http)."""

import errno
import functools
import http.client
import pathlib
import socket
import ssl
import urllib.error
import urllib.request

import pytest

from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import _http
from uacpy.data._chain import raise_substantive


class _FakeResp:
    headers = {}                      # mirror a real urllib response

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, amt=-1):           # real responses accept a byte count
        return b'OK'


def test_retries_on_429_then_succeeds(monkeypatch):
    calls = {'n': 0}

    def fake_urlopen(req, timeout=None):
        calls['n'] += 1
        if calls['n'] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, 'Too Many Requests',
                                         {'Retry-After': '1'}, None)
        return _FakeResp()

    monkeypatch.setattr(_http.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda s: None)   # no real wait
    assert _http.http_get('http://x') == b'OK'
    assert calls['n'] == 2                                     # retried once


def test_every_request_carries_the_one_user_agent(monkeypatch):
    """USER_AGENT is the one User-Agent of every module: the default of
    http_get, so a caller that names none sends it too."""
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req.get_header('User-agent'))
        return _FakeResp()

    monkeypatch.setattr(_http.urllib.request, 'urlopen', fake_urlopen)
    _http.http_get('http://x')
    _http.http_get('http://x', user_agent='other')
    assert sent == [_http.USER_AGENT, 'other']


@pytest.mark.parametrize('failure', [
    lambda: ssl.SSLEOFError(8, 'EOF occurred in violation of protocol'),
    lambda: http.client.LineTooLong('header line'),
    lambda: http.client.BadStatusLine('HTTP/1.1 ???')],
    ids=['SSLEOFError', 'LineTooLong', 'BadStatusLine'])
def test_a_failure_while_reading_the_response_is_a_data_fetch_error(
        monkeypatch, failure):
    """getresponse()/read() errors reach http_get unwrapped by urllib; they
    leave it typed, so a source chain moves on, and are not retried."""
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(1)
        raise failure()

    monkeypatch.setattr(_http.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda s: None)
    with pytest.raises(DataFetchError, match='Could not read the response'):
        _http.http_get('http://x')
    assert len(calls) == 1


def test_raises_after_retries_exhausted(monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, 'Too Many', {}, None)

    monkeypatch.setattr(_http.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda s: None)
    with pytest.raises(DataFetchError, match='429'):
        _http.http_get('http://x')


def test_non_retry_code_fails_fast(monkeypatch):
    calls = {'n': 0}

    def fake_urlopen(req, timeout=None):
        calls['n'] += 1
        raise urllib.error.HTTPError(req.full_url, 400, 'Bad Request', {}, None)

    monkeypatch.setattr(_http.urllib.request, 'urlopen', fake_urlopen)
    with pytest.raises(DataFetchError, match='400'):
        _http.http_get('http://x')
    assert calls['n'] == 1                                     # no retry on 400


def test_retry_after_parsing():
    err = urllib.error.HTTPError('http://x', 429, 'x', {'Retry-After': '3'}, None)
    assert _http._retry_after(err, 0) == 3.0
    err3 = urllib.error.HTTPError('http://x', 429, 'x', {'Retry-After': '999'}, None)
    assert _http._retry_after(err3, 0) == _http._MAX_BACKOFF_S    # capped
    err0 = urllib.error.HTTPError('http://x', 429, 'x', {'Retry-After': '0'}, None)
    assert _http._retry_after(err0, 3) == 1.0                  # floored


@pytest.mark.parametrize('headers, sleeps', [
    ({}, [1.5, 3.0, 6.0, 8.0]),
    ({'Retry-After': 'Wed, 21 Oct 2026 07:28:00 GMT'}, [1.5, 3.0, 6.0, 8.0]),
    ({'Retry-After': '2'}, [2.0, 2.0, 2.0, 2.0]),
], ids=['no-header', 'http-date-header', 'seconds-header'])
def test_an_unavailable_status_backs_off_as_a_transport_failure_does(
        monkeypatch, headers, sleeps):
    """A 503 that names no wait in seconds is retried on the exponential
    ladder of the transport branch, 18.5 s over the four retries, so an
    outage of several seconds is outlasted; a Retry-After in seconds is the
    server's own wait and is kept."""
    waits = []

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 503,
                                     'Service Unavailable', headers, None)

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.time, 'sleep', waits.append)
    with pytest.raises(DataFetchError, match='HTTP 503'):
        _http.http_get('http://x')
    assert waits == sleeps


@pytest.mark.parametrize('status, unavailable', [
    (503, True), (429, True), (500, True), (404, False)])
def test_a_given_up_request_says_whether_the_server_was_unavailable(
        monkeypatch, status, unavailable):
    """``unavailable_status`` tells a request the service could not serve
    now (429 / 5xx through every retry) from one it refused for good, so a
    paged download knows which page is worth asking for again."""
    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, status, 'x', {}, None)

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda s: None)
    with pytest.raises(DataFetchError, match=f'HTTP {status}') as raised:
        _http.http_get('http://x')
    assert _http.unavailable_status(raised.value) == (status if unavailable
                                                      else None)


def test_a_transport_failure_is_not_an_unavailable_status():
    assert _http.unavailable_status(
        _http.ServiceUnreachableError('Could not reach http://x.')) is None


@pytest.mark.parametrize('url', ['file:///etc/passwd', 'ftp://h/x', '/etc/passwd'])
def test_non_http_scheme_rejected_before_urlopen(url, monkeypatch):
    # The guard must fire before urlopen is ever reached (no local-file read).
    def boom(*a, **k):                       # pragma: no cover - must not run
        raise AssertionError('urlopen should not be called')
    monkeypatch.setattr(_http.urllib.request, 'urlopen', boom)
    with pytest.raises(DataFetchError, match='http/https'):
        _http.http_get(url)


class _SizedResp(_FakeResp):
    def __init__(self, body, content_length=None):
        self._body = body
        self.headers = {} if content_length is None else {
            'Content-Length': str(content_length)}

    def read(self, amt=-1):
        return self._body[:amt] if amt and amt >= 0 else self._body


def test_size_cap_rejects_oversize_body(monkeypatch):
    monkeypatch.setattr(_http.urllib.request, 'urlopen',
                        lambda req, timeout=None: _SizedResp(b'x' * 50))
    with pytest.raises(DataFetchError, match='cap'):
        _http.http_get('http://x', max_bytes=10)


def test_size_cap_rejects_oversize_content_length(monkeypatch):
    monkeypatch.setattr(_http.urllib.request, 'urlopen',
                        lambda req, timeout=None: _SizedResp(b'x', content_length=10000))
    with pytest.raises(DataFetchError, match='cap'):
        _http.http_get('http://x', max_bytes=100)


def test_size_cap_passes_within_limit(monkeypatch):
    monkeypatch.setattr(_http.urllib.request, 'urlopen',
                        lambda req, timeout=None: _SizedResp(b'hello'))
    assert _http.http_get('http://x', max_bytes=100) == b'hello'


def test_checked_member_size_caps_bomb():
    assert _http.checked_member_size(100, 'a.tif', max_bytes=1000) == 100
    with pytest.raises(DataFetchError, match='decompression bomb'):
        _http.checked_member_size(2000, 'a.tif', max_bytes=1000)
    with pytest.raises(DataFetchError, match='decompression bomb'):
        _http.checked_member_size(-1, 'a.tif', max_bytes=1000)


def test_raise_substantive_rejects_an_empty_error_list():
    # errors[-1] on an empty chain raised IndexError with no remediation.
    with pytest.raises(ConfigurationError, match='No data source was tried'):
        raise_substantive([])


_INSTALL = "Run `./install.sh --data gebco` from the uacpy repository root."
_NETWORK = "Check network connectivity."


def _missing_then(*live):
    from uacpy.data._cache import MissingCacheError
    return [MissingCacheError('Offline gebco data not found.',
                              remediation=_INSTALL), *live]


@pytest.mark.parametrize('errors, remediation', [
    # Nothing was reached: installing the data is a fix too.
    (lambda: _missing_then(_http.ServiceUnreachableError(
        'Could not reach x.', remediation=_NETWORK)),
     f"{_NETWORK}\nOr install the data offline: {_INSTALL}"),
    # A live service answered about the data: its own remedy only.
    (lambda: _missing_then(DataFetchError('On land.',
                                          remediation='Move offshore.')),
     'Move offshore.'),
    (lambda: _missing_then(
        _http.ServiceUnreachableError('Could not reach x.',
                                      remediation=_NETWORK),
        DataFetchError('On land.', remediation='Move offshore.')),
     _NETWORK),
    # A refusal of the call, not a missing install, adds nothing.
    (lambda: [ConfigurationError('Needs date=.', remediation='Pass date=.'),
              _http.ServiceUnreachableError('Could not reach x.',
                                            remediation=_NETWORK)],
     _NETWORK),
], ids=['unreachable', 'answered', 'mixed', 'not-a-cache-miss'])
def test_an_unreachable_chain_names_the_missing_install(errors, remediation):
    with pytest.raises(DataFetchError, match='On land|Could not reach') \
            as raised:
        raise_substantive(errors())
    assert raised.value.remediation == remediation


def test_fetch_bathy_offline_with_no_grid_names_the_install(tmp_path,
                                                           monkeypatch):
    """No GEBCO grid and OpenTopoData unreachable: the error says both how
    to reach the network and how to install the grid."""
    from uacpy import data
    from uacpy.data import _cache, bathymetry
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()

    def unreachable(url, **kwargs):
        raise _http.ServiceUnreachableError(f'Could not reach {url}.',
                                            remediation=_NETWORK)
    monkeypatch.setattr(bathymetry, 'http_get', unreachable)
    with pytest.raises(_http.ServiceUnreachableError,
                       match='Could not reach') as raised:
        data.fetch_bathy((45.6, -6.2))
    assert raised.value.remediation.startswith(_NETWORK)
    assert './install.sh --data gebco' in raised.value.remediation


def test_a_refused_connection_gets_one_quick_retry_not_the_ladder():
    """ECONNREFUSED is the remote answering instantly with a rejection, so
    the fetch makes one quick second attempt and raises — the exponential
    ladder is for flakes that need time (resets, timeouts, 5xx), and
    against a down host its sleeps multiply across every grid of a
    multi-file build. Port 9 (discard) is closed on any test host, so the
    refusal is local and immediate."""
    import time as _time
    t0 = _time.monotonic()
    with pytest.raises(DataFetchError, match='after 1 retries'):
        _http.http_get('http://127.0.0.1:9/grid.tif', timeout=10.0)
    assert _time.monotonic() - t0 < 5.0


@pytest.mark.parametrize('failure, sleeps', [
    (lambda: urllib.error.URLError(socket.gaierror(
        socket.EAI_AGAIN, 'Temporary failure in name resolution')), [1.0]),
    (lambda: urllib.error.URLError(ConnectionResetError(
        errno.ECONNRESET, 'reset')), [1.5, 3.0, 6.0, 8.0]),
], ids=['resolver-eai-again', 'connection-reset'])
def test_a_temporary_resolver_failure_gets_one_quick_retry(
        monkeypatch, failure, sleeps):
    """A host without a network answers every lookup with EAI_AGAIN at
    once, so an offline 'auto' chain would pay the 18.5 s ladder per live
    URL before reaching its cache; the resolver failure gets the single
    quick retry a refusal gets, while a reset keeps the full ladder."""
    waits = []

    def urlopen(request, timeout=None):
        raise failure()

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.time, 'sleep', waits.append)
    with pytest.raises(_http.ServiceUnreachableError, match='Could not reach'):
        _http.http_get('http://example.invalid/x', timeout=5.0)
    assert waits == sleeps


class TestAHostThatDoesNotResolveFailsAtOnce:
    def test_no_retry_ladder_on_a_permanent_dns_failure(self):
        import time
        from uacpy.data._http import http_get
        from uacpy.core.exceptions import DataFetchError
        t0 = time.monotonic()
        with pytest.raises(DataFetchError,
                           match='Could not resolve the host') as info:
            http_get('http://no-such-host.invalid/grid.nc', timeout=5.0,
                     source='test')
        elapsed = time.monotonic() - t0
        if 'retries' in str(info.value):
            pytest.skip("resolver reported a temporary failure (offline?), "
                        "which stays on the retry ladder")
        assert 'resolve' in str(info.value)
        assert elapsed < 5.0, elapsed


def test_chain_any_walks_reason_and_cause_and_survives_a_cycle():
    """Both classifiers share one walker now. It follows ``URLError.reason``
    and ``__cause__``, and the ``seen`` set stops a self-referential chain
    from looping forever."""
    import socket
    import urllib.error
    from uacpy.data._http import _chain_any

    inner = socket.gaierror(socket.EAI_NONAME, 'Name or service not known')
    via_reason = urllib.error.URLError(inner)
    assert _chain_any(via_reason, lambda e: isinstance(e, socket.gaierror))

    outer = RuntimeError('wrapped')
    outer.__cause__ = inner
    assert _chain_any(outer, lambda e: isinstance(e, socket.gaierror))
    assert not _chain_any(outer, lambda e: isinstance(e, ZeroDivisionError))

    loop = RuntimeError('self')
    loop.__cause__ = loop
    assert not _chain_any(loop, lambda e: isinstance(e, socket.gaierror))
    assert _chain_any(loop, lambda e: isinstance(e, RuntimeError))


def test_both_classifiers_discriminate_through_the_shared_walker():
    """EAI_AGAIN stays transient; a non-refused errno stays non-refused."""
    import errno as _errno
    import socket
    import urllib.error
    from uacpy.data._http import (_is_connection_refused,
                                  _is_permanent_dns_failure)

    permanent = urllib.error.URLError(
        socket.gaierror(socket.EAI_NONAME, 'no such host'))
    transient = urllib.error.URLError(
        socket.gaierror(socket.EAI_AGAIN, 'try again'))
    assert _is_permanent_dns_failure(permanent)
    assert not _is_permanent_dns_failure(transient)
    assert not _is_connection_refused(permanent)

    refused = urllib.error.URLError(ConnectionRefusedError(
        _errno.ECONNREFUSED, 'refused'))
    timed_out = urllib.error.URLError(OSError(_errno.ETIMEDOUT, 'timed out'))
    assert _is_connection_refused(refused)
    assert not _is_connection_refused(timed_out)
    assert not _is_permanent_dns_failure(refused)


@pytest.mark.parametrize('failure, attempts', [
    # The connection never opened: urlopen wraps it in URLError.
    (lambda: urllib.error.URLError(TimeoutError('timed out')), 1),
    (lambda: urllib.error.URLError(OSError(errno.ETIMEDOUT, 'timed out')), 1),
    # The connection opened and the response was slow: the ladder stands.
    (lambda: TimeoutError('timed out'), _http._MAX_RETRIES + 1),
], ids=['connect-timeout', 'connect-etimedout', 'read-timeout'])
def test_a_connection_that_does_not_open_costs_one_timeout(
        monkeypatch, failure, attempts):
    """A host that drops packets would otherwise cost 5 timeouts plus
    18.5 s of back-off per URL; only the connect phase skips the ladder."""
    calls = []

    def urlopen(request, timeout=None):
        calls.append(timeout)
        raise failure()

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda s: None)
    with pytest.raises(DataFetchError, match='Could not reach'):
        _http.http_get('http://192.0.2.1/x', timeout=120.0)
    assert len(calls) == attempts


# ── curl_download resumes a broken transfer ────────────────────────────────


def _fake_curl(script, log):
    """A ``subprocess.run`` that plays ``script`` and writes like curl would.

    Each entry is the number of bytes that attempt manages to write before it
    raises, or ``None`` for an attempt that completes. ``-C -`` appends, its
    absence truncates — which is the whole behaviour under test.
    """
    import subprocess as sp

    payload = bytes(range(256)) * 64

    def run(command, **kwargs):
        log.append(list(command))
        out = pathlib.Path(command[command.index('-o') + 1])
        resuming = '-C' in command
        have = out.stat().st_size if resuming and out.exists() else 0
        wrote = script.pop(0)
        chunk = payload[have:] if wrote is None else payload[have:have + wrote]
        with open(out, 'ab' if resuming else 'wb') as handle:
            handle.write(chunk)
        if wrote is not None:
            raise sp.CalledProcessError(18, command)
        return sp.CompletedProcess(command, 0)

    return run, payload


def test_a_broken_transfer_is_resumed_rather_than_restarted(tmp_path,
                                                            monkeypatch):
    """The bug: curl fixes the ``-C -`` offset when it starts, so an internal
    ``--retry`` restarts there and discards what the failed attempt wrote."""
    log = []
    run, payload = _fake_curl([4000, 6000, None], log)
    monkeypatch.setattr(_http.shutil, 'which', lambda _: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', run)
    out = tmp_path / 'grid.nc'

    assert _http.curl_download('https://example.invalid/g.nc', out,
                               timeout=30.0, verbose=False) is True
    assert out.read_bytes() == payload, "the grid arrived corrupt"
    assert len(log) == 3, "the transfer was not retried to completion"
    assert '-C' not in log[0], "the first attempt has nothing to resume onto"
    assert all('-C' in command for command in log[1:]), (
        "a later attempt restarted the transfer instead of resuming it")
    assert not any('--retry' in command for command in log), (
        "--retry is back: curl's internal retry discards the partial file")


def test_a_host_that_refuses_ranges_gets_the_file_from_byte_zero(
        tmp_path, monkeypatch):
    """curl exit 33 is "this server does not do byte ranges". Retrying the
    resume it just refused only repeats the refusal, so the file restarts."""
    import subprocess as sp
    log = []
    payload = b'x' * 500
    state = {'attempt': 0}

    def run(command, **kwargs):
        log.append(list(command))
        out = pathlib.Path(command[command.index('-o') + 1])
        state['attempt'] += 1
        if state['attempt'] == 1:
            out.write_bytes(payload[:100])
            raise sp.CalledProcessError(18, command)
        if state['attempt'] == 2:
            raise sp.CalledProcessError(33, command)   # refuses the range
        assert '-C' not in command, "resumed onto a host that refuses ranges"
        out.write_bytes(payload)
        return sp.CompletedProcess(command, 0)

    monkeypatch.setattr(_http.shutil, 'which', lambda _: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', run)
    out = tmp_path / 'grid.nc'
    assert _http.curl_download('https://example.invalid/g.nc', out,
                               timeout=30.0, verbose=False) is True
    assert out.read_bytes() == payload
    assert '-C' in log[1], "the second attempt should have tried to resume"


def test_two_attempts_without_progress_give_up_and_drop_the_partial(
        tmp_path, monkeypatch):
    """A resume that keeps failing at the same offset is not going to finish;
    spending the whole attempt budget on it only multiplies the timeout."""
    import subprocess as sp
    log = []

    def run(command, **kwargs):
        log.append(list(command))
        out = pathlib.Path(command[command.index('-o') + 1])
        if len(log) == 1:
            out.write_bytes(b'y' * 200)
        raise sp.CalledProcessError(18, command)

    monkeypatch.setattr(_http.shutil, 'which', lambda _: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', run)
    out = tmp_path / 'grid.nc'
    assert _http.curl_download('https://example.invalid/g.nc', out,
                               timeout=30.0, verbose=False) is False
    assert not out.exists(), "a failed download left a file for the cache"
    assert len(log) == 3, (
        f"gave up after {len(log)} attempts; expected the first, then two "
        f"that make no progress")
    assert not list(tmp_path.glob('*')), "the staging file was left behind"


# ── every static-grid downloader takes an address override ─────────────────


class _Recorded(Exception):
    """Raised by a stubbed transport once it has recorded its address."""


#: One row per cache filler — the nine ``download_*_db`` fetchers and the
#: coastline downloader behind the map plotters: the module that defines it,
#: the keyword it takes an address on, and the transport attributes to stub. A
#: fetcher that imports its transport inside the function body reaches it
#: through ``uacpy.data._http``, so that is where the stub goes; the rest
#: bind it at module scope and take the stub in their own namespace.
_ADDRESS_OVERRIDES = [
    ('uacpy.data.crust1_local', 'download_crust1_db', 'url',
     [('uacpy.data.crust1_local', 'http_get')]),
    ('uacpy.data.globsed_local', 'download_globsed_db', 'url',
     [('uacpy.data.globsed_local', 'download_grid_file')]),
    ('uacpy.data.graw_local', 'download_graw_db', 'url',
     [('uacpy.data._http', 'download_grid_file')]),
    ('uacpy.data.glodap_local', 'download_glodap_db', 'url',
     [('uacpy.data._http', 'curl_download')]),
    ('uacpy.data.diesing_local', 'download_diesing_db', 'url',
     [('uacpy.data._http', 'curl_download')]),
    ('uacpy.data.sediment_db', 'download_sediment_db', 'url',
     [('uacpy.data.sediment_db', 'http_get')]),
    ('uacpy.data.wind_local', 'download_wind_db', 'url',
     [('uacpy.data._http', 'curl_download')]),
    ('uacpy.data.emodnet_local', 'download_emodnet_db', 'base_url',
     [('uacpy.data.emodnet_local', 'http_get')]),
    ('uacpy.data.seaice_local', 'download_seaice_db', 'base_url',
     [('uacpy.data.seaice_local', 'http_get')]),
    # Not a ``_db`` name and not in ``uacpy.data``, but the same contract: it
    # fills the offline cache the map plotters read, so it is pinned with its
    # nine siblings rather than on its own where the next one would be missed.
    ('uacpy.visualization.basemap', 'download_coastline', 'url',
     [('uacpy.visualization.basemap', 'http_get')]),
]

_MIRROR = 'https://mirror.invalid/somewhere'


def _stub_transports(monkeypatch, targets, seen):
    import importlib

    def record(*args, **kwargs):
        # The address is the first argument that looks like one: these
        # transports take it first (``http_get``, ``curl_download``) or second
        # (``download_grid_file``, behind the dataset name).
        address = next((a for a in args if isinstance(a, str) and '://' in a),
                       kwargs.get('url'))
        seen.append(address)
        raise _Recorded(address)

    for module_name, attr in targets:
        monkeypatch.setattr(importlib.import_module(module_name), attr, record)


@pytest.mark.parametrize(
    'module_name,func_name,keyword,targets', _ADDRESS_OVERRIDES,
    ids=[row[1] for row in _ADDRESS_OVERRIDES])
def test_every_downloader_fetches_the_address_it_is_given(
        module_name, func_name, keyword, targets, tmp_path, monkeypatch):
    """The address a caller passes is the address that is requested.

    A publisher that moves, a site that 403s every path, a hung service: each
    is a fetcher pinned to one hostname with no way past it except editing the
    package. Every one of them therefore takes ``url=`` (or ``base_url=``
    where it builds many requests from a directory tree), and this drives all
    ten, because forwarding the keyword is exactly the step that is easy to
    add to a signature and forget in the body — ``download_coastline`` had the
    signature of the other nine and no override at all.
    """
    import importlib

    module = importlib.import_module(module_name)
    seen = []
    _stub_transports(monkeypatch, targets, seen)
    # tifffile/shapely are imported before the first fetch by two of these.
    if func_name == 'download_seaice_db':
        pytest.importorskip('tifffile')
    if func_name == 'download_emodnet_db':
        pytest.importorskip('shapely')

    with pytest.raises(
            (_Recorded, DataFetchError),
            match=r'https://mirror\.invalid/|No NSIDC sea-ice grids'):
        getattr(module, func_name)(
            cache_dir=str(tmp_path / func_name),
            **{keyword: f'{_MIRROR}/{func_name}.bin'})

    assert seen, f"{func_name} reached no transport"
    assert seen[0].startswith(_MIRROR), (
        f"{func_name} ignored {keyword}= and fetched {seen[0]!r}")


def test_the_override_table_covers_every_downloader():
    """The sweep itself: a new cache filler must be listed here, or the
    parametrisation above silently stops covering the package.

    Two namespaces, because the cache is filled from two: the ``download_*_db``
    fetchers in ``uacpy.data``, and ``download_coastline`` in
    ``uacpy.visualization``, which caches the land polygons every map plotter
    draws. Looking only at ``uacpy.data`` is what let that one ship with no
    ``url=`` at all while its nine siblings had one.
    """
    import uacpy.data as data
    import uacpy.visualization as viz

    fetchers = {name for name in data.__all__
                if name.startswith('download_') and name.endswith('_db')}
    fetchers |= {name for name in viz.__all__ if name.startswith('download_')}
    assert fetchers == {row[1] for row in _ADDRESS_OVERRIDES}


@pytest.mark.parametrize('url', ['file:///etc/passwd', 'ftp://h/x', '/etc/passwd'])
def test_curl_refuses_a_non_http_address_too(url, tmp_path, monkeypatch):
    """``curl -fL`` reads ``file://`` and speaks ftp as happily as urlopen, and
    the large grids take the curl path, so the guard that blocks local-file
    disclosure has to sit on both transports."""
    def boom(*a, **k):                    # pragma: no cover - must not run
        raise AssertionError('curl should not be launched')
    monkeypatch.setattr(_http.shutil, 'which', lambda _: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', boom)
    with pytest.raises(DataFetchError, match='http/https'):
        _http.curl_download(url, tmp_path / 'out.bin', timeout=5.0,
                            verbose=False)


@pytest.mark.parametrize('scheme', ['ftp', 'file'])
def test_a_redirect_that_lands_outside_http_returns_no_bytes(scheme,
                                                             monkeypatch):
    """The address is checked; so is where it ends up.

    Python's own ``HTTPRedirectHandler`` follows a 302 into ``ftp://`` (it
    excludes only schemes outside http/https/ftp), so a host at a permitted
    https address could answer with a redirect into the very scheme
    ``_ALLOWED_SCHEMES`` exists to forbid. The final URL is checked before any
    byte is read.
    """
    class _Redirected(_FakeResp):
        url = f'{scheme}://example.invalid/g.nc'

        def read(self, amt=-1):          # pragma: no cover - must not run
            raise AssertionError('the body was read from ' + self.url)

    monkeypatch.setattr(_http.urllib.request, 'urlopen',
                        lambda req, timeout=None: _Redirected())
    with pytest.raises(DataFetchError, match='http/https'):
        _http.http_get('https://example.invalid/g.nc')


def test_curl_is_told_which_schemes_a_redirect_may_use(tmp_path, monkeypatch):
    """The same rule on the other transport, where it is argv rather than a
    handler: without ``--proto-redir`` curl follows ftp on a redirect."""
    log = []

    def run(command, **kwargs):
        log.append(list(command))
        raise RuntimeError('stop after argv capture')

    monkeypatch.setattr(_http.shutil, 'which', lambda _: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='stop after argv capture'):
        _http.curl_download('https://example.invalid/g.nc', tmp_path / 'g.nc',
                            timeout=5.0, verbose=False)
    argv = log[0]
    assert '--proto-redir' in argv
    assert argv[argv.index('--proto-redir') + 1] == '=http,https'
    assert argv[argv.index('--proto') + 1] == '=http,https'



# ── one invalidation rule for every cache filler ──────────────────────────


def _download_functions():
    """``(module, function)`` for every ``download_*_db`` in ``uacpy.data``."""
    import ast
    from pathlib import Path
    root = Path(_http.__file__).parent
    for path in sorted(root.glob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if (isinstance(node, ast.FunctionDef)
                    and node.name.startswith('download_')
                    and node.name.endswith('_db')):
                yield path.stem, node


def test_every_download_drops_every_data_memo():
    """A download ends with ``_cache.invalidate_grids()`` (directly, or
    through ``download_grid_file``, which calls it), so the next read of any
    backend reopens what is on disk: one rule, rather than each fetcher
    clearing only its own memo."""
    import ast
    found, missing = [], []
    for module, node in _download_functions():
        found.append(node.name)
        calls = {ast.unparse(c.func) for c in ast.walk(node)
                 if isinstance(c, ast.Call)}
        if not calls & {'_cache.invalidate_grids', 'download_grid_file'}:
            missing.append(f'{module}.{node.name}')
    assert len(found) >= 9, found
    assert not missing, missing


def _archive(kind, member, body):
    """The bytes of a zip or tar.gz holding ``body`` as ``member`` beside an
    unrelated file."""
    import io
    import tarfile
    import zipfile
    buf = io.BytesIO()
    if kind == 'zip':
        with zipfile.ZipFile(buf, 'w') as zf:
            zf.writestr('README.txt', b'x')
            zf.writestr('nested/' + member, body)
    else:
        with tarfile.open(fileobj=buf, mode='w:gz') as tf:
            for name, data in (('README.txt', b'x'), ('nested/' + member, body)):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize('kind', ['zip', 'tar'])
def test_download_member_writes_the_named_member_of_either_archive(
        kind, tmp_path, monkeypatch):
    """The member is found by its base name at any depth of a zip or a
    tar.gz, written to ``out``, and the staged archive is deleted."""
    blob = _archive(kind, 'grid.nc', b'THE-GRID')
    monkeypatch.setattr(_http, 'curl_download', lambda *a, **kw: False)
    monkeypatch.setattr(_http, 'http_get', lambda url, **kw: blob)
    out = _http.download_member('demo', 'https://example.invalid/a',
                                'grid.nc', tmp_path / 'grid.nc')
    assert out.read_bytes() == b'THE-GRID'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['grid.nc']


@pytest.mark.parametrize('kind', ['zip', 'tar'])
def test_download_member_refuses_an_archive_without_the_member(
        kind, tmp_path, monkeypatch):
    blob = _archive(kind, 'other.nc', b'x')
    monkeypatch.setattr(_http, 'curl_download', lambda *a, **kw: False)
    monkeypatch.setattr(_http, 'http_get', lambda url, **kw: blob)
    with pytest.raises(DataFetchError, match='demo archive has no grid.nc'):
        _http.download_member('demo', 'https://example.invalid/a',
                              'grid.nc', tmp_path / 'grid.nc')
    assert not (tmp_path / 'grid.nc').exists()


def test_a_download_drops_the_memos_of_every_backend(tmp_path, monkeypatch):
    """Filling one dataset drops what every other backend holds too: the
    diesing download empties the sediment and EMODnet memos."""
    from uacpy.data import diesing_local, emodnet_local, sediment_db
    blob = _archive('zip', diesing_local.RASTER_FILE, _tiff())
    monkeypatch.setattr(_http, 'curl_download', lambda *a, **kw: False)
    monkeypatch.setattr(_http, 'http_get', lambda url, **kw: blob)
    memos = [diesing_local._model.memo, sediment_db._samples.memo,
             emodnet_local._index.memo]
    try:
        for memo in memos:
            memo['sentinel-root'] = object()
        diesing_local.download_diesing_db(cache_dir=str(tmp_path))
        assert [dict(m) for m in memos] == [{}, {}, {}]
    finally:
        for memo in memos:
            memo.pop('sentinel-root', None)


# ── a download is checked for its format before it is installed ───────────

#: What a server in maintenance, a CDN or a network login page serves with
#: status 200 in place of the file.
_ERROR_PAGE = (b"<html><body><h1>Service temporarily unavailable</h1>"
               b"</body></html>\n")
_URL = 'https://x.invalid/f'


@functools.lru_cache(maxsize=None)
def _netcdf(data_model='NETCDF4'):
    """The bytes of a NetCDF file of that data model holding one 64 x 64
    variable."""
    import tempfile
    import netCDF4
    import numpy as np
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / 'grid.nc'
        ds = netCDF4.Dataset(path, 'w', format=data_model)
        ds.createDimension('y', 64)
        ds.createDimension('x', 64)
        ds.createVariable('z', 'f4', ('y', 'x'))[:] = np.arange(
            4096.0).reshape(64, 64)
        ds.close()
        return path.read_bytes()


@functools.lru_cache(maxsize=None)
def _tiff():
    """The bytes of a TIFF image of 64 x 64 pixels."""
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.new('F', (64, 64)).save(buffer, format='TIFF')
    return buffer.getvalue()


def _noise(size=40000):
    """Bytes no compressor shortens, so a cut lands inside them."""
    import numpy as np
    return np.random.default_rng(0).bytes(size)


def _plain_tar(member, body):
    import io
    import tarfile
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tf:
        info = tarfile.TarInfo(member)
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


def _first_half(body):
    return body[:len(body) // 2]


class _Body:
    """A ``urlopen`` reply carrying ``body`` with status 200."""

    def __init__(self, body):
        self._body = body
        self.headers = {'Content-Length': str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount=-1):
        return self._body


def _serve(monkeypatch, body, *, curl=False):
    """Every request is answered 200 with ``body`` and its own length:
    through urllib (no curl on the host), or through a curl that writes it
    and exits 0."""
    monkeypatch.setattr(_http.urllib.request, 'urlopen',
                        lambda request, timeout=None: _Body(body))
    monkeypatch.setattr(_http.time, 'sleep', lambda seconds: None)
    if not curl:
        monkeypatch.setattr(_http.shutil, 'which', lambda name: None)
        return

    def run(command, **kwargs):
        pathlib.Path(command[command.index('-o') + 1]).write_bytes(body)

    monkeypatch.setattr(_http.shutil, 'which', lambda name: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', run)


def _files_under(root):
    return sorted(str(p.relative_to(root)) for p in pathlib.Path(root).rglob('*')
                  if p.is_file())


#: Files the library that reads their format opens, by a short name: the
#: format asked for, and what builds the body.
_GENUINE = {
    'netcdf4': ('netcdf', _netcdf),
    'netcdf-classic': ('netcdf', lambda: _netcdf('NETCDF3_CLASSIC')),
    'netcdf-64bit-offset': ('netcdf',
                            lambda: _netcdf('NETCDF3_64BIT_OFFSET')),
    'netcdf-64bit-data': ('netcdf', lambda: _netcdf('NETCDF3_64BIT_DATA')),
    # HDF5 lets a file begin with a block of the user's own bytes, 512 or a
    # power of two above it, before the superblock.
    'netcdf4-behind-a-user-block': ('netcdf', lambda: bytes(512) + _netcdf()),
    'netcdf4-behind-a-text-user-block': (
        'netcdf', lambda: b'{"title": "x"}'.ljust(512) + _netcdf()),
    'tiff': ('tiff', _tiff),
    'zip': ('archive', lambda: _archive('zip', 'grid.nc', _netcdf())),
    'zip-behind-leading-bytes': (
        'archive',
        lambda: b'#!/bin/sh\n' + _archive('zip', 'grid.nc', _netcdf())),
    'tar-gz': ('archive', lambda: _archive('tar', 'grid.nc', _netcdf())),
    'tar': ('archive', lambda: _plain_tar('grid.nc', _netcdf())),
}


def _as_checked(tmp_path, kind, body):
    """What a download hands the check: the staged file, and for an archive
    the body a downloader holds in memory as well."""
    staged = tmp_path / 'staged'
    staged.write_bytes(body)
    return [staged, body] if kind == 'archive' else [staged]


@pytest.mark.parametrize('name', list(_GENUINE))
def test_a_file_the_library_that_reads_it_opens_passes(name, tmp_path):
    kind, build = _GENUINE[name]
    for data in _as_checked(tmp_path, kind, build()):
        assert _http.checked_format(data, kind, url=_URL) is data


#: Bodies that are no file of any binary format, by a short name.
_NOT_DATA = {'html': _ERROR_PAGE, 'doctype': b'<!DOCTYPE html><html></html>',
             'json-error': b'{"error": "rate limit exceeded"}', 'empty': b'',
             'two-bytes': b'CD'}


@pytest.mark.parametrize('kind', ['netcdf', 'tiff', 'archive'])
@pytest.mark.parametrize('arrived', list(_NOT_DATA))
def test_a_body_of_another_kind_is_refused_naming_what_arrived(
        kind, arrived, tmp_path):
    """The error names the address, the size and the first bytes, so an
    error page served with status 200 is recognisable from the message."""
    body = _NOT_DATA[arrived]
    for data in _as_checked(tmp_path, kind, body):
        with pytest.raises(DataFetchError, match='x.invalid/f') as raised:
            _http.checked_format(data, kind, url=_URL)
        assert f'{len(body)} bytes' in raised.value.message
        assert repr(body[:16]) in raised.value.message


#: Files that begin as their format does and stop short, by a short name.
_CUT_SHORT = {
    'netcdf4-first-half': ('netcdf', lambda: _first_half(_netcdf())),
    'netcdf4-first-64-bytes': ('netcdf', lambda: _netcdf()[:64]),
    'netcdf-classic-first-half': (
        'netcdf', lambda: _first_half(_netcdf('NETCDF3_CLASSIC'))),
    'netcdf-classic-first-64-bytes': (
        'netcdf', lambda: _netcdf('NETCDF3_CLASSIC')[:64]),
    'tiff-first-half': ('tiff', lambda: _first_half(_tiff())),
    'tiff-first-64-bytes': ('tiff', lambda: _tiff()[:64]),
    'zip-first-half': (
        'archive', lambda: _first_half(_archive('zip', 'grid.nc', _noise()))),
    'zip-less-its-last-bytes': (
        'archive', lambda: _archive('zip', 'grid.nc', _noise())[:-10]),
    'tar-gz-first-40-bytes': (
        'archive', lambda: _archive('tar', 'grid.nc', _noise())[:40]),
}


@pytest.mark.parametrize('name', list(_CUT_SHORT))
def test_a_file_cut_short_is_refused(name, tmp_path):
    """The right first bytes are not the file: one the library that reads
    the format cannot open is refused."""
    kind, build = _CUT_SHORT[name]
    body = build()
    for data in _as_checked(tmp_path, kind, body):
        with pytest.raises(DataFetchError, match='x.invalid/f') as raised:
            _http.checked_format(data, kind, url=_URL)
        assert f'{len(body)} bytes' in raised.value.message
        assert repr(body[:16]) in raised.value.message


@pytest.mark.parametrize('curl', [False, True], ids=['urllib', 'curl'])
def test_fetch_file_installs_nothing_it_did_not_ask_for(tmp_path,
                                                        monkeypatch, curl):
    """An error page arriving with status 200 is refused before it reaches
    the final name, by either transport: no file, no staging file, and a
    file already installed there is kept."""
    out = tmp_path / 'grid.nc'
    out.write_bytes(_netcdf())
    _serve(monkeypatch, _ERROR_PAGE, curl=curl)
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        _http.fetch_file('https://x.invalid/grid.nc', out, source='demo',
                         kind='netcdf')
    assert _files_under(tmp_path) == ['grid.nc']
    assert out.read_bytes() == _netcdf()


@pytest.mark.parametrize('curl', [False, True], ids=['urllib', 'curl'])
def test_fetch_file_installs_a_file_of_the_expected_format(tmp_path,
                                                           monkeypatch, curl):
    _serve(monkeypatch, _netcdf(), curl=curl)
    out = _http.fetch_file('https://x.invalid/grid.nc', tmp_path / 'grid.nc',
                           source='demo', kind='netcdf')
    assert out.read_bytes() == _netcdf()
    assert _files_under(tmp_path) == ['grid.nc']


@pytest.mark.parametrize('cut', [_first_half, lambda body: body[:64]],
                         ids=['first-half', 'first-64-bytes'])
@pytest.mark.parametrize('curl', [False, True], ids=['urllib', 'curl'])
def test_a_grid_cut_short_is_not_installed(cut, curl, tmp_path, monkeypatch):
    """The first part of a NetCDF-4 grid, served with status 200 and a
    length that agrees with it: no transport notices, the library does, and
    the cache keeps the grid it held."""
    from uacpy.data import globsed_local
    cache = tmp_path / 'globsed'
    cache.mkdir()
    held = cache / globsed_local.GLOBSED_FILE
    held.write_bytes(_netcdf())
    _serve(monkeypatch, cut(_netcdf()), curl=curl)
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        globsed_local.download_globsed_db(cache_dir=str(cache))
    assert _files_under(cache) == [globsed_local.GLOBSED_FILE]
    assert held.read_bytes() == _netcdf()


_CLASSIC_MODELS = ['NETCDF3_CLASSIC', 'NETCDF3_64BIT_OFFSET',
                   'NETCDF3_64BIT_DATA']


@functools.lru_cache(maxsize=None)
def _classic(data_model, layout):
    """The bytes of a classic-format NetCDF file whose last value is
    followed by no padding: ``'fixed'`` holds one variable of fixed shape,
    ``'records'`` one more beside two record variables of seven records,
    ``'one-record-variable'`` a single record variable of six 6-byte
    records (the layout the format leaves unpadded between records), and
    ``'no-record-yet'`` a record variable of no record beside a fixed
    one."""
    import tempfile
    import netCDF4
    import numpy as np
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / 'grid.nc'
        ds = netCDF4.Dataset(path, 'w', format=data_model)
        ds.title = 'a header attribute of odd length.'
        ds.createDimension('x', 3)
        if layout != 'fixed':
            ds.createDimension('t', None)
        if layout != 'one-record-variable':
            fixed = ds.createVariable('z', 'f4', ('x',))
            fixed.units = 'm'
            fixed[:] = np.arange(3.0)
        if layout == 'records':
            ds.createVariable('a', 'f4', ('t', 'x'))[:] = np.ones((7, 3))
            ds.createVariable('b', 'f8', ('t',))[:] = np.arange(7.0)
        elif layout == 'one-record-variable':
            ds.createVariable('s', 'i2', ('t', 'x'))[:] = np.ones((6, 3))
        elif layout == 'no-record-yet':
            ds.createVariable('a', 'f4', ('t', 'x'))
        ds.close()
        return path.read_bytes()


_CLASSIC_LAYOUTS = ['fixed', 'records', 'one-record-variable',
                    'no-record-yet']


@pytest.mark.parametrize('layout', _CLASSIC_LAYOUTS)
@pytest.mark.parametrize('data_model', _CLASSIC_MODELS)
def test_a_classic_file_holding_all_its_values_passes(data_model, layout,
                                                      tmp_path):
    staged = tmp_path / 'staged'
    staged.write_bytes(_classic(data_model, layout))
    assert _http.checked_format(staged, 'netcdf', url=_URL) == staged


@pytest.mark.parametrize('missing', [1, 100])
@pytest.mark.parametrize('layout', _CLASSIC_LAYOUTS)
@pytest.mark.parametrize('data_model', _CLASSIC_MODELS)
def test_a_classic_file_short_of_its_last_values_is_refused(
        data_model, layout, missing, tmp_path):
    """A classic-format file records no length and netCDF4 opens it
    however much is missing, the absent values reading as zeros: where its
    header says the values end is what the file is held to, to the byte."""
    staged = tmp_path / 'staged'
    staged.write_bytes(_classic(data_model, layout)[:-missing])
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        _http.checked_format(staged, 'netcdf', url=_URL)


def test_the_padding_after_the_last_value_is_not_required(tmp_path):
    """The format pads each variable to four bytes, and a writer may leave
    the padding off the end of the file: five characters are five bytes."""
    import netCDF4
    path = tmp_path / 'text.nc'
    ds = netCDF4.Dataset(path, 'w', format='NETCDF3_CLASSIC')
    ds.createDimension('n', 5)
    ds.createVariable('c', 'S1', ('n',))[:] = list('abcde')
    ds.close()
    body = path.read_bytes()
    path.write_bytes(body[:-3])
    assert _http.checked_format(path, 'netcdf', url=_URL) == path
    path.write_bytes(body[:-4])
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        _http.checked_format(path, 'netcdf', url=_URL)


def test_a_grid_behind_a_user_block_is_installed(tmp_path, monkeypatch):
    """A NetCDF-4 file may begin with a block of other bytes: netCDF4 opens
    it, so the download does."""
    from uacpy.data import globsed_local
    body = bytes(512) + _netcdf()
    _serve(monkeypatch, body)
    out = globsed_local.download_globsed_db(cache_dir=str(tmp_path))
    assert out.read_bytes() == body


def test_an_archive_that_is_an_error_page_is_a_data_fetch_error(tmp_path,
                                                                monkeypatch):
    _serve(monkeypatch, _ERROR_PAGE)
    with pytest.raises(DataFetchError, match='not a zip or tar archive'):
        _http.download_member('demo', 'https://x.invalid/a.tar.gz',
                              'grid.nc', tmp_path / 'grid.nc')
    assert _files_under(tmp_path) == []


@pytest.mark.parametrize('kind, cut, fragment', [
    # A zip is opened by the directory at its end: one cut anywhere has none.
    ('zip', _first_half, 'not a zip or tar archive'),
    ('zip', lambda body: body[:-10], 'not a zip or tar archive'),
    # A tar is read from its start: one cut before its first header does
    # not open, one cut inside the member stops the read of the member.
    ('tar', lambda body: body[:40], 'not a zip or tar archive'),
    ('tar', _first_half, 'cannot be read'),
], ids=['zip-first-half', 'zip-less-its-last-bytes', 'tar-first-40-bytes',
        'tar-first-half'])
def test_an_archive_cut_short_installs_no_member(kind, cut, fragment,
                                                 tmp_path, monkeypatch):
    _serve(monkeypatch, cut(_archive(kind, 'grid.nc', _noise())))
    with pytest.raises(DataFetchError, match=fragment):
        _http.download_member('demo', 'https://x.invalid/a', 'grid.nc',
                              tmp_path / 'grid.nc')
    assert _files_under(tmp_path) == []


@pytest.mark.parametrize('kind', ['zip', 'tar'])
def test_a_member_of_another_format_is_not_installed(kind, tmp_path,
                                                     monkeypatch):
    """The archive is genuine and the member it carries is not the grid:
    nothing is written under the final name."""
    _serve(monkeypatch, _archive(kind, 'grid.nc', _ERROR_PAGE))
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        _http.download_member('demo', 'https://x.invalid/a', 'grid.nc',
                              tmp_path / 'grid.nc', member_kind='netcdf')
    assert _files_under(tmp_path) == []


@pytest.mark.parametrize('cut', [_first_half, lambda body: body[:64]],
                         ids=['first-half', 'first-64-bytes'])
def test_a_member_cut_short_is_not_installed(cut, tmp_path, monkeypatch):
    """The GLODAP tarball is whole and the pH grid inside it is the first
    part of one: the cache keeps the grid it held."""
    from uacpy.data import glodap_local
    cache = tmp_path / 'glodap'
    cache.mkdir()
    held = cache / glodap_local.GLODAP_FILE
    held.write_bytes(_netcdf())
    _serve(monkeypatch,
           _archive('tar', glodap_local.GLODAP_FILE, cut(_netcdf())))
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        glodap_local.download_glodap_db(cache_dir=str(cache))
    assert _files_under(cache) == [glodap_local.GLODAP_FILE]
    assert held.read_bytes() == _netcdf()


def _tar_with_link(member, target, *, kind='symlink', holding=None):
    """The bytes of a tar.gz whose ``member`` is a link to ``target``;
    ``holding`` maps the names of the regular files beside it to their
    bodies."""
    import io
    import tarfile
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tf:
        for name, body in (holding or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
        link = tarfile.TarInfo(member)
        link.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
        link.linkname = target
        tf.addfile(link)
    return buffer.getvalue()


@pytest.mark.parametrize('kind', ['symlink', 'hard-link'])
@pytest.mark.parametrize('target', ['/etc/hostname', '../outside.nc'])
def test_a_member_that_links_out_of_the_archive_is_a_data_fetch_error(
        kind, target, tmp_path, monkeypatch):
    """The wanted member is a link whose target the archive does not hold:
    the typed error names the dataset and the member, and nothing outside
    the archive is read."""
    (tmp_path / 'outside.nc').write_bytes(_netcdf())
    cache = tmp_path / 'cache'
    cache.mkdir()
    _serve(monkeypatch, _tar_with_link('nested/grid.nc', target, kind=kind))
    with pytest.raises(DataFetchError, match='demo archive') as raised:
        _http.download_member('demo', 'https://x.invalid/a', 'grid.nc',
                              cache / 'grid.nc', member_kind='netcdf')
    assert 'nested/grid.nc' in raised.value.message
    assert target in raised.value.message
    assert _files_under(cache) == []


def test_a_member_that_links_inside_the_archive_is_read_there(
        tmp_path, monkeypatch):
    """A tar stores a file it holds twice as a link to the first copy: the
    member is read from the archive itself."""
    _serve(monkeypatch, _tar_with_link(
        'nested/grid.nc', 'data/grid-v2.nc', kind='hard-link',
        holding={'data/grid-v2.nc': _netcdf()}))
    out = _http.download_member('demo', 'https://x.invalid/a', 'grid.nc',
                                tmp_path / 'grid.nc', member_kind='netcdf')
    assert out.read_bytes() == _netcdf()


@pytest.mark.parametrize('dataset, member', [
    ('crust1', 'crust1.0/crust1.vp'), ('sediment', 'g00127sample.txt')])
def test_a_link_out_of_the_archive_is_refused_by_the_downloaders_that_read_it(
        dataset, member, tmp_path, monkeypatch):
    """CRUST1.0 and the grain-size database read their tarball's members
    themselves: a member that is a link to a file outside it is the typed
    error there too, and nothing is installed."""
    _id, download, _fragment = next(row for row in _each_downloader()
                                    if row[0] == dataset)
    _serve(monkeypatch, _tar_with_link(member, '/etc/hostname'))
    cache = tmp_path / dataset
    with pytest.raises(DataFetchError, match='/etc/hostname'):
        download(cache_dir=str(cache))
    assert _files_under(cache) == []


def _each_downloader():
    """``(id, call(cache_dir), fragment of its error)`` for every cache
    filler of ``uacpy.data``."""
    from uacpy.data import (crust1_local, diesing_local, emodnet_local,
                            globsed_local, glodap_local, graw_local,
                            seaice_local, sediment_db, wind_local)
    return [
        ('graw', graw_local.download_graw_db, 'not a NetCDF file'),
        ('globsed', globsed_local.download_globsed_db, 'not a NetCDF file'),
        ('wind', wind_local.download_wind_db, 'not a NetCDF file'),
        ('glodap', glodap_local.download_glodap_db,
         'not a zip or tar archive'),
        ('diesing', diesing_local.download_diesing_db,
         'not a zip or tar archive'),
        ('crust1', crust1_local.download_crust1_db,
         'not a zip or tar archive'),
        ('sediment', sediment_db.download_sediment_db,
         'not a zip or tar archive'),
        ('emodnet', emodnet_local.download_emodnet_db,
         'does not parse as JSON'),
        ('seaice', lambda cache_dir: seaice_local.download_seaice_db(
            cache_dir=cache_dir, years=[2023]), 'No NSIDC sea-ice grids'),
    ]


@pytest.mark.parametrize('dataset', [
    'graw', 'globsed', 'wind', 'glodap', 'diesing', 'crust1', 'sediment',
    'emodnet', 'seaice'])
def test_no_downloader_installs_an_error_page(dataset, tmp_path, monkeypatch):
    """Every address answers 200 with an HTML page. Each downloader raises
    the typed error and leaves nothing in its cache directory: no file a
    later read would take for the dataset."""
    if dataset == 'emodnet':
        pytest.importorskip('shapely')
    if dataset == 'seaice':
        pytest.importorskip('tifffile')
    _id, download, fragment = next(row for row in _each_downloader()
                                   if row[0] == dataset)
    _serve(monkeypatch, _ERROR_PAGE)
    cache = tmp_path / dataset
    with pytest.raises(DataFetchError, match=fragment):
        download(cache_dir=str(cache))
    assert _files_under(cache) == []


@pytest.mark.parametrize('cut, fragment', [
    (lambda body: body[:40], 'not a zip or tar archive'),
    (_first_half, 'cannot be read'),
], ids=['first-40-bytes', 'first-half'])
@pytest.mark.parametrize('dataset', ['crust1', 'sediment'])
def test_a_cut_short_archive_is_refused_by_the_downloaders_that_read_it(
        dataset, cut, fragment, tmp_path, monkeypatch):
    """CRUST1.0 and the grain-size database open their tarball themselves:
    one that stops before its first header, or between its members, is the
    typed error there too."""
    _id, download, _fragment = next(row for row in _each_downloader()
                                    if row[0] == dataset)
    _serve(monkeypatch, cut(_archive('tar', 'grid.nc', _noise())))
    cache = tmp_path / dataset
    with pytest.raises(DataFetchError, match=fragment):
        download(cache_dir=str(cache))
    assert _files_under(cache) == []


def test_crust1_asks_the_mirror_when_the_publisher_serves_a_page(
        tmp_path, monkeypatch):
    """A page served with status 200 is an address that did not answer:
    the next one is asked, and its archive installed."""
    import hashlib
    import io
    import tarfile
    from uacpy.data import crust1_local
    bodies = {name: b'1.0\n' for name in crust1_local.CRUST1_MD5}
    monkeypatch.setattr(crust1_local, 'CRUST1_MD5',
                        {name: hashlib.md5(body).hexdigest()
                         for name, body in bodies.items()})
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name, body in bodies.items():
            info = tarfile.TarInfo(f'crust1.0/{name}')
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    asked = []

    def http_get(url, **kwargs):
        asked.append(url)
        return (_ERROR_PAGE if url == crust1_local.CRUST1_URL
                else buffer.getvalue())

    monkeypatch.setattr(crust1_local, 'http_get', http_get)
    out = crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'c'))
    assert asked == [crust1_local.CRUST1_URL,
                     crust1_local.CRUST1_MIRROR_URLS[0]]
    assert sorted(p.name for p in out.iterdir()) == sorted(bodies)


def test_a_genuine_archive_member_is_installed(tmp_path, monkeypatch):
    """The GLODAP tarball with a NetCDF pH grid inside, and the Diesing zip
    with a TIFF raster — the zip behind leading bytes, as a self-extracting
    one is: both pass and install the member."""
    from uacpy.data import diesing_local, glodap_local
    _serve(monkeypatch, _archive('tar', glodap_local.GLODAP_FILE, _netcdf()))
    grid = glodap_local.download_glodap_db(cache_dir=str(tmp_path / 'g'))
    assert grid.read_bytes() == _netcdf()
    _serve(monkeypatch, b'#!/bin/sh\n' + _archive(
        'zip', diesing_local.RASTER_FILE, _tiff()))
    raster = diesing_local.download_diesing_db(cache_dir=str(tmp_path / 'd'))
    assert raster.read_bytes() == _tiff()


# ── the suite's outbound-connection guard (conftest) ────────────────────────

def test_a_connection_to_another_machine_fails_the_test():
    """conftest's guard: an unmarked test that reaches past this machine
    fails, through a fetcher too — the failure is no ``Exception``, so the
    fetcher's own error handling cannot turn it into a fallback."""
    with pytest.raises(pytest.fail.Exception, match='opened a connection'):
        socket.create_connection(('192.0.2.1', 80), timeout=1)
    with pytest.raises(pytest.fail.Exception, match='opened a connection'):
        _http.http_get('http://192.0.2.1/x', timeout=1)


def test_a_connection_to_this_machine_is_allowed():
    server = socket.socket()
    server.bind(('127.0.0.1', 0))
    server.listen(1)
    try:
        socket.create_connection(server.getsockname(), timeout=1).close()
    finally:
        server.close()
