"""Tests for the offline EMODnet seabed backend (uacpy.data.emodnet_local).

Mocks the WFS so the download/index/query path runs without network. Skipped
where shapely (a default uacpy dependency) is unavailable.
"""

import json

import numpy as np
import pytest

pytest.importorskip('shapely')

from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import emodnet_local, fetch_bottom_transect


def _poly_feature(folk, box):
    minx, miny, maxx, maxy = box           # lon0, lat0, lon1, lat1
    ring = [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]
    return {'type': 'Feature', 'properties': {'folk_5cl': folk},
            'geometry': {'type': 'Polygon', 'coordinates': [ring]}}


def _wfs(features, *, page_cap=None, matched=True):
    """A WFS ``http_get`` stub serving ``features`` page by page from the
    request's ``startIndex``/``count``, capped at ``page_cap`` per page;
    ``matched`` reports ``numberMatched`` (``True`` the real count, an int a
    given one, ``False`` none)."""
    import urllib.parse

    def get(url, **kw):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start, count = int(q['startIndex'][0]), int(q['count'][0])
        if page_cap is not None:
            count = min(count, page_cap)
        body = {'type': 'FeatureCollection',
                'features': features[start:start + count]}
        if matched is not False:
            body['numberMatched'] = (len(features) if matched is True
                                     else matched)
        return json.dumps(body)
    return get


def test_download_builds_wkb_index(tmp_path, monkeypatch):
    feats = [_poly_feature(2, (-41, 30, -40, 31)),
             _poly_feature(5, (2, 50, 3, 51))]
    monkeypatch.setattr(emodnet_local, 'http_get', _wfs(feats))
    out = emodnet_local.download_emodnet_db(cache_dir=str(tmp_path))
    assert out.exists()
    with np.load(out, allow_pickle=False) as z:
        assert z['codes'].tolist() == [2, 5]
        # offsets are n+1 cut points into the concatenated WKB blob
        assert z['offsets'].tolist() == [0, z['offsets'][1], z['wkb'].size]


def _three_polygons():
    return [_poly_feature(2, (-41, 30, -40, 31)),
            _poly_feature(1, (-41, 31, -40, 32)),
            _poly_feature(5, (2, 50, 3, 51))]


@pytest.mark.parametrize('matched', [True, False],
                         ids=['count-reported', 'no-count'])
def test_a_server_page_cap_below_the_request_downloads_every_polygon(
        tmp_path, monkeypatch, matched):
    monkeypatch.setattr(emodnet_local, 'http_get',
                        _wfs(_three_polygons(), page_cap=1, matched=matched))
    out = emodnet_local.download_emodnet_db(cache_dir=str(tmp_path))
    with np.load(out, allow_pickle=False) as z:
        assert z['codes'].tolist() == [2, 1, 5]


def test_paging_that_ends_short_of_the_reported_count_writes_no_index(
        tmp_path, monkeypatch):
    monkeypatch.setattr(emodnet_local, 'http_get',
                        _wfs(_three_polygons(), page_cap=1, matched=5))
    with pytest.raises(DataFetchError, match='3 of the 5 polygons'):
        emodnet_local.download_emodnet_db(cache_dir=str(tmp_path))
    assert not (tmp_path / emodnet_local.INDEX_FILE).exists()


def test_paging_that_ends_short_leaves_no_pages_to_resume_from(
        tmp_path, monkeypatch):
    """Pages that do not add up to the server's count are not kept: a later
    call would resume onto the same short set."""
    monkeypatch.setattr(emodnet_local, 'http_get',
                        _wfs(_three_polygons(), page_cap=1, matched=5))
    with pytest.raises(DataFetchError, match='3 of the 5 polygons'):
        emodnet_local.download_emodnet_db(cache_dir=str(tmp_path))
    assert list(tmp_path.iterdir()) == []


# ── a paged download that outlives a server outage ────────────────────────

_WFS_URL = 'http://wfs.test/geoserver/wfs'
#: The waits of one ``http_get`` call that meets an unavailable server on
#: every attempt.
_LADDER = [1.5, 3.0, 6.0, 8.0]


class _Reply:
    """What ``urlopen`` returns: a context manager with a body to read."""

    def __init__(self, body):
        self._body = body
        self.headers = {'Content-Length': str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount=-1):
        return self._body


class _OutageWfs:
    """A WFS behind ``urllib.request.urlopen``, on a simulated clock.

    Serves ``features`` page by page with their count as ``numberMatched``.
    A request for a page starting at or after ``down_from`` is answered
    ``status`` (503) while the clock is before ``down_until`` — or, with
    ``in_place``, status 200 and that body in place of the page; the clock
    advances only by the waits the code asks ``time.sleep`` for, which are
    recorded in ``waits``. ``requests`` lists the start index of every
    request received."""

    def __init__(self, features, *, down_from=None, down_until=0.0,
                 status=503, matched=None, on_request=None, in_place=None):
        self.features = list(features)
        self.down_from, self.down_until = down_from, down_until
        self.status, self.in_place = status, in_place
        self.matched = matched
        self.on_request = on_request
        self.clock = 0.0
        self.waits, self.requests = [], []

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.clock += seconds

    def urlopen(self, request, timeout=None):
        import urllib.error
        import urllib.parse
        query = urllib.parse.parse_qs(
            urllib.parse.urlparse(request.full_url).query)
        start, count = int(query['startIndex'][0]), int(query['count'][0])
        self.requests.append(start)
        if self.on_request is not None:
            self.on_request(start)
        if (self.down_from is not None and start >= self.down_from
                and self.clock < self.down_until):
            if self.in_place is not None:
                return _Reply(self.in_place)
            raise urllib.error.HTTPError(request.full_url, self.status,
                                         'Service Unavailable', {}, None)
        return _Reply(json.dumps({
            'type': 'FeatureCollection',
            'numberMatched': (len(self.features) if self.matched is None
                              else self.matched),
            'features': self.features[start:start + count]}).encode())


def _five_polygons():
    return [_poly_feature(code, (lon, 30, lon + 1, 31))
            for code, lon in zip((2, 1, 5, 3, 4), range(-45, -40))]


@pytest.fixture
def outage_wfs(monkeypatch):
    """Install an :class:`_OutageWfs` under ``http_get`` with pages of two
    polygons (starts 0, 2, 4 for five), and no real waiting."""
    from uacpy.data import _http

    def install(features=None, **outage):
        wfs = _OutageWfs(_five_polygons() if features is None else features,
                         **outage)
        monkeypatch.setattr(_http.urllib.request, 'urlopen', wfs.urlopen)
        monkeypatch.setattr(_http.time, 'sleep', wfs.sleep)
        return wfs

    monkeypatch.setattr(emodnet_local, '_PAGE', 2)
    return install


def _index_codes(path):
    with np.load(path, allow_pickle=False) as z:
        assert z['offsets'].size == z['codes'].size + 1
        assert z['offsets'][-1] == z['wkb'].size
        return z['codes'].tolist()


def _download(tmp_path, **kwargs):
    return emodnet_local.download_emodnet_db(cache_dir=str(tmp_path),
                                             base_url=_WFS_URL, **kwargs)


def test_a_fifteen_second_outage_on_the_third_page_is_ridden_out(
        tmp_path, outage_wfs):
    """The server answers 503 to the third page for 15 s: the download waits
    on the backoff ladder and completes, leaving the index alone."""
    wfs = outage_wfs(down_from=4, down_until=15.0)
    out = _download(tmp_path)
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert wfs.waits == _LADDER
    assert wfs.requests == [0, 2] + [4] * 5
    assert [p.name for p in tmp_path.iterdir()] == [emodnet_local.INDEX_FILE]


def test_an_outage_past_the_budget_keeps_the_pages_and_the_next_call_resumes(
        tmp_path, outage_wfs):
    """An outage the page's patience does not outlast raises a short
    DataFetchError and writes no index; the completed pages stay staged, and
    the next call asks for the missing page only."""
    wfs = outage_wfs(down_from=4, down_until=float('inf'))
    with pytest.raises(DataFetchError, match='unavailable') as raised:
        _download(tmp_path)
    assert len(str(raised.value)) < 500
    assert 'download_emodnet_db' in raised.value.remediation
    # One ladder per round, each further round after a longer wait, a few
    # minutes in all.
    rounds = list(emodnet_local._PAGE_ROUND_WAITS)
    assert rounds == sorted(rounds) and len(set(rounds)) == len(rounds)
    assert wfs.waits == _LADDER + [w for wait in rounds
                                   for w in [wait] + _LADDER]
    assert sum(_LADDER) < sum(wfs.waits) <= 300.0
    assert not (tmp_path / emodnet_local.INDEX_FILE).exists()
    staging = tmp_path / emodnet_local._STAGING_DIR
    assert {emodnet_local._page_file(staging, start).name
            for start in (0, 2)} <= {p.name for p in staging.iterdir()}

    healthy = outage_wfs()
    out = _download(tmp_path)
    assert healthy.requests == [4]
    assert healthy.waits == []
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert [p.name for p in tmp_path.iterdir()] == [emodnet_local.INDEX_FILE]


def test_a_resumed_index_equals_an_uninterrupted_one(tmp_path, outage_wfs):
    outage_wfs(down_from=2, down_until=float('inf'))
    with pytest.raises(DataFetchError, match='unavailable'):
        _download(tmp_path / 'resumed')
    outage_wfs()
    resumed = _download(tmp_path / 'resumed')
    whole = _download(tmp_path / 'whole')
    with np.load(resumed, allow_pickle=False) as a, \
            np.load(whole, allow_pickle=False) as b:
        assert sorted(a.files) == sorted(b.files) == ['codes', 'offsets',
                                                      'wkb']
        for name in a.files:
            assert a[name].dtype == b[name].dtype
            assert np.array_equal(a[name], b[name])


def _interrupted(tmp_path, outage_wfs):
    """A download stopped by an outage on its third page, pages 0 and 2
    staged."""
    outage_wfs(down_from=4, down_until=float('inf'))
    with pytest.raises(DataFetchError, match='unavailable'):
        _download(tmp_path)


def test_pages_staged_under_another_server_total_are_discarded(
        tmp_path, outage_wfs):
    """The layer gained a polygon since the pages were staged: the first
    page fetched reports another count, so nothing staged is reused."""
    _interrupted(tmp_path, outage_wfs)
    grown = outage_wfs(_five_polygons() + [_poly_feature(1, (0, 0, 1, 1))])
    out = _download(tmp_path)
    assert grown.requests == [4, 0, 2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4, 1]


@pytest.mark.parametrize('change', ['page size', 'layer', 'server'])
def test_pages_staged_by_another_query_are_discarded(
        tmp_path, outage_wfs, monkeypatch, change):
    _interrupted(tmp_path, outage_wfs)
    healthy = outage_wfs()
    base_url = _WFS_URL
    if change == 'page size':
        monkeypatch.setattr(emodnet_local, '_PAGE', 3)
    elif change == 'layer':
        monkeypatch.setattr(emodnet_local, 'EMODNET_LAYER', 'other:layer')
    else:
        base_url = 'http://mirror.test/wfs'
    out = emodnet_local.download_emodnet_db(cache_dir=str(tmp_path),
                                            base_url=base_url)
    assert healthy.requests == ([0, 3] if change == 'page size'
                                else [0, 2, 4])
    assert _index_codes(out) == [2, 1, 5, 3, 4]


def test_a_damaged_staged_page_restarts_the_download(tmp_path, outage_wfs):
    _interrupted(tmp_path, outage_wfs)
    staging = tmp_path / emodnet_local._STAGING_DIR
    emodnet_local._page_file(staging, 2).write_bytes(b'not an npz')
    healthy = outage_wfs()
    out = _download(tmp_path)
    assert healthy.requests == [0, 2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4]


def test_a_link_standing_where_the_pages_are_staged_is_not_followed(
        tmp_path, outage_wfs):
    """Page files are found by name on a later call, so the staging area is
    a real directory: a link placed at its name is replaced, and nothing is
    read from or written to where it points."""
    elsewhere = tmp_path / 'elsewhere'
    _interrupted(tmp_path / 'first', outage_wfs)
    (tmp_path / 'first' / emodnet_local._STAGING_DIR).rename(elsewhere)
    kept = sorted(p.name for p in elsewhere.iterdir())
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / emodnet_local._STAGING_DIR).symlink_to(elsewhere)
    healthy = outage_wfs()
    out = _download(cache)
    assert healthy.requests == [0, 2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert sorted(p.name for p in elsewhere.iterdir()) == kept
    assert [p.name for p in cache.iterdir()] == [emodnet_local.INDEX_FILE]


def test_stale_pages_that_cannot_be_removed_stop_the_download(
        tmp_path, outage_wfs, monkeypatch):
    """Pages of another query left in place would be resumed from by a later
    call, so failing to remove them is an error, not a silent restart."""
    _interrupted(tmp_path, outage_wfs)
    healthy = outage_wfs()

    def locked(path, **kwargs):
        raise PermissionError(13, 'Permission denied', str(path))

    monkeypatch.setattr(emodnet_local.shutil, 'rmtree', locked)
    monkeypatch.setattr(emodnet_local, '_PAGE', 3)
    with pytest.raises(DataFetchError, match='could not be removed'):
        _download(tmp_path)
    assert healthy.requests == []
    assert not (tmp_path / emodnet_local.INDEX_FILE).exists()


def test_a_resumed_page_with_no_count_is_not_a_changed_layer(
        tmp_path, outage_wfs):
    """A server may report ``numberMatched: "unknown"`` on a later page;
    that says nothing about the layer, so the staged pages are kept and
    only the missing one is asked for."""
    _interrupted(tmp_path, outage_wfs)
    uncounted = outage_wfs(matched='unknown')
    out = _download(tmp_path)
    assert uncounted.requests == [4]
    assert _index_codes(out) == [2, 1, 5, 3, 4]


def test_a_staged_count_with_no_page_gives_way_to_the_servers(
        tmp_path, outage_wfs):
    """A manifest staged with no page under it (the first page's write did
    not finish) carries a count the layer has since outgrown: the download
    starts at the first page and takes the count that page reports."""
    staging = tmp_path / emodnet_local._STAGING_DIR
    query = {'base_url': _WFS_URL, 'layer': emodnet_local.EMODNET_LAYER,
             'sort_by': emodnet_local._SORT_BY, 'page_size': 2}
    emodnet_local._begin_staging(staging, query, 5)
    grown = outage_wfs(_five_polygons() + [_poly_feature(1, (0, 0, 1, 1))])
    out = _download(tmp_path)
    assert grown.requests == [0, 2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4, 1]


def test_a_second_download_into_the_same_cache_is_refused_while_one_runs(
        tmp_path, outage_wfs):
    """Two downloads into one cache would resume from and then remove each
    other's staged pages. The second is refused while the first runs, and
    the first completes."""
    pytest.importorskip('fcntl')
    second = {'started': False, 'refused': False}

    def second_download(start):
        if start == 2 and not second['started']:
            second['started'] = True
            with pytest.raises(DataFetchError, match='Another'):
                _download(tmp_path)
            second['refused'] = True

    wfs = outage_wfs(on_request=second_download)
    out = _download(tmp_path)
    assert second['refused']
    assert wfs.requests == [0, 2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert [p.name for p in tmp_path.iterdir()] == [emodnet_local.INDEX_FILE]
    # The cache is free again once the download has ended.
    assert _index_codes(_download(tmp_path)) == [2, 1, 5, 3, 4]


def test_a_request_the_server_refuses_for_good_gets_no_further_rounds(
        tmp_path, outage_wfs):
    """Only an unavailable server (429 / 5xx) is worth waiting for: a 404
    raises as http_get gave it, after one request and no wait."""
    wfs = outage_wfs(down_from=2, down_until=float('inf'), status=404)
    with pytest.raises(DataFetchError, match='HTTP 404'):
        _download(tmp_path)
    assert wfs.requests == [0, 2]
    assert wfs.waits == []
    assert not (tmp_path / emodnet_local.INDEX_FILE).exists()


#: Bodies a WFS serves with status 200 that are no page of polygons, and a
#: fragment of what the error says of each.
_NO_PAGE = {
    'exception-report': (b'<?xml version="1.0"?><ows:ExceptionReport/>',
                         'does not parse as JSON'),
    'cut-short': (b'{"type": "FeatureCollection", "features": [',
                  'does not parse as JSON'),
    'array': (b'[]', 'no list of features'),
    'error-object': (b'{"error": "backend busy"}', 'no list of features'),
    'features-null': (b'{"type": "FeatureCollection", "features": null}',
                      'no list of features'),
}


@pytest.mark.parametrize('answer', list(_NO_PAGE))
def test_a_body_that_is_no_page_for_a_while_is_waited_out(
        answer, tmp_path, outage_wfs):
    """Status 200 with something other than the second page, for 15 s: it
    is no end of the paging. The page is asked for once more after the
    round's wait and the download completes."""
    wfs = outage_wfs(down_from=2, down_until=15.0,
                     in_place=_NO_PAGE[answer][0])
    out = _download(tmp_path)
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert wfs.waits == [emodnet_local._PAGE_ROUND_WAITS[0]]
    assert wfs.requests == [0, 2, 2, 4]
    assert [p.name for p in tmp_path.iterdir()] == [emodnet_local.INDEX_FILE]


@pytest.mark.parametrize('answer', list(_NO_PAGE))
def test_a_body_that_stays_no_page_keeps_the_pages_and_the_next_call_resumes(
        answer, tmp_path, outage_wfs):
    """Through every round the second page arrives as something else: the
    typed error says what arrived, no index is written, the first page stays
    staged, and the next call asks for the pages after it only."""
    body, fragment = _NO_PAGE[answer]
    wfs = outage_wfs(down_from=2, down_until=float('inf'), in_place=body)
    with pytest.raises(DataFetchError, match=fragment) as raised:
        _download(tmp_path)
    assert f'{len(body)} bytes beginning {body[:80]!r}' in raised.value.message
    assert 'download_emodnet_db' in raised.value.remediation
    assert wfs.waits == list(emodnet_local._PAGE_ROUND_WAITS)
    assert wfs.requests == [0] + [2] * (len(wfs.waits) + 1)
    assert not (tmp_path / emodnet_local.INDEX_FILE).exists()
    staging = tmp_path / emodnet_local._STAGING_DIR
    assert emodnet_local._page_file(staging, 0).exists()

    healthy = outage_wfs()
    out = _download(tmp_path)
    assert healthy.requests == [2, 4]
    assert _index_codes(out) == [2, 1, 5, 3, 4]


@pytest.mark.parametrize('body', [
    b'<html><body><h1>Welcome</h1></body></html>\n',
    b'Not Found', b''], ids=['html', 'text', 'empty'])
def test_a_first_page_that_is_not_json_is_refused_at_once(
        body, tmp_path, outage_wfs):
    """An address that answers the first request with something that does
    not begin as JSON is a wrong endpoint, with no page staged to protect:
    one request, no wait, and the error names the address and what
    arrived."""
    wfs = outage_wfs(down_from=0, down_until=float('inf'), in_place=body)
    with pytest.raises(DataFetchError, match='base_url') as raised:
        _download(tmp_path)
    assert wfs.waits == []
    assert wfs.requests == [0]
    assert _WFS_URL in raised.value.message
    assert f'{len(body)} bytes beginning {body[:80]!r}' in raised.value.message
    assert [p.name for p in tmp_path.iterdir()] == []


@pytest.mark.parametrize('answer', ['cut-short', 'error-object'])
def test_a_first_page_of_damaged_json_is_given_the_rounds(
        answer, tmp_path, outage_wfs):
    """JSON cut short, or an error object: the address speaks JSON, so the
    first page gets the patience every other page gets."""
    wfs = outage_wfs(down_from=0, down_until=15.0,
                     in_place=_NO_PAGE[answer][0])
    out = _download(tmp_path)
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert wfs.waits == [emodnet_local._PAGE_ROUND_WAITS[0]]
    assert wfs.requests == [0, 0, 2, 4]


def test_a_page_that_is_not_json_is_waited_out_once_pages_are_staged(
        tmp_path, outage_wfs):
    """Pages staged by an earlier call are worth the wait: markup in place
    of the page the resumed download starts on is given the rounds."""
    _interrupted(tmp_path, outage_wfs)
    wfs = outage_wfs(down_from=4, down_until=15.0,
                     in_place=b'<html><body>maintenance</body></html>')
    out = _download(tmp_path)
    assert _index_codes(out) == [2, 1, 5, 3, 4]
    assert wfs.waits == [emodnet_local._PAGE_ROUND_WAITS[0]]
    assert wfs.requests == [4, 4]


def test_query_after_download(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    emodnet_local._index.memo.clear()
    feats = [_poly_feature(2, (-41, 30, -40, 31))]      # Sand
    monkeypatch.setattr(emodnet_local, 'http_get', _wfs(feats))
    emodnet_local.download_emodnet_db()                 # → <cache>/emodnet/

    bp = emodnet_local.fetch_bottom_emodnet_local((30.5, -40.5))
    assert bp.acoustic_type == 'half-space' and bp.grain_size_phi == 2.0
    with pytest.raises(DataFetchError, match=r'European seas \+ Caribbean only'):
        emodnet_local.fetch_emodnet_substrate_local((0.0, -140.0))   # mid-Pacific, no polygon


def test_transect_holds_and_varies(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    emodnet_local._index.memo.clear()
    feats = [_poly_feature(2, (-41, 30, -40, 31)),
             _poly_feature(1, (-41, 31, -40, 32))]      # Sand then Mud band
    monkeypatch.setattr(emodnet_local, 'http_get', _wfs(feats))
    emodnet_local.download_emodnet_db()
    rdb = fetch_bottom_transect(
        (30.5, -40.5), (31.5, -40.5), source='emodnet', n_points=3)
    assert rdb.halfspace_sound_speed.shape == (3,)
    assert (rdb.halfspace_sound_speed > 1500).all()
    # Sand (ϕ 2.0) at the start, Mud to muddy Sand (ϕ 5.0) at the end: the
    # first and last sound speeds differ, sand the faster.
    assert rdb.halfspace_sound_speed[0] != rdb.halfspace_sound_speed[-1]
    assert rdb.halfspace_sound_speed[0] > rdb.halfspace_sound_speed[-1]


def test_unknown_folk_class_refuses_default(tmp_path, monkeypatch):
    # An out-of-range Folk-5 code must raise rather than fabricate a default
    # 'mixed sediment' bottom.
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    emodnet_local._index.memo.clear()
    feats = [_poly_feature(99, (-41, 30, -40, 31))]     # bogus class
    monkeypatch.setattr(emodnet_local, 'http_get', _wfs(feats))
    emodnet_local.download_emodnet_db()
    with pytest.raises(DataFetchError, match='unrecognised Folk-5'):
        emodnet_local.fetch_bottom_emodnet_local((30.5, -40.5))


def test_missing_cache_names_install_flag(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    emodnet_local._index.memo.clear()
    with pytest.raises(ConfigurationError, match='install.sh --data emodnet'):
        emodnet_local.fetch_bottom_emodnet_local((56.0, 3.0))


def test_a_shared_boundary_point_resolves_to_the_lowest_polygon_index(
        tmp_path, monkeypatch):
    pytest.importorskip('shapely')
    from uacpy.data import emodnet_local
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    emodnet_local._index.memo.clear()
    feats = [_poly_feature(2, (-41, 30, -40, 31)),
             _poly_feature(1, (-41, 31, -40, 32))]   # share the lat=31 edge
    monkeypatch.setattr(emodnet_local, 'http_get', _wfs(feats))
    emodnet_local.download_emodnet_db()
    sub = emodnet_local.fetch_emodnet_substrate_local((31.0, -40.5))  # on the shared edge
    assert sub.folk_class == 2                            # polygon index 0
    assert sub.folk_class_scheme == 'folk5'


def test_the_package_level_bottom_names_are_the_source_dispatchers():
    """``uacpy.data`` exports one seabed fetcher per shape, taking the source
    as an argument; each provider's own fetchers live in its module only, so
    the offline EMODnet polygons and the NCEI grain-size samples are never
    told apart by a name suffix."""
    from uacpy import data
    from uacpy.data import environment, sediment_db
    assert data.fetch_bottom is environment.fetch_bottom
    assert data.fetch_bottom_transect is environment.fetch_bottom_transect
    for name in ('fetch_bottom_emodnet_local', 'fetch_bottom_grainsize'):
        assert name not in data.__all__
        assert not hasattr(data, name), name
    assert callable(emodnet_local.fetch_bottom_emodnet_local)
    assert callable(sediment_db.fetch_bottom_grainsize)
    assert not hasattr(emodnet_local, 'fetch_bottom_grainsize')
