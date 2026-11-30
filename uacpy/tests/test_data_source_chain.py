"""Tests for the source-fallback chain (uacpy.data._chain): which attempt
answers, and the notice a chain gives when it passed over a source that
could not be asked — its installed copy missing or unreadable, its live
service not reached — rather than one that had no data at the point.
"""

import socket
import urllib.error

import pytest

from uacpy.core.exceptions import (
    ConfigurationError, DataFetchError, FallbackWarning, ProvenanceWarning,
)
from uacpy.data import _cache, _chain
from uacpy.data._http import ServiceUnreachableError
from uacpy.tests.conftest import recorded_warnings


def _missing(source='x'):
    return _cache.MissingCacheError(f"Offline {source} data not found.")


def _unreadable():
    return _cache.UnreadableCacheError("Cached data is present but unreadable.")


def _unreachable():
    return ServiceUnreachableError("Could not reach http://service.test.")


def _unavailable(status=503):
    """What http_get raises once a service has answered ``status`` through
    every retry."""
    try:
        raise urllib.error.HTTPError('http://service.test', status,
                                     'Service Unavailable', {}, None)
    except urllib.error.HTTPError as reply:
        error = DataFetchError(f"Request failed: HTTP {status}.")
        error.__cause__ = reply
        return error


def _no_coverage():
    return DataFetchError("No data at this point.")


def _answers(outcomes):
    """A chain ``call`` from ``{(source, backend): outcome}``: an exception
    is raised, anything else returned. Records the attempts made."""
    made = []

    def call(source, backend):
        made.append((source, backend))
        outcome = outcomes[(source, backend)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    call.made = made
    return call


def _first_answer(outcomes):
    """``first_answer`` over ``outcomes`` in order: its result and the
    warnings it gave."""
    with recorded_warnings() as rec:
        result = _chain.first_answer(list(outcomes), _answers(outcomes))
    return result, rec


class TestASourceThatCouldNotBeAskedIsNamed:
    """A later source answering after an earlier one said nothing about the
    data gives one FallbackWarning naming each such source."""

    @pytest.mark.parametrize('failures', [
        {('a', 'local'): _missing()},
        {('a', 'local'): _unreadable()},
        {('a', 'live'): _unreachable()},
        {('a', 'live'): _unavailable()},
        {('a', 'local'): _missing(), ('a', 'live'): _unreachable()},
        {('a', 'local'): _unreadable(), ('a', 'live'): _unreachable()},
        {('a', 'local'): _missing(), ('a', 'live'): _unavailable(429)},
    ], ids=['not-installed', 'unreadable', 'unreachable', 'unavailable',
            'not-installed-and-unreachable', 'unreadable-and-unreachable',
            'not-installed-and-unavailable'])
    def test_one_warning_names_the_skipped_source(self, failures):
        result, rec = _first_answer({**failures, ('b', 'local'): 'B'})
        assert result == ('B', ('b', 'local'))
        (notice,) = rec
        assert notice.category is FallbackWarning
        assert "'a'" in str(notice.message) and "'b'" in str(notice.message)

    def test_every_skipped_source_is_named_in_the_one_warning(self):
        result, rec = _first_answer({
            ('a', 'local'): _missing(), ('a', 'live'): _unreachable(),
            ('b', 'local'): _no_coverage(),
            ('c', 'local'): _missing(),
            ('d', 'live'): _unreachable(),
            ('e', 'local'): 'E'})
        assert result == ('E', ('e', 'local'))
        (notice,) = rec
        text = str(notice.message)
        assert all(f"'{source}'" in text for source in 'acde')
        assert "'b'" not in text

    def test_the_reason_tells_a_missing_copy_from_an_unreached_service(self):
        _, (not_installed,) = _first_answer({('a', 'local'): _missing(),
                                             ('b', 'local'): 'B'})
        _, (unreached,) = _first_answer({('a', 'live'): _unreachable(),
                                         ('b', 'local'): 'B'})
        assert str(not_installed.message) != str(unreached.message)


class TestASourceThatAnsweredAboutTheDataStaysQuiet:

    @pytest.mark.parametrize('failures', [
        {('a', 'live'): _no_coverage()},
        # The installed copy read "no data here": the source has answered.
        {('a', 'local'): _no_coverage()},
        # The copy is missing but the live twin answered about the data.
        {('a', 'local'): _missing(), ('a', 'live'): _no_coverage()},
        # The service refused the request itself: an answer, not an outage.
        {('a', 'live'): _unavailable(404)},
        # The caller's input, not the source's availability.
        {('a', 'live'): _chain.MissingPrerequisiteError("a requires date=.")},
        {('a', 'live'): ConfigurationError("a has no transect fetch.")},
    ], ids=['no-coverage', 'local-no-coverage', 'live-twin-no-coverage',
            'refused-request', 'missing-prerequisite', 'no-transect-fetch'])
    def test_no_warning(self, failures):
        result, rec = _first_answer({**failures, ('b', 'local'): 'B'})
        assert result == ('B', ('b', 'local'))
        assert list(rec) == []

    def test_a_live_twin_answering_for_its_missing_copy_is_the_same_source(
            self):
        result, rec = _first_answer({('a', 'local'): _missing(),
                                     ('a', 'live'): 'A'})
        assert result == ('A', ('a', 'live'))
        assert list(rec) == []

    def test_a_first_source_that_answers_gives_no_warning(self):
        result, rec = _first_answer({('a', 'local'): 'A',
                                     ('b', 'local'): 'B'})
        assert result == ('A', ('a', 'local'))
        assert list(rec) == []


def test_a_chain_nothing_answers_raises_and_gives_no_notice():
    outcomes = {('a', 'local'): _missing(), ('a', 'live'): _unreachable(),
                ('b', 'live'): _no_coverage()}
    with recorded_warnings() as rec:
        with pytest.raises(ServiceUnreachableError, match='Could not reach'):
            _chain.first_answer(list(outcomes), _answers(outcomes))
    assert list(rec) == []


def test_a_local_answer_ends_its_source_and_a_missing_copy_does_not():
    """The notice changes nothing about which attempts are made: a cached
    twin that read an answer ends its source, a missing one does not."""
    call = _answers({('a', 'local'): _no_coverage(), ('a', 'live'): 'A',
                     ('b', 'local'): _missing(), ('b', 'live'): 'B'})
    with recorded_warnings():
        result = _chain.first_answer(
            [('a', 'local'), ('a', 'live'), ('b', 'local'), ('b', 'live')],
            call)
    assert result == ('B', ('b', 'live'))
    assert call.made == [('a', 'local'), ('b', 'local'), ('b', 'live')]


# ── through fetch_environment ─────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _no_live_dry_point_check(monkeypatch):
    """fetch_environment's fetchers first ask whether the point is dry, from
    the GEBCO grid or else OpenTopoData; these tests are about the chains
    behind that check, so it never reaches the network."""
    from uacpy.data import bathymetry, environment
    noop = lambda point, **kw: None                            # noqa: E731
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point', noop)
    monkeypatch.setattr(environment, '_refuse_a_dry_point', noop)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A synthetic cache holding GEBCO (1500 m everywhere), one WOA23
    column and the grain-size samples at (30.5, -40.5)."""
    pytest.importorskip('netCDF4')
    from uacpy.data import sediment_db, woa23_local
    from uacpy.tests._cache_builders import (_write_gebco, _write_sediment,
                                             _write_woa)
    root = tmp_path / 'data_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    woa23_local._DATASETS.clear()
    sediment_db._samples.memo.clear()
    _write_gebco(root)
    _write_woa(root)
    _write_sediment(root)
    yield root
    _cache.invalidate_grids()
    woa23_local._DATASETS.clear()
    sediment_db._samples.memo.clear()


@pytest.fixture
def no_network(monkeypatch):
    """Every request fails as on a host with no name resolution: at once,
    with no retry and no wait."""
    from uacpy.data import _http

    def urlopen(request, timeout=None):
        raise urllib.error.URLError(socket.gaierror(
            socket.EAI_NONAME, 'Name or service not known'))

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.shutil, 'which', lambda name: None)


def _gmrt(monkeypatch, failure):
    """Every GMRT request ends in ``failure``."""
    from uacpy.data import gmrt_live

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(gmrt_live, 'http_get', fail)


def _naming(rec, source):
    return [w for w in rec if f"'{source}'" in str(w.message)]


def test_an_unreachable_source_is_named_once_by_fetch_environment(
        installed, monkeypatch):
    import uacpy.data as data
    _gmrt(monkeypatch, _unreachable())
    with recorded_warnings() as rec:
        env = data.fetch_environment(
            (30.5, -40.5), bathymetry_sources=('gmrt', 'gebco'),
            ssp_sources='local', bottom_sources='grainsize')
    assert [p.source.id for p in env.bathymetry.data_sources] == ['gebco']
    (notice,) = _naming(rec, 'gmrt')
    assert notice.category is ProvenanceWarning
    assert "'gebco'" in str(notice.message)


def test_a_source_with_no_coverage_is_not_named(installed, monkeypatch):
    import uacpy.data as data
    _gmrt(monkeypatch, _no_coverage())
    with recorded_warnings() as rec:
        env = data.fetch_environment(
            (30.5, -40.5), bathymetry_sources=('gmrt', 'gebco'),
            ssp_sources='local', bottom_sources='grainsize')
    assert [p.source.id for p in env.bathymetry.data_sources] == ['gebco']
    assert _naming(rec, 'gmrt') == []


def test_healthy_sources_give_no_notice(installed):
    """Each chain's first source is installed and answers, so no warning
    names a source: neither the one that answered nor the one behind it."""
    import uacpy.data as data
    with recorded_warnings() as rec:
        env = data.fetch_environment(
            (30.5, -40.5), bathymetry_sources=('gebco', 'gmrt'),
            ssp_sources=('woa23', 'copernicus'),
            bottom_sources=('grainsize', 'pelagic'))
    answered = [p.source.id for p in env.data_sources]
    assert answered == ['gebco', 'woa23', 'grainsize']
    for source in answered + ['gmrt', 'copernicus', 'pelagic']:
        assert _naming(rec, source) == []


def test_an_empty_cache_falling_to_the_last_resort_seabed_is_warned(
        tmp_path, monkeypatch, no_network):
    """With nothing installed and no network, bottom_sources='auto' ends on
    the depth and latitude rule: the one notice names the rule that answered
    and every seabed source that could not be asked on the way. MARS is not
    one of them: the point is outside its coverage, which it says without a
    request."""
    import uacpy.data as data
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()
    with recorded_warnings() as rec:
        env = data.fetch_environment((30.5, -40.5), bathymetry=3000.0,
                                     ssp=1500.0, bottom_sources='auto')
    assert [p.source.id for p in env.data_sources] == ['pelagic']
    (notice,) = _naming(rec, 'pelagic')
    text = str(notice.message)
    assert all(f"'{source}'" in text
               for source in ('emodnet', 'grainsize', 'diesing'))
    assert "'mars'" not in text


def test_a_transect_names_a_skipped_source_once(tmp_path, monkeypatch,
                                                no_network):
    """A range-dependent seabed asks the chain at every waypoint; the
    notice is one item of the fetch's one summary, not one per waypoint."""
    import uacpy.data as data
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()
    with recorded_warnings() as rec:
        data.fetch_environment(
            (30.5, -40.5), transect_to=(30.5, -39.5),
            bathymetry=[[0.0, 3000.0], [96000.0, 3200.0]], ssp=1500.0,
            bottom_sources='local', bottom_n_points=4)
    (notice,) = _naming(rec, 'pelagic')
    assert str(notice.message).count("'grainsize'") == 1


def test_an_empty_sample_directory_is_a_dataset_not_installed(tmp_path,
                                                              monkeypatch,
                                                              no_network):
    """A download that failed after creating ``sediment/`` leaves a
    directory with no sample file: the grain-size source is not installed,
    and the chain names it with the others it could not ask."""
    import uacpy.data as data
    from uacpy.data import sediment_db
    root = tmp_path / 'cache'
    (root / 'sediment').mkdir(parents=True)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    sediment_db._samples.memo.clear()
    with pytest.raises(_cache.MissingCacheError,
                       match='install.sh --data sediment'):
        sediment_db.fetch_bottom_grainsize((30.5, -40.5))
    with recorded_warnings() as rec:
        env = data.fetch_environment((30.5, -40.5), bathymetry=3000.0,
                                     ssp=1500.0, bottom_sources='local')
    assert [p.source.id for p in env.data_sources] == ['pelagic']
    (notice,) = _naming(rec, 'pelagic')
    assert all(f"'{source}'" in str(notice.message)
               for source in ('diesing', 'grainsize', 'emodnet'))
