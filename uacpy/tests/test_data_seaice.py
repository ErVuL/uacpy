"""Tests for the NSIDC sea-ice climatology backend (uacpy.data.seaice_local)."""

import warnings

import numpy as np
import pytest

from uacpy.core.exceptions import (
    ConfigurationError, DataFetchError, ProvenanceWarning,
)
from uacpy.core.geo import great_circle_km
from uacpy.data import seaice_local
from uacpy.tests.conftest import recorded_warnings


def test_decode_to_fraction():
    a = np.array([[0, 500, 1000], [2510, 2530, 2540]], dtype=np.uint16)
    f = seaice_local._to_fraction(a)
    assert f[0].tolist() == [0.0, 0.5, 1.0]      # concentration ×10 → fraction
    assert f[1, 0] == 1.0                         # pole hole → perennial ice
    assert np.isnan(f[1, 1]) and np.isnan(f[1, 2])   # coast / land


class _FakeTF:
    """Stands in for a ``pyproj.Transformer``, forward and inverse.

    The forward map sends every coordinate to one projected point, so it has
    no true inverse; ``direction='INVERSE'`` returns the seed lon/lat the fake
    was built to represent. That is what ``_cell_center`` calls to name a
    substituted cell, and no test here asserts on the coordinates it reports.
    """

    def __init__(self, x, y, lon=0.0, lat=85.0):
        self._x, self._y = x, y
        self._lon, self._lat = lon, lat

    def transform(self, a, b, direction=None):
        if direction == 'INVERSE':
            return self._lon, self._lat
        return self._x, self._y


@pytest.fixture
def synthetic_model(monkeypatch):
    g = seaice_local._GRID['N']
    # A point that maps to pixel (row=2, col=3) of the North grid.
    x = g['x0'] + 3 * g['px']
    y = g['y0'] - 2 * g['px']
    north = np.zeros((12, 5, 6), dtype=np.float32)
    north[2, 2, 3] = 0.7                          # March, that pixel
    # June: one unobserved pixel amid observed water — NSIDC's coastline class,
    # withheld for land spillover, not because the cell is dry.
    north[5] = 0.8
    north[5, 2, 3] = np.nan
    # September: nothing observed anywhere, which is what genuine land looks
    # like once the climatology has averaged the flag codes away.
    north[8] = np.nan
    model = {'tf': {'N': _FakeTF(x, y), 'S': _FakeTF(0.0, 0.0)},
             'N': north, 'S': np.zeros((12, 5, 6), dtype=np.float32),
             'years': [2019, 2023]}
    monkeypatch.setattr(seaice_local, '_model', lambda: model)
    return model


def test_concentration_value(synthetic_model):
    assert seaice_local.fetch_sea_ice_concentration((85.0, 0.0), month=3) == \
        pytest.approx(0.7)


def test_concentration_by_date(synthetic_model):
    assert seaice_local.fetch_sea_ice_concentration((85.0, 0.0),
                                                    date='2026-03-15') == pytest.approx(0.7)


def test_land_raises(synthetic_model):
    """No observed cell within the search radius means the point is inland."""
    with pytest.raises(DataFetchError, match='inland'):
        seaice_local.fetch_sea_ice_concentration((85.0, 0.0), month=9)


def test_a_coastal_spillover_cell_takes_its_observed_neighbour(synthetic_model):
    """NSIDC withholds a concentration at its coastline class because of land
    spillover in the passive-microwave footprint, not because the cell is dry,
    and the averaged climatology cannot tell that class from true land — both are
    NaN. Reading such a cell as open water put a pressure-release surface in the
    middle of pack ice: measured at Tiksi (71.65, 128.90) and Pond Inlet
    (72.70, -77.95), both of which sit in 93-99 % March ice."""
    got = seaice_local.fetch_sea_ice_concentration((85.0, 0.0), month=6)
    assert got == pytest.approx(0.8)


def test_out_of_grid_is_ice_free(monkeypatch):
    far = {'tf': {'N': _FakeTF(1e9, 1e9), 'S': _FakeTF(1e9, 1e9)},
           'N': np.zeros((12, 5, 6), np.float32), 'S': np.zeros((12, 5, 6), np.float32),
           'years': [2019, 2023]}
    monkeypatch.setattr(seaice_local, '_model', lambda: far)
    assert seaice_local.fetch_sea_ice_concentration((85.0, 0.0), month=3) == 0.0


def test_date_and_month_rejected(synthetic_model):
    with pytest.raises(ConfigurationError, match='not both'):
        seaice_local.fetch_sea_ice_concentration((85.0, 0.0), date='2026-03-01', month=3)


def test_requires_date_or_month(synthetic_model):
    with pytest.raises(ConfigurationError, match='date.*month'):
        seaice_local.fetch_sea_ice_concentration((85.0, 0.0))


def test_transect_classifies_each_waypoint_from_its_own_cell(monkeypatch):
    # Two latitude bands of the North grid, both in column 3: row 1 (poleward
    # of 85.25°N) holds 0.9 pack ice, row 3 (equatorward) holds 0.05 open
    # water. Waypoints at 86, 85.67, 85.33, 85°N each read their own cell.
    g = seaice_local._GRID['N']

    class _LatBandTF:
        def transform(self, a, b, direction=None):
            if direction == 'INVERSE':       # a cell centre: its band's latitude
                return 0.0, (85.5 if b > g['y0'] - 2 * g['px'] else 85.0)
            row = 1 if b >= 85.25 else 3
            return g['x0'] + 3.5 * g['px'], g['y0'] - (row + 0.5) * g['px']

    north = np.zeros((12, 5, 6), dtype=np.float32)
    north[2, 1, 3] = 0.9
    north[2, 3, 3] = 0.05
    model = {'tf': {'N': _LatBandTF(), 'S': _LatBandTF()},
             'N': north, 'S': np.zeros((12, 5, 6), dtype=np.float32),
             'years': [2019, 2023]}
    monkeypatch.setattr(seaice_local, '_model', lambda: model)

    track = seaice_local.fetch_sea_ice_concentration_transect(
        (86.0, 0.0), (85.0, 0.0), month=3, n_points=4)
    r, c = track.ranges, track.data
    # One record per waypoint: its own requested point and the centre of
    # the cell it read (85.5 N in the pack-ice band, 85.0 N in the other).
    assert [p.source.id for p in track.provenance] == ['seaice'] * 4
    assert [p.requested_point[0] for p in track.provenance] == \
        pytest.approx(track.lats.tolist())
    assert [p.data_point[0] for p in track.provenance] == \
        pytest.approx([85.5, 85.5, 85.5, 85.0])
    assert r.shape == (4,) and c.shape == (4,)
    assert r[0] == 0.0 and np.all(np.diff(r) > 0)
    assert c.tolist() == pytest.approx([0.9, 0.9, 0.9, 0.05])
    # 'auto' keeps one waypoint per cell crossed, the ends anchored.
    auto = seaice_local.fetch_sea_ice_concentration_transect(
        (86.0, 0.0), (85.0, 0.0), month=3, n_points='auto', max_points=50)
    assert auto.lats.tolist() == pytest.approx([86.0, 85.0])
    assert auto.data.tolist() == pytest.approx([0.9, 0.05])
    assert len(auto.provenance) == 2
    # The same per-waypoint zones drive the surface classification: 0.9 ≥ the
    # 15 % ice-edge → elastic canopy, 0.05 < it → open-water vacuum.
    surf = seaice_local.fetch_sea_ice_surface_transect(
        (86.0, 0.0), (85.0, 0.0), month=3, n_points=4)
    assert [bp.acoustic_type for bp in surf.nodes] == \
        ['half-space', 'half-space', 'half-space', 'vacuum']


def test_fetch_sea_ice_surface_transect(synthetic_model):
    # March pixel reads 0.7 ≥ threshold along the whole transect → an elastic
    # Surface carrier with one node per waypoint.
    from uacpy.core.surface import Surface
    surf = seaice_local.fetch_sea_ice_surface_transect(
        (85.0, 0.0), (85.5, 0.0), month=3, n_points=4)
    assert isinstance(surf, Surface)
    assert surf.n_ranges == 4 and surf.is_elastic
    assert surf.at(range=0).acoustic_type == 'half-space'
    assert {p.source.id for p in surf.data_sources} == {'seaice'}
    assert [p.range for p in surf.data_sources] == list(surf.ranges)


def test_auto_transect_places_ice_edge_at_observed_boundary(monkeypatch):
    """Regression: the 'auto' collapse must keep the probe samples bracketing
    each zone change. The former midpoint collapse anchored a two-run
    (ice → open water) transect at its endpoints only, and the nearest-node
    ``Surface`` then rebuilt the edge at mid-transect — 600+ km off the
    NSIDC March edge on an (85°N, 0°E) → (60°N, 0°E) transect."""
    length = 1_000_000.0
    edge_m = 300_000.0                    # ice for r < edge_m, open water beyond
    probe_n = 200
    step_m = length / (probe_n - 1)

    def fake_transect(start, end, *, date=None, month=None, n_points=6,
                      max_distance_km=None):
        r = np.linspace(0.0, length, n_points)
        return _track(r, np.where(r < edge_m, 0.9, 0.0))

    monkeypatch.setattr(seaice_local, 'fetch_sea_ice_concentration_transect',
                        fake_transect)
    surf = seaice_local.fetch_sea_ice_surface_transect(
        (85.0, 0.0), (60.0, 0.0), month=3, max_points=probe_n)
    rr = np.asarray(surf.ranges, dtype=float)
    kinds = [bp.acoustic_type for bp in surf.nodes]
    assert rr[0] == 0.0 and rr[-1] == pytest.approx(length)
    assert kinds[0] == 'half-space' and kinds[-1] == 'vacuum'
    # Nearest-node reconstruction transitions midway between adjacent kept
    # nodes of different kind; that must land within one probe step of the
    # edge the probe observed.
    transitions = [(rr[i] + rr[i + 1]) / 2.0
                   for i in range(len(kinds) - 1) if kinds[i] != kinds[i + 1]]
    assert len(transitions) == 1
    assert abs(transitions[0] - edge_m) <= step_m
    assert surf.at(range=edge_m - step_m).acoustic_type == 'half-space'
    assert surf.at(range=edge_m + step_m).acoustic_type == 'vacuum'


def test_an_explicit_count_is_used_as_given_and_refused_above_max_points(
        monkeypatch):
    seen = []

    def fake_transect(start, end, *, date=None, month=None, n_points=6,
                      max_distance_km=None):
        seen.append(n_points)
        return _track(np.linspace(0.0, 1.0e6, n_points), np.full(n_points, 0.9))

    monkeypatch.setattr(seaice_local, 'fetch_sea_ice_concentration_transect',
                        fake_transect)
    seaice_local.fetch_sea_ice_surface_transect(
        (85.0, 0.0), (60.0, 0.0), month=3, n_points=1500)
    seaice_local.fetch_sea_ice_surface_transect(
        (85.0, 0.0), (60.0, 0.0), month=3, n_points=3, max_points=3)
    assert seen == [1500, 3]
    with pytest.raises(ConfigurationError,
                       match=r'n_points=4 exceeds max_points=3'):
        seaice_local.fetch_sea_ice_surface_transect(
            (85.0, 0.0), (60.0, 0.0), month=3, n_points=4, max_points=3)
    assert seen == [1500, 3]


def test_auto_transect_collapses_a_uniform_zone_to_one_node(monkeypatch):
    """A single run (ice everywhere) still collapses to one range-independent
    node — two identical columns would read as a range-dependent surface."""
    def fake_transect(start, end, *, date=None, month=None, n_points=6,
                      max_distance_km=None):
        return _track(np.linspace(0.0, 1.0e6, n_points), np.full(n_points, 0.9))

    monkeypatch.setattr(seaice_local, 'fetch_sea_ice_concentration_transect',
                        fake_transect)
    surf = seaice_local.fetch_sea_ice_surface_transect(
        (85.0, 0.0), (60.0, 0.0), month=3, max_points=50)
    assert surf.n_ranges == 1
    assert surf.at(range=0).acoustic_type == 'half-space'


@pytest.mark.parametrize('bad', [15, -0.01, 1.01, float('nan')])
def test_a_threshold_that_is_no_fraction_is_refused(bad):
    with pytest.raises(ConfigurationError, match='concentration fraction'):
        seaice_local.sea_ice_surface(0.3, threshold=bad)


def test_the_threshold_bounds_zero_and_one_are_accepted():
    assert seaice_local.sea_ice_surface(0.0, threshold=0.0) is not None
    assert seaice_local.sea_ice_surface(0.99, threshold=1.0) is None
    assert seaice_local.sea_ice_surface(1.0, threshold=1.0) is not None


def test_sea_ice_surface_gates_on_threshold():
    # Below the 15 % ice-edge → open water (no surface override).
    assert seaice_local.sea_ice_surface(0.10) is None
    assert seaice_local.sea_ice_surface(0.30, threshold=0.5) is None
    # At/above → an elastic ice canopy. Jensen, Kuperman, Porter & Schmidt,
    # *Computational Ocean Acoustics*, quote two attenuation pairs for the same
    # 3500/1800 m/s, 900 kg/m³ canopy: 0.4/1.0 dB/λ for the Arctic propagation
    # example and 0.5/1.0 dB/λ elsewhere. uacpy implements 0.4
    # (``SEA_ICE_COMPRESSIONAL_ATTENUATION``), so that is what this pins.
    bp = seaice_local.sea_ice_surface(0.15)
    assert bp is not None and bp.acoustic_type == 'half-space'
    assert (bp.sound_speed, bp.shear_speed, bp.density) == (3500.0, 1800.0, 0.9)
    assert (bp.attenuation, bp.shear_attenuation) == (0.4, 1.0)


def test_sea_ice_surface_nan_is_open_water():
    # A non-finite concentration (NaN land/coast/out-of-grid cell) must be
    # treated as open water, never silently as ice: NaN < threshold is False,
    # so without the isfinite guard a land pixel would get an elastic canopy.
    assert seaice_local.sea_ice_surface(np.nan) is None
    assert seaice_local.sea_ice_surface(float('inf')) is None


def test_fetch_sea_ice_surface(synthetic_model):
    # 0.7 at the March pixel >= threshold -> ice. June's unobserved pixel takes
    # its 0.8 neighbour, so it is ice too. September has nothing observed
    # anywhere -> inland -> raises.
    ice = seaice_local.fetch_sea_ice_surface((85.0, 0.0), month=3)
    assert [(p.source.id, p.requested_point) for p in ice.data_sources] == [
        ('seaice', (85.0, 0.0))]
    assert seaice_local.fetch_sea_ice_surface((85.0, 0.0), month=6) is not None
    with pytest.raises(DataFetchError, match='inland'):
        seaice_local.fetch_sea_ice_surface((85.0, 0.0), month=9)


def test_download_builds_climatology(tmp_path, monkeypatch):
    pytest.importorskip('tifffile')             # default dep; guard a stripped-down env
    monkeypatch.setattr(seaice_local, 'http_get', lambda url, **kw: b'TIFF')
    monkeypatch.setattr('tifffile.imread',
                        lambda b: np.full((4, 4), 600, dtype=np.uint16))
    out = seaice_local.download_seaice_db(cache_dir=str(tmp_path), years=[2023])
    assert out.exists()
    with np.load(out, allow_pickle=False) as climo:
        assert climo['N'].shape == (12, 4, 4)
        assert np.allclose(climo['N'], 0.6)      # 600/1000


def test_a_full_climatology_builds_without_a_coverage_warning(tmp_path,
                                                              monkeypatch):
    """Every requested grid decodes, so nothing is skipped and the build is
    silent — the warning below must not fire on a healthy download."""
    pytest.importorskip('tifffile')
    monkeypatch.setattr(seaice_local, 'http_get', lambda url, **kw: b'TIFF')
    monkeypatch.setattr('tifffile.imread',
                        lambda b: np.full((4, 4), 600, dtype=np.uint16))
    with warnings.catch_warnings():
        warnings.simplefilter('error')           # any warning fails the test
        seaice_local.download_seaice_db(cache_dir=str(tmp_path),
                                        years=[2022, 2023])


def test_a_partial_climatology_says_how_thin_it_is(tmp_path, monkeypatch):
    """A grid that will not fetch or decode is skipped, so a month can be
    averaged over fewer years than were requested. Only a month with nothing
    at all raises; a partial one is a valid but thinner climatology, and
    silence would present a one-year mean as the two-year mean asked for."""
    pytest.importorskip('tifffile')
    monkeypatch.setattr(seaice_local, 'http_get', lambda url, **kw: b'TIFF')

    calls = {'n': 0}

    def flaky(buf):
        # Fail March of the first year only: that month averages 1 of 2 years
        # while the other eleven get both, so the shortfall is per-month.
        calls['n'] += 1
        if calls['n'] == 3:
            raise ValueError('truncated TIFF')
        return np.full((4, 4), 600, dtype=np.uint16)

    monkeypatch.setattr('tifffile.imread', flaky)
    with pytest.warns(UserWarning, match=r'3: 1/2'):
        out = seaice_local.download_seaice_db(cache_dir=str(tmp_path),
                                              years=[2022, 2023])
    with np.load(out, allow_pickle=False) as climo:
        assert climo['N'].shape == (12, 4, 4)    # still a usable climatology


def test_a_never_observed_cell_averages_to_nan_with_no_warnings_window(
        tmp_path, monkeypatch, recwarn):
    """A cell no year observed (land, coast: code 2540) averages to NaN and
    an observed one to the mean of its observations, as np.nanmean gives —
    with no warning, and without a warnings.catch_warnings window, which
    edits the process-global filter list for every thread while held."""
    pytest.importorskip('tifffile')

    def no_window(*a, **k):
        raise AssertionError('a process-global warnings window was opened')

    def grid(buf):
        year_2022 = b'_2022' in buf.getvalue()
        return np.array([[2540, 600, 2540 if year_2022 else 400],
                         [1000, 1000, 1000]], dtype=np.uint16)

    monkeypatch.setattr(seaice_local, 'http_get',
                        lambda url, **kw: url.encode())
    monkeypatch.setattr('tifffile.imread', grid)
    with monkeypatch.context() as during:   # pytest itself opens windows
        during.setattr(seaice_local.warnings, 'catch_warnings', no_window)
        out = seaice_local.download_seaice_db(cache_dir=str(tmp_path),
                                              years=[2022, 2023])
    with np.load(out, allow_pickle=False) as climo:
        north = climo['N']
    assert north.shape == (12, 2, 3) and north.dtype == np.float32
    assert np.isnan(north[:, 0, 0]).all()
    assert np.allclose(north[:, 0, 1], 0.6)
    assert np.allclose(north[:, 0, 2], 0.4)      # observed in 2023 only
    assert np.allclose(north[:, 1, :], 1.0)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_fetch_sea_ice_surface_transect_warns_once_for_no_data_waypoints(monkeypatch):
    def fake_transect(start, end, *, date=None, month=None, n_points=6,
                      max_distance_km=None):
        conc = np.full(n_points, 0.9)
        conc[:2] = np.nan                      # land clipped along the track
        return _track(np.linspace(0.0, 1.0e5, n_points), conc)

    monkeypatch.setattr(seaice_local, 'fetch_sea_ice_concentration_transect',
                        fake_transect)
    with recorded_warnings() as rec:
        surf = seaice_local.fetch_sea_ice_surface_transect(
            (85.0, 0.0), (60.0, 0.0), month=3, n_points=8)
    hits = [w for w in rec if 'no NSIDC concentration' in str(w.message)]
    assert len(hits) == 1
    # Folded into the call's one provenance notice, not a warning of its own.
    from uacpy.core.exceptions import ProvenanceWarning
    assert hits[0].category is ProvenanceWarning
    assert '2 of 8' in str(hits[0].message)
    assert 'not measured' in str(hits[0].message)
    # The no-data waypoints classify as open water (vacuum), not as ice.
    assert surf.at(range=0).acoustic_type == 'vacuum'


def test_fetch_sea_ice_surface_transect_with_full_coverage_does_not_warn(monkeypatch):
    def fake_transect(start, end, *, date=None, month=None, n_points=6,
                      max_distance_km=None):
        conc = np.where(np.arange(n_points) < n_points // 2, 0.9, 0.0)
        return _track(np.linspace(0.0, 1.0e5, n_points), conc)

    monkeypatch.setattr(seaice_local, 'fetch_sea_ice_concentration_transect',
                        fake_transect)
    with recorded_warnings() as rec:
        seaice_local.fetch_sea_ice_surface_transect(
            (85.0, 0.0), (60.0, 0.0), month=3, n_points=8)
    assert not [w for w in rec if 'no NSIDC concentration' in str(w.message)]


def test_sea_ice_names_the_cell_it_substituted(monkeypatch):
    """The hop to a neighbouring observed cell is up to 2 cells (50 km) and
    changes the answer, so the offset rule warns with the cell it read and
    the km, one cell past the own cell's half-diagonal; a
    ``max_distance_km`` below the hop refuses it."""
    pytest.importorskip('pyproj')
    from uacpy.data import seaice_local
    grid = np.full((12, 5, 5), np.nan, dtype=np.float32)
    grid[:, 2, 3] = 0.8                       # one observed cell, east of centre
    model = {'tf': {h: seaice_local._pyproj_transformer(
        seaice_local._GRID[h]['epsg']) for h in ('N', 'S')},
        'N': grid, 'S': grid, 'years': [2019, 2023]}
    monkeypatch.setattr(seaice_local, '_model', lambda: model)
    monkeypatch.setattr(seaice_local, '_rowcol',
                        lambda m, hemi, lat, lon: (2, 2))
    here = seaice_local._cell_center(model, 'N', 2, 2)
    there = seaice_local._cell_center(model, 'N', 2, 3)
    hop = float(great_circle_km(*here, *there))
    assert hop > seaice_local._cell_half_diagonal_km(model, 'N', 2, 2)
    with pytest.warns(ProvenanceWarning,
                      match=rf'the cell centred .* {hop:.1f} km'):
        conc, prov = seaice_local._sea_ice_at(here, month=3)
    assert conc == pytest.approx(0.8)
    assert prov.data_point == pytest.approx(there)
    assert prov.offset_km == pytest.approx(hop)
    with pytest.raises(DataFetchError, match='max_distance_km'):
        seaice_local.fetch_sea_ice_concentration(here, month=3,
                                                 max_distance_km=hop - 0.1)
    with pytest.warns(ProvenanceWarning):
        assert seaice_local.fetch_sea_ice_concentration(
            here, month=3, max_distance_km=hop + 0.1) == pytest.approx(0.8)


def test_sea_ice_direct_hit_is_silent(monkeypatch):
    pytest.importorskip('pyproj')
    from uacpy.data import seaice_local
    grid = np.full((12, 5, 5), 0.8, dtype=np.float32)
    model = {'tf': {h: seaice_local._pyproj_transformer(
        seaice_local._GRID[h]['epsg']) for h in ('N', 'S')},
        'N': grid, 'S': grid, 'years': [2019, 2023]}
    monkeypatch.setattr(seaice_local, '_model', lambda: model)
    monkeypatch.setattr(seaice_local, '_rowcol',
                        lambda m, hemi, lat, lon: (2, 2))
    here = seaice_local._cell_center(model, 'N', 2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert seaice_local.fetch_sea_ice_concentration(
            here, month=3) == pytest.approx(0.8)
        _conc, prov = seaice_local._sea_ice_at(here, month=3)
    assert prov.offset_km == pytest.approx(0.0, abs=1e-6)


def test_sea_ice_canopy_roughness_is_opt_in():
    """The published 0.4/1.0 dB/λ parameters describe a smooth plate, so the
    default stays 0; a caller who wants the scattering passes a roughness."""
    from uacpy.data.seaice_local import (SEA_ICE_TYPICAL_ROUGHNESS,
                                         sea_ice_surface)
    smooth = sea_ice_surface(0.9)
    rough = sea_ice_surface(0.9, roughness=SEA_ICE_TYPICAL_ROUGHNESS)
    assert not smooth.roughness
    assert rough.roughness == pytest.approx(SEA_ICE_TYPICAL_ROUGHNESS)
    for field in ('sound_speed', 'shear_speed', 'density', 'attenuation',
                  'shear_attenuation'):
        assert getattr(smooth, field) == getattr(rough, field)


def test_an_all_failing_first_year_sweep_stops_the_climatology_build(
        monkeypatch, tmp_path):
    """12 of 12 fetch failures in the first year sweep raise the typed
    error before any later year is attempted, so an unreachable server
    costs one sweep of retries, not five."""
    import uacpy.data.seaice_local as si
    calls = []
    def refused(url, **kwargs):
        calls.append(url)
        raise DataFetchError('connection refused')
    monkeypatch.setattr(si, 'http_get', refused)
    with pytest.raises(DataFetchError,
                       match=r'stopping before the remaining 4 year'):
        si.download_seaice_db(cache_dir=tmp_path, years=range(2021, 2026))
    assert len(calls) == 12


class TestTheObservedNeighbourNearestTheRequestIsTaken:
    def test_rank_orders_the_candidates(self):
        from uacpy.data.seaice_local import _observed_at
        grid = np.full((5, 5), np.nan)
        grid[1, 2] = 0.3            # ring-1 meridional neighbour, first in ring order
        grid[2, 3] = 0.7            # ring-1 zonal neighbour, nearer to a request at col 2.9
        value, cell = _observed_at(grid, 2, 2)
        assert cell == (1, 2)       # ring order: the file-order tie
        value, cell = _observed_at(grid, 2, 2, rank=lambda r, c: (r - 2.0) ** 2 + (c - 2.9) ** 2)
        assert cell == (2, 3) and value == 0.7

    def test_a_fractional_month_is_refused(self):
        from uacpy.data.seaice_local import fetch_sea_ice_concentration
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='integer month'):
            fetch_sea_ice_concentration((72.0, -150.0), month=6.7)


# ── climatology vintage (the reference period the cache records) ─────────────

def test_a_built_seaice_cache_records_its_years(tmp_path, monkeypatch):
    """The sea-ice default ``years`` is derived from ``date.today()`` at BUILD
    time, so without this key a cache's vintage differs per build and cannot
    be recovered from the file."""
    pytest.importorskip('tifffile')
    monkeypatch.setattr(seaice_local, 'http_get', lambda url, **kw: b'TIFF')
    monkeypatch.setattr('tifffile.imread',
                        lambda b: np.full((4, 4), 600, dtype=np.uint16))
    out = seaice_local.download_seaice_db(cache_dir=str(tmp_path),
                                          years=[2021, 2022, 2023])
    with np.load(out, allow_pickle=False) as climo:
        assert [int(y) for y in climo['years']] == [2021, 2022, 2023]
        assert climo['N'].shape == (12, 4, 4)      # and the grids still land


def test_the_seaice_period_is_read_back_from_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    seaice_local._model.memo.clear()
    dest = tmp_path / 'seaice'
    dest.mkdir(parents=True)
    grids = {h: np.full((12, 4, 4), 0.6, dtype=np.float32) for h in ('N', 'S')}
    np.savez_compressed(dest / seaice_local.INDEX_FILE,
                        years=np.arange(2019, 2024, dtype=np.int32), **grids)
    monkeypatch.setattr(seaice_local, '_pyproj_transformer',
                        lambda epsg, **kw: _FakeTF(0.0, 0.0))
    assert seaice_local.climatology_period() == '2019-2023 (climatology)'


def test_a_seaice_cache_without_its_period_is_refused_as_unreadable(
        tmp_path, monkeypatch):
    """uacpy reads only the cache format it writes, which records the years
    averaged; a cache without them is refused with the reinstall hint."""
    from uacpy.data._cache import UnreadableCacheError
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    seaice_local._model.memo.clear()
    dest = tmp_path / 'seaice'
    dest.mkdir(parents=True)
    grids = {h: np.full((12, 4, 4), 0.6, dtype=np.float32) for h in ('N', 'S')}
    np.savez_compressed(dest / seaice_local.INDEX_FILE, **grids)
    monkeypatch.setattr(seaice_local, '_pyproj_transformer',
                        lambda epsg, **kw: _FakeTF(0.0, 0.0))
    with pytest.raises(UnreadableCacheError,
                       match=r'install\.sh --data seaice'):
        seaice_local.climatology_period()


def test_a_fetched_sea_ice_canopy_is_dated_by_the_cache_period(
        synthetic_model):
    """The canopy's own fetcher stamps the climatology period it read, so an
    environment built on it cites the vintage with no lookup of its own."""
    surface = seaice_local.fetch_sea_ice_surface((85.0, 0.0), month=3)
    (prov,) = surface.data_sources
    assert prov.source.id == 'seaice'
    assert prov.data_date == '2019-2023 (climatology)'


def _full_north(synthetic_model):
    """The synthetic climatology on the full 448 x 304 North grid (0.7 at
    the March pixel the fake projection maps to), which a SeaIceGrid
    requires."""
    north = np.zeros((12, 448, 304), dtype=np.float32)
    north[2, 2, 3] = 0.7
    synthetic_model['N'] = north
    return north


def test_editing_a_sea_ice_grid_leaves_the_climatology_untouched(
        synthetic_model):
    """The grid is a map for the user to mask or threshold; the record is
    read-only and ``np.array(grid)`` a copy, so the process-wide climatology
    the fetchers read does not change with it."""
    _full_north(synthetic_model)
    grid = seaice_local.fetch_sea_ice_grid(3, hemi='N')
    with pytest.raises(ValueError, match='read-only'):
        grid.concentration[2, 3] = 0.1
    edited = np.array(grid)
    edited[2, 3] = 0.1
    assert seaice_local.fetch_sea_ice_concentration((85.0, 0.0), month=3) == \
        pytest.approx(0.7)
    assert seaice_local.fetch_sea_ice_grid(3, hemi='N').concentration[2, 3] == \
        pytest.approx(0.7)


def test_fetch_sea_ice_grid_is_a_record_with_its_hemisphere_and_provenance(
        synthetic_model):
    """The map carries what its plot and an export need: the hemisphere,
    the month, the climatology's provenance; numpy reads its
    concentration."""
    north = _full_north(synthetic_model)
    grid = seaice_local.fetch_sea_ice_grid(3, hemi='N')
    assert isinstance(grid, seaice_local.SeaIceGrid)
    assert (grid.hemi, grid.month, grid.crs) == ('N', 3, 'EPSG:3411')
    assert grid.provenance.source.id == 'seaice'
    assert grid.provenance.data_date == '2019-2023 (climatology)'
    assert np.array_equal(np.asarray(grid), north[2])
    assert grid.concentration.dtype == np.float32


def test_the_grid_coordinates_are_the_cells_the_point_lookup_reads():
    """``x`` / ``y`` are the projected cell centres and ``lats`` / ``lons``
    their unprojection, the arithmetic of the point lookup's
    ``_cell_center``: the cell south-east of the pole (row 234, column 154
    north) and its southern twin."""
    for hemi, (row, col) in (('N', (234, 154)), ('S', (174, 158))):
        g = seaice_local._GRID[hemi]
        grid = seaice_local.SeaIceGrid(
            concentration=np.zeros(g['shape'], dtype=np.float32), hemi=hemi,
            month=1)
        assert grid.x.shape == (g['shape'][1],)
        assert grid.y.shape == (g['shape'][0],)
        assert grid.lats.shape == grid.lons.shape == g['shape']
        assert (grid.x[col], grid.y[row]) == (12500.0, -12500.0)
        model = {'tf': {hemi: seaice_local._pyproj_transformer(g['epsg'])}}
        lat, lon = seaice_local._cell_center(model, hemi, row, col)
        assert grid.lats[row, col] == pytest.approx(lat, abs=1e-9)
        assert grid.lons[row, col] == pytest.approx(lon, abs=1e-9)


@pytest.mark.parametrize('kwargs, match', [
    (dict(hemi='n'), r"hemi='n' is not a hemisphere of the NSIDC grid"),
    (dict(hemi='S'), r"\(448, 304\), the hemi='N' grid"),
    (dict(month=13), r'month=13'),
])
def test_a_sea_ice_grid_off_its_hemisphere_is_refused(kwargs, match):
    """The coordinates and the map's overlays are placed on the hemisphere's
    NSIDC cells, so a record whose array is another grid is refused."""
    fields = dict(concentration=np.zeros((448, 304)), hemi='N', month=3)
    fields.update(kwargs)
    with pytest.raises(ConfigurationError, match=match):
        seaice_local.SeaIceGrid(**fields)


def test_a_sea_ice_grid_round_trips_through_its_exports():
    """``to_dict`` / ``from_dict`` and ``to_xarray`` / ``from_xarray``
    rebuild the record; the xarray form carries the cell coordinates."""
    from uacpy.data import SOURCES, DataProvenance
    grid = seaice_local.SeaIceGrid(
        concentration=np.full((332, 316), 0.25), hemi='S', month=9,
        provenance=DataProvenance(source=SOURCES['seaice'],
                                  data_date='2019-2023 (climatology)'))
    back = seaice_local.SeaIceGrid.from_dict(grid.to_dict())
    assert (back.hemi, back.month) == ('S', 9)
    assert np.array_equal(back.concentration, grid.concentration)
    assert back.provenance.data_date == '2019-2023 (climatology)'
    pytest.importorskip('xarray')
    dataset = grid.to_xarray()
    assert dataset['concentration'].dims == ('y', 'x')
    assert np.array_equal(dataset['lat'].values, grid.lats)
    again = seaice_local.SeaIceGrid.from_xarray(dataset)
    assert (again.hemi, again.month) == ('S', 9)
    assert np.array_equal(again.concentration, grid.concentration)


def test_fetch_sea_ice_grid_names_the_bad_month_before_the_bad_hemisphere(monkeypatch):
    monkeypatch.setattr(seaice_local, '_model', lambda: pytest.fail('no grid load'))
    with pytest.raises(ConfigurationError, match='month=13'):
        seaice_local.fetch_sea_ice_grid(13, hemi='X')
    with pytest.raises(ConfigurationError, match="hemi must be 'N'/'S'"):
        seaice_local.fetch_sea_ice_grid(3, hemi='X')


def _track(ranges, concentration):
    """A concentration transect, as fetch_sea_ice_concentration_transect
    returns it (the waypoints play no part in the surface built from it)."""
    from uacpy.data import SOURCES, AlongTrack, DataProvenance
    n = len(ranges)
    return AlongTrack(ranges=ranges, lats=np.zeros(n), lons=np.zeros(n),
                      data=concentration, unit='1',
                      quantity='sea_ice_concentration',
                      provenance=(DataProvenance(source=SOURCES['seaice']),) * n)

