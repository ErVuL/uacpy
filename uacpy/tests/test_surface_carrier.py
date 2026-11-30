"""Unit tests for the Surface / Bathymetry / Altimetry shape & property carriers."""


import numpy as np
import pytest

from uacpy.core.boundary import BoundaryProperties
from uacpy.core.surface import Surface
from uacpy.core.bathymetry import Bathymetry
from uacpy.core.altimetry import Altimetry
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.models.kraken import _checks, _window
from uacpy.tests.conftest import recorded_warnings
from uacpy.core.environment import Environment
import uacpy


def _ice():
    return BoundaryProperties(acoustic_type='half-space', sound_speed=3500.0,
                              density=0.9, shear_speed=1800.0, attenuation=1.0)


class TestSurfaceCarrier:
    def test_coerce_uniform_delegates_like_boundaryproperties(self):
        s = Surface.coerce(_ice())
        assert not s.is_range_dependent
        # delegated BoundaryProperties reads
        assert s.acoustic_type == 'half-space'
        assert s.sound_speed == 3500.0 and s.shear_speed == 1800.0

    def test_coerce_none_is_vacuum(self):
        s = Surface.coerce(None)
        assert s.acoustic_type == 'vacuum' and not s.is_range_dependent

    def test_range_dependent_at_isel_no_eval(self):
        openw = BoundaryProperties(acoustic_type='vacuum')
        s = Surface.coerce([(0.0, openw), (5000.0, _ice())])
        assert s.is_range_dependent and s.n_ranges == 2
        assert s.at(range=1000).acoustic_type == 'vacuum'      # nearest 0
        assert s.at(range=6000).acoustic_type == 'half-space'  # nearest 5000
        assert s.isel(range=1).shear_speed == 1800.0
        assert not hasattr(s, 'eval')                          # property carrier

    def test_collapse_r0_rmax_mean(self):
        s = Surface.coerce([(0.0, _ice()), (5000.0,
                            BoundaryProperties(acoustic_type='half-space',
                                               sound_speed=3700.0, density=0.92,
                                               shear_speed=2000.0))])
        assert s.collapse_range('r0').sound_speed == 3500.0
        assert s.collapse_range('rmax').sound_speed == 3700.0
        assert s.collapse_range('mean').sound_speed == pytest.approx(3600.0)

    def test_mismatched_ranges_raises(self):
        with pytest.raises(ConfigurationError,
                           match='must have the same length'):
            Surface(nodes=[_ice(), _ice()], ranges=[0.0])

    def test_isel_reads_a_whole_index_only(self):
        """A position is a whole number: 1.0 reads node 1, while 1.7, a bool
        or text is refused rather than truncated (int() would read 1.7 as
        1), on every range carrier with ``isel``."""
        from uacpy.core import Bottom, SeabedColumn, SedimentLayer
        s = Surface.coerce([(0.0, _ice()), (5000.0, _ice())])
        bathy = Bathymetry.coerce([(0.0, 10.0), (100.0, 20.0), (200.0, 30.0)])
        column = SeabedColumn(
            layers=[SedimentLayer(thickness=5.0, sound_speed=1600.0,
                                  density=1.6, attenuation=0.2)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1800.0, density=2.0,
                                         attenuation=0.5))
        bottom = Bottom(columns=[column, column], ranges=[0.0, 1.0])
        assert bathy.isel(range=1.0) == 20.0
        np.testing.assert_array_equal(bathy.isel(range=[0, 2.0]),
                                      [10.0, 30.0])
        for call in (lambda i: s.isel(range=i),
                     lambda i: bathy.isel(range=i),
                     lambda i: bottom.isel(range=i),
                     lambda i: column.isel(layer=i)):
            call(0.0)
            for bad in (1.7, True, 'a'):
                with pytest.raises(ConfigurationError,
                                   match='must be a whole index'):
                    call(bad)
        with pytest.raises(ConfigurationError, match='must be a whole index'):
            bathy.isel(range=[0, 1.5])

    def test_isel_out_of_range_is_typed(self):
        s = Surface.coerce([(0.0, _ice()), (5000.0, _ice())])
        with pytest.raises(IndexError, match="Surface.isel"):
            s.isel(range=99)
        with pytest.raises(IndexError, match="Surface.isel"):
            s.isel(range=-99)

    def test_collapse_mean_carries_roughness(self):
        a = BoundaryProperties(acoustic_type='half-space', sound_speed=3500.0,
                               density=0.9, shear_speed=1800.0, roughness=1.5)
        b = BoundaryProperties(acoustic_type='half-space', sound_speed=3500.0,
                               density=0.9, shear_speed=1800.0, roughness=2.5)
        s = Surface(nodes=[a, b], ranges=[0.0, 5000.0])
        assert s.collapse_range('mean').nodes[0].roughness == pytest.approx(2.0)
        assert s.collapse_range('median').nodes[0].roughness == pytest.approx(2.0)

    def test_a_uniform_surface_collapses_to_a_copy(self):
        """Every collapse returns a new carrier, a uniform surface too, so
        editing the result never edits the source (Bottom's contract)."""
        s = Surface.coerce(BoundaryProperties(
            acoustic_type='half-space', sound_speed=3500.0, density=0.9,
            roughness=1.0))
        out = s.collapse_range('r0')
        assert out is not s
        out.nodes[0].roughness = 5.0
        assert s.nodes[0].roughness == pytest.approx(1.0)


class TestAltimetryCarrier:
    """Heights are metres about the mean surface, **positive up** — the
    opposite sign to bathymetry depths, which are positive down. A negative
    height is a trough, not a deeper seabed."""

    def test_at_eval_isel(self):
        a = Altimetry(ranges=[0.0, 10000.0], heights=[0.0, -8.0])
        assert a.eval(range=5000) == pytest.approx(-4.0)       # linear
        assert a.at(range=4000) == 0.0                         # nearest node 0
        assert a.isel(range=1) == -8.0
        assert a.is_range_dependent and a.varies_with_range

    def test_heights_any_sign(self):
        a = Altimetry(ranges=[0.0, 5000.0], heights=[2.0, -3.0])  # crest + trough
        assert float(np.max(a.heights)) == 2.0 and a.eval(range=0) == 2.0

    def test_isel_out_of_range_is_typed(self):
        a = Altimetry(ranges=[0.0, 10000.0], heights=[0.0, -8.0])
        with pytest.raises(IndexError, match="Altimetry.isel"):
            a.isel(range=99)


class TestBathymetryCarrier:
    def test_at_eval_isel(self):
        b = Bathymetry(ranges=[0.0, 8000.0], depths=[100.0, 60.0])
        assert b.eval(range=4000) == pytest.approx(80.0)
        assert b.at(range=1000) == 100.0
        assert b.isel(range=1) == 60.0
        assert b.depth == 100.0 and b.is_range_dependent and b.varies_with_range

    def test_node_count_and_value_change_are_two_questions(self):
        from uacpy.core.environment import Environment
        flat = Bathymetry(ranges=[0.0, 8000.0], depths=[100.0, 100.0])
        assert flat.is_range_dependent and not flat.varies_with_range
        calm = Altimetry(ranges=[0.0, 8000.0], heights=[0.0, 0.0])
        assert calm.is_range_dependent and not calm.varies_with_range
        one = Bathymetry(ranges=[0.0], depths=[100.0])
        assert not one.is_range_dependent and not one.varies_with_range
        # the environment asks the bathymetry whether its depths change
        assert not Environment(bathymetry=flat, ssp=1500.0).is_range_dependent

    def test_positive_depth_enforced(self):
        with pytest.raises(ConfigurationError,
                           match='Bathymetry depths must be positive'):
            Bathymetry(ranges=[0.0], depths=[-5.0])

    def test_isel_out_of_range_is_typed(self):
        b = Bathymetry(ranges=[0.0, 8000.0], depths=[100.0, 60.0])
        with pytest.raises(IndexError, match="Bathymetry.isel"):
            b.isel(range=99)


class TestSurfaceModelBehaviour:
    """How a ``Surface`` reaches a model: it counts towards
    ``env.is_range_dependent``, and Kraken reads the *collapsed* surface
    rather than the raw carrier when deciding what the deck carries."""

    def _ice(self):
        return BoundaryProperties(acoustic_type='half-space', sound_speed=3500.0,
                                  density=0.9, shear_speed=1800.0,
                                  attenuation=0.5, shear_attenuation=1.0)

    def test_env_is_range_dependent_includes_surface(self):
        import uacpy
        env = uacpy.Environment(
            bathymetry=300.0, ssp=1500.0,
            surface=Surface.coerce([(0.0, BoundaryProperties(acoustic_type='vacuum')),
                                    (5000.0, self._ice())]))
        # surface-only range-dependence must register (else it is silently dropped)
        assert env.is_range_dependent
        assert env.range_max == 5000.0

    @pytest.mark.requires_binary
    def test_kraken_runs_under_an_ice_canopy(self):
        """An elastic top half-space is supported.

        ``krakenc.f90:220-222`` folds ``HSTop%cS`` into ``cMin``
        symmetrically with the bottom at ``:210-212``, so an ice canopy sets
        ``ElasticFlag`` and drags the automatic search floor to 0.84x the ice
        shear speed; the solver then chases the ice/water Scholte mode and
        fails at 1 kHz and 2 kHz. ``kraken._window.c_low_for`` pins the floor
        at the minimum compressional speed instead, and the band runs:
        measured 64.82 dB at 50 Hz, 65.03 at 120, 56.70 at 400, 58.17 at
        1 kHz and 60.24 at 2 kHz on a 300 m column under a 3500/1800 m/s
        canopy.
        """
        import numpy as np
        import uacpy
        env = uacpy.Environment(bathymetry=300.0, ssp=1500.0, surface=self._ice())
        src = uacpy.Source(depths=50.0, frequencies=120.0)
        rcv = uacpy.Receiver(depths=[100.0], ranges=[2000.0])
        tl = np.asarray(uacpy.Kraken(verbose=False).compute_field(env, src, rcv).dB,
                        dtype=float)
        assert np.isfinite(tl).all()

    @pytest.mark.requires_binary
    def test_an_ice_canopy_pins_the_phase_speed_floor(self):
        """The floor is the minimum compressional speed, not KRAKEN's own
        automatic choice — which an elastic surface would drag below the
        waterborne modes."""
        import uacpy
        from uacpy.models.kraken import Kraken
        iced = uacpy.Environment(bathymetry=300.0, ssp=1500.0, surface=self._ice())
        fluid = uacpy.Environment(bathymetry=300.0, ssp=1500.0)
        model = Kraken(verbose=False)
        assert _window.c_low_for(
            iced, collapse=model._collapse,
            pinned_c_low=model.c_low) == pytest.approx(1500.0)
        # A wholly fluid environment still hands the choice to KRAKEN.
        model = Kraken(verbose=False)
        assert _window.c_low_for(fluid, collapse=model._collapse,
                                 pinned_c_low=model.c_low) == 0.0

    @pytest.mark.requires_binary
    def test_the_phase_speed_floor_reads_the_collapsed_surface(self):
        import uacpy
        # Kraken carries a single global top, so a range-dependent surface is
        # collapsed first; open water at r=0 collapses to vacuum, leaving no
        # elastic top and so no reason to pin the floor.
        env = uacpy.Environment(
            bathymetry=300.0, ssp=1500.0,
            surface=Surface.coerce([(0.0, BoundaryProperties(acoustic_type='vacuum')),
                                    (5000.0, self._ice())]))
        from uacpy.models.kraken import Kraken
        model = Kraken(verbose=False)
        assert _checks.has_elastic_surface(model._project_environment(env),
                                           collapse=model._collapse) is False


class TestSurfaceValidation:
    """A mean over mixed boundary types has no meaning, so it must raise
    rather than average a vacuum against a half-space."""

    def test_mixed_type_mean_collapse_clear_error(self):
        s = Surface.coerce([(0.0, BoundaryProperties(acoustic_type='vacuum')),
                            (5000.0, BoundaryProperties(acoustic_type='half-space',
                                                        sound_speed=3500.0,
                                                        density=0.9, shear_speed=1800.0))])
        with pytest.raises(ConfigurationError, match="single boundary type"):
            s.collapse_range('mean')


class TestRangeAxisFiniteness:
    """Every range axis goes through the shared ``_require_non_negative``
    validator, which checks finiteness first — ``+inf`` passes a bare
    ``< 0`` test and a strictly-increasing check, and NaN passes both."""

    @pytest.mark.parametrize('bad', [np.inf, np.nan])
    def test_surface_ranges_reject_non_finite(self, bad):
        with pytest.raises(ConfigurationError, match='finite'):
            Surface(nodes=[BoundaryProperties(), BoundaryProperties()],
                    ranges=[0.0, bad])

    def test_surface_ranges_reject_negative(self):
        with pytest.raises(ConfigurationError, match='non-negative'):
            Surface(nodes=[BoundaryProperties(), BoundaryProperties()],
                    ranges=[-1.0, 5.0])


class TestAltimetryProvenance:
    """``Altimetry`` carries ``data_sources`` like every other shape carrier,
    so a fetched sea surface keeps the date/coords the fetcher returned."""

    @staticmethod
    def _record():
        from uacpy.data.sources import DataProvenance, DataSource
        return DataProvenance(source=DataSource(
            id='test-altimetry', name='Test', used_for='altimetry',
            license='x', attribution='x', citation='x', url='x',
            commercial_use=True))

    def test_altimetry_carries_data_sources(self):
        alt = Altimetry(ranges=[0.0, 100.0], heights=[0.1, -0.2],
                        data_sources=(self._record(),))
        assert [r.source.id for r in alt.data_sources] == ['test-altimetry']

    def test_env_aggregates_altimetry_provenance(self):
        import uacpy
        alt = Altimetry(ranges=[0.0, 100.0], heights=[0.1, -0.2],
                        data_sources=(self._record(),))
        env = uacpy.Environment(name='t', bathymetry=100.0, ssp=1500.0,
                                altimetry=alt)
        assert [r.source.id for r in env.data_sources] == ['test-altimetry']

    def test_altimetry_rejects_bare_data_source(self):
        from uacpy.data.sources import DataSource
        bare = DataSource(id='x', name='x', used_for='x', license='x',
                          attribution='x', citation='x', url='x',
                          commercial_use=True)
        with pytest.raises(ConfigurationError, match='DataProvenance'):
            Altimetry(ranges=[0.0], heights=[0.0], data_sources=(bare,))

    def test_bathymetry_sibling_aggregates(self):
        import uacpy
        bathy = Bathymetry(ranges=[0.0, 100.0], depths=[100.0, 90.0],
                           data_sources=(self._record(),))
        env = uacpy.Environment(name='t', bathymetry=bathy, ssp=1500.0)
        assert [r.source.id for r in env.data_sources] == ['test-altimetry']


class TestDelegatedWritesAreValidated:
    """Writes through the Surface proxy obey the ``BoundaryProperties``
    construction rules, so the proxy cannot store a value on the nodes that
    their constructor would refuse."""

    @staticmethod
    def _halfspace_surface():
        return Surface.coerce(BoundaryProperties(sound_speed=1700.0))

    def test_a_type_field_write_rebuilds_every_node(self):
        """A type write goes through the ``BoundaryProperties`` constructor:
        a rigid type drops the half-space parameters, and a reflection file
        on a rigid node is the conflict the constructor refuses."""
        s = self._halfspace_surface()
        s.acoustic_type = 'rigid'
        assert repr(s.nodes[0]) == 'BoundaryProperties(rigid)'
        with pytest.raises(ConfigurationError, match='ignores half-space'):
            s.reflection_file = 'top.trc'
        assert s.nodes[0].reflection_file is None

    def test_numeric_rules_mirror_the_constructor(self):
        s = self._halfspace_surface()
        with pytest.raises(ConfigurationError, match='must be positive'):
            s.density = -3.0
        with pytest.raises(ConfigurationError, match='must be positive'):
            s.sound_speed = 0.0
        with pytest.warns(ValidityWarning, match='exceeds'):
            s.attenuation = 500.0
        with pytest.raises(ConfigurationError, match='non-negative'):
            s.roughness = -1.0

    def test_vacuum_nodes_reject_halfspace_params(self):
        s = Surface.coerce(None)
        with pytest.raises(ConfigurationError, match='vacuum'):
            s.sound_speed = 1700.0
        s.roughness = 0.5
        assert s.nodes[0].roughness == 0.5

    def test_valid_writes_reach_every_node(self):
        s = Surface.coerce([(0.0, _ice()), (5000.0, _ice())])
        s.attenuation = 0.7
        assert [p.attenuation for p in s.nodes] == [0.7, 0.7]
        assert s.attenuation == 0.7


class TestCollapseFileNodes:
    """'mean'/'median' over uniform 'file' nodes keeps the shared table and
    reduces only the roughness; distinct tables refuse to blend."""

    @staticmethod
    def _file_node(roughness):
        return BoundaryProperties(acoustic_type='file',
                                  reflection_file='top.trc',
                                  roughness=roughness)

    def test_shared_table_collapses_to_it_with_reduced_roughness(self):
        s = Surface.coerce([(0.0, self._file_node(0.1)),
                            (5000.0, self._file_node(0.3))])
        c = s.collapse_range('mean')
        node = c.nodes[0]
        assert node.acoustic_type == 'file'
        assert node.reflection_file == 'top.trc'
        assert node.roughness == pytest.approx(0.2)

    def test_distinct_tables_refuse_to_blend(self):
        a = self._file_node(0.1)
        b = BoundaryProperties(acoustic_type='file',
                               reflection_file='other.trc')
        s = Surface.coerce([(0.0, a), (5000.0, b)])
        with pytest.raises(ConfigurationError, match='different reflection'):
            s.collapse_range('median')


def _two_node_vacuum_surface():
    """Vacuum surface nodes at 0 and 5 km with roughness 1 m and 2 m."""
    return Surface(
        nodes=[
            BoundaryProperties(acoustic_type='vacuum', roughness=1.0),
            BoundaryProperties(acoustic_type='vacuum', roughness=2.0),
        ],
        ranges=np.array([0.0, 5000.0]))


class TestSurfaceAccessorsReturnCopies:
    """``Surface.at`` / ``Surface.isel`` hand back a copy, matching `Bottom`
    and ``Bottom.halfspace_at``. Returning the stored node from one accessor
    and a copy from another left a caller no way to tell which results were
    safe to mutate. The delegated attributes (``surface.roughness`` …) stay
    the in-place route: reads come from the r = 0 node, writes broadcast to
    every node, and ``.nodes[i]`` addresses one node."""

    def test_at_result_is_not_the_stored_node(self):
        s = _two_node_vacuum_surface()
        got = s.at(range=0.0)
        got.roughness = 99.0
        assert s.nodes[0].roughness == pytest.approx(1.0)

    def test_isel_result_is_not_the_stored_node(self):
        s = _two_node_vacuum_surface()
        got = s.isel(range=1)
        got.roughness = 99.0
        assert s.nodes[1].roughness == pytest.approx(2.0)

    def test_the_copies_carry_the_stored_values(self):
        s = _two_node_vacuum_surface()
        assert s.at(range=100.0).roughness == pytest.approx(1.0)
        assert s.at(range=4900.0).roughness == pytest.approx(2.0)
        assert s.isel(range=-1).acoustic_type == 'vacuum'

    def test_delegated_attribute_writes_reach_the_node(self):
        s = _two_node_vacuum_surface()
        s.roughness = 3.0
        assert s.nodes[0].roughness == pytest.approx(3.0)
        assert s.at(range=0.0).roughness == pytest.approx(3.0)


class TestSurfaceDelegatedWriteBroadcasts:
    """A delegated write (``surface.roughness = …``) propagates to every
    range node — a uniform broadcast. On a multi-node surface it warns,
    because it flattens any range dependence; ``.nodes[i]`` is the
    single-node route. On a single-node surface the broadcast and the one
    node are the same thing, so it is silent."""

    def test_a_multi_node_write_warns_and_reaches_every_node(self):
        s = _two_node_vacuum_surface()
        with pytest.warns(UserWarning, match=r"sets all 2 range nodes"):
            s.roughness = 3.0
        assert all(p.roughness == pytest.approx(3.0) for p in s.nodes)

    def test_the_multi_node_warning_names_the_callers_file(self):
        """The write is delegated through the helper the seabed carriers
        share, so the warning walks out of the package to the assigning
        line rather than counting frames to it."""
        s = _two_node_vacuum_surface()
        with recorded_warnings() as caught:
            s.roughness = 3.0
        (w,) = [w for w in caught if 'sets all 2 range' in str(w.message)]
        assert w.filename == __file__

    def test_the_multi_node_warning_points_at_properties(self):
        s = _two_node_vacuum_surface()
        with pytest.warns(UserWarning, match=r"\.nodes\[i\]"):
            s.roughness = 3.0

    def test_a_single_node_write_is_silent_and_writes_through(self):
        s = Surface(nodes=[
            BoundaryProperties(acoustic_type='vacuum', roughness=1.0)])
        with recorded_warnings() as caught:
            s.roughness = 5.0
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert s.nodes[0].roughness == pytest.approx(5.0)
        assert s.roughness == pytest.approx(5.0)


class TestSurfaceValidatesGrainSizePhi:
    """The delegated-write validator applies the ``BoundaryProperties``
    construction rules to ``surface.<field> = value``, and ``grain_size_phi``
    was the one field it stepped over entirely: a NaN or inf ϕ was stored
    where every sibling field rejects one, and ``None`` — the field's own
    unset value — died in ``float(None)`` with a bare ``TypeError``. The ϕ
    *range* stays unchecked here, as at construction: ϕ = −log₂(d/mm) is
    signed, and ``grain_size_to_geoacoustics`` warns naming each model's
    valid interval at the point of use."""

    @staticmethod
    def _surface():
        return Surface(nodes=[BoundaryProperties(
            acoustic_type='half-space', sound_speed=1600.0, density=1.8,
            attenuation=0.5)])

    @pytest.mark.parametrize('bad', [float('nan'), float('inf'),
                                     float('-inf')])
    def test_a_non_finite_phi_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match='grain_size_phi'):
            self._surface().grain_size_phi = bad

    def test_the_node_keeps_its_previous_value_after_a_refusal(self):
        s = self._surface()
        s.grain_size_phi = 3.5
        with pytest.raises(ConfigurationError,
                           match='grain_size_phi must be finite'):
            s.grain_size_phi = float('nan')
        assert s.nodes[0].grain_size_phi == pytest.approx(3.5)

    @pytest.mark.parametrize('phi', [3.5, 0.0, -2.0])
    def test_a_signed_finite_phi_is_stored(self, phi):
        s = self._surface()
        s.grain_size_phi = phi
        assert s.grain_size_phi == pytest.approx(phi)
        assert s.nodes[0].grain_size_phi == pytest.approx(phi)

    def test_none_clears_it(self):
        s = self._surface()
        s.grain_size_phi = 3.5
        s.grain_size_phi = None
        assert s.grain_size_phi is None
        assert s.nodes[0].grain_size_phi is None

    def test_the_write_reaches_every_node(self):
        s = Surface(nodes=[
            BoundaryProperties(acoustic_type='half-space', sound_speed=1600.0,
                               density=1.8, attenuation=0.5),
            BoundaryProperties(acoustic_type='half-space', sound_speed=1700.0,
                               density=1.9, attenuation=0.5)],
            ranges=np.array([0.0, 1000.0]))
        s.grain_size_phi = 4.0
        assert [p.grain_size_phi for p in s.nodes] == [4.0, 4.0]

    def test_a_parameter_free_node_refuses_it_first(self):
        s = Surface(nodes=[BoundaryProperties(acoustic_type='vacuum')])
        with pytest.raises(ConfigurationError, match='vacuum'):
            s.grain_size_phi = 3.5

    @pytest.mark.parametrize('field, bad', [
        ('density', -1.0), ('sound_speed', 0.0), ('roughness', -1.0),
        ('attenuation', -1.0), ('shear_speed', -1.0)])
    def test_every_sibling_field_refuses_its_own_bad_value(self, field, bad):
        with pytest.raises(ConfigurationError,
                           match='must be (non-negative|positive)'):
            setattr(self._surface(), field, bad)


# ── Bathymetry / Altimetry axes and queries ──────────────────────────────────

def test_bathymetry_must_be_strictly_increasing():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        Environment(bathymetry=[(0.0, 100.0), (5000.0, 200.0), (3000.0, 150.0)])


def test_altimetry_must_be_strictly_increasing():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        Environment(
            bathymetry=100.0,
            altimetry=[(0.0, 0.0), (2000.0, 1.0), (1000.0, 0.5)],
        )


def test_bathymetry_eval_interpolates_off_grid():
    env = Environment(bathymetry=[(0.0, 100.0), (10_000.0, 200.0)])
    assert env.bathymetry.eval(range=5_000.0) == pytest.approx(150.0)
    # Constant extrapolation past the last range.
    assert env.bathymetry.eval(range=20_000.0) == pytest.approx(200.0)


def test_a_profile_query_refusal_names_the_call():
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (1000.0, 200.0)])
    with pytest.raises(ConfigurationError,
                       match=r'^Bathymetry\.eval: method must be one of'):
        env.bathymetry.eval(range=500.0, method='spline')


@pytest.mark.parametrize("bad", ['deep', object(), {'a': 1}])
def test_bathymetry_nonnumeric_is_typed(bad):
    with pytest.raises(ConfigurationError, match='Bathymetry: .*non-numeric'):
        uacpy.Environment(bathymetry=bad, ssp=1500.0)


def test_altimetry_nonnumeric_is_typed():
    with pytest.raises(ConfigurationError, match='Altimetry: .*non-numeric'):
        uacpy.Environment(bathymetry=100.0, ssp=1500.0, altimetry='wavy')
