"""``Environment`` and the input carriers it holds.

Construction and coercion of ``Environment``, ``Bathymetry``, ``Bottom``,
``Surface`` and ``BoundaryProperties``: which spellings each ``ssp=``,
``bathymetry=`` and ``bottom=`` accepts, what a reassigned carrier becomes,
``copy()`` and geolocation, and the refusals every core carrier shares
(complex coordinates, non-finite queries, bool scalars).

A recurring subject is the label query. ``at()`` and its siblings pick a
node with ``argmin(|axis - label|)``, which ranks nothing when every
distance is NaN and hands back index 0, a real node, so the caller sees a
plausible answer to an unanswerable question. Those guards are pinned on
both sides: the label that must be refused, and the legitimate one next to
it that must still work.
"""

import dataclasses
import numpy as np
import pytest
import re
import tempfile
import uacpy
import warnings
from pathlib import Path
from uacpy.core import BoundaryProperties
from uacpy.core import Environment
from uacpy.tests.conftest import water_density_env
from uacpy.core.altimetry import Altimetry
from uacpy.core.bathymetry import Bathymetry
from uacpy.core.bottom import Bottom
from uacpy.core.bottom import SeabedColumn
from uacpy.io.at_codes import AttenuationUnits
from uacpy.core.boundary import BoundaryType
from uacpy.core.constants import DEFAULT_WATER_DENSITY
from uacpy.core.environment import SoundSpeedProfile
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field
from uacpy.core.source import Source
from uacpy.core.surface import Surface
from uacpy.models.kraken._segments import segment_environment_by_range
from uacpy.models.kraken import _checks
from decimal import Decimal
from fractions import Fraction
from uacpy.core.environment import SedimentLayer


class TestEnvironment:
    """Tests for Environment class."""

    def test_create_simple_environment(self, simple_env):
        """Test creating a simple isovelocity environment."""
        assert simple_env.name == "Test Environment"
        assert simple_env.depth == 100.0
        assert float(simple_env.ssp.sound_speed[0, 0]) == 1500.0
        assert simple_env.ssp.kind == 'isovelocity'
        assert not simple_env.is_range_dependent

    def test_create_parabolic_ssp_environment(self, parabolic_ssp_env):
        """Construction of a 100-m parabolic-SSP env."""
        assert parabolic_ssp_env.name == "Parabolic SSP"
        assert parabolic_ssp_env.depth == 100.0
        assert parabolic_ssp_env.ssp.n_depths == 21
        assert parabolic_ssp_env.ssp.kind == 'measured'

    def test_create_munk_environment(self, munk_env):
        """Construction of a deep-water Munk env using from_munk()."""
        assert munk_env.name == "Munk Profile"
        assert munk_env.depth == 5000.0
        assert munk_env.ssp.kind == 'munk'

    def test_range_dependent_environment(self, range_dependent_env):
        """Test range-dependent environment."""
        assert range_dependent_env.is_range_dependent
        assert range_dependent_env.bathymetry.n_ranges == 11
        assert range_dependent_env.bathymetry.depths[0] == 80.0
        assert range_dependent_env.bathymetry.depths[-1] == 120.0

    def test_max_range(self, simple_env, range_dependent_env):
        """range_max is the range extent (0 when range-independent), symmetric
        with depth and matching the bathymetry range axis."""
        assert simple_env.range_max == 0.0
        assert range_dependent_env.range_max == pytest.approx(
            float(range_dependent_env.bathymetry.ranges.max()))

    def test_max_range_covers_single_node_ranged_carriers(self):
        """A carrier whose ranged axis holds one node still marks a range
        coordinate, even though it is not range-*dependent* (that is a
        more-than-one-node test); range_max must include it."""
        from uacpy.core.environment import (
            Bottom, SeabedColumn, BoundaryProperties, SoundSpeedProfile,
            Surface,
        )
        surf = Surface(nodes=[BoundaryProperties(acoustic_type='vacuum')],
                       ranges=[5000.0])
        assert uacpy.Environment(bathymetry=100.0,
                                 surface=surf).range_max == 5000.0
        ssp = SoundSpeedProfile(depths=[0.0, 100.0],
                                sound_speed=[[1500.0], [1500.0]], ranges=[7000.0])
        assert uacpy.Environment(bathymetry=100.0,
                                 ssp=ssp).range_max == 7000.0
        bot = Bottom(columns=[SeabedColumn(
            layers=[], halfspace=BoundaryProperties(sound_speed=1700.0))],
            ranges=[9000.0])
        assert uacpy.Environment(bathymetry=100.0,
                                 bottom=bot).range_max == 9000.0

    def test_ssp_pairs_shape(self, simple_env, parabolic_ssp_env):
        """SSP pairs view always has shape (N, 2)."""
        assert simple_env.ssp.to_pairs().shape[1] == 2
        assert parabolic_ssp_env.ssp.to_pairs().shape[1] == 2

    def test_bathymetry_collapse_range(self, range_dependent_env):
        """Median depth of the fixture's 11-node 80..120 m linspace is its
        middle node — exactly 100.0."""
        assert range_dependent_env.bathymetry.collapse_range('median') == 100.0
        bathymetry = range_dependent_env.bathymetry
        assert bathymetry.collapse_range() == float(bathymetry.depths.max())
        assert bathymetry.collapse_range('r0') == float(bathymetry.depths[0])
        assert bathymetry.collapse_range('rmax') == float(bathymetry.depths[-1])
        assert bathymetry.depths[0] != bathymetry.depths[-1]
        for unknown in ('deepest', 'initial'):
            with pytest.raises(ConfigurationError,
                               match='Bathymetry.collapse_range'):
                bathymetry.collapse_range(unknown)

    @pytest.mark.requires_binary
    def test_one_collapse_dict_spells_the_first_column_r0_for_every_carrier(
            self):
        """``collapse={'bathymetry': 'r0', 'ssp': 'r0'}`` is one vocabulary:
        a model takes 'r0' and 'rmax' for the bathymetry as for the other
        carriers."""
        from uacpy.models import Scooter
        Scooter(collapse={'bathymetry': 'r0', 'ssp': 'r0',
                          'bottom_range': 'r0'})
        Scooter(collapse={'bathymetry': 'rmax'})
        with pytest.raises(ConfigurationError, match="'initial'"):
            Scooter(collapse={'bathymetry': 'initial'})

    def test_depth_is_read_only(self, simple_env):
        """``env.depth`` is derived from bathymetry (a getter-only property);
        assigning to it raises rather than silently shadowing the
        bathymetry."""
        with pytest.raises(
                AttributeError,
                match="property 'depth' of 'Environment' object has no setter"):
            simple_env.depth = 200.0

    def test_invalid_depth(self):
        """Test that negative depth raises error."""
        with pytest.raises(ConfigurationError,
                           match='Bathymetry depths must be positive'):
            uacpy.Environment(name="Test", bathymetry=-10, ssp=1500)

    def test_a_z_up_profile_is_refused_and_one_running_below_0_m_kept(self):
        """Depths are positive down: a z-up cast sorted bottom-first
        (-200 … 0, increasing) is refused naming the convention. A profile
        that starts above 0 m and runs below it is kept as given, with or
        without an altimetry: an Acoustics Toolbox deck's first SSP depth
        is its top boundary (misc/sspMod.f90:355), as in AT's free-space
        decks (-200 … 200 m)."""
        z = np.linspace(0.0, 200.0, 11)
        c = 1500.0 + 0.05 * z
        with pytest.raises(ConfigurationError,
                           match=r'every sample is at or above the sea '
                                 r'surface \(-200 to 0 m\); depths are '
                                 r'metres, positive down'):
            Environment(bathymetry=200.0,
                        ssp=np.column_stack([-z[::-1], c[::-1]]))
        free_space = np.column_stack([np.r_[-z[::-1], z[1:]],
                                      np.r_[c[::-1], c[1:]]])
        for altimetry in (None, [(0.0, 0.0), (500.0, 1.0), (1000.0, -1.0)]):
            env = Environment(bathymetry=200.0, ssp=free_space,
                              altimetry=altimetry)
            np.testing.assert_array_equal(env.ssp.depths, free_space[:, 0])

    def test_a_track_ending_at_zero_depth_is_told_where_to_end(self):
        """A wedge run to its apex (depth 0) is refused with the remedy:
        stop at a small positive depth short of the apex."""
        with pytest.raises(ConfigurationError,
                           match=r"end a shoaling track at a small positive "
                                 r"depth, short of the apex or shoreline\); "
                                 r"got 0\.0 at flat index 1"):
            uacpy.Environment(bathymetry=[(0.0, 200.0), (4000.0, 0.0)])

    def test_a_negative_depth_names_the_z_up_reading(self):
        """A negative bathymetry, source or receiver depth is refused with
        the z-up remedy the profile's refusal gives, pass -z; a NaN depth,
        which no z-up axis explains, is refused without it."""
        with pytest.raises(ConfigurationError,
                           match=r"Bathymetry depths must be positive, > 0 "
                                 r"\(metres, down; end a shoaling track .*; "
                                 r"pass -z for a z-up axis\)"):
            uacpy.Environment(bathymetry=-50.0)
        for depth, said in ((-5.0, True), (np.nan, False)):
            for carrier in (
                    lambda: uacpy.Source(depths=depth, frequencies=100.0),
                    lambda: uacpy.Receiver(depths=depth, ranges=100.0)):
                with pytest.raises(ConfigurationError,
                                   match=r"depths must be") as info:
                    carrier()
                assert ('(metres, positive down from surface; pass -z for '
                        'a z-up axis)' in str(info.value)) is said
                assert ('z-up' in str(info.value)) is said

    def test_bathymetry_rejects_negative_range(self):
        """Bathymetry ranges are measured from the source; they cannot
        be negative."""
        with pytest.raises(ConfigurationError, match="ranges must be non-negative"):
            uacpy.Environment(
                name="Test",
                bathymetry=[[-100.0, 80.0], [5000.0, 90.0]],
                ssp=1500,
            )

    @pytest.mark.parametrize('seabed', [
        BoundaryProperties(sound_speed=1600.0, density=1.5, attenuation=0.5),
        'sand', 1600.0], ids=['carrier', 'preset', 'speed'])
    def test_a_seabed_passed_third_is_refused_naming_the_slot(self, seabed):
        """The third positional argument is ``altimetry``: a seabed passed
        there is refused naming that slot, and the remedy names
        ``bottom=``."""
        with pytest.raises(ConfigurationError,
                           match="third positional argument") as info:
            uacpy.Environment(100.0, 1500.0, seabed)
        assert 'bottom=' in info.value.remediation


class TestEnvironmentWaterDensity:
    """``Environment.water_density``: sea water by default (1.027 g/cm³),
    an explicit value kept through copies, range segmentation and
    Kraken's single-profile reduction; the wrong unit refused."""

    def test_default_is_sea_water_not_one(self):
        assert DEFAULT_WATER_DENSITY == 1.027
        assert water_density_env().water_density == 1.027

    def test_an_explicit_value_is_kept(self):
        assert water_density_env(water_density=1.0).water_density == 1.0
        assert water_density_env(water_density=1.03).water_density == 1.03

    def test_kg_per_m3_is_refused_with_the_unit_named(self):
        with pytest.raises(ConfigurationError, match='g/cm³.*kg/m³'):
            water_density_env(water_density=1027.0)

    def test_a_non_number_is_refused(self):
        with pytest.raises(ConfigurationError, match='number in g/cm³'):
            water_density_env(water_density='sea water')

    def test_copy_keeps_it(self):
        assert water_density_env(water_density=1.02).copy().water_density == 1.02

    def test_range_segmentation_keeps_it(self):
        env = water_density_env(bathymetry=[(0.0, 100.0), (5000.0, 200.0)],
                   water_density=1.02)
        for _, seg in segment_environment_by_range(env, n_segments=3):
            assert seg.water_density == 1.02

    @pytest.mark.requires_binary  # constructs Kraken (resolves its binary)
    def test_krakens_single_profile_reduction_keeps_it(self):
        from uacpy.models import Kraken
        env = water_density_env(bathymetry=[(0.0, 100.0), (5000.0, 200.0)],
                   water_density=1.02)
        model = Kraken(verbose=False)
        assert _checks.modes_single_profile(
            env, collapse=model._collapse,
            model_name=model.model_name).water_density \
            == 1.02


@pytest.mark.requires_binary  # constructs models (resolves their binaries)
class TestCopyAndGeolocation:
    """`.copy()` is universal across carriers + results; Environment carries
    optional geolocation/date provenance that survives copy."""

    def test_copy_symmetry_across_carriers_and_io(self):
        import uacpy
        from uacpy import (Bathymetry, Altimetry, Surface, Bottom,
                           SoundSpeedProfile, BoundaryProperties)
        from uacpy.core.boundary import SedimentLayer
        from uacpy.core.bottom import SeabedColumn
        objs = [
            Bathymetry(ranges=[0, 1000.], depths=[100, 90.]),
            Altimetry(ranges=[0, 1000.], heights=[0, -2.]),
            Surface.coerce(BoundaryProperties(acoustic_type='vacuum')),
            Bottom.from_halfspace(BoundaryProperties()),
            SeabedColumn(layers=[], halfspace=BoundaryProperties()),
            SedimentLayer(thickness=5.0, sound_speed=1600.0, density=1.8,
                          attenuation=0.2),
            BoundaryProperties(),
            SoundSpeedProfile.from_pairs([(0, 1500), (100, 1490.)]),
            uacpy.Source(depths=50., frequencies=120.),
            uacpy.Receiver(depths=[100.], ranges=[2000.]),
            uacpy.Environment(bathymetry=200., ssp=1500.),
        ]
        for o in objs:
            c = o.copy()
            assert type(c) is type(o) and c is not o
            # Deep copy: no top-level array is shared, so mutating the
            # copy can never reach the original.
            for name, val in vars(o).items():
                if isinstance(val, np.ndarray):
                    assert not np.shares_memory(getattr(c, name), val), (
                        type(o).__name__, name)

    def test_every_carrier_docs_call_a_carrier_has_copy(self):
        """``copy()``'s docstring says "symmetric with the other carriers" at
        nine sites, and docs/DEV.md section 5 names the carrier set. Two of
        the classes it lists — both components of ``SeabedColumn``, which has
        ``copy()`` — reached that claim without the method."""
        import uacpy
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        from uacpy.core.bottom import Bottom, SeabedColumn
        from uacpy.core.surface import Surface
        carriers = (uacpy.SoundSpeedProfile, uacpy.Bathymetry,
                    uacpy.Altimetry, SedimentLayer, SeabedColumn, Bottom,
                    BoundaryProperties, Surface, uacpy.Source,
                    uacpy.Receiver, uacpy.Environment)
        missing = sorted(c.__name__ for c in carriers
                         if not callable(getattr(c, 'copy', None)))
        assert not missing, (
            f"carrier(s) {missing} are named in docs/DEV.md section 5 but "
            f"have no copy()")

    def test_the_bottom_components_copy_deeply(self):
        """The two additions, driven: a mutation of the copy must not reach
        the original, which is the whole content of "deep"."""
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        layer = SedimentLayer(thickness=5.0, sound_speed=1600.0, density=1.8,
                              attenuation=0.2)
        clone = layer.copy()
        assert clone is not layer and clone == layer
        clone.sound_speed = 1900.0
        assert layer.sound_speed == 1600.0

        props = BoundaryProperties(sound_speed=1700.0, density=1.9)
        twin = props.copy()
        assert twin is not props and twin == props
        twin.density = 2.5
        assert props.density == 1.9

    def test_source_and_receiver_copy_the_whole_attribute_surface(self):
        """``Source`` / ``Receiver`` deep-copy like every other carrier, so an
        attribute added to either is carried across without editing
        ``copy()``, and no array is shared with the original."""
        import uacpy
        objs = [
            uacpy.Source(depths=[10., 50.], frequencies=[100., 200.],
                         source_type='line',
                         beam_pattern=np.array([[-90., -20.], [90., 0.]])),
            uacpy.Receiver(depths=[100., 200.], ranges=[1000., 2000.]),
        ]
        for o in objs:
            c = o.copy()
            assert vars(c).keys() == vars(o).keys(), type(o).__name__
            for name, val in vars(o).items():
                new = getattr(c, name)
                if isinstance(val, np.ndarray):
                    np.testing.assert_array_equal(new, val)
                    assert not np.shares_memory(new, val), name
                else:
                    assert new == val, name

    def test_result_copy_is_independent(self):
        import uacpy
        env = uacpy.Environment(bathymetry=300., ssp=1500.)
        f = uacpy.Bellhop().compute_field(
            env, uacpy.Source(depths=50., frequencies=150.),
            uacpy.Receiver(depths=[100., 200.], ranges=[2000., 4000.]))
        c = f.copy()
        assert type(c) is type(f) and c is not f
        # Mutating the copy's payload must not reach the original.
        assert not np.shares_memory(c.data, f.data)
        baseline = f.data.copy()
        c.data[...] = 999.0
        np.testing.assert_array_equal(f.data, baseline)

    def test_environment_geolocation_and_date(self):
        import datetime
        import uacpy
        e = uacpy.Environment(bathymetry=200., ssp=1500.,
                              location=(75., 12.5), date='2026-03-15')
        assert e.location == (75., 12.5)
        assert e.date == datetime.date(2026, 3, 15)
        assert e.transect is None
        # transect → location defaults to the midpoint; explicit overrides it
        t = uacpy.Environment(bathymetry=[(0, 200), (10000, 300)], ssp=1500.,
                              transect=((75., 0.), (77., 40.)))
        # the midpoint of the great-circle path, not the mean of the ends
        assert t.location == pytest.approx((76.8098, 18.5404), abs=1e-4)
        o = uacpy.Environment(bathymetry=200., ssp=1500., location=(75., 0.),
                              transect=((75., 0.), (77., 40.)))
        assert o.location == (75., 0.)
        # survives a deep copy
        c = t.copy()
        assert c.location == t.location
        assert c.transect == ((75., 0.), (77., 40.))
        # hand-built env carries none of it
        plain = uacpy.Environment(bathymetry=100., ssp=1500.)
        assert plain.location is None and plain.transect is None and plain.date is None

    @pytest.mark.parametrize("bad", [(91.0, 0.0), ('a', 'b'), 'not-a-date'])
    def test_environment_geolocation_typed_errors(self, bad):
        import uacpy
        with pytest.raises(ConfigurationError,
                           match='Environment: (date|location)'):
            if isinstance(bad, str):
                uacpy.Environment(bathymetry=100., ssp=1500., date=bad)
            else:
                uacpy.Environment(bathymetry=100., ssp=1500., location=bad)

    def test_metadata_is_the_environments_own_copy_and_survives_copies(self):
        """``metadata`` is copied in, so the caller's later edit leaves the
        environment as built; ``copy()``, ``without_shear()`` and the
        ``to_dict`` / ``from_dict`` round trip keep it, a datetime
        included."""
        import datetime
        mine = {'cruise': 'PEL-26', 'cast_ids': [12, 13],
                'launched': datetime.datetime(2026, 1, 1, 12, 30)}
        env = Environment(bathymetry=100.0, bottom='sand', metadata=mine)
        mine['cast_ids'].append(14)
        assert env.metadata['cast_ids'] == [12, 13]
        assert Environment(bathymetry=100.0).metadata == {}
        assert env.copy().metadata == env.metadata
        assert env.without_shear().metadata == env.metadata
        assert Environment.from_dict(env.to_dict()).metadata == env.metadata

    def test_metadata_refuses_a_non_dict(self):
        with pytest.raises(ConfigurationError,
                           match='metadata must be a dict, got str'):
            Environment(bathymetry=100.0, metadata='cruise PEL-26')
        env = Environment(bathymetry=100.0, metadata={'note': 'kept'})
        with pytest.raises(ConfigurationError,
                           match='metadata must be a dict, got str'):
            env.metadata = 'cruise PEL-26'
        assert env.metadata == {'note': 'kept'}

    @pytest.mark.parametrize('bad, remedy', [
        ({'location': (48.3, -4.6)}, 'location=...'),
        ({'date': '2026-07-15', 'data_sources': ()},
         'extra_data_sources=..., date=...')])
    def test_metadata_refuses_a_setting_of_the_environment(self, bad, remedy):
        """A setting held in metadata would be a second value of it, which
        nothing reads; an assignment is refused as the constructor refuses
        it and leaves the environment's own."""
        with pytest.raises(ConfigurationError) as excinfo:
            Environment(bathymetry=100.0, metadata=bad)
        assert excinfo.value.code == 'metadata.restates_field'
        assert excinfo.value.parameter == 'metadata'
        assert remedy in excinfo.value.remediation
        env = Environment(bathymetry=100.0, metadata={'note': 'kept'})
        with pytest.raises(ConfigurationError) as excinfo:
            env.metadata = bad
        assert excinfo.value.code == 'metadata.restates_field'
        assert env.metadata == {'note': 'kept'}
        nested = Environment(bathymetry=100.0, metadata={'metadata': {}})
        assert nested.metadata == {'metadata': {}}


class TestWithoutShearIsTheFluidCopy:
    """``env.without_shear()``: every shear speed and shear attenuation 0 —
    seabed layers, half-spaces of every column, an elastic surface — the
    compressional numbers kept, the original untouched."""

    @staticmethod
    def _elastic_env():
        ice = BoundaryProperties(acoustic_type='half-space', sound_speed=3500.0,
                                 density=0.9, attenuation=0.4,
                                 shear_speed=1800.0, shear_attenuation=1.0)
        columns = [SeabedColumn.from_presets([('sand', 5.0)],
                                             halfspace='limestone')
                   for _ in range(2)]
        return Environment(
            bathymetry=100.0, ssp=1500.0, surface=ice,
            bottom=Bottom.from_columns(columns, ranges=[0, 5000]))

    def test_no_medium_keeps_a_shear(self):
        env = self._elastic_env()
        fluid = env.without_shear()
        media = [*(layer for c in fluid.bottom.columns for layer in c.layers),
                 *(c.halfspace for c in fluid.bottom.columns),
                 *fluid.surface.nodes]
        assert len(media) == 5
        assert all((m.shear_speed, m.shear_attenuation) == (0.0, 0.0)
                   for m in media)
        assert not fluid.bottom.is_elastic and not fluid.surface.is_elastic

    def test_the_compressional_numbers_and_the_original_are_kept(self):
        env = self._elastic_env()
        fluid = env.without_shear()
        for kept, given in ((fluid.bottom.columns[1].halfspace,
                             env.bottom.columns[1].halfspace),
                            (fluid.bottom.columns[0].layers[0],
                             env.bottom.columns[0].layers[0]),
                            (fluid.surface.nodes[0], env.surface.nodes[0])):
            assert (kept.sound_speed, kept.density, kept.attenuation) == (
                given.sound_speed, given.density, given.attenuation)
        assert env.bottom.columns[0].halfspace.shear_speed == 1500.0
        assert env.surface.nodes[0].shear_speed == 1800.0

    def test_a_rigid_seabed_passes_through(self):
        env = Environment(bathymetry=100.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        assert env.without_shear().bottom.acoustic_type == 'rigid'


class TestCarrierPredicatesAreProperties:
    """The ``is_*`` predicates the models and writers branch on must be
    properties, not methods.

    As bound methods they are always truthy, so ``if env.bottom.is_layered:``
    silently takes the True branch for every environment.
    """

    _NAMES = (
        ('bathymetry', 'is_range_dependent'), ('bathymetry', 'varies_with_range'),
        ('ssp', 'is_range_dependent'),
        ('bottom', 'is_range_dependent'), ('bottom', 'is_layered'),
        ('bottom', 'is_elastic'),
        ('surface', 'is_range_dependent'), ('surface', 'is_elastic'),
        (None, 'is_range_dependent'),
    )

    @pytest.mark.parametrize('carrier,name', _NAMES)
    def test_is_a_property(self, carrier, name):
        import inspect
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
        owner = type(env if carrier is None else getattr(env, carrier))
        found = inspect.getattr_static(owner, name)
        assert isinstance(found, property), (
            f"{owner.__name__}.{name} is a {type(found).__name__}; "
            f"as a method it is always truthy in a boolean test")

    def test_flat_environment_reports_false_not_truthy_method(self):
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
        for carrier, name in self._NAMES:
            owner = env if carrier is None else getattr(env, carrier)
            assert getattr(owner, name) is False, f"{carrier}.{name} should be False"


class TestZeroDimensionalArraysCoerceLikeTheirScalars:
    """A 0-d ndarray is a scalar in every respect except ``isinstance``, so
    the carriers have to see through it the way ``ssp=`` already does:
    ``np.array(True)`` is the bool a depth guard exists to refuse, and
    ``np.array(1600.0)`` is the scalar sound speed ``bottom=`` documents
    itself as taking."""

    def test_a_zero_dimensional_bool_is_refused_as_a_depth(self):
        for spelling in (True, np.bool_(True), np.array(True)):
            with pytest.raises(ConfigurationError, match='is a bool'):
                Bathymetry.coerce(spelling)

    def test_a_zero_dimensional_bool_is_refused_through_the_environment(self):
        with pytest.raises(ConfigurationError, match='is a bool'):
            Environment(bathymetry=np.array(True), ssp=1500.0)

    def test_a_zero_dimensional_depth_coerces_to_that_depth(self):
        assert float(Bathymetry.coerce(np.array(100.0)).depths[0]) == 100.0

    def test_a_zero_dimensional_sound_speed_builds_the_same_bottom(self):
        flat = Environment(bathymetry=100.0, ssp=1500.0, bottom=1600.0)
        zero_d = Environment(bathymetry=100.0, ssp=1500.0,
                             bottom=np.array(1600.0))
        assert (zero_d.bottom.halfspace_at(range=0.0).sound_speed
                == flat.bottom.halfspace_at(range=0.0).sound_speed)

    def test_a_zero_dimensional_bool_is_refused_as_a_sound_speed(self):
        with pytest.raises(ConfigurationError, match='is a bool'):
            Environment(bathymetry=100.0, ssp=1500.0,
                        bottom=np.array(True))

    @pytest.mark.parametrize('name, value', [
        ('ssp', np.array(1500.0 + 0j)), ('ssp', np.complex128(1500.0)),
        ('bottom', np.array(1600.0 + 0j)), ('bottom', np.complex128(1600.0)),
        ('bathymetry', np.array(100.0 + 0j)),
        ('bathymetry', np.complex128(100.0))])
    def test_a_complex_scalar_is_not_a_sound_speed_or_a_depth(self, name,
                                                              value):
        # Read as a scalar it would be its real part.
        kw = dict(bathymetry=100.0, ssp=1500.0)
        kw[name] = value
        with pytest.raises(ConfigurationError,
                           match=r'(?i)must be a (scalar|positive scalar|'
                                 r'Bottom)'):
            Environment(**kw)


class TestBathymetryCoerceRefusesNonNumericScalars:
    """A numeric string is not a depth. ``_scalar_or_none`` returns for
    every numeric scalar, so a 0-d value reaching the fallback (``'100'``,
    ``b'100'``, a 0-d string array, ``None``) must be refused with a message
    that names it, the way ``SoundSpeedProfile.coerce`` refuses a string."""

    @pytest.mark.parametrize('spelling', ['100', b'100', np.array('100')],
                             ids=['str', 'bytes', '0-d str array'])
    def test_a_numeric_string_is_refused_and_named(self, spelling):
        with pytest.raises(ConfigurationError, match='non-numeric') as info:
            Bathymetry.coerce(spelling)
        assert repr(spelling) in str(info.value)

    def test_none_keeps_its_non_numeric_message(self):
        with pytest.raises(ConfigurationError, match='non-numeric None'):
            Bathymetry.coerce(None)

    def test_the_environment_refuses_a_string_bathymetry(self):
        with pytest.raises(ConfigurationError, match='non-numeric'):
            Environment(bathymetry='100', ssp=1500.0)

    def test_a_numeric_scalar_coerces_to_a_flat_seafloor(self):
        assert Bathymetry.coerce(np.float32(100.0)).depth == 100.0


class TestTwoColumnsAreRefusedByEveryTableCoercer:
    """``bathymetry=``, ``altimetry=`` and ``ssp=`` take ``(N, 2)`` pairs;
    two columns of any other length cannot be pairs and are refused naming
    ``np.column_stack``, by the one rule the three share. A 2 x 2 input is
    two pairs, the documented form, so a two-point table written as pairs
    builds; two 1-D arrays are columns at any length; both sides pinned."""

    @pytest.mark.parametrize('kwargs, name', [
        (dict(bathymetry=([0.0, 5000.0, 10000.0], [100.0, 150.0, 200.0])),
         'bathymetry'),
        (dict(bathymetry=[[0.0, 5000.0, 10000.0], [100.0, 150.0, 200.0]]),
         'bathymetry'),
        (dict(bathymetry=100.0,
              altimetry=([0.0, 5000.0, 10000.0], [0.5, -0.5, 0.2])),
         'altimetry'),
        (dict(bathymetry=100.0, ssp=np.array([[0.0, 50.0, 100.0],
                                             [1500.0, 1495.0, 1490.0]])),
         'ssp'),
    ])
    def test_columns_longer_than_two_are_refused_naming_column_stack(
            self, kwargs, name):
        with pytest.raises(ConfigurationError,
                           match=rf'{name}=\(.*\) is two columns') as err:
            Environment(**kwargs)
        assert 'np.column_stack' in str(err.value)

    @pytest.mark.parametrize('kwargs, name', [
        (dict(bathymetry=(np.array([0.0, 10000.0]), np.array([100.0, 200.0]))),
         'bathymetry'),
        (dict(bathymetry=100.0,
              altimetry=[np.array([0.0, 10000.0]), np.array([0.5, -0.5])]),
         'altimetry'),
        (dict(bathymetry=100.0,
              ssp=(np.array([0.0, 100.0]), np.array([1500.0, 1490.0]))),
         'ssp'),
    ])
    def test_two_arrays_of_two_samples_are_refused_as_columns(
            self, kwargs, name):
        # Read as pairs they would build a 10 km deep seafloor at r = 0, or a
        # 100 m/s water layer, with no message.
        with pytest.raises(ConfigurationError,
                           match=rf'{name}=\(.*\) is two columns') as err:
            Environment(**kwargs)
        assert 'read as columns at any length' in str(err.value)

    @pytest.mark.parametrize('kwargs, name', [
        (dict(bathymetry=([0.0, 10000.0], [100.0, 200.0])), 'bathymetry'),
        (dict(bathymetry=100.0, altimetry=([0.0, 10000.0], [0.5, -0.5])),
         'altimetry'),
        (dict(bathymetry=100.0, ssp=([0.0, 100.0], [1500.0, 1490.0])), 'ssp'),
    ])
    def test_a_tuple_of_two_lists_of_two_samples_is_refused_as_columns(
            self, kwargs, name):
        # (ranges, depths) written with lists; read as pairs it would build a
        # 10 km deep seafloor at r = 0, or a 100 m/s water layer.
        with pytest.raises(ConfigurationError,
                           match=rf'{name}=\(.*\) is two columns') as err:
            Environment(**kwargs)
        assert 'a tuple of two lists, are read as columns' in str(err.value)

    @pytest.mark.parametrize('pairs', [
        [[0.0, 100.0], [10000.0, 200.0]],
        ((0.0, 100.0), (10000.0, 200.0)),
        [(0.0, 100.0), (10000.0, 200.0)],
    ], ids=['nested list', 'tuple of tuples', 'list of tuples'])
    def test_the_written_pair_forms_of_a_two_point_table_build(self, pairs):
        env = Environment(bathymetry=pairs)
        np.testing.assert_array_equal(env.bathymetry.ranges, [0.0, 10000.0])
        np.testing.assert_array_equal(env.bathymetry.depths, [100.0, 200.0])

    def test_a_two_by_two_array_is_two_pairs(self):
        env = Environment(bathymetry=np.array([[0.0, 100.0],
                                               [10000.0, 200.0]]))
        np.testing.assert_array_equal(env.bathymetry.depths, [100.0, 200.0])

    def test_a_two_point_table_of_pairs_builds(self):
        env = Environment(bathymetry=[(0.0, 100.0), (10000.0, 200.0)],
                          altimetry=[(0.0, 0.5), (10000.0, -0.5)])
        np.testing.assert_array_equal(env.bathymetry.ranges, [0.0, 10000.0])
        np.testing.assert_array_equal(env.bathymetry.depths, [100.0, 200.0])
        np.testing.assert_array_equal(env.altimetry.heights, [0.5, -0.5])


class TestAProfileHeldOverTheDeepWaterIsAnnounced:
    """A profile ending above the seafloor is held at its deepest speed down
    to it. The hold is announced by a FallbackWarning when pressure alone
    (Mackenzie's 1.630e-2 m/s per m) would raise the speed by more than
    5 m/s over it, a 306.7 m span: pinned on both sides of the span, and
    an isovelocity profile is silent at any depth."""

    @staticmethod
    def _holds(bathymetry, ssp):
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            env = Environment(bathymetry=bathymetry, ssp=ssp)
        return env, [w for w in caught if 'held constant' in str(w.message)]

    @pytest.mark.parametrize('gap, warns', [(300.0, False), (310.0, True),
                                            (3782.0, True)])
    def test_a_hold_is_announced_past_five_metres_per_second(self, gap,
                                                            warns):
        env, caught = self._holds(1000.0 + gap,
                                  [(0.0, 1507.0), (1000.0, 1490.0)])
        assert len(caught) == int(warns)
        np.testing.assert_array_equal(env.ssp.sound_speed[-1], [1490.0])
        if warns:
            assert issubclass(caught[0].category, uacpy.FallbackWarning)
            assert f'bottom {gap:g} m' in str(caught[0].message)

    def test_a_measured_absorption_table_short_of_the_seafloor_is_held(self):
        """The water below a measured table's last row takes that row: a
        substituted value, announced as a FallbackWarning; a table that
        reaches the seafloor is silent."""
        from uacpy.tests.conftest import measured_absorption_table
        for depth, warns in ((100.0, False), (150.0, True)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                Environment(bathymetry=depth,
                            absorption=measured_absorption_table())
            held = [w for w in caught if 'held there' in str(w.message)]
            assert len(held) == int(warns)
            if warns:
                assert held[0].category is uacpy.FallbackWarning
                assert 'below 100 m it takes the 100 m row' in \
                    str(held[0].message)

    def test_an_isovelocity_profile_held_over_a_gap_is_silent(self):
        # Isovelocity is a statement that the speed does not change, so
        # holding it is no extrapolation: the profile is held over 3782 m
        # here and nothing is announced.
        from uacpy.core.ssp import SoundSpeedProfile
        env, caught = self._holds(
            4782.0, SoundSpeedProfile.from_isovelocity(1000.0, 1500.0))
        assert env.ssp.depths[-1] == pytest.approx(4782.0)
        assert 1000.0 in env.ssp.depths
        assert caught == []


class TestFromStringRefusesNonStrings:
    """``BoundaryType.from_string`` / ``AttenuationUnits.from_string`` refuse
    a non-string, non-enum input as a ``ConfigurationError`` naming the
    received type, and the carrier-level ``acoustic_type`` message keeps its
    own wording."""

    @pytest.mark.parametrize("bad", [2, None])
    def test_boundary_type_names_the_received_type(self, bad):
        with pytest.raises(ConfigurationError,
                           match=type(bad).__name__):
            BoundaryType.from_string(bad)

    @pytest.mark.parametrize("bad", [2, None])
    def test_attenuation_units_names_the_received_type(self, bad):
        with pytest.raises(ConfigurationError,
                           match=type(bad).__name__):
            AttenuationUnits.from_string(bad)

    def test_the_carrier_message_names_the_bad_acoustic_type(self):
        with pytest.raises(ConfigurationError,
                           match=r"acoustic_type=2 is not recognized"):
            BoundaryProperties(acoustic_type=2)

    def test_the_lowercase_m_is_refused_before_the_uppercasing_lookup(self):
        """``'m'`` and ``'M'`` are two different AT units, and the lookup
        below upper-cases — so only an explicit guard keeps ``'m'`` from
        silently becoming ``DB_PER_M``. Both sides of that case boundary."""
        with pytest.raises(ConfigurationError, match="has no enum member"):
            AttenuationUnits.from_string('m')
        assert AttenuationUnits.from_string('M') is AttenuationUnits.DB_PER_M

    def test_from_string_is_documented_as_having_no_in_package_caller(self):
        """The reader's question at an unreferenced public parser is "what
        calls this?", and the answer — nothing, because every writer hardwires
        ``TOPOPT(3:3)='W'`` — is the useful one. A ``grep`` that finds only
        this test is otherwise indistinguishable from dead code."""
        import ast
        from pathlib import Path

        import uacpy
        package = Path(uacpy.__file__).resolve().parent
        callers = []
        for path in sorted(package.rglob('*.py')):
            if 'third_party' in path.parts or 'tests' in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'from_string'
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'AttenuationUnits'):
                    callers.append(f"{path.relative_to(package)}:{node.lineno}")
        prose = AttenuationUnits.from_string.__doc__ or ''
        if callers:
            assert 'No uacpy API takes an attenuation unit' not in prose, (
                f"the docstring says nothing calls this, but {callers} do")
        else:
            assert 'No uacpy API takes an attenuation unit' in prose


class TestEnvironmentStoresItsCoordinatesAsGiven:
    """A geolocation longitude is accepted in either sign convention up to
    one full wrap and stored exactly as given; a lookup wraps it
    (``normalize_lon``). Beyond a full wrap it is refused."""

    def test_a_lon_beyond_180_is_stored_as_given(self):
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          location=(10.0, 250.0))
        assert env.location == (10.0, 250.0)

    @pytest.mark.parametrize('lon', [360.0, -360.0])
    def test_a_full_wrap_either_way_is_stored_as_given(self, lon):
        env = Environment(bathymetry=100.0, ssp=1500.0, location=(10.0, lon))
        assert env.location == (10.0, lon)

    @pytest.mark.parametrize('lon', [360.5, -360.5])
    def test_a_lon_past_a_full_wrap_is_refused_either_way(self, lon):
        with pytest.raises(ConfigurationError,
                           match=r"Environment: location: longitude must be "
                                 r"in \[-360, 360\]"):
            Environment(bathymetry=100.0, ssp=1500.0, location=(10.0, lon))

    def test_a_transect_across_the_antimeridian_gets_its_great_circle_midpoint(self):
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          transect=((0.0, 170.0), (0.0, -160.0)))
        assert env.location[0] == pytest.approx(0.0)
        assert env.location[1] == pytest.approx(-175.0)

    def test_an_in_range_longitude_is_stored_bit_exactly(self):
        # ==, not approx: ((lon + 180) % 360) - 180 returns -6.199999999999989
        # for -6.2, which is why the carrier never wraps what it stores.
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          location=(10.0, -6.2))
        assert env.location[1] == -6.2

    def test_a_datetime_is_stored_as_its_utc_calendar_date(self):
        import datetime as dt
        late = dt.datetime(2026, 3, 15, 23, 30,
                           tzinfo=dt.timezone(dt.timedelta(hours=-2)))
        env = Environment(bathymetry=100.0, ssp=1500.0, date=late)
        assert env.date == dt.date(2026, 3, 16)
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          date=np.datetime64('2026-03-15T12:00'))
        assert env.date == dt.date(2026, 3, 15)

    def test_a_lon_beyond_a_full_wrap_is_rejected(self):
        with pytest.raises(ConfigurationError, match="longitude"):
            Environment(bathymetry=100.0, ssp=1500.0,
                        location=(10.0, 9999.0))


class TestEnvironmentCoerceDispatchesRejectBool:
    """``True``/``False`` reach the scalar dispatch arm as numbers (bool is
    an int subclass; ``np.ndim(True) == 0``), where they would mean a 1 or
    0 m/s ocean, a 1 or 0 m/s half-space, or a 1 m deep seafloor. All three
    coerce dispatches refuse bools with a typed error instead."""

    @pytest.mark.parametrize("value", [True, False])
    def test_ssp_bool_raises_a_typed_error(self, value):
        with pytest.raises(ConfigurationError, match="bool"):
            SoundSpeedProfile.coerce(value, depth_max=100.0)

    @pytest.mark.parametrize("value", [True, False])
    def test_bottom_bool_raises_a_typed_error(self, value):
        with pytest.raises(ConfigurationError, match="bool"):
            Bottom.coerce(value)

    @pytest.mark.parametrize("value", [True, False, np.True_])
    def test_bathymetry_bool_raises_a_typed_error(self, value):
        with pytest.raises(ConfigurationError, match="bool"):
            Bathymetry.coerce(value)

    def test_numeric_scalars_coerce_on_all_three_axes(self):
        assert SoundSpeedProfile.coerce(
            1480, depth_max=50.0).sound_speed[0, 0] == pytest.approx(1480.0)
        bottom = Bottom.coerce(1700)
        assert bottom.halfspace_at(
            range=0.0).sound_speed == pytest.approx(1700.0)
        assert Bathymetry.coerce(120).depth == pytest.approx(120.0)

    @pytest.mark.parametrize('spelling', [
        1500.0, 1500, np.float64(1500.0), np.int64(1500),
        np.array(1500.0), np.array(1500),
    ], ids=['float', 'int', 'np.float64', 'np.int64', '0d-float-array',
            '0d-int-array'])
    def test_every_scalar_spelling_reaches_isovelocity(self, spelling):
        """``Environment(ssp=np.array(1500.0))`` failed while
        ``Environment(bathymetry=np.array(200.0))`` succeeded in the same
        constructor call: a 0-d ndarray matches no ``isinstance`` in the
        scalar chain and fell through to ``from_pairs``, which complained
        about an ``(N, 2)`` shape the caller never asked for."""
        profile = SoundSpeedProfile.coerce(spelling, depth_max=50.0)
        assert profile.sound_speed[0, 0] == pytest.approx(1500.0)
        env = uacpy.Environment(bathymetry=200.0, ssp=spelling)
        assert env.ssp.sound_speed[0, 0] == pytest.approx(1500.0)

    @pytest.mark.parametrize('spelling', [
        np.array('abc'), np.array(object(), dtype=object),
    ], ids=['0d-string-array', '0d-object-array'])
    def test_a_non_numeric_zero_d_array_raises_a_typed_error(self, spelling):
        # The other side of the same branch: admitting the numeric 0-d
        # spelling must not route a string or an object into float().
        with pytest.raises(ConfigurationError, match='0-d array'):
            SoundSpeedProfile.coerce(spelling, depth_max=50.0)

    def test_a_zero_d_bool_array_is_refused_like_a_bool(self):
        with pytest.raises(ConfigurationError, match='is a bool'):
            SoundSpeedProfile.coerce(np.array(True), depth_max=50.0)

    def test_a_one_d_array_is_refused_and_a_two_d_array_is_pairs(self):
        # The dimension boundary: 0-d is a scalar, 1-d is refused with a
        # message naming both accepted forms, 2-d is (depth, c) pairs.
        with pytest.raises(ConfigurationError, match=r'shape \(N, 2\)'):
            SoundSpeedProfile.coerce(np.array([1500.0, 1490.0]),
                                     depth_max=50.0)
        profile = SoundSpeedProfile.coerce(
            np.array([[0.0, 1500.0], [50.0, 1490.0]]), depth_max=50.0)
        assert profile.sound_speed[0, 0] == pytest.approx(1500.0)


def test_surface_and_bottom_delegate_the_same_boundary_field_set():
    """``Surface`` and ``Bottom`` hold their nodes in the same
    ``BoundaryProperties``, so the names each follows through on a delegated
    write cannot differ: ``core.surface`` reads the one set
    ``core.boundary`` defines (identity, not equality — two copies edited in
    step would still pass an equality test, then drift)."""
    from uacpy.core import surface
    from uacpy.core.boundary import _HALFSPACE_DELEGATED
    assert surface._HALFSPACE_DELEGATED is _HALFSPACE_DELEGATED
    assert not any(isinstance(v, frozenset) and v == _HALFSPACE_DELEGATED
                   and v is not _HALFSPACE_DELEGATED
                   for v in vars(surface).values())
    # Every delegated name is a real BoundaryProperties field, which is what
    # makes one shared set correct rather than a coincidence.
    fields = {f.name for f in dataclasses.fields(BoundaryProperties)}
    assert _HALFSPACE_DELEGATED <= fields


def _two_vacuum_boundaries():
    return [BoundaryProperties(acoustic_type='vacuum') for _ in range(2)]


def _two_vacuum_columns():
    return [SeabedColumn([], BoundaryProperties(acoustic_type='vacuum'))
            for _ in range(2)]


# Every coordinate array a core carrier casts with
# ``np.array(..., dtype=float)``, as
# ``(message label, ctor, field, complex samples, real samples, siblings)``.
# The six carriers are ``Source``, ``Receiver``, ``SoundSpeedProfile``,
# ``_RangeProfile`` — the last through both of its concrete subclasses, since
# the guard reads ``_VALUE_FIELD`` and so builds a different label for each —
# plus the two range-dependent boundary carriers ``Surface`` and ``Bottom``.
_COMPLEX_COORDINATE_FIELDS = [
    ("source depths", uacpy.Source, 'depths',
     [50.0 + 2.0j], [50.0], dict(frequencies=100.0)),
    ("source frequencies", uacpy.Source, 'frequencies',
     [100.0 + 5.0j], [100.0], dict(depths=50.0)),
    ("receiver depths", uacpy.Receiver, 'depths',
     [50.0 + 2.0j], [50.0], dict(ranges=[1000.0])),
    ("receiver ranges", uacpy.Receiver, 'ranges',
     [1000.0 + 5.0j], [1000.0], dict(depths=[50.0])),
    ("SoundSpeedProfile.depths", SoundSpeedProfile, 'depths',
     [0.0, 100.0 + 1.0j], [0.0, 100.0], dict(sound_speed=[1500.0, 1490.0])),
    ("SoundSpeedProfile sound speeds", SoundSpeedProfile, 'sound_speed',
     [1500.0 + 2.0j, 1490.0], [1500.0, 1490.0], dict(depths=[0.0, 100.0])),
    ("SoundSpeedProfile.ranges", SoundSpeedProfile, 'ranges',
     [0.0 + 1.0j, 1000.0], [0.0, 1000.0],
     dict(depths=[0.0, 100.0],
          sound_speed=[[1500.0, 1500.0], [1490.0, 1490.0]])),
    ("Bathymetry ranges", Bathymetry, 'ranges',
     [0.0 + 1.0j, 1000.0], [0.0, 1000.0], dict(depths=[100.0, 120.0])),
    ("Bathymetry depths", Bathymetry, 'depths',
     [100.0 + 7.0j, 120.0], [100.0, 120.0], dict(ranges=[0.0, 1000.0])),
    ("Altimetry ranges", Altimetry, 'ranges',
     [0.0 + 1.0j, 1000.0], [0.0, 1000.0], dict(heights=[0.5, -0.5])),
    ("Altimetry heights", Altimetry, 'heights',
     [0.5 + 1.0j, -0.5], [0.5, -0.5], dict(ranges=[0.0, 1000.0])),
    ("Surface.ranges", Surface, 'ranges',
     [0.0 + 1.0j, 1000.0], [0.0, 1000.0],
     dict(nodes=_two_vacuum_boundaries())),
    ("Bottom.ranges", Bottom, 'ranges',
     [0.0 + 1.0j, 1000.0], [0.0, 1000.0],
     dict(columns=_two_vacuum_columns())),
]


_COMPLEX_FIELD_IDS = [case[0] for case in _COMPLEX_COORDINATE_FIELDS]


class TestEveryCoreCarrierReadsOnlyRealNumbers:
    """Every carrier field of numbers is read by the package's one rule for
    numbers: a bool among the numbers (NumPy reads ``[True, 2.0]`` as
    ``[1.0, 2.0]``) and text — numeric or not — are refused by the field's
    name, where a cast would store 1, or what the text spells; a
    ``Fraction`` is a number."""

    @pytest.mark.parametrize("first, said", [
        (True, 'a bool'), (np.True_, 'a bool'), ('5', 'text')],
        ids=['bool', 'numpy bool', 'text'])
    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_a_field_holding_a_non_number_is_refused_naming_it(
            self, label, ctor, field, bad, good, siblings, first, said):
        values = [first] + list(good[1:]) if len(good) > 1 else [first]
        with pytest.raises(ConfigurationError,
                           match=re.escape(f"{label} must be ")
                           + r"(real numbers.*got " + said + r"|a number, "
                           r"not (a bool|text))"):
            ctor(**{field: values}, **siblings)

    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_fractions_are_numbers(self, label, ctor, field, bad, good,
                                   siblings):
        from fractions import Fraction
        carrier = ctor(**{field: [Fraction(v).limit_denominator()
                                  for v in good]}, **siblings)
        np.testing.assert_allclose(np.asarray(getattr(carrier, field),
                                              dtype=float).ravel(),
                                   np.ravel(good))

    @pytest.mark.parametrize("door", [
        'SoundSpeedProfile.from_pairs', 'SoundSpeedProfile.from_isovelocity',
        'SoundSpeedProfile.from_casts', 'SoundSpeedProfile.from_2d',
        'SoundSpeedProfile.from_temperature_salinity',
        'SoundSpeedProfile.from_munk', 'Source source_level_dB',
        'Source beam_pattern', 'Bathymetry pairs', 'Altimetry pairs',
        'Surface pairs', 'Environment water_density',
        'Environment location', 'Environment transect',
        'FrancoisGarrison temperature', 'absorption_francois_garrison pH',
        'sound_speed_at_depth salinity'])
    def test_every_entry_of_numbers_refuses_a_bool(self, door):
        """The carriers' other entries of numbers read them by the same
        rule: a bool is refused, typed, where it would be read as 1."""
        from uacpy.core.absorption import FrancoisGarrison
        from uacpy.core.acoustics.attenuation import (
            absorption_francois_garrison)
        from uacpy.core.acoustics.seawater import sound_speed_at_depth
        from uacpy.core.boundary import BoundaryProperties
        calls = {
            'SoundSpeedProfile.from_pairs': lambda: SoundSpeedProfile.from_pairs(
                [[0.0, 1500.0], [True, 1490.0]]),
            'SoundSpeedProfile.from_isovelocity':
                lambda: SoundSpeedProfile.from_isovelocity(True),
            'SoundSpeedProfile.from_casts': lambda: SoundSpeedProfile.from_casts(
                [0.0, True], [[(0.0, 1500.0)], [(0.0, 1500.0)]]),
            'SoundSpeedProfile.from_2d': lambda: SoundSpeedProfile.from_2d(
                [0.0, 100.0], [0.0, 1000.0],
                [[1500.0, True], [1490.0, 1490.0]]),
            'SoundSpeedProfile.from_temperature_salinity':
                lambda: SoundSpeedProfile.from_temperature_salinity(
                    temperature=True, salinity=35.0, depths=[0.0, 100.0]),
            'SoundSpeedProfile.from_munk':
                lambda: SoundSpeedProfile.from_munk(5000.0, n_points=True),
            'Source source_level_dB': lambda: Source(
                depths=50.0, frequencies=100.0, source_level_dB=True),
            'Source beam_pattern': lambda: Source(
                depths=50.0, frequencies=100.0,
                beam_pattern=[[-90.0, 0.0], [90.0, True]]),
            'Bathymetry pairs': lambda: Bathymetry.coerce(
                [(0.0, 100.0), (1000.0, True)]),
            'Altimetry pairs': lambda: Altimetry.coerce(
                [(0.0, 0.5), (1000.0, True)]),
            'Surface pairs': lambda: Surface.coerce(
                [(True, BoundaryProperties(acoustic_type='vacuum'))]),
            'Environment water_density': lambda: Environment(
                bathymetry=100.0, ssp=1500.0, water_density=True),
            'Environment location': lambda: Environment(
                bathymetry=100.0, ssp=1500.0, location=(True, 5.0)),
            'Environment transect': lambda: Environment(
                bathymetry=100.0, ssp=1500.0,
                transect=((43.0, 5.0), (43.5, True))),
            'FrancoisGarrison temperature': lambda: FrancoisGarrison(
                temperature=True),
            'absorption_francois_garrison pH':
                lambda: absorption_francois_garrison(1000.0, pH=True),
            'sound_speed_at_depth salinity': lambda: sound_speed_at_depth(
                10.0, '35', 100.0),
        }
        with pytest.raises(ConfigurationError,
                           match=r"(?i)bool|number|numeric|coordinate pair|"
                                 r"integer"):
            calls[door]()


class TestEveryCoreCarrierRejectsComplexCoordinates:
    """One typed ``ConfigurationError`` for a complex coordinate, on every
    carrier and in every container spelling.

    The float64 cast each carrier applies destroys a complex input two
    different ways — an ndarray keeps only the real part under a
    ``ComplexWarning`` that the suite's ``ignore::UserWarning`` filter hides,
    a scalar or list raises a bare ``TypeError`` from ``float()`` naming no
    field — so the guard runs ahead of the cast and both spellings are pinned
    per field, together with the real construction it lets through.
    """

    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_a_complex_ndarray_raises_a_typed_error_naming_the_field(
            self, label, ctor, field, bad, good, siblings):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(ConfigurationError,
                               match=re.escape(f"{label} must be real numbers")):
                ctor(**{field: np.array(bad)}, **siblings)

    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_a_complex_list_raises_the_same_typed_error_as_an_ndarray(
            self, label, ctor, field, bad, good, siblings):
        with pytest.raises(ConfigurationError,
                           match=re.escape(f"{label} must be real numbers")):
            ctor(**{field: bad}, **siblings)

    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_a_complex_dtype_carrying_a_zero_imaginary_part_is_refused(
            self, label, ctor, field, bad, good, siblings):
        # The near side of the boundary: dtype is the criterion, because the
        # cast emits its ComplexWarning for any complex dtype regardless of
        # what the imaginary parts hold (measured on numpy 2.5).
        with pytest.raises(ConfigurationError,
                           match=re.escape(f"{label} must be real numbers")):
            ctor(**{field: np.array(good, dtype=complex)}, **siblings)

    @pytest.mark.parametrize("label,ctor,field,bad,good,siblings",
                             _COMPLEX_COORDINATE_FIELDS,
                             ids=_COMPLEX_FIELD_IDS)
    def test_a_real_float_array_constructs_and_is_stored_as_float64(
            self, label, ctor, field, bad, good, siblings):
        # The far side of the same boundary, and the guard's cost: a real
        # array reaches the cast untouched and raises no warning of any kind.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            carrier = ctor(**{field: np.array(good, dtype=float)}, **siblings)
        assert np.asarray(getattr(carrier, field)).dtype == np.float64

    def test_a_complex_scalar_raises_a_typed_error(self):
        # The bare-scalar spelling, which only the single-value fields take.
        with pytest.raises(ConfigurationError,
                           match="source frequencies must be a real number, "
                                 "not complex"):
            Source(depths=50.0, frequencies=100.0 + 5.0j)

    def test_the_error_names_the_first_element_carrying_an_imaginary_part(self):
        # Not flat index 0: one complex element promotes the whole array, so
        # the leading sample prints as ``(10+0j)`` and names nothing the
        # caller can act on.
        with pytest.raises(
                ConfigurationError,
                match='must be real numbers; got complex value') as exc:
            Source(depths=[10.0, 50.0 + 2.0j, 90.0], frequencies=100.0)
        assert '(50+2j) at flat index 1 of 3 value(s)' in str(exc.value)

    def test_an_empty_complex_array_reports_its_dtype(self):
        # No element to point at, so the offence is the dtype itself; the
        # alternative is an IndexError out of the guard.
        with pytest.raises(ConfigurationError,
                           match="an empty array of dtype complex"):
            Source(depths=np.array([], dtype=complex), frequencies=100.0)

    # ``Field.coords`` arrives as a dict rather than a named field, so it
    # cannot ride the table above, but it casts the same way and is the one
    # place where a complex *axis* is easy to confuse with the complex
    # ``data`` a pressure field legitimately carries.
    @pytest.mark.parametrize('axis', [np.array([0.0 + 1.0j, 10.0]),
                                      [0.0 + 1.0j, 10.0],
                                      np.array([0.0, 10.0], dtype=complex)],
                             ids=['ndarray', 'list', 'zero_imaginary_dtype'])
    def test_a_complex_field_coordinate_axis_is_refused_by_name(self, axis):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(
                    ConfigurationError,
                    match=re.escape("Field.coords['range'] must be real")):
                Field(data=np.zeros(2), coords={'range': axis})

    def test_a_complex_field_data_array_is_accepted(self):
        """The far side of the guard, and the reason it is on the coords and
        not on the Field: pressure is complex on every frequency-domain
        result, and only the axis is required to be a real distance."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            f = Field(data=np.array([1.0 + 2.0j, 3.0 - 1.0j]),
                      coords={'range': [0.0, 10.0]})
        assert np.iscomplexobj(f.data)
        assert f.coords['range'].dtype == np.float64


def _bathymetry():
    return Bathymetry(ranges=[0.0, 1000.0, 2000.0],
                      depths=[100.0, 200.0, 300.0])


class TestRangeProfileQueriesMustBeFinite:
    """``Bathymetry``/``Altimetry`` query a profile by searchsorted rather
    than through ``collapse_axis``, so a NaN or inf range walked to an end
    node and returned that node's stored value as a successful lookup. The
    query stays array-capable — ``PropagationModel`` hands it the whole
    receiver range axis — so the check is element-wise."""

    def test_bathymetry_at_nan_range_raises_a_typed_label_error(self):
        with pytest.raises(ConfigurationError,
                           match="range=nan is not a finite label"):
            _bathymetry().at(range=np.nan)

    @pytest.mark.parametrize('bad', [np.inf, -np.inf])
    def test_bathymetry_at_infinite_range_raises(self, bad):
        with pytest.raises(ConfigurationError, match="not a finite label"):
            _bathymetry().at(range=bad)

    def test_bathymetry_eval_nan_range_raises(self):
        with pytest.raises(ConfigurationError, match="not a finite label"):
            _bathymetry().eval(range=float('nan'))

    def test_bathymetry_eval_rejects_an_array_containing_one_nan(self):
        with pytest.raises(ConfigurationError,
                           match='is not a finite label') as exc:
            _bathymetry().eval(range=np.array([0.0, np.nan, 2000.0]))
        assert "1 of 3 query ranges" in str(exc.value)

    def test_bathymetry_eval_accepts_a_finite_array_of_ranges(self):
        out = _bathymetry().eval(range=np.array([0.0, 1500.0]))
        assert isinstance(out, np.ndarray)
        assert np.allclose(out, [100.0, 250.0])

    def test_bathymetry_at_a_finite_range_returns_the_nearest_depth(self):
        assert _bathymetry().at(range=900.0) == 200.0

    def test_altimetry_at_nan_range_raises(self):
        alt = Altimetry(ranges=[0.0, 1000.0], heights=[0.0, 1.0])
        with pytest.raises(ConfigurationError, match="not a finite label"):
            alt.at(range=np.nan)


def _nearest_probe_field():
    return Field(data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                 coords={'depth': [0.0, 50.0],
                         'range': [0.0, 500.0, 1000.0]},
                 model='Test')


def _bottom():
    return Bottom.from_halfspaces([0.0, 1000.0, 2000.0],
                                  sound_speed=[1600.0, 1700.0, 1800.0],
                                  density=1.8, attenuation=0.5)


class TestSharedNearestPathRefusesAnAxisAbsorbingLabel:
    """``_grid.py``'s argmin-based nearest lookups refuse a finite label so
    far outside the axis that every ``|axis - label|`` rounds to the same
    value — the refusal ``Field.at`` makes on its own argmin path. A label
    that still ranks (1e9 against a metre-scale axis) answers with the
    correct end node."""

    def test_bottom_at_refuses_the_absorbing_label(self):
        with pytest.raises(ConfigurationError, match='same distance'):
            _bottom().at(range=1e300)

    def test_bottom_at_answers_a_rankable_out_of_span_label(self):
        assert _bottom().at(range=1e9).halfspace.sound_speed == \
            pytest.approx(1800.0, rel=1e-12)

    def test_bottom_at_matches_field_at_on_the_absorbing_label(self):
        with pytest.raises(
                ConfigurationError,
                match='every sample rounds to the same distance') as exc_field:
            _nearest_probe_field().at(depth=1e300)
        with pytest.raises(
                ConfigurationError,
                match='every sample rounds to the same distance') as exc_bottom:
            _bottom().at(range=1e300)
        assert 'same distance' in str(exc_field.value)
        assert 'same distance' in str(exc_bottom.value)

    def test_surface_at_refuses_the_absorbing_label(self):
        s = Surface.coerce(
            [(0.0, BoundaryProperties(acoustic_type='vacuum')),
             (1000.0, BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=340.0, density=0.0012,
                                         attenuation=0.0))])
        with pytest.raises(ConfigurationError, match='same distance'):
            s.at(range=1e300)

    def test_ssp_at_refuses_the_absorbing_depth_label(self):
        ssp = SoundSpeedProfile(depths=[0.0, 50.0, 100.0],
                                sound_speed=[1500.0, 1490.0, 1495.0])
        with pytest.raises(ConfigurationError, match='same distance'):
            ssp.at(depth=1e300)

    def test_field_eval_nearest_matches_field_at_refusal(self):
        with pytest.raises(ConfigurationError, match='same distance'):
            _nearest_probe_field().eval(depth=1e300, method='nearest')

    def test_bathymetry_searchsorted_path_answers_the_far_node(self):
        """``Bathymetry.at`` brackets by searchsorted + midpoint compare,
        which is cancellation-immune: the huge label resolves to the correct
        end node on both sides."""
        bath = Bathymetry(ranges=[0.0, 1000.0, 2000.0],
                          depths=[100.0, 200.0, 300.0])
        assert bath.at(range=1e300) == pytest.approx(300.0, rel=1e-12)
        assert bath.at(range=-1e300) == pytest.approx(100.0, rel=1e-12)

    def test_a_single_node_axis_takes_any_finite_label(self):
        """One node cannot tie with another, so there is nothing to lose."""
        b1 = Bottom.from_halfspaces([5000.0], sound_speed=[1600.0],
                                    density=1.8, attenuation=0.5)
        assert b1.at(range=1e300).halfspace.sound_speed == \
            pytest.approx(1600.0, rel=1e-12)


class TestScalarSpellingsAreSharedByTheThreeCoercers:
    """``ssp=``, ``bathymetry=`` and ``bottom=`` accept a Python number and a
    numeric 0-d array as the same scalar, and refuse a bool (bare or 0-d)
    through one guard."""

    @pytest.mark.parametrize('spelling', [1500.0, np.array(1500.0), np.float32(1500.0)])
    def test_a_scalar_ssp_is_isovelocity(self, spelling):
        env = uacpy.Environment(name='t', bathymetry=100.0, ssp=spelling)
        assert np.allclose(env.ssp.sound_speed, 1500.0)

    @pytest.mark.parametrize('spelling', [100.0, np.array(100.0)])
    def test_a_scalar_bathymetry_is_flat(self, spelling):
        env = uacpy.Environment(name='t', bathymetry=spelling, ssp=1500.0)
        assert float(env.depth) == 100.0

    def test_a_zero_d_bottom_is_a_half_space(self):
        env = uacpy.Environment(name='t', bathymetry=100.0, ssp=1500.0,
                                bottom=np.array(1650.0))
        assert env.bottom.halfspace_at(range=0.0).sound_speed == 1650.0

    @pytest.mark.parametrize('kw', ['ssp', 'bathymetry', 'bottom'])
    @pytest.mark.parametrize('bad', [True, np.array(True)])
    def test_a_bool_is_refused_by_all_three(self, kw, bad):
        base = dict(name='t', bathymetry=100.0, ssp=1500.0)
        base[kw] = bad
        with pytest.raises(ConfigurationError, match='is a bool'):
            uacpy.Environment(**base)


class TestOneElementSspArrayIsToldTheAcceptedForms:
    """A 1-D ``ssp`` array with a single entry is neither a scalar nor a
    pair table; the refusal names ``ssp=`` and both accepted forms."""

    @pytest.mark.parametrize('value', [np.array([1500.0]), [1500.0]])
    def test_message_names_the_scalar_and_pair_forms(self, value):
        with pytest.raises(ConfigurationError,
                           match='ssp must be a scalar') as info:
            Environment(bathymetry=100.0, ssp=value)
        text = str(info.value)
        assert 'ssp=' in text
        assert 'scalar' in text
        assert '(depth, sound_speed)' in text

    def test_two_entry_flat_array_is_refused_as_a_pair_table(self):
        with pytest.raises(ConfigurationError,
                           match='ssp must be a scalar') as info:
            Environment(bathymetry=100.0, ssp=np.array([1500.0, 1520.0]))
        assert 'ssp=' in str(info.value)

    def test_scalar_and_pairs_coerce(self):
        assert Environment(bathymetry=100.0, ssp=1500.0).ssp is not None
        env = Environment(bathymetry=100.0,
                          ssp=[(0.0, 1500.0), (100.0, 1480.0)])
        assert env.ssp is not None


class TestAReassignedCarrierIsCoercedLikeAConstructedOne:
    """``env.bottom = BoundaryProperties(...)`` is coerced to a ``Bottom`` as
    the constructor coerces it, so every wrapper reading ``bottom.columns``
    meets one."""

    def test_bottom_surface_and_ssp_are_coerced_on_assignment(self):
        from uacpy import Environment, BoundaryProperties
        from uacpy.core.bottom import Bottom
        from uacpy.core.surface import Surface
        from uacpy.core.ssp import SoundSpeedProfile
        env = Environment(bathymetry=100.0, ssp=1500.0)
        env.bottom = BoundaryProperties(acoustic_type='half-space',
                                        sound_speed=1700.0, density=1.8,
                                        attenuation=0.5)
        assert isinstance(env.bottom, Bottom)
        assert env.bottom.halfspace_at(range=0.0).sound_speed == 1700.0
        env.surface = BoundaryProperties(acoustic_type='vacuum')
        assert isinstance(env.surface, Surface)
        env.ssp = 1490.0
        assert isinstance(env.ssp, SoundSpeedProfile)


class TestTheEnvironmentKeepsItsOwnCarriers:
    """The environment holds its own copy of every carrier it is
    given, so an edit of the caller's object leaves it as built. An
    assignment is completed as the constructor completes the same
    argument, and ``data_sources`` is read from the carriers each time."""

    @staticmethod
    def _prov(source_id):
        from uacpy.data.sources import SOURCES, DataProvenance
        return (DataProvenance(source=SOURCES[source_id]),)

    def test_construction_never_aliases_a_callers_object(self):
        from uacpy.core.absorption import Thorp
        from uacpy.core.ssp import SoundSpeedProfile
        from uacpy.core.surface import Surface
        given = dict(
            bathymetry=Bathymetry(ranges=np.array([0.0]),
                                  depths=np.array([100.0])),
            ssp=SoundSpeedProfile.from_pairs([(0.0, 1500.0),
                                              (200.0, 1490.0)]),
            bottom=Bottom.from_halfspace(BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0,
                density=1.8)),
            surface=Surface(nodes=[
                BoundaryProperties(acoustic_type='vacuum')]),
            altimetry=Altimetry(ranges=np.array([0.0, 1000.0]),
                                heights=np.array([0.0, 1.0])),
            absorption=Thorp())
        env = Environment(**given)
        for name, obj in given.items():
            assert getattr(env, name) is not obj, name
        given['bathymetry'].depths = [300.0]
        given['ssp'].sound_speed = [1400.0, 1400.0]
        given['bottom'].sound_speed = 1600.0
        given['altimetry'].heights = [0.0, 2.0]
        assert env.depth == 100.0
        assert env.ssp.sound_speed[0, 0] == 1500.0
        assert env.bottom.halfspace_at(range=0.0).sound_speed == 1700.0
        assert env.altimetry.heights[-1] == 1.0

    def test_a_deeper_seafloor_extends_the_profile_on_assignment(self):
        from uacpy.core.ssp import SoundSpeedProfile
        env = Environment(bathymetry=100.0,
                          ssp=[(0.0, 1500.0), (100.0, 1490.0)])
        env.bathymetry = 500.0
        assert env.ssp.depths[-1] == 500.0
        env.ssp = SoundSpeedProfile.from_pairs([(0.0, 1500.0),
                                                (50.0, 1495.0)])
        assert env.ssp.depths[-1] == 500.0

    def test_data_sources_follow_a_reassigned_carrier(self):
        env = Environment(bathymetry=100.0, bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1700.0, density=1.8,
            data_sources=self._prov('crust1')))
        assert [p.source.id for p in env.data_sources] == ['crust1']
        env.bottom = BoundaryProperties(
            acoustic_type='half-space', sound_speed=1650.0, density=1.7,
            data_sources=self._prov('grainsize'))
        assert [p.source.id for p in env.data_sources] == ['grainsize']

    def test_data_sources_are_read_only(self):
        env = Environment(bathymetry=100.0)
        with pytest.raises(AttributeError, match='data_sources'):
            env.data_sources = self._prov('gebco')
        assert env.data_sources == ()

    def test_extra_records_sit_between_the_carriers_and_the_altimetry(
            self):
        env = Environment(
            bathymetry=Bathymetry(ranges=np.array([0.0]),
                                  depths=np.array([100.0]),
                                  data_sources=self._prov('gebco')),
            altimetry=Altimetry(ranges=np.array([0.0, 1000.0]),
                                heights=np.array([0.0, 1.0]),
                                data_sources=self._prov('waverys')),
            extra_data_sources=(self._prov('woa23')
                                + self._prov('gebco')))
        assert ([p.source.id for p in env.data_sources]
                == ['gebco', 'woa23', 'waverys'])

    def test_the_absorption_records_follow_the_surface(self):
        """A law's own records (a fetched water's T, S and pH) sit with the
        carriers', after the surface and before the extra records."""
        from uacpy.core.absorption import FrancoisGarrison
        env = Environment(
            bathymetry=Bathymetry(ranges=np.array([0.0]),
                                  depths=np.array([100.0]),
                                  data_sources=self._prov('gebco')),
            absorption=FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0,
                                        data_sources=self._prov('woa23')),
            altimetry=Altimetry(ranges=np.array([0.0, 1000.0]),
                                heights=np.array([0.0, 1.0]),
                                data_sources=self._prov('waverys')),
            extra_data_sources=self._prov('glodap'))
        assert ([p.source.id for p in env.data_sources]
                == ['gebco', 'woa23', 'glodap', 'waverys'])

    def test_a_derived_location_follows_a_reassigned_transect(self):
        from uacpy.core.geo import great_circle_midpoint
        a, b, c = (43.0, 5.0), (43.0, 6.0), (44.0, 6.0)
        env = Environment(bathymetry=100.0, transect=(a, b))
        env.transect = (a, c)
        assert env.location == great_circle_midpoint(a, c)
        pinned = Environment(bathymetry=100.0, transect=(a, b),
                             location=(43.5, 5.5))
        pinned.transect = (a, c)
        assert pinned.location == (43.5, 5.5)

    def test_an_assignment_copies_only_the_assigned_value(self):
        """The other carriers are the environment's own already; an
        assignment leaves them in place, however large they are."""
        env = Environment(bathymetry=100.0,
                          ssp=[(0.0, 1500.0), (100.0, 1490.0)])
        ssp, surface, bathymetry = env.ssp, env.surface, env.bathymetry
        new = Bottom.from_halfspace(BoundaryProperties(
            acoustic_type='half-space', sound_speed=1700.0, density=1.8))
        env.bottom = new
        assert env.bottom is not new
        assert env.ssp is ssp and env.surface is surface
        assert env.bathymetry is bathymetry
        env.bathymetry = 50.0           # the profile already spans it
        assert env.ssp is ssp


class TestEnvironmentIO:
    """Tests for Environment I/O."""

    def test_environment_with_bathymetry_file(self):
        """Test loading environment with bathymetry from file."""
        # Create temporary bathymetry file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("# Range(m) Depth(m)\n")
            f.write("0 80\n")
            f.write("5000 100\n")
            f.write("10000 120\n")
            bathy_file = f.name

        try:
            # Load bathymetry
            bathymetry = np.loadtxt(bathy_file)

            env = uacpy.Environment(
                name="Test",
                ssp=1500.0,
                bathymetry=bathymetry
            )

            assert env.is_range_dependent
            assert env.bathymetry.n_ranges == 3
            assert env.bathymetry.depths[0] == 80
            assert env.bathymetry.depths[-1] == 120

        finally:
            Path(bathy_file).unlink()

    def test_environment_ssp_from_array(self):
        """Test creating environment with SSP from array."""
        depths = np.linspace(0, 100, 11)
        sound_speeds = 1500 + depths * 0.1  # Linear gradient

        ssp_data = np.column_stack([depths, sound_speeds])

        env = uacpy.Environment(
            name="Test",
            bathymetry=100.0,
            ssp=SoundSpeedProfile.from_pairs(ssp_data)
        )

        assert len(env.ssp.to_pairs()) == 11
        assert np.allclose(env.ssp.to_pairs()[:, 0], depths)


class TestTheEnvironmentFileIsWrittenPortably:
    """``Environment.to_netcdf`` writes its groups the way every carrier's
    NetCDF is written (``write_netcdf_groups``): a bool attribute, which
    netCDF4 refuses as written, and a complex variable, which neither
    backend stores as written, both reach the file; the round trip still
    returns the environment."""

    def test_a_bool_attribute_and_a_complex_variable_reach_the_file(
            self, tmp_path, monkeypatch):
        xarray = pytest.importorskip('xarray')
        pytest.importorskip('netCDF4')
        original = Bathymetry.to_xarray

        def with_extras(self):
            ds = original(self)
            ds.attrs['measured'] = True
            ds['phase'] = ('range', np.exp(1j * np.asarray(self.ranges)))
            return ds

        monkeypatch.setattr(Bathymetry, 'to_xarray', with_extras)
        env = Environment(bathymetry=[(0.0, 100.0), (5000.0, 150.0)],
                          ssp=1500.0, name='portable')
        path = tmp_path / 'env.nc'
        env.to_netcdf(path, engine='netcdf4')
        group = xarray.open_dataset(path, group='bathymetry',
                                    engine='netcdf4')
        assert int(group.attrs['measured']) == 1
        group.close()
        back = Environment.from_netcdf(path, engine='netcdf4')
        np.testing.assert_array_equal(back.bathymetry.depths, [100.0, 150.0])

    def test_a_file_of_another_class_is_refused_naming_its_reader(
            self, tmp_path):
        """A result's file, or another carrier's, handed to
        Environment.from_netcdf is refused typed, naming what it holds and
        the call that reads it."""
        pytest.importorskip('xarray')
        field = Field(data=np.ones((2, 3)),
                      coords={'depth': [1.0, 2.0], 'range': [1.0, 2.0, 3.0]},
                      model='Test', unit='dB')
        field.to_netcdf(tmp_path / 'field.nc')
        SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1490.0]
                          ).to_netcdf(tmp_path / 'ssp.nc')
        for name, what, reader in (
                ('field.nc', 'a Field', 'Field.from_netcdf(path)'),
                ('ssp.nc', 'a SoundSpeedProfile',
                 'SoundSpeedProfile.from_netcdf(path)')):
            with pytest.raises(ConfigurationError,
                               match=rf"(?s)Environment\.from_netcdf: .*"
                                     rf"holds {what}, not an Environment\..*"
                                     rf"{re.escape(reader)}"):
                Environment.from_netcdf(tmp_path / name)


class TestAcousticFieldsAreAlwaysPresentOnTheirCarriers:
    """The contract the io writers read half-space properties under.

    The writers address ``hs.shear_speed``, ``layer.shear_attenuation``,
    ``env.surface.roughness`` and their siblings directly. That is only
    safe because every carrier fills all six acoustic fields at
    construction, so there is nothing for a ``getattr`` default to catch:

    * ``BoundaryProperties.__post_init__`` walks ``_ACOUSTIC_DEFAULTS``
      (density, sound_speed, attenuation, roughness, shear_speed,
      shear_attenuation) and either substitutes the default for a ``None``
      or coerces the given value with ``float()``, then requires each to
      be non-negative.
    * ``SedimentLayer`` declares shear_speed / shear_attenuation /
      roughness as plain floats defaulting to 0.0 and coerces them the
      same way.
    * ``Surface.__getattr__`` forwards each of those names to
      ``properties[0]``, and ``Surface.__post_init__`` refuses an empty
      node list and any node that is not a ``BoundaryProperties``.

    If any of that changes, the writers raise ``AttributeError`` instead
    of silently emitting a default into a deck — which is why this is
    pinned rather than left implicit.
    """

    FIELDS = ('density', 'sound_speed', 'attenuation', 'roughness',
              'shear_speed', 'shear_attenuation')

    @pytest.mark.parametrize('kwargs', [
        {},
        {'acoustic_type': 'vacuum'},
        {'acoustic_type': 'rigid'},
        {'acoustic_type': 'half-space', 'sound_speed': 1800.0,
         'density': 2.0, 'attenuation': 0.1},
        {'acoustic_type': 'half-space', 'sound_speed': 2400.0,
         'density': 2.5, 'attenuation': 0.2, 'shear_speed': 1000.0,
         'shear_attenuation': 0.4, 'roughness': 0.6},
    ])
    def test_boundary_properties_fills_every_acoustic_field(self, kwargs):
        bp = BoundaryProperties(**kwargs)
        for name in self.FIELDS:
            value = getattr(bp, name)
            assert isinstance(value, float), name
            assert value >= 0.0, name

    def test_sediment_layer_fills_every_optional_field(self):
        from uacpy.core.environment import SedimentLayer
        layer = SedimentLayer(thickness=5.0, sound_speed=1550.0, density=1.5)
        for name in ('attenuation', 'shear_speed', 'shear_attenuation',
                     'roughness'):
            value = getattr(layer, name)
            assert isinstance(value, float), name
            assert value >= 0.0, name

    def test_a_surface_forwards_every_acoustic_field_to_its_first_node(self):
        env = Environment(bathymetry=100.0, ssp=1500.0)
        for name in self.FIELDS:
            assert getattr(env.surface, name) == getattr(
                env.surface.nodes[0], name), name

    def test_a_surface_cannot_be_built_without_a_node_to_forward_to(self):
        from uacpy.core.surface import Surface
        with pytest.raises(ConfigurationError, match='at least one'):
            Surface(nodes=[])

    def test_a_halfspace_lookup_returns_a_boundary_properties(self):
        """``halfspace_at`` is the other carrier the writers address
        directly, and it must hand back the filled dataclass, not a
        duck-typed stand-in."""
        env = Environment(bathymetry=100.0, ssp=1500.0)
        hs = env.bottom.halfspace_at(range=0.0)
        assert isinstance(hs, BoundaryProperties)
        for name in self.FIELDS:
            assert isinstance(getattr(hs, name), float), name


class TestAnAbsorptionLawSurvivesExport:
    """Every absorption law — Thorp, a Francois-Garrison row and profile,
    Biological, a constant — comes back from ``to_dict`` and NetCDF as the
    same law, under the law's field names, and a measured table as the same
    table."""

    @staticmethod
    def _envs():
        from uacpy.core.absorption import (
            Biological, ConstantAbsorption, FrancoisGarrison, Thorp)
        from uacpy.tests.conftest import (
            measured_absorption_table, two_layer_absorption)
        laws = {'thorp': Thorp(), 'fg': FrancoisGarrison(temperature=4.0, salinity=34.5, pH=7.9),
                'bio': Biological(layers=[(30, 45, 1000, 5, 1)]),
                'const': ConstantAbsorption(0.02),
                'p': two_layer_absorption(), 't': measured_absorption_table(),
                'axes': FrancoisGarrison(
                    temperature=[(0.0, 20.0), (60.0, 9.0), (100.0, 8.0)],
                    salinity=35.0, pH=[(0.0, 8.1), (100.0, 7.9)],
                    ph_scale='total')}
        return [Environment(name=name, bathymetry=100.0, absorption=law)
                for name, law in laws.items()]

    @staticmethod
    def _same_law(a, b):
        from uacpy.core.absorption import Absorption, AbsorptionCoefficient
        if isinstance(a, Absorption):
            return a == b
        # A measured table comes back as the table, with every field.
        assert isinstance(a, AbsorptionCoefficient)
        return (np.array_equal(a.data, b.data)
                and np.array_equal(a.depths, b.depths)
                and np.array_equal(a.frequencies, b.frequencies)
                and (a.units, a.model, a.depth, a.parameters)
                == (b.units, b.model, b.depth, b.parameters))

    def test_to_dict(self):
        for env in self._envs():
            back = Environment.from_dict(env.to_dict())
            assert type(back.absorption) is type(env.absorption)
            assert self._same_law(back.absorption, env.absorption)

    def test_netcdf(self, tmp_path):
        pytest.importorskip('xarray')
        pytest.importorskip('h5netcdf')
        pytest.importorskip('h5py')
        for env in self._envs():
            path = tmp_path / f'{env.name}.nc'
            env.to_netcdf(path, engine='h5netcdf')
            back = Environment.from_netcdf(path, engine='h5netcdf')
            assert type(back.absorption) is type(env.absorption)
            assert self._same_law(back.absorption, env.absorption)


# ── carriers: assignment is checked as construction is; shared validators ────

# Each row: a valid carrier, a field and a value its constructor refuses. The
# constructor must refuse the value, and so must an assignment to a built
# carrier, leaving it as it was. A row whose constructor accepted the value
# would test nothing, so that half is asserted first.
def _ssp():
    return uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                   sound_speed=[1500.0, 1490.0])


def _layer():
    return SedimentLayer(thickness=10.0, sound_speed=1650.0, density=1.9)


def _halfspace():
    return BoundaryProperties(sound_speed=1700.0, density=1.8)


def _fg():
    return uacpy.FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0)


_REFUSED_ASSIGNMENTS = [
    (_ssp, 'depths', [5.0, 1.0]),
    (_ssp, 'sound_speed', [-1.0, -1.0]),
    (lambda: uacpy.Bathymetry(ranges=[0.0, 1000.0], depths=[100.0, 120.0]),
     'depths', [-1.0, -1.0]),
    (lambda: uacpy.Altimetry(ranges=[0.0, 1000.0], heights=[0.0, 1.0]),
     'heights', [np.nan, 1.0]),
    (_layer, 'thickness', -1.0),
    (_layer, 'attenuation', -0.5),
    (_halfspace, 'density', -1.0),
    (_halfspace, 'acoustic_type', 'halfspace'),
    (lambda: BoundaryProperties(), 'density', 2.0),
    (_fg, 'temperature', float('nan')),
    (_fg, 'pH', 14.1),
    (_fg, 'pH', -0.1),
    (lambda: uacpy.BiologicalLayer(10.0, 50.0, 1000.0, 5.0, 0.01),
     'z_bottom', 5.0),
    (lambda: uacpy.ConstantAbsorption(0.1), 'value', -1.0),
    (lambda: uacpy.Source(depths=50.0, frequencies=100.0), 'depths', -5.0),
    (lambda: uacpy.Receiver(depths=[10.0], ranges=[100.0, 200.0]),
     'ranges', [3.0, 1.0]),
    (_layer, 'roughness', -1.0),
    (_halfspace, 'roughness', -1.0),
    (lambda: BoundaryProperties(acoustic_type='vacuum'), 'roughness', -1.0),
    (lambda: Environment(bathymetry=100.0), 'location', (999.0, 0.0)),
    (lambda: Environment(bathymetry=100.0), 'transect', ((43.0, 5.0),)),
    (lambda: Environment(bathymetry=100.0), 'bathymetry', -10.0),
    (lambda: Environment(bathymetry=100.0), 'water_density', 1027.0),
    (lambda: Environment(bathymetry=100.0), 'absorption', 'thorp'),
    (lambda: Environment(bathymetry=100.0), 'extra_data_sources',
     ('GEBCO',)),
]


@pytest.mark.parametrize('build, field, bad', _REFUSED_ASSIGNMENTS,
                         ids=[f'{i}-{row[1]}' for i, row
                              in enumerate(_REFUSED_ASSIGNMENTS)])
def test_every_carrier_refuses_an_assignment_its_constructor_refuses(
        build, field, bad):
    import dataclasses
    import re
    carrier = build()
    kwargs = {f.name: carrier.__dict__[f.name]
              for f in dataclasses.fields(carrier)}
    if isinstance(carrier, BoundaryProperties):
        kwargs = carrier._fields_for_assignment(field, bad)
    kwargs[field] = bad
    try:
        type(carrier)(**kwargs)
    except ConfigurationError as exc:
        refusal = str(exc)
    else:
        pytest.fail(f"{type(carrier).__name__}({field}={bad!r}) was accepted "
                    f"by the constructor; the row tests nothing")
    before = repr(carrier)
    # The assignment is refused with the constructor's own message.
    with pytest.raises(ConfigurationError, match=re.escape(refusal)):
        setattr(carrier, field, bad)
    assert repr(carrier) == before


def test_a_carrier_is_under_construction_only_while_its_init_runs():
    """``RevalidateOnAssignMixin`` treats a store as construction while the
    carrier's id is in ``_carrier``'s thread-local set. The id is added on
    entry to ``__init__`` and removed in a ``finally``, so the set is empty
    between constructions — also after a refused one — and a carrier born at
    an address a freed one used is checked on assignment like any other.
    Thousands of short-lived carriers make the address reuse happen."""
    from uacpy.core._carrier import _under_construction
    assert _under_construction() == set()
    with pytest.raises(ConfigurationError, match='thickness'):
        SedimentLayer(thickness=-1.0, sound_speed=1650.0, density=1.9)
    assert _under_construction() == set()
    seen = set()
    for i in range(5000):
        layer = SedimentLayer(thickness=10.0 + i % 7, sound_speed=1650.0,
                              density=1.9)
        seen.add(id(layer))
        assert _under_construction() == set()
        if i % 250 == 0:
            with pytest.raises(ConfigurationError, match='thickness'):
                layer.thickness = -1.0
            assert layer.thickness == 10.0 + i % 7
        del layer
    # The loop reused addresses: fewer distinct ids than carriers built.
    assert len(seen) < 5000


_MISTYPED_ASSIGNMENTS = [
    (lambda: Environment(bathymetry=100.0), 'water_densty', 'water_density'),
    (lambda: uacpy.Source(depths=10.0, frequencies=100.0), 'frequncies',
     'frequencies'),
    (lambda: uacpy.Receiver(depths=[10.0, 20.0], ranges=[1000.0]), 'depth',
     'depths'),
    (_ssp, 'soundspeed', 'sound_speed'),
    (lambda: uacpy.Bathymetry(ranges=[0.0, 1000.0], depths=[100.0, 120.0]),
     'depht', 'depths'),
    (_halfspace, 'sound_sped', 'sound_speed'),
    (_layer, 'thicknes', 'thickness'),
    (_fg, 'temprature', 'temperature'),
]


@pytest.mark.parametrize('build, typo, meant', _MISTYPED_ASSIGNMENTS,
                         ids=[row[1] for row in _MISTYPED_ASSIGNMENTS])
def test_a_mistyped_setting_is_refused_naming_the_field_meant(build, typo,
                                                              meant):
    """A name that is neither a field nor declared by the class would be
    stored as an attribute nothing reads, the run keeping the old value:
    the assignment is refused, naming the nearest field, and the carrier is
    left as it was."""
    carrier = build()
    before = repr(carrier)
    with pytest.raises(ConfigurationError,
                       match=f"no setting named '{typo}'.*Did you mean "
                             f"'{meant}'"):
        setattr(carrier, typo, 1.0)
    assert typo not in vars(carrier)
    assert repr(carrier) == before


@pytest.mark.parametrize('build, meant', [
    (lambda: uacpy.FrancoisGarrison(temperature=10.0, salinity=35.0, ph=8.0), 'pH'),
    (lambda: Environment(bathymetry=100.0, waterdensity=1.0),
     'water_density'),
    (lambda: uacpy.Source(depth=10.0, frequencies=100.0), 'depths'),
    (lambda: SedimentLayer(thicknes=10.0, sound_speed=1650.0, density=1.9),
     'thickness'),
], ids=['pH', 'water_density', 'depths', 'thickness'])
def test_a_mistyped_constructor_keyword_names_the_field_meant(build, meant):
    """The engines' constructors name the knob a misspelt keyword meant;
    so do the carriers', matching without case (``ph`` is ``pH``)."""
    with pytest.raises(TypeError, match=f"unexpected keyword argument .*"
                                        f"Did you mean '{meant}'"):
        build()


@pytest.mark.parametrize('build, wrong, right', [
    (lambda: Environment(depth=100.0), 'depth', 'bathymetry'),
    (lambda: Environment(water_depth=100.0), 'water_depth', 'bathymetry'),
    (lambda: Environment(bathymetry=100.0, sound_speed=1500.0),
     'sound_speed', 'ssp'),
    (lambda: Environment(bathymetry=100.0, c=1500.0), 'c', 'ssp'),
    (lambda: Environment(bathymetry=100.0, seabed='sand'), 'seabed',
     'bottom'),
    (lambda: uacpy.Source(depths=10.0, freq=100.0), 'freq', 'frequencies'),
    (lambda: uacpy.Source(depths=10.0, frequency=100.0), 'frequency',
     'frequencies'),
    (lambda: uacpy.Receiver(depth=10.0, ranges=[1000.0]), 'depth', 'depths'),
    (lambda: uacpy.Receiver(depths=10.0, range=1000.0), 'range', 'ranges'),
])
def test_a_keyword_under_another_common_name_names_the_field_meant(
        build, wrong, right):
    """A name nothing like the field's (``depth`` for ``bathymetry``,
    ``c`` for ``ssp``) is answered from the carrier's table of them, a near
    spelling by its distance as before; the error stays the ``TypeError`` a
    constructor raises for an unknown keyword."""
    with pytest.raises(TypeError,
                       match=f"unexpected keyword argument '{wrong}'") as info:
        build()
    assert type(info.value) is TypeError
    assert f"Did you mean '{right}'?" in str(info.value)


def test_a_declared_delegated_or_private_name_assigns():
    """The refusal leaves alone what a carrier declares: the half-space
    names a seabed forwards to its nodes, the CRUST1.0 fetcher's
    ``sediment_thickness_source`` stamp, and leading-underscore
    bookkeeping."""
    env = Environment(bathymetry=100.0, bottom='sand')
    env.bottom.sound_speed = 1600.0
    assert env.bottom.columns[0].halfspace.sound_speed == 1600.0
    column = env.bottom.columns[0]
    assert column.sediment_thickness_source is None
    column.sediment_thickness_source = 'globsed'
    env.bottom.sediment_thickness_source = 'globsed'
    assert (column.sediment_thickness_source,
            env.bottom.sediment_thickness_source) == ('globsed', 'globsed')
    env._note = 1
    assert env._note == 1


def test_an_assignment_is_normalised_as_the_constructor_normalises():
    """An accepted assignment is stored as the constructor would store it:
    a list of speeds becomes the ``(n_depth, 1)`` float array."""
    ssp = _ssp()
    ssp.sound_speed = [1510.0, 1500.0]
    assert isinstance(ssp.sound_speed, np.ndarray)
    assert ssp.sound_speed.shape == (2, 1)


@pytest.mark.parametrize('kind', ['vacuum', 'rigid'])
def test_a_parameter_free_boundary_takes_a_roughness_and_refuses_geoacoustics(
        kind):
    """A vacuum or rigid node holds the resolved defaults of the half-space
    parameters it ignores; rebuilding it with them passed explicitly would
    read as the conflict its constructor refuses, so an interface write and a
    provenance write go through, and a geoacoustic one is refused as
    ``BoundaryProperties(kind, density=2)`` is."""
    node = BoundaryProperties(acoustic_type=kind)
    node.roughness = 1.0
    node.data_sources = ()
    assert (node.acoustic_type, node.roughness) == (kind, 1.0)
    for field in ('density', 'sound_speed', 'attenuation', 'shear_speed',
                  'shear_attenuation'):
        with pytest.raises(ConfigurationError, match='ignores half-space'):
            setattr(node, field, 2.0)
    assert (node.acoustic_type, node.roughness) == (kind, 1.0)
    halfspace = _halfspace()
    halfspace.acoustic_type = kind
    assert repr(halfspace) == f'BoundaryProperties({kind})'


def test_independent_bathy_ssp_bottom_ranges_compose_ok():
    """Bathymetry, RD-SSP, and RD-bottom each have their own range axis
    of different lengths; the env constructs without complaint and
    everything is reachable via the lookup helpers."""
    bathy = [(0.0, 100.0), (2_000.0, 120.0), (8_000.0, 180.0)]
    ssp = SoundSpeedProfile.from_2d(
        depths=np.array([0.0, 200.0]),
        ranges=np.array([0.0, 5_000.0, 12_000.0]),
        matrix=np.array([[1500.0, 1495.0, 1490.0],
                         [1480.0, 1475.0, 1470.0]])
    )
    rd_bot = Bottom.from_halfspaces(
        np.array([0.0, 3_000.0, 6_000.0, 9_000.0]),
        sound_speed=np.array([1600.0, 1650.0, 1700.0, 1750.0]),
        density=np.array([1.5, 1.6, 1.7, 1.8]),
        attenuation=np.array([0.3, 0.35, 0.4, 0.45]),
        acoustic_type='half-space',
    )
    env = Environment(bathymetry=bathy, ssp=ssp, bottom=rd_bot)
    assert env.is_range_dependent
    assert env.bathymetry.eval(range=4_000.0) == pytest.approx(140.0)
    assert env.ssp.eval(range=4_000.0).sound_speed[0, 0] == pytest.approx(1496.0)
    # The seabed steps midway between its 3 and 6 km columns.
    assert env.bottom.halfspace_at(range=4_500.0 - 1e-6).sound_speed == 1650.0
    assert env.bottom.halfspace_at(range=4_500.0 + 1e-6).sound_speed == 1700.0


def test_kraken_segmentation_unions_distinct_axes():
    """Kraken builds its segment list from the union of bathy / SSP
    / bottom change-points, so a bathy with 3 ranges and an SSP with 5
    ranges should yield at least 5 segments."""
    from uacpy.models.kraken._segments import segment_environment_by_range

    ssp = SoundSpeedProfile.from_2d(
        depths=np.array([0.0, 200.0]),
        ranges=np.array([0.0, 2_000.0, 4_000.0, 6_000.0, 10_000.0]),
        matrix=np.tile(np.array([[1500.0], [1480.0]]), (1, 5))
    )
    env = Environment(
        bathymetry=[(0.0, 100.0), (5_000.0, 150.0), (10_000.0, 200.0)],
        ssp=ssp,
    )
    segments = segment_environment_by_range(env)
    seg_ranges = [r for r, _ in segments]
    for rk in (0.0, 2_000.0, 4_000.0, 5_000.0, 6_000.0, 10_000.0):
        assert any(abs(r - rk) < 1.0 for r in seg_ranges), (
            f"missing union point {rk} in {seg_ranges}"
        )


class TestAxesMustSurviveTheDeckPrintResolution:
    """Every carrier axis was validated at full float precision while every deck
    prints depths in metres and ranges in kilometres at ``%.6f``. Two samples
    closer than that become one token: on a range axis the readers reject it
    (``misc/sspMod.f90:342``, ``Bellhop/bdryMod.f90:132``/``:231``,
    ``misc/SourceReceiverPositions.f90:163``, with ``monotonicMod`` strict), and
    on a source/receiver depth axis the equivalent ERROUTs are commented out
    (``SourceReceiverPositions.f90:142``/``:146``) so the deck silently carries
    the same depth twice. Two of the seven axes produced silent all-NaN from
    Kraken before this."""

    def test_ssp_depths(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.SoundSpeedProfile.from_pairs(
                np.array([[0.0, 1500.0], [1e-7, 1500.0], [100.0, 1500.0]]))

    def test_ssp_ranges(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.SoundSpeedProfile(
                depths=[0.0, 100.0], sound_speed=np.full((2, 3), 1500.0),
                ranges=[0.0, 1e-7, 5000.0])

    def test_bathymetry_ranges(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.bathymetry.Bathymetry(
                depths=[100.0, 100.0, 120.0], ranges=[0.0, 1e-7, 5000.0])

    def test_altimetry_ranges(self):
        from uacpy.core.altimetry import Altimetry
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            Altimetry(heights=[0.0, 0.0, 0.0], ranges=[0.0, 1e-7, 5000.0])

    def test_source_depths(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.Source(depths=[25.0, 25.0 + 1e-7], frequencies=200.0)

    def test_receiver_ranges(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.Receiver(depths=50.0, ranges=[1000.0, 1000.0 + 1e-7])

    def test_receiver_depths(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            uacpy.core.Receiver(depths=[50.0, 50.0 + 1e-7], ranges=1000.0)

    def test_bottom_ranges(self):
        from uacpy.core.bottom import Bottom, SeabedColumn
        hs = uacpy.core.BoundaryProperties(sound_speed=1600.0, density=1.7)
        col = SeabedColumn(layers=[], halfspace=hs)
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='must increase by more than'):
            Bottom(columns=[col, col, col], ranges=[0.0, 1e-7, 5000.0])

    def test_the_resolutions_are_the_ones_the_decks_print(self):
        """1 µm on a depth axis (metres at %.6f) and 1 mm on a range axis
        (kilometres at %.6f)."""
        from uacpy.core.deck_limits import (
            DECK_DEPTH_RESOLUTION, DECK_RANGE_RESOLUTION,
        )
        assert DECK_DEPTH_RESOLUTION == 1e-6
        assert DECK_RANGE_RESOLUTION == 1e-3

    def test_the_writer_prints_at_the_resolution_the_carriers_admit(self):
        """The link the two numbers rest on, driven rather than restated.

        The carriers admit a step of ``DECK_DEPTH_RESOLUTION`` because the
        deck can print it; the writer's column format is what decides whether
        it can. Both sides of that threshold: one resolution apart must give
        two tokens, and anything below it must give one."""
        from uacpy.core.deck_limits import (
            DECK_AXIS_DECIMALS, DECK_DEPTH_RESOLUTION,
            DECK_RANGE_RESOLUTION,
        )
        from uacpy.core.deck_limits import DECK_DEPTH_FMT
        from uacpy.core.units import m_to_km

        def token(value, fmt):
            return format(value, fmt)

        depth = 100.0
        assert (token(depth, DECK_DEPTH_FMT)
                != token(depth + DECK_DEPTH_RESOLUTION, DECK_DEPTH_FMT))
        assert (token(depth, DECK_DEPTH_FMT)
                == token(depth + DECK_DEPTH_RESOLUTION / 10.0,
                         DECK_DEPTH_FMT))

        range_fmt = f'.{DECK_AXIS_DECIMALS}f'
        r = 4000.0
        assert (token(float(m_to_km(r)), range_fmt)
                != token(float(m_to_km(r + DECK_RANGE_RESOLUTION)),
                         range_fmt))
        assert (token(float(m_to_km(r)), range_fmt)
                == token(float(m_to_km(r + DECK_RANGE_RESOLUTION / 10.0)),
                         range_fmt))


    @pytest.mark.parametrize('axis', ['depths', 'ranges'])
    def test_ordinary_axes_pass(self, axis):
        kw = {'depths': 50.0, 'ranges': np.linspace(500.0, 5000.0, 10)}
        if axis == 'depths':
            kw['depths'] = np.linspace(10.0, 90.0, 9)
        assert uacpy.core.Receiver(**kw) is not None


class TestValidatorMessagesStayBounded:
    """The shared validators report the first offending element (value, flat
    index) and the axis length, never the whole array — so the exception for
    a large axis stays a single readable line."""

    def test_finite_reports_first_offender_not_the_array(self):
        from uacpy.core._validate import require_finite
        big = np.arange(50000.0)
        big[123] = np.nan
        with pytest.raises(ConfigurationError) as exc:
            require_finite(big, "X")
        assert exc.value.code == 'value.not_finite'
        msg = str(exc.value)
        assert len(msg) < 500
        assert "index 123" in msg
        assert "50000" in msg

    def test_positive_reports_first_offender(self):
        from uacpy.core._validate import require_positive
        vals = np.ones(10000)
        vals[7] = -2.0
        with pytest.raises(ConfigurationError) as exc:
            require_positive(vals, "X")
        assert exc.value.code == 'value.not_positive'
        msg = str(exc.value)
        assert len(msg) < 500
        assert "-2" in msg and "index 7" in msg

    @pytest.mark.parametrize('guard', ['require_positive',
                                       'require_non_negative'])
    @pytest.mark.parametrize('values, code', [
        ('1.0', 'value.not_a_number'),
        (b'1', 'value.not_a_number'),
        (True, 'value.not_a_number'),
        (np.array(True), 'value.not_a_number'),
        (np.complex128(1.0), 'value.not_a_number'),
        (None, 'value.not_a_number'),
        (Decimal('1.5'), 'value.not_a_number'),
        (np.array(['1.0', '2.0']), 'value.not_a_number'),
        (np.array([True, True]), 'value.not_a_number'),
        ([True, 2.0], 'value.not_a_number'),
        ([2.0, np.True_], 'value.not_a_number'),
        ([1.0, None], 'value.not_a_number'),
        (np.array([1.0 + 0j]), 'value.complex')])
    def test_a_carrier_guard_reads_only_real_numbers(self, guard, values,
                                                     code):
        """The carrier guards read values by the package's one rule, element
        by element: cast to float, text would pass as what it spells, a
        bool as 1 or 0 — also among numbers, which NumPy reads as numbers —
        and a complex value as its real part."""
        from uacpy.core import _validate
        with pytest.raises(ConfigurationError) as excinfo:
            getattr(_validate, guard)(values, "X")
        assert excinfo.value.code == code

    @pytest.mark.parametrize('values, said', [
        (True, r'X must be a number, not a bool \(got True\)\.'),
        (np.array(['1.0', '2.0']), r'X must be real numbers; got text in'),
        (np.array([1.0 + 0j]), r'X must be real numbers; got complex')])
    def test_the_refusal_says_what_kind_of_value_it_got(self, values, said):
        from uacpy.core._validate import require_positive
        with pytest.raises(ConfigurationError, match=f'^{said}'):
            require_positive(values, "X")

    @pytest.mark.parametrize('values', [2, np.int64(2), np.float32(2.0),
                                        np.array(2.0), [1.0, 2], (1, 2),
                                        Fraction(3, 2), [Fraction(1, 2), 2.0],
                                        np.array([1.0, 2.0], dtype=object)])
    def test_a_carrier_guard_takes_real_numbers(self, values):
        from uacpy.core._validate import require_non_negative, require_positive
        require_positive(values, "X")
        require_non_negative(values, "X")

    def test_non_negative_reports_first_offender(self):
        from uacpy.core._validate import require_non_negative
        vals = np.zeros(10000)
        vals[42] = -1.5
        with pytest.raises(ConfigurationError) as exc:
            require_non_negative(vals, "X")
        assert exc.value.code == 'value.negative'
        msg = str(exc.value)
        assert len(msg) < 500
        assert "-1.5" in msg and "index 42" in msg

    def test_strictly_increasing_reports_pair_and_length(self):
        from uacpy.core._validate import require_strictly_increasing
        axis = np.arange(10000.0)
        axis[500] = 0.0
        with pytest.raises(ConfigurationError) as exc:
            require_strictly_increasing(axis, "X")
        assert exc.value.code == 'axis.not_increasing'
        msg = str(exc.value)
        assert len(msg) < 500
        assert "axis length 10000" in msg


class TestAnEmptyAxisIsRefused:
    """``_require_strictly_increasing`` guards every range / depth axis that
    a deck writer indexes and an interpolator samples, and both read the axis
    positionally: a zero-length one reaches them as a bare ``IndexError`` or
    zero-size reduction. One sample is a legitimate axis and stays accepted.
    """

    def test_zero_samples_are_refused_and_one_sample_is_accepted(self):
        from uacpy.core._validate import require_strictly_increasing
        with pytest.raises(ConfigurationError) as exc:
            require_strictly_increasing(np.array([]), "X.ranges")
        assert exc.value.code == 'axis.empty'
        assert "X.ranges" in exc.value.remediation
        require_strictly_increasing(np.array([7.0]), "X.ranges")

    def test_an_ssp_range_axis_of_zero_columns_is_refused(self):
        """Measured entry point: this profile carries no sound speeds at all.
        It reaches ``write_bellhop_env_file``'s ``ssp_matrix[:, 0]`` as an
        ``IndexError`` naming no input the caller passed."""
        with pytest.raises(ConfigurationError, match="at least one value"):
            SoundSpeedProfile(depths=np.array([0.0, 200.0]),
                              sound_speed=np.zeros((2, 0)), ranges=np.array([]))

    @pytest.mark.parametrize('build', [
        lambda: uacpy.Receiver(depths=[], ranges=[1000.0]),
        lambda: uacpy.Receiver(depths=[10.0], ranges=[]),
        lambda: uacpy.Source(depths=[], frequencies=[100.0]),
        lambda: SoundSpeedProfile(depths=np.array([]), sound_speed=np.array([])),
        lambda: SoundSpeedProfile(depths=np.array([0.0, 200.0]),
                                  sound_speed=np.zeros((2, 0)), ranges=np.array([])),
        lambda: Bottom(columns=[SeabedColumn(
            layers=[], halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1600.0,
                density=1.8, attenuation=0.5))], ranges=np.array([])),
        lambda: uacpy.Bathymetry(ranges=np.array([]), depths=np.array([])),
        lambda: uacpy.Altimetry(ranges=np.array([]), heights=np.array([])),
    ])
    def test_every_axis_carrier_refuses_an_empty_axis(self, build):
        with pytest.raises(ConfigurationError, match='at least one'):
            build()

    def test_the_value_predicates_accept_an_empty_array(self):
        """The asymmetry is deliberate: ``_require_finite`` also guards
        ``Field.coords``, where an axis sliced to nothing is a supported
        state that ``Field.max`` reports in those terms."""
        from uacpy.core._validate import (
            require_finite, require_positive, require_non_negative,
        )
        empty = np.array([])
        require_finite(empty, "X")
        require_positive(empty, "X")
        require_non_negative(empty, "X")
        field = uacpy.Field(data=np.zeros((0,), dtype=complex),
                            coords={'range': empty})
        assert field.coords['range'].size == 0
        with pytest.raises(ConfigurationError, match="sliced to nothing"):
            field.max()


class TestAssignmentIsValidatedLikeConstruction:
    """``Environment``, ``Source`` and ``Receiver`` refuse on assignment what
    they refuse at construction, and normalise what they normalise there; a
    refused assignment leaves the carrier as it was."""

    def test_environment_refuses_a_kg_per_m3_water_density(self):
        env = Environment(bathymetry=100.0)
        with pytest.raises(ConfigurationError, match="kg/m³"):
            env.water_density = 1027.0
        assert env.water_density == pytest.approx(1.027)

    def test_environment_stores_an_assigned_density_as_a_float(self):
        env = Environment(bathymetry=100.0)
        env.water_density = np.float32(1.03)
        assert type(env.water_density) is float

    def test_environment_refuses_an_absorption_that_is_not_a_model(self):
        env = Environment(bathymetry=100.0)
        with pytest.raises(ConfigurationError, match="must be an Absorption law"):
            env.absorption = 'thorp'
        assert env.absorption is None

    def test_an_assigned_z_up_profile_is_refused_and_waves_drop_freely(self):
        """Assigning a z-up profile is refused and the environment keeps its
        own; dropping the altimetry over a sample its crests held is
        accepted (the profile runs below 0 m)."""
        env = Environment(bathymetry=100.0,
                          ssp=[(-0.5, 1499.5), (100.0, 1510.0)],
                          altimetry=[(0.0, 1.0), (1000.0, -1.0)])
        with pytest.raises(ConfigurationError, match='positive down'):
            env.ssp = [(-100.0, 1490.0), (-50.0, 1495.0), (0.0, 1510.0)]
        assert env.ssp.depths[0] == -0.5
        env.altimetry = None
        assert env.altimetry is None and env.ssp.depths[0] == -0.5

    def test_source_normalises_assigned_depths_and_frequencies(self):
        src = uacpy.Source(depths=50.0, frequencies=100.0)
        src.depths = [40.0, 60.0]
        src.frequencies = 200.0
        assert src.depths.dtype == np.float64
        np.testing.assert_array_equal(src.frequencies, [200.0])
        np.testing.assert_array_equal(src.weights, [1.0, 1.0])

    def test_source_refuses_decreasing_depths_and_keeps_its_own(self):
        src = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0)
        with pytest.raises(ConfigurationError, match="strictly increasing"):
            src.depths = [60.0, 40.0]
        np.testing.assert_array_equal(src.depths, [40.0, 60.0])

    def test_a_uniform_source_weight_follows_new_depths(self):
        src = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0,
                           weights=2.0)
        src.depths = [10.0, 20.0, 30.0]
        np.testing.assert_array_equal(src.weights, [2.0, 2.0, 2.0])

    def test_distinct_source_weights_refuse_a_new_depth_count(self):
        src = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0,
                           weights=[1.0, -1.0])
        with pytest.raises(ConfigurationError, match="different weights"):
            src.depths = [10.0, 20.0, 30.0]
        src.depths = [10.0, 20.0]
        np.testing.assert_array_equal(src.weights, [1.0, -1.0])

    def test_source_refuses_an_assigned_weight_count_mismatch(self):
        src = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0)
        with pytest.raises(ConfigurationError, match="one weight per depth"):
            src.weights = [1.0, 2.0, 3.0]

    def test_receiver_refuses_a_negative_non_increasing_axis(self):
        rcv = uacpy.Receiver(depths=[10.0, 20.0], ranges=[100.0, 200.0])
        with pytest.raises(ConfigurationError, match="non-negative"):
            rcv.depths = np.array([20.0, 10.0, -5.0])
        np.testing.assert_array_equal(rcv.depths, [10.0, 20.0])
        rcv.ranges = 500.0
        np.testing.assert_array_equal(rcv.ranges, [500.0])

    def test_a_copy_and_a_pickle_keep_validating(self):
        import pickle
        src = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0)
        for other in (src.copy(), pickle.loads(pickle.dumps(src))):
            with pytest.raises(ConfigurationError,
                               match='depths must be strictly increasing'):
                other.depths = [60.0, 40.0]
            assert sorted(vars(other)) == sorted(vars(src))


@pytest.mark.parametrize('rho, refused', [
    (1.2, None), (0.85, None), (20.0, None),
    (np.nextafter(20.0, 21.0), 'reads as kg/m³'),
    (1027.0, 'reads as kg/m³'), (0.0, 'positive and finite'),
    (-1.0, 'positive and finite'), (np.nan, 'positive and finite')])
def test_a_water_density_above_20_reads_as_kg_per_m3(rho, refused):
    """Any positive g/cm³ water density is accepted (a brine of 1.2, a
    laboratory liquid of 0.85: no engine refuses one); a value above 20,
    the threshold every density input shares, reads as kg/m³."""
    def build():
        return uacpy.Environment(
            name='rho', bathymetry=100.0, ssp=1500.0, water_density=rho,
            bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                            attenuation=0.5))
    if refused:
        with pytest.raises(ConfigurationError, match=refused):
            build()
    else:
        assert build().water_density == rho
