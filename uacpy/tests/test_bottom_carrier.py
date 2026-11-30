"""Unit tests for the unified ``Bottom`` / ``SeabedColumn`` carrier.

Self-contained: expected values are hand-computed golden numbers (no coupling
to any other carrier type).
"""

import pytest

import copy

import numpy as np

import uacpy
from uacpy.core.boundary import SedimentLayer, BoundaryProperties
from uacpy.core.bottom import SeabedColumn, Bottom
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core.materials import get_material, list_materials
from uacpy.models.ram import _seabed as ram_seabed
from uacpy.core.surface import Surface
from uacpy.tests.conftest import (range_independent_layered_env,
                                  wide_range_dependent_env)
from uacpy.tests.conftest import recorded_warnings


def _hs(cp=1800.0, rho=1.9, a=0.3, cs=0.0, a_s=0.0):
    return BoundaryProperties(acoustic_type='half-space', sound_speed=cp,
                              density=rho, attenuation=a, shear_speed=cs,
                              shear_attenuation=a_s)


def _layers():
    return [SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                          attenuation=0.4),
            SedimentLayer(thickness=20, sound_speed=1700, density=1.8,
                          attenuation=0.3)]


# ─── acoustic_type inference ────────────────────────────────────────────────

@pytest.mark.parametrize('build', [
    lambda density: SedimentLayer(thickness=5.0, sound_speed=1600.0,
                                  density=density),
    lambda density: BoundaryProperties(sound_speed=1600.0, density=density),
], ids=['SedimentLayer', 'BoundaryProperties'])
class TestADensityTypedInKgPerCubicMetreIsRefused:
    """A density over 20 g/cm³ is a kg/m³ number in a g/cm³ slot, refused
    as reflection_coeff and the water density refuse it."""

    def test_it_is_refused_naming_the_g_per_cm3_value_it_means(self, build):
        with pytest.raises(ConfigurationError,
                           match=r'density=1500 reads as kg/m³') as e:
            build(1500.0)
        assert 'density=1.5' in str(e.value)

    def test_the_bound_is_twenty_g_per_cm3(self, build):
        with pytest.raises(ConfigurationError, match='reads as kg/m³'):
            build(20.001)
        assert build(20.0).density == 20.0


class TestAcousticTypeInference:
    """acoustic_type inference keys on *explicitly passed* parameters, not on
    value-vs-default comparison — passing the documented default values must
    still mean 'half-space'."""

    def test_bare_construction_is_vacuum(self):
        assert BoundaryProperties().acoustic_type == 'vacuum'

    def test_default_valued_params_infer_halfspace(self):
        # 1600/1.5/0.5 are exactly the resolved defaults; explicitly passing
        # them must still build a half-space, never a silent vacuum.
        bp = BoundaryProperties(sound_speed=1600.0, density=1.5,
                                attenuation=0.5)
        assert bp.acoustic_type == 'half-space'
        assert bp.sound_speed == 1600.0

    def test_single_default_valued_param_infers_halfspace(self):
        assert BoundaryProperties(sound_speed=1600.0).acoustic_type == \
            'half-space'

    def test_unset_params_resolve_to_documented_defaults(self):
        bp = BoundaryProperties(sound_speed=1700.0)
        assert bp.density == 1.5 and bp.attenuation == 0.5
        assert bp.roughness == 0.0 and bp.shear_speed == 0.0

    def test_environment_scalar_bottom_1600_is_halfspace(self):
        # The documented scalar form with the textbook sand speed — which
        # coincides with the class default — must be a half-space.
        from uacpy.core.environment import Environment
        env = Environment(bathymetry=100.0, bottom=1600)
        assert env.bottom.acoustic_type == 'half-space'
        assert env.bottom.columns[0].halfspace.sound_speed == 1600.0

    def test_explicit_vacuum_with_params_raises(self):
        with pytest.raises(ConfigurationError,
                           match='ignores half-space acoustic parameters'):
            BoundaryProperties(acoustic_type='vacuum', sound_speed=1600.0)

    def test_vacuum_bottom_reductions_stay_parameter_free(self):
        cols = [SeabedColumn([], BoundaryProperties(acoustic_type='vacuum'))
                for _ in range(2)]
        b = Bottom.from_columns(cols, ranges=[0.0, 5000.0])
        assert b.collapse_range('mean').acoustic_type == 'vacuum'
        assert b.halfspace_at(range=2500.0).acoustic_type == 'vacuum'


# ─── construction / queries ────────────────────────────────────────────────

class TestBottomQueries:
    def test_halfspace_flags(self):
        b = Bottom.from_halfspace(_hs())
        assert not b.is_layered and not b.is_range_dependent
        assert b.n_ranges == 1 and b.ranges is None and not b.is_elastic
        assert b.acoustic_type == 'half-space'

    def test_layered_flag(self):
        b = Bottom.from_column(SeabedColumn(_layers(), _hs()))
        assert b.is_layered and not b.is_range_dependent

    def test_rd_halfspace_flags(self):
        b = Bottom.from_halfspaces([0, 5000, 10000], sound_speed=[1600, 1700, 1800],
                                   density=[1.5, 1.6, 1.7], attenuation=[.5, .4, .3])
        assert b.is_range_dependent and not b.is_layered and b.n_ranges == 3

    def test_rd_layered_flags(self):
        col = SeabedColumn(_layers(), _hs())
        b = Bottom.from_columns([col, col], ranges=[0, 8000])
        assert b.is_range_dependent and b.is_layered

    def test_elastic_detected_layer_and_halfspace(self):
        assert Bottom.from_column(SeabedColumn(_layers(), _hs(cs=600))).is_elastic
        assert Bottom.from_column(SeabedColumn(
            [SedimentLayer(5, sound_speed=1600, density=1.5, attenuation=0.3, shear_speed=200)], _hs())).is_elastic

    def test_bottom_rejects_column_count_range_mismatch_and_nonmonotone_ranges(self):
        with pytest.raises(ConfigurationError,       # ranges=None needs 1 column
                           match='needs exactly one column'):
            Bottom(columns=[SeabedColumn([], _hs()), SeabedColumn([], _hs())])
        with pytest.raises(ConfigurationError,       # length mismatch
                           match='must match columns length'):
            Bottom(columns=[SeabedColumn([], _hs())], ranges=[0, 1])
        with pytest.raises(ConfigurationError,       # non-monotone ranges
                           match='Bottom.ranges must be strictly increasing'):
            Bottom.from_columns([SeabedColumn([], _hs())] * 2, ranges=[5, 5])


class TestSeabedColumnAccessors:
    """``SeabedColumn.at(depth=)`` → material at sub-bottom depth (step
    lookup); ``isel(layer=i)`` → the SedimentLayer; no ``eval`` (distinct
    materials can't blend)."""

    def _col(self):
        # layer0: 0-10 m cp1600 · layer1: 10-30 m cp1700 · half-space cp2200
        return SeabedColumn(layers=_layers(), halfspace=_hs(cp=2200.0))

    def test_at_depth_step_lookup(self):
        c = self._col()
        assert c.at(depth=5).sound_speed == 1600
        assert c.at(depth=25).sound_speed == 1700
        assert c.at(depth=100).sound_speed == 2200       # below layers → hs
        assert c.at(depth=10).sound_speed == 1600        # boundary → upper layer

    def test_isel_layer(self):
        c = self._col()
        assert c.isel(layer=0).sound_speed == 1600
        assert isinstance(c.isel(layer=1), SedimentLayer)
        with pytest.raises(IndexError, match="SeabedColumn.isel"):
            c.isel(layer=9)

    def test_no_eval(self):
        assert not hasattr(SeabedColumn, 'eval')

    def test_layer_at_maps_a_boundary_depth_to_the_upper_layer(self):
        c = self._col()                       # 0-10 m: 1600, 10-30 m: 1700
        assert c.layer_at(5.0).sound_speed == 1600
        assert c.layer_at(10.0).sound_speed == 1600      # boundary → upper
        assert c.layer_at(20.0).sound_speed == 1700
        assert c.layer_at(30.0).sound_speed == 1700      # stack bottom → upper
        assert c.layer_at(30.5) is None                  # below the stack

    def test_at_and_sample_agree_on_boundary_convention(self):
        # at() and RAM's sample_at_depths share one layer-boundary rule:
        # a depth exactly on an internal boundary maps to the UPPER layer.
        c = self._col()                                  # 0-10:1600, 10-30:1700
        cs, _, _ = ram_seabed.sample_at_depths(c, n_points=4, max_thickness=30)
        # sample depths 0, 10, 20, 30 → upper layer at the 10 m interface
        assert cs[0] == c.at(depth=0).sound_speed == 1600
        assert cs[1] == c.at(depth=10).sound_speed == 1600   # boundary → upper
        assert cs[2] == c.at(depth=20).sound_speed == 1700
        assert cs[3] == c.at(depth=30).sound_speed == 1700   # boundary → upper


# ─── half-space column ──────────────────────────────────────────────────────

class TestHalfspaceColumn:
    def test_breakpoints(self):
        col = SeabedColumn(layers=[], halfspace=_hs(cp=1800.0))
        bp = ram_seabed.piecewise_breakpoints(col, seafloor_depth=100.0,
                                              zmax=400.0)
        assert bp['sound_speed'] == [(100.0, 1800.0), (400.0, 1800.0)]

    def test_collapse_degrades_to_halfspace(self):
        col = SeabedColumn(layers=[], halfspace=_hs(cp=1800.0))
        for m in ('halfspace', 'top_layer', 'volume_average'):
            assert col.collapse_layers(m).sound_speed == 1800.0


# ─── layered column ─────────────────────────────────────────────────────────

class TestLayeredColumn:
    def test_breakpoints_step_function(self):
        col = SeabedColumn(_layers(), _hs(cp=1800))
        bp = ram_seabed.piecewise_breakpoints(col, 100.0, 400.0,
                                              ('sound_speed',))
        # layer1 10 m, layer2 20 m from seafloor 100 → deepest layer bottom 130
        assert bp['sound_speed'] == [
            (100.0, 1600.0), (110.0, 1600.0),     # layer 1 (10 m)
            (110.0, 1700.0), (130.0, 1700.0),     # layer 2 (20 m)
            (130.0, 1800.0), (400.0, 1800.0),     # half-space to zmax
        ]

    def test_total_thickness(self):
        assert SeabedColumn(_layers(), _hs()).total_thickness() == 30.0

    def test_collapse_top_layer(self):
        c = SeabedColumn(_layers(), _hs(cp=1800)).collapse_layers('top_layer')
        assert c.sound_speed == 1600 and c.density == 1.5

    def test_collapse_volume_average(self):
        # weights: layer thk [10,20] + halfspace weight = last layer thk (20)
        # cp = (10*1600 + 20*1700 + 20*1800) / (10+20+20) = 86000/50 = 1720
        c = SeabedColumn(_layers(), _hs(cp=1800, rho=1.9, a=0.3)).collapse_layers('volume_average')
        assert c.sound_speed == pytest.approx(1720.0)

    def test_collapse_carries_the_seafloor_roughness(self):
        # A material's roughness is the interface at its top: the layer
        # collapses report the seafloor's (the first layer's), the
        # half-space collapse the half-space as given.
        hs = _hs(cp=1800)
        hs.roughness = 0.25
        layers = _layers()
        layers[0] = SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                                  attenuation=0.4, roughness=0.4)
        col = SeabedColumn(layers, hs)
        assert col.collapse_layers('top_layer').roughness == 0.4
        assert col.collapse_layers('volume_average').roughness == 0.4
        assert col.collapse_layers('halfspace').roughness == 0.25

    def test_a_collapse_names_only_the_material_its_numbers_come_from(self):
        """Sand over a gravel half-space: the top layer is sand with no grain
        size (as ``at(depth=0)`` reads it), a volume average is no single
        material, and only the half-space reduction is gravel at ϕ = -1."""
        col = SeabedColumn.from_presets([('sand', 10.0)], halfspace='gravel')
        top = col.collapse_layers('top_layer')
        assert (top.name, top.grain_size_phi) == ('sand', None)
        at_top = col.at(depth=0.0)
        assert (at_top.name, at_top.grain_size_phi) == ('sand', None)
        blend = col.collapse_layers('volume_average')
        assert (blend.name, blend.grain_size_phi) == (None, None)
        deep = col.collapse_layers('halfspace')
        assert (deep.name, deep.grain_size_phi) == ('gravel', -1.0)

    def test_the_scattering_parameters_of_a_top_layer_collapse_are_the_tops(
            self):
        """``BottomParameters.from_bottom`` reads the surficial material:
        the top-layer collapse gives the sand top's parameters, not
        gravel's."""
        from uacpy.sonar import BottomParameters
        col = SeabedColumn.from_presets([('sand', 10.0)], halfspace='gravel')
        whole = BottomParameters.from_bottom(col, water_sound_speed=1500.0)
        top = BottomParameters.from_bottom(col.collapse_layers('top_layer'),
                                           water_sound_speed=1500.0)
        assert top.spectral_strength == pytest.approx(
            whole.spectral_strength, rel=1e-12)
        assert top.density_ratio == pytest.approx(whole.density_ratio,
                                                  rel=1e-12)


# ─── carrier construction ───────────────────────────────────────────────────

class TestSedimentLayer:
    """Tests for the SedimentLayer dataclass."""

    def test_layer_stores_fields_and_defaults_attenuation_and_zero_shear(self):
        layer = SedimentLayer(thickness=10, sound_speed=1650, density=1.9)
        assert layer.thickness == 10
        assert layer.sound_speed == 1650
        assert layer.density == 1.9
        assert layer.attenuation == 0.5  # default
        assert layer.shear_speed == 0.0  # default

    def test_validation_negative_thickness(self):
        """A negative thickness is a bad user value, so ConfigurationError."""
        with pytest.raises(ConfigurationError, match="thickness"):
            SedimentLayer(thickness=-5, sound_speed=1650, density=1.9)

    def test_validation_negative_sound_speed(self):
        """A negative sound speed is a bad user value, so ConfigurationError."""
        with pytest.raises(ConfigurationError, match="sound_speed"):
            SedimentLayer(thickness=10, sound_speed=-100, density=1.9)

    def test_elastic_layer(self):
        """Test layer with shear properties."""
        layer = SedimentLayer(
            thickness=20, sound_speed=1700, density=2.0,
            shear_speed=400, shear_attenuation=1.0
        )
        assert layer.shear_speed == 400
        assert layer.shear_attenuation == 1.0


class TestLayeredBottom:
    """Tests for the SeabedColumn class."""

    def test_two_layer_column_sums_total_thickness(self):
        lb = SeabedColumn(
            layers=[
                SedimentLayer(thickness=10, sound_speed=1550, density=1.3, attenuation=0.5),
                SedimentLayer(thickness=50, sound_speed=1650, density=1.7, attenuation=0.3),
            ],
            halfspace=BoundaryProperties(
                acoustic_type='half-space',
                sound_speed=1800, density=2.0, attenuation=0.1
            )
        )
        assert len(lb.layers) == 2
        assert lb.total_thickness() == 60

    def test_layer_depths(self):
        """Test layer depth computation."""
        lb = SeabedColumn(
            layers=[
                SedimentLayer(thickness=10, sound_speed=1550, density=1.3),
                SedimentLayer(thickness=50, sound_speed=1650, density=1.7),
            ],
            halfspace=BoundaryProperties(acoustic_type='half-space', sound_speed=1800, density=2.0)
        )
        depths = lb.layer_depths(200)
        assert depths[0] == (200, 210)
        assert depths[1] == (210, 260)

    def test_empty_layers_is_halfspace(self):
        """A 0-layer SeabedColumn is a valid pure half-space."""
        col = SeabedColumn(
            layers=[],
            halfspace=BoundaryProperties(acoustic_type='half-space', sound_speed=1800, density=2.0)
        )
        assert not col.is_layered and col.total_thickness() == 0.0

    def test_environment_with_layered_bottom(self):
        """Test Environment coerces a SeabedColumn into a layered Bottom."""
        lb = SeabedColumn(
            layers=[SedimentLayer(thickness=10, sound_speed=1550, density=1.3)],
            halfspace=BoundaryProperties(acoustic_type='half-space', sound_speed=1800, density=2.0)
        )
        env = uacpy.Environment(name='test', bathymetry=100, bottom=lb)

        assert (env.bottom.is_layered and not env.bottom.is_range_dependent)
        assert not (env.bottom.is_range_dependent and not env.bottom.is_layered)
        # A copy of the caller's column, not the column itself.
        assert env.bottom.columns[0] == lb
        assert env.bottom.columns[0] is not lb
        assert env.bottom.columns[0].halfspace.sound_speed == 1800

    def test_environment_plain_boundary_properties(self):
        """A half-space bottom is a non-layered, range-independent Bottom."""
        env = uacpy.Environment(name='test', bathymetry=100)
        assert not (env.bottom.is_layered and not env.bottom.is_range_dependent) and not env.bottom.is_range_dependent
        assert isinstance(env.bottom, uacpy.Bottom)


# ─── range-dependent half-space: nearest step, opt-in blend, reductions ─────

class TestRDHalfspace:
    def _b(self):
        return Bottom.from_halfspaces(
            [0, 5000, 12000], sound_speed=[1600, 1700, 1800],
            density=[1.5, 1.6, 1.7], attenuation=[0.5, 0.4, 0.3])

    def test_halfspace_at_default_is_the_nearest_column(self):
        """The default is the same step rule as ``at`` / ``column_index_at``:
        the switch sits midway between consecutive nodes, and either side
        of it the column is returned intact (no blended value anywhere)."""
        b = self._b()
        eps = 1e-6
        assert b.halfspace_at(range=0).sound_speed == 1600
        assert b.halfspace_at(range=2500 - eps).sound_speed == 1600
        assert b.halfspace_at(range=2500 - eps).density == 1.5
        assert b.halfspace_at(range=2500 + eps).sound_speed == 1700
        assert b.halfspace_at(range=2500 + eps).density == 1.6
        assert b.halfspace_at(range=8500 - eps).sound_speed == 1700
        assert b.halfspace_at(range=8500 + eps).sound_speed == 1800
        assert b.halfspace_at(range=12000).sound_speed == 1800
        assert (b.halfspace_at(range=7000).sound_speed
                == b.halfspace_at(range=7000, method='nearest').sound_speed
                == 1700)

    def test_halfspace_at_linear_is_an_explicit_opt_in(self):
        b = self._b()

        def lin(r):
            return b.halfspace_at(range=r, method='linear')
        assert lin(0).sound_speed == pytest.approx(1600)
        assert lin(2500).sound_speed == pytest.approx(1650)   # midpoint
        assert lin(2500).density == pytest.approx(1.55)
        # between 5000 and 12000 at 7000: t = 2000/7000
        assert lin(7000).sound_speed == pytest.approx(1700 + (2000 / 7000) * 100)
        assert lin(12000).sound_speed == pytest.approx(1800)

    def test_soa_views(self):
        b = self._b()
        assert b.halfspace_sound_speed.tolist() == [1600, 1700, 1800]
        assert b.halfspace_density.tolist() == [1.5, 1.6, 1.7]

    def test_collapse_range(self):
        b = self._b()
        assert b.collapse_range('r0').columns[0].halfspace.sound_speed == 1600
        assert b.collapse_range('rmax').columns[0].halfspace.sound_speed == 1800
        assert b.collapse_range('mean').columns[0].halfspace.sound_speed == pytest.approx(1700)
        assert b.collapse_range('median').columns[0].halfspace.sound_speed == pytest.approx(1700)

    def test_collapse_range_mean_carries_roughness(self):
        lo = _hs(); lo.roughness = 0.5
        hi = _hs(); hi.roughness = 1.5
        b = Bottom.from_columns([SeabedColumn([], lo), SeabedColumn([], hi)],
                                ranges=[0, 5000])
        assert b.collapse_range('mean').columns[0].halfspace.roughness == pytest.approx(1.0)
        assert b.collapse_range('median').columns[0].halfspace.roughness == pytest.approx(1.0)

    @pytest.mark.parametrize('far', ['sand', 'gravel'])
    def test_a_reduction_keeps_a_name_only_when_every_column_shares_it(
            self, far):
        """Sand at 0 m and ``far`` at 5 km: the median, the mean and the
        linear blend carry sand's name and grain size only when both columns
        are sand."""
        b = Bottom.from_columns(
            [SeabedColumn.from_halfspace(BoundaryProperties.from_preset(n))
             for n in ('sand', far)], ranges=[0, 5000])
        same = far == 'sand'
        sand_phi = BoundaryProperties.from_preset('sand').grain_size_phi
        for reduced in (b.collapse_range('median').columns[0].halfspace,
                        b.collapse_range('mean').columns[0].halfspace,
                        b.halfspace_at(range=2000.0, method='linear')):
            assert reduced.name == ('sand' if same else None)
            assert reduced.grain_size_phi == (sand_phi if same else None)


# ─── range-dependent layered: nearest only ──────────────────────────────────

class TestRDLayered:
    def _b(self):
        near = SeabedColumn(_layers(), _hs(cp=1900))
        far = SeabedColumn([SedimentLayer(5, sound_speed=1650, density=1.8, attenuation=0.3)], _hs(cp=2200))
        return Bottom.from_columns([near, far], ranges=[0, 10000])

    def test_at_nearest_column(self):
        b = self._b()
        assert b.at(range=0).halfspace.sound_speed == 1900
        assert b.at(range=4000).halfspace.sound_speed == 1900   # nearer 0
        assert b.at(range=7000).halfspace.sound_speed == 2200   # nearer 10000

    def test_isel_positional_column(self):
        b = self._b()
        assert b.isel(range=0).halfspace.sound_speed == 1900
        assert b.isel(range=1).halfspace.sound_speed == 2200
        with pytest.raises(IndexError, match="Bottom.isel"):
            b.isel(range=9)

    def test_halfspace_at_is_nearest_when_layered(self):
        b = self._b()
        assert b.halfspace_at(range=4000).sound_speed == 1900
        assert b.halfspace_at(range=7000).sound_speed == 2200

    def test_max_total_thickness(self):
        assert self._b().total_thickness_max() == 30.0   # near column 10+20

    def test_mean_range_collapse_raises(self):
        with pytest.raises(ConfigurationError,
                           match='is undefined for a layered bottom'):
            self._b().collapse_range('mean')

    def test_all_sound_speeds(self):
        speeds = self._b().all_sound_speeds()
        assert set(speeds) == {1600, 1700, 1900, 1650, 2200}


# ─── two-axis collapse (base-collapse semantics) ────────────────────────────

class TestCollapse:
    def test_layers_collapse_keeps_range_axis(self):
        near = SeabedColumn(_layers(), _hs(cp=1900))
        far = SeabedColumn([SedimentLayer(5, sound_speed=1650, density=1.8, attenuation=0.3)], _hs(cp=2200))
        flat = Bottom.from_columns([near, far], ranges=[0, 10000]).collapse(layers='halfspace')
        assert flat.is_range_dependent and not flat.is_layered
        assert flat.halfspace_sound_speed.tolist() == [1900, 2200]

    def test_range_then_layers(self):
        near = SeabedColumn(_layers(), _hs(cp=1900))
        far = SeabedColumn(_layers(), _hs(cp=2200))
        out = Bottom.from_columns([near, far], ranges=[0, 10000]).collapse(
            range='rmax', layers='halfspace')
        assert not out.is_range_dependent and not out.is_layered
        assert out.columns[0].halfspace.sound_speed == 2200

    def test_to_halfspace(self):
        b = Bottom.from_column(SeabedColumn(_layers(), _hs(cp=1800)))
        assert b.to_halfspace().sound_speed == 1800

    def test_the_range_reductions_default_to_the_engines_median(self):
        """Three half-spaces 1600 / 1700 / 2000 m/s: 'median' gives 1700,
        where 'r0' would give 1600 and 'mean' 1766.7 — the method answers
        as an engine's default collapse does."""
        b = Bottom.from_halfspaces(
            [0.0, 5000.0, 10000.0], sound_speed=[1600.0, 1700.0, 2000.0],
            density=[1.9, 1.9, 1.9], attenuation=[0.3, 0.3, 0.3])
        assert b.collapse_range().columns[0].halfspace.sound_speed == \
            pytest.approx(1700.0)
        assert b.to_halfspace().sound_speed == pytest.approx(1700.0)


def test_from_grain_size_builds_halfspace():
    hs = BoundaryProperties.from_grain_size(2.0)
    assert hs.acoustic_type == 'half-space'
    assert hs.grain_size_phi == 2.0          # retained as metadata
    assert hs.sound_speed > 1500.0           # sand is faster than water
    # model= selects the conversion; the two differ.
    assert (BoundaryProperties.from_grain_size(2.0, model='apl-uw').sound_speed
            != pytest.approx(hs.sound_speed))
    # Bottom-level convenience builds a range-independent half-space.
    b = Bottom.from_grain_size(2.0)
    assert b.halfspace_at(range=0.0).acoustic_type == 'half-space'


def test_seabedcolumn_copy_is_deep():
    c = SeabedColumn([], BoundaryProperties())
    assert c.copy() is not c and type(c.copy()) is SeabedColumn


# ─── from_halfspaces roughness ─────────────────────────────────────────────

@pytest.mark.parametrize('field, value', [
    ('sound_speed', "1600"), ('density', True), ('ranges', ["0", "1000"])])
def test_from_halfspaces_refuses_values_that_are_not_real_numbers(
        field, value):
    """Each per-range value is read through the carriers' one validator, so
    text and bools are refused rather than cast to floats."""
    kwargs = dict(ranges=[0.0, 1000.0], sound_speed=1600.0, density=1.5,
                  attenuation=0.5)
    kwargs[field] = value
    with pytest.raises(ConfigurationError, match=field):
        Bottom.from_halfspaces(**kwargs)


def test_from_halfspaces_roughness_scalar():
    b = Bottom.from_halfspaces([0.0, 5000.0], sound_speed=[1600.0, 1700.0],
                               density=[1.5, 1.6], attenuation=[0.5, 0.4],
                               roughness=0.3)
    assert all(c.halfspace.roughness == pytest.approx(0.3) for c in b.columns)


def test_from_halfspaces_roughness_per_range():
    b = Bottom.from_halfspaces([0.0, 5000.0], sound_speed=[1600.0, 1700.0],
                               density=[1.5, 1.6], attenuation=[0.5, 0.4],
                               roughness=[0.1, 0.4])
    assert b.halfspace_roughness.tolist() == [
        pytest.approx(0.1), pytest.approx(0.4)]


def test_from_halfspaces_roughness_default_zero():
    b = Bottom.from_halfspaces([0.0, 5000.0], sound_speed=[1600.0, 1700.0],
                               density=[1.5, 1.6], attenuation=[0.5, 0.4])
    assert all(c.halfspace.roughness == 0.0 for c in b.columns)


def test_from_halfspaces_roughness_length_mismatch():
    with pytest.raises(ConfigurationError, match='roughness'):
        Bottom.from_halfspaces([0.0, 5000.0], sound_speed=[1600.0, 1700.0],
                               density=[1.5, 1.6], attenuation=[0.5, 0.4],
                               roughness=[0.1, 0.2, 0.3])


def test_from_halfspaces_single_break_keeps_ranges():
    """A single range break is still a range coordinate (it feeds
    ``env.max_range``), even though one column is not range-*dependent*."""
    b = Bottom.from_halfspaces([500.0], sound_speed=1600.0, density=1.8,
                               attenuation=0.5)
    assert b.ranges is not None
    assert b.ranges.tolist() == [500.0]
    assert not b.is_range_dependent


# ─── collapse over a parameter-free half-space ─────────────────────────────

@pytest.mark.parametrize('kind', ['vacuum', 'rigid'])
@pytest.mark.parametrize('method', ['halfspace', 'top_layer', 'volume_average'])
def test_collapse_over_parameter_free_halfspace(kind, method):
    """A layered column over a ``'vacuum'``/``'rigid'`` half-space collapses
    back to that parameter-free type instead of raising.

    Those types carry no acoustic parameters, so handing the reduced cp/rho/a
    to ``BoundaryProperties`` trips its explicit-conflict guard. Only the
    interfacial ``roughness`` survives: the seafloor's (the first layer's)
    on a layer collapse, the half-space's on ``'halfspace'``.
    """
    layers = _layers()
    layers[0] = SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                              attenuation=0.4, roughness=0.4)
    col = SeabedColumn(
        layers=layers,
        halfspace=BoundaryProperties(acoustic_type=kind, roughness=1.5))
    out = col.collapse_layers(method)
    assert out.acoustic_type == kind
    assert out.roughness == pytest.approx(1.5 if method == 'halfspace'
                                          else 0.4)


def test_collapse_over_file_halfspace_keeps_reflection_file():
    """A ``'file'`` half-space keeps its ``reflection_file`` — the type is
    meaningless without it."""
    col = SeabedColumn(
        layers=_layers(),
        halfspace=BoundaryProperties(acoustic_type='file',
                                     reflection_file='bottom.brc'))
    for method in ('halfspace', 'top_layer', 'volume_average'):
        out = col.collapse_layers(method)
        assert out.acoustic_type == 'file'
        assert out.reflection_file == 'bottom.brc'


def test_each_collapse_mode_reduces_the_column_to_its_own_speed():
    """Regression guard on the numeric reduction itself: thickness-weighted
    mean over 1600(10 m), 1700(20 m) and the half-space at the deepest layer's
    weight (20 m) = 1720 m/s."""
    col = SeabedColumn(layers=_layers(), halfspace=_hs(cp=1800.0))
    assert col.collapse_layers('top_layer').sound_speed == pytest.approx(1600.0)
    assert col.collapse_layers('volume_average').sound_speed == pytest.approx(1720.0)
    assert col.collapse_layers('halfspace').sound_speed == pytest.approx(1800.0)


@pytest.mark.parametrize('layers', [[], _layers()])
def test_collapse_rejects_unknown_method_in_both_branches(layers):
    """The method name is validated once on entry, so the no-layer shortcut
    rejects a typo just like the layered path."""
    col = SeabedColumn(layers=layers, halfspace=_hs())
    with pytest.raises(ConfigurationError, match='unknown method'):
        col.collapse_layers('bogus')


def test_at_depth_carries_layer_name():
    col = SeabedColumn(
        layers=[SedimentLayer.from_preset('sand', thickness=10.0)],
        halfspace=_hs())
    assert col.at(depth=5.0).name == 'sand'


def test_at_depth_carries_layer_roughness():
    """``SedimentLayer.roughness`` and ``BoundaryProperties.roughness`` both
    describe the interface at the top of their material, so the step lookup
    hands the layer's own number back rather than a default 0."""
    col = SeabedColumn(
        layers=[SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                              attenuation=0.4, roughness=0.35)],
        halfspace=_hs())
    col.halfspace.roughness = 0.1
    assert col.at(depth=5.0).roughness == pytest.approx(0.35)
    assert col.at(depth=50.0).roughness == pytest.approx(0.1)


def test_collapse_reports_the_seabed_surface_roughness():
    """The counterpart of the line above: a reduction over the whole stack has
    one interface to report, the seafloor, whose roughness is the first
    layer's (0.35), not the buried base of the stack (0.1)."""
    col = SeabedColumn(
        layers=[SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                              attenuation=0.4, roughness=0.35)],
        halfspace=_hs())
    col.halfspace.roughness = 0.1
    assert col.collapse_layers('volume_average').roughness == pytest.approx(
        0.35)
    assert col.collapse_layers('top_layer').roughness == pytest.approx(0.35)


class TestAccessorsReturnCopies:
    """Every `Bottom` / `SeabedColumn` accessor hands back a copy, so a caller
    never has to know whether a result is safe to mutate. ``halfspace_at``
    already deep-copied; ``at`` and ``isel`` handed out the stored object."""

    def _bottom(self):
        return Bottom.from_column(SeabedColumn(layers=_layers(), halfspace=_hs()))

    def test_bottom_at_result_is_not_the_stored_column(self):
        b = self._bottom()
        got = b.at(range=0.0)
        got.halfspace.sound_speed = 9999.0
        assert b.columns[0].halfspace.sound_speed == pytest.approx(1800.0)

    def test_bottom_isel_result_is_not_the_stored_column(self):
        b = self._bottom()
        got = b.isel(range=0)
        got.layers[0].sound_speed = 9999.0
        assert b.columns[0].layers[0].sound_speed == pytest.approx(1600.0)

    def test_seabedcolumn_isel_result_is_not_the_stored_layer(self):
        col = SeabedColumn(layers=_layers(), halfspace=_hs())
        got = col.isel(layer=0)
        got.density = 9.9
        assert col.layers[0].density == pytest.approx(1.5)

    def test_the_copies_carry_the_stored_values(self):
        b = self._bottom()
        assert b.at(range=0.0).halfspace.sound_speed == pytest.approx(1800.0)
        assert b.isel(range=0).layers[1].sound_speed == pytest.approx(1700.0)
        assert b.columns[0].isel(layer=1).thickness == pytest.approx(20.0)


class TestReductionsReturnCopies:
    """The reductions that *pick* a column — ``collapse_range('r0'/'rmax')``,
    ``'median'`` on a layered bottom, and the one-column-in/one-column-out
    early return — put that column straight into the new ``Bottom``, so the
    result shared its ``SeabedColumn`` with the parent and a write through
    the reduction edited the carrier it came from. The averaging methods
    build a fresh half-space and never had the problem. Same contract as
    ``at`` / ``isel`` / ``halfspace_at`` above."""

    @staticmethod
    def _rd(layered=False):
        return Bottom.from_columns(
            [SeabedColumn(layers=_layers() if layered else [],
                          halfspace=_hs(cp=cp))
             for cp in (1600.0, 1700.0, 1800.0)],
            ranges=[0.0, 1000.0, 2000.0])

    @pytest.mark.parametrize('method, index', [('r0', 0), ('rmax', -1)])
    def test_a_picked_column_does_not_write_back(self, method, index):
        b = self._rd()
        b.collapse_range(method).columns[0].halfspace.sound_speed = 9999.0
        assert b.columns[index].halfspace.sound_speed == pytest.approx(
            1600.0 if index == 0 else 1800.0)

    def test_a_layered_median_does_not_write_back(self):
        b = self._rd(layered=True)
        with pytest.warns(uacpy.FallbackWarning):
            picked = b.collapse_range('median')
        picked.columns[0].layers[0].sound_speed = 9999.0
        assert b.columns[1].layers[0].sound_speed == pytest.approx(1600.0)

    def test_a_layered_median_names_the_column_it_picks(self):
        """Layer stacks cannot be averaged, so 'median' of a layered bottom
        is its middle column; a FallbackWarning names it. A half-space
        bottom takes a property-wise median, silently."""
        import warnings
        with pytest.warns(uacpy.FallbackWarning,
                          match=r"index 1 of 3, at 1000 m"):
            picked = self._rd(layered=True).collapse_range('median')
        assert picked.columns[0].halfspace.sound_speed == pytest.approx(1700.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._rd().collapse_range('median')
            self._rd(layered=True).collapse_range('r0')

    def test_collapse_on_the_range_axis_does_not_write_back(self):
        b = self._rd()
        b.collapse(range='rmax').columns[0].halfspace.density = 2.2
        assert b.columns[-1].halfspace.density == pytest.approx(1.9)

    def test_a_range_independent_bottom_does_not_write_back(self):
        b = Bottom.from_column(SeabedColumn(layers=[], halfspace=_hs()))
        b.collapse_range('r0').columns[0].halfspace.attenuation = 7.0
        assert b.columns[0].halfspace.attenuation == pytest.approx(0.3)

    def test_to_halfspace_does_not_write_back(self):
        b = self._rd()
        b.to_halfspace('r0').sound_speed = 9999.0
        assert b.columns[0].halfspace.sound_speed == pytest.approx(1600.0)

    @pytest.mark.parametrize('method, expected',
                             [('r0', 1600.0), ('rmax', 1800.0),
                              ('mean', 1700.0), ('median', 1700.0)])
    def test_the_copies_carry_the_reduced_values(self, method, expected):
        got = self._rd().collapse_range(method).columns[0].halfspace
        assert got.sound_speed == pytest.approx(expected)


class TestSingleNodeRangesSurvivesReduction:
    """``ranges=[r]`` is a coordinate at range r, not a range-*dependent*
    axis: ``from_halfspaces`` keeps it and ``env.max_range`` reads it. A
    reduction that leaves the column count alone must therefore leave it
    alone too — dropping it moved ``env.max_range`` from 5000 m to 0."""

    def _bottom(self):
        return Bottom.from_halfspaces([5000.0], sound_speed=1700.0,
                                      density=1.8, attenuation=0.5)

    @pytest.mark.parametrize('method', ['r0', 'rmax', 'mean', 'median'])
    def test_collapse_range_keeps_the_single_node(self, method):
        assert self._bottom().collapse_range(method).ranges.tolist() == [5000.0]

    def test_collapse_layers_keeps_the_single_node(self):
        out = self._bottom().collapse(layers='halfspace')
        assert out.ranges.tolist() == [5000.0]

    def test_env_max_range_survives(self):
        env = uacpy.Environment(name='t', bathymetry=100.0,
                                bottom=self._bottom().collapse_range('r0'))
        assert env.range_max == pytest.approx(5000.0)

    def test_a_real_reduction_drops_the_axis(self):
        """Two columns down to one: the range axis no longer describes the
        result, so it goes."""
        b = Bottom.from_halfspaces([0.0, 5000.0], sound_speed=[1700.0, 1800.0],
                                   density=1.8, attenuation=0.5)
        assert b.collapse_range('r0').ranges is None
        assert b.collapse_range('mean').ranges is None

    def test_a_range_independent_bottom_stays_range_independent(self):
        b = Bottom.from_halfspace(_hs())
        assert b.collapse_range('r0').ranges is None
        assert b.collapse(layers='halfspace').ranges is None


def test_halfspace_at_rejects_bad_method_on_range_independent_bottom():
    """The ``method`` guard runs before the range-independent shortcut, so a
    typo cannot be silently accepted."""
    b = Bottom.from_halfspace(BoundaryProperties(sound_speed=1700.0))
    with pytest.raises(ConfigurationError, match='method must be'):
        b.halfspace_at(range=0.0, method='bogus')


class TestBoundaryPropertiesRoughnessSign:
    """``roughness`` is an RMS magnitude, so it takes the same sign check as
    the acoustic parameters beside it.

    Its exclusion from the ``half_space_offenders`` list is about
    ``acoustic_type`` inference — roughness is an interface property every
    boundary type carries, so it must not make a vacuum surface infer
    ``'half-space'``. That is not a reason to accept a negative value: OASES
    reads the sign of column 7 as an encoding, and ``rough(m).lt.-1e-10``
    makes INENVI re-read the layer record as nine tokens
    (``oases/src/oaseun31.f:72-93``) where uacpy emits eight, shifting every
    later READ in the deck. ``SedimentLayer`` has always checked it.
    """

    def test_negative_roughness_is_rejected(self):
        with pytest.raises(ConfigurationError,
                           match='roughness must be non-negative'):
            BoundaryProperties(roughness=-0.5)

    def test_zero_and_positive_roughness_are_accepted(self):
        assert BoundaryProperties(roughness=0.0).roughness == 0.0
        assert BoundaryProperties(roughness=2.5).roughness == 2.5

    def test_roughness_does_not_infer_a_half_space(self):
        """The sign check must not turn roughness into a half-space
        parameter — a rough pressure-release sea surface stays a vacuum."""
        assert BoundaryProperties(roughness=2.0).acoustic_type == 'vacuum'

    def test_roughness_may_accompany_an_explicit_vacuum(self):
        """The explicit-conflict guard lists only cp/rho/alpha/cs, so a rough
        vacuum surface is still constructible."""
        assert BoundaryProperties(acoustic_type='vacuum',
                                  roughness=2.0).roughness == 2.0

    def test_sediment_layer_agrees(self):
        with pytest.raises(ConfigurationError,
                           match='roughness must be non-negative'):
            SedimentLayer(thickness=10, sound_speed=1600, density=1.5,
                          roughness=-1.0)


# ─── mixed-type blending guards ────────────────────────────────────────────

def test_halfspace_at_mixed_types_defaults_to_nearest():
    """Mixed-type columns must not blend: the default reads the nearest
    column intact (its own type and values), and an explicit
    method='linear' is refused instead of averaging placeholders."""
    bot = Bottom(
        columns=[
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type='vacuum')),
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                sound_speed=1800.0, density=1.9, attenuation=0.8)),
        ],
        ranges=[0.0, 10_000.0])
    far = bot.halfspace_at(range=10_000.0)
    assert far.acoustic_type == 'half-space'
    assert far.sound_speed == pytest.approx(1800.0)
    near = bot.halfspace_at(range=0.0)
    assert near.acoustic_type == 'vacuum'
    with pytest.raises(ConfigurationError, match="linear"):
        bot.halfspace_at(range=5_000.0, method='linear')


def test_collapse_range_mean_refuses_mixed_types():
    """Averaging across boundary types would fold construction placeholders
    into the numbers — same guard Surface.collapse_range applies."""
    bot = Bottom(
        columns=[
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type='vacuum')),
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                sound_speed=1800.0, density=1.9, attenuation=0.8)),
        ],
        ranges=[0.0, 10_000.0])
    for method in ('mean', 'median'):
        with pytest.raises(ConfigurationError, match="single boundary type"):
            bot.collapse_range(method)


def test_all_sound_speeds_skips_precalc_placeholder():
    """A 'precalc' half-space carries the resolved 1600 m/s placeholder, not
    a seabed speed; aggregate speeds must skip it like vacuum/rigid/file so
    it never feeds a c0 or phase-speed bound."""
    col = SeabedColumn(
        [SedimentLayer(thickness=10, sound_speed=1550, density=1.6,
                       attenuation=0.4)],
        BoundaryProperties(acoustic_type='precalc',
                           reflection_file='bot.irc'))
    assert Bottom.from_column(col).all_sound_speeds() == [1550.0]
    bare = SeabedColumn([], BoundaryProperties(acoustic_type='precalc',
                                               reflection_file='bot.irc'))
    assert Bottom.from_column(bare).all_sound_speeds() == []


class TestSelectRangeFileColumns:
    """'mean'/'median' cannot numerically average reflection-table columns:
    a uniform axis sharing one table collapses to that table (only the
    roughness, the one genuine number such nodes carry, is reduced), and
    differing tables are refused instead of silently dropping one."""

    @staticmethod
    def _file_col(path, roughness=0.0):
        return SeabedColumn([], BoundaryProperties(
            acoustic_type='file', reflection_file=path, roughness=roughness))

    @pytest.mark.parametrize('method', ['mean', 'median'])
    def test_shared_spec_collapses_to_it(self, method):
        b = Bottom.from_columns(
            [self._file_col('bot.brc', 0.1), self._file_col('bot.brc', 0.3)],
            ranges=[0.0, 5000.0])
        out = b.collapse_range(method).columns[0].halfspace
        assert out.acoustic_type == 'file'
        assert out.reflection_file == 'bot.brc'
        assert out.roughness == pytest.approx(0.2)

    @pytest.mark.parametrize('method', ['mean', 'median'])
    def test_differing_specs_raise(self, method):
        b = Bottom.from_columns(
            [self._file_col('a.brc'), self._file_col('b.brc')],
            ranges=[0.0, 5000.0])
        with pytest.raises(ConfigurationError, match='reflection files'):
            b.collapse_range(method)


class TestBottomAndSurfaceShareOneNearestRule:
    """``Bottom`` and ``Surface`` select with the same nearest rule.

    Neither carrier can blend its entries, so both answer ``at`` by landing on
    a stored index — the rule lives once in :mod:`uacpy.core._grid` and each
    carrier's ``_nearest_index`` delegates to it. A private copy in either
    module is what this catches: two copies drift, and the drift shows up as
    one carrier accepting a label the other refuses.
    """

    def test_both_modules_bind_the_one_grid_helper(self):
        from uacpy.core import _grid
        from uacpy.core import bottom as bottom_module
        from uacpy.core import surface as surface_module
        assert (bottom_module.nearest_index_on_axis
                is _grid.nearest_index_on_axis)
        assert (surface_module.nearest_index_on_axis
                is _grid.nearest_index_on_axis)

    @pytest.mark.parametrize('bad', [float('nan'), float('inf'),
                                     float('-inf')])
    def test_both_carriers_refuse_the_same_non_finite_label(self, bad):
        from uacpy.core.surface import Surface
        bottom = Bottom.from_columns(
            [SeabedColumn(_layers(), _hs()), SeabedColumn(_layers(), _hs())],
            ranges=[0.0, 5000.0])
        surface = Surface(
            nodes=[BoundaryProperties(acoustic_type='vacuum'),
                        BoundaryProperties(acoustic_type='vacuum')],
            ranges=[0.0, 5000.0])
        with pytest.raises(ConfigurationError, match='finite label'):
            bottom.at(range=bad)
        with pytest.raises(ConfigurationError, match='finite label'):
            surface.at(range=bad)

    def test_column_index_at_and_at_share_the_bottom_validation_path(self):
        """``column_index_at`` is ``at``'s read-only counterpart, so it must
        refuse every label ``at`` refuses rather than answering index 0."""
        bottom = Bottom.from_columns(
            [SeabedColumn(_layers(), _hs()), SeabedColumn(_layers(), _hs())],
            ranges=[0.0, 5000.0])
        for bad in (float('nan'), float('inf')):
            with pytest.raises(ConfigurationError,
                               match='is not a finite label'):
                bottom.column_index_at(range=bad)
            with pytest.raises(ConfigurationError,
                               match='is not a finite label'):
                bottom.at(range=bad)
        assert bottom.columns[bottom.column_index_at(range=5000.0)] \
            is bottom.columns[1]


class TestSedimentLayerPresetCopiesRoughness:
    """``SedimentLayer.from_preset`` carries the preset's ``roughness``,
    matching ``BoundaryProperties.from_preset`` on every material, and an
    explicit override wins."""

    def test_every_preset_roughness_matches_the_materials_table(self):
        for name in list_materials():
            layer = SedimentLayer.from_preset(name, thickness=1.0)
            assert layer.roughness == pytest.approx(
                get_material(name)['roughness']), name

    def test_layer_and_boundary_presets_agree_on_roughness(self):
        for name in list_materials():
            layer = SedimentLayer.from_preset(name, thickness=1.0)
            boundary = BoundaryProperties.from_preset(name)
            assert layer.roughness == pytest.approx(boundary.roughness), name

    def test_roughness_override_wins_over_the_preset(self):
        layer = SedimentLayer.from_preset('sand', thickness=1.0,
                                          roughness=0.3)
        assert layer.roughness == pytest.approx(0.3)

    def test_a_nonzero_preset_roughness_reaches_the_layer(self, monkeypatch):
        # Every shipped preset carries roughness 0.0, so the parity tests
        # above pass whether or not from_preset copies the field; a patched
        # preset makes the copy observable.
        from types import MappingProxyType
        from uacpy.core import materials
        rough = dict(materials.MATERIALS['sand'], roughness=0.05)
        monkeypatch.setattr(materials, 'MATERIALS', MappingProxyType(
            {**materials.MATERIALS, 'sand': MappingProxyType(rough)}))
        layer = SedimentLayer.from_preset('sand', thickness=1.0)
        assert layer.roughness == pytest.approx(0.05)


class TestSedimentLayerCoercesNumericFieldsToFloat:
    """The numeric fields are stored as the floats they read as, by the
    package's one rule for a scalar (as ``BoundaryProperties`` stores its
    own): text — numeric or not —, a bool and a complex value are refused at
    construction, by the field's name, rather than stored as what they
    spell, 1 or 0, or their real part."""

    @pytest.mark.parametrize('value, what', [
        ('1650', 'a number, not text'), ('fast', 'a number, not text'),
        (True, 'a number, not a bool'), (np.array(True), 'a number, not a bool'),
        (np.complex128(1650.0), 'a real number, not complex')])
    def test_a_value_that_is_not_one_real_number_is_refused(self, value,
                                                            what):
        with pytest.raises(ConfigurationError,
                           match=f'^SedimentLayer sound_speed must be {what}'):
            SedimentLayer(thickness=10.0, sound_speed=value, density=1.9)

    def test_an_integer_is_stored_as_a_float(self):
        layer = SedimentLayer(thickness=10, sound_speed=np.int64(1650),
                              density=2)
        assert isinstance(layer.sound_speed, float)
        assert layer.sound_speed == 1650.0

    def test_numpy_scalars_construct(self):
        layer = SedimentLayer(thickness=np.float64(10.0),
                              sound_speed=np.float64(1650.0),
                              density=np.float64(1.9))
        assert isinstance(layer.density, float)


def _halfspace(cp):
    return BoundaryProperties(acoustic_type='half-space', sound_speed=cp,
                              density=1.5, attenuation=0.5)


def _range_dependent_bottom():
    return Bottom(columns=[SeabedColumn(layers=[], halfspace=_halfspace(1600.0)),
                           SeabedColumn(layers=[], halfspace=_halfspace(1800.0))],
                  ranges=[0.0, 5000.0])


class TestBoundaryCarrierLabelsMustBeFiniteScalars:
    """``Bottom``/``SeabedColumn``/``Surface`` pick a node with
    ``argmin(|axis - label|)``, which ranks nothing when every distance is
    NaN and hands back index 0 — a real column, so the caller sees a
    plausible answer to an unanswerable query."""

    def test_bottom_at_nan_range_raises_a_typed_label_error(self):
        with pytest.raises(ConfigurationError,
                           match="range=nan is not a finite label"):
            _range_dependent_bottom().at(range=np.nan)

    def test_bottom_at_inf_range_raises(self):
        with pytest.raises(ConfigurationError, match="not a finite label"):
            _range_dependent_bottom().at(range=np.inf)

    def test_bottom_at_array_range_raises_a_typed_scalar_label_error(self):
        with pytest.raises(ConfigurationError,
                           match=r"^Bottom\.at: range=.* is not one value"):
            _range_dependent_bottom().at(range=np.array([0.0, 5000.0]))

    def test_bottom_at_a_finite_range_returns_the_nearest_column(self):
        bottom = _range_dependent_bottom()
        assert bottom.at(range=4900.0).halfspace.sound_speed == 1800.0

    def test_a_range_independent_bottom_also_rejects_a_nan_range(self):
        bottom = Bottom(columns=[SeabedColumn(layers=[],
                                              halfspace=_halfspace(1600.0))])
        with pytest.raises(ConfigurationError, match="not a finite label"):
            bottom.at(range=np.nan)

    def test_halfspace_at_nan_range_blames_the_label_not_the_density(self):
        # The blend path never reaches ``_nearest_index``: np.interp carried
        # the NaN into every blended property and BoundaryProperties then
        # reported a non-finite density.
        with pytest.raises(ConfigurationError,
                           match='is not a finite label') as exc:
            _range_dependent_bottom().halfspace_at(range=np.nan,
                                                   method='linear')
        assert "range=nan is not a finite label" in str(exc.value)
        assert "density must be finite" not in str(exc.value)

    def test_halfspace_at_nearest_nan_range_raises(self):
        with pytest.raises(ConfigurationError, match="not a finite label"):
            _range_dependent_bottom().halfspace_at(range=np.nan,
                                                   method='nearest')

    def test_halfspace_at_a_finite_range_blends_the_two_columns(self):
        bp = _range_dependent_bottom().halfspace_at(range=2500.0,
                                                    method='linear')
        assert bp.sound_speed == pytest.approx(1700.0)

    def test_seabed_column_at_nan_depth_raises_a_typed_label_error(self):
        col = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1550.0,
                                  density=1.4, attenuation=0.3)],
            halfspace=_halfspace(1800.0))
        with pytest.raises(ConfigurationError,
                           match="depth=nan is not a finite label"):
            col.at(depth=np.nan)

    def test_seabed_column_at_a_finite_depth_returns_the_containing_layer(self):
        col = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1550.0,
                                  density=1.4, attenuation=0.3)],
            halfspace=_halfspace(1800.0))
        assert col.at(depth=5.0).sound_speed == 1550.0
        assert col.at(depth=50.0).sound_speed == 1800.0

    def test_sample_at_depths_returns_the_enclosing_layers_speed(self):
        col = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1550.0,
                                  density=1.4, attenuation=0.3)],
            halfspace=_halfspace(1800.0))
        cp, rho, attn = ram_seabed.sample_at_depths(col, 4)
        assert np.allclose(cp, 1550.0)

    def test_surface_at_nan_range_raises(self):
        surface = Surface(
            nodes=[BoundaryProperties(acoustic_type='vacuum'),
                        BoundaryProperties(acoustic_type='rigid')],
            ranges=[0.0, 5000.0])
        with pytest.raises(ConfigurationError,
                           match="range=nan is not a finite label"):
            surface.at(range=np.nan)

    def test_surface_at_a_finite_range_returns_the_nearest_node(self):
        surface = Surface(
            nodes=[BoundaryProperties(acoustic_type='vacuum'),
                        BoundaryProperties(acoustic_type='rigid')],
            ranges=[0.0, 5000.0])
        assert surface.at(range=4000.0).acoustic_type == 'rigid'


class TestColumnIndexAt:
    """``Bottom.column_index_at`` names the column ``Bottom.at`` would copy."""

    def test_it_indexes_the_column_at_returns(self):
        env = wide_range_dependent_env()
        bottom = env.bottom
        for r in np.linspace(0.0, 60000.0, 61):
            i = bottom.column_index_at(range=float(r))
            live = bottom.columns[i]
            copied = bottom.at(range=float(r))
            assert [la.thickness for la in live.layers] == \
                   [la.thickness for la in copied.layers]
            assert live.halfspace.sound_speed == copied.halfspace.sound_speed

    def test_it_returns_the_only_index_for_a_range_independent_bottom(self):
        bottom = range_independent_layered_env().bottom
        assert bottom.n_ranges == 1
        assert bottom.column_index_at(range=0.0) == 0
        assert bottom.column_index_at(range=1e9) == 0

    def test_it_hands_back_the_live_column_not_a_copy(self):
        # The whole point of the accessor: no deep copy stands between the
        # caller and the carrier, which is why the docstring calls it
        # read-only and points mutation at ``at``.
        bottom = wide_range_dependent_env().bottom
        i = bottom.column_index_at(range=30000.0)
        assert bottom.columns[i] is bottom.columns[i]
        assert bottom.columns[i] is not bottom.at(range=30000.0)

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_it_rejects_a_non_finite_range_the_way_at_does(self, bad):
        bottom = wide_range_dependent_env().bottom
        with pytest.raises(ConfigurationError, match='is not a finite label'):
            bottom.column_index_at(range=bad)
        with pytest.raises(ConfigurationError, match='is not a finite label'):
            bottom.at(range=bad)

    def test_it_rejects_an_array_range_the_way_at_does(self):
        bottom = wide_range_dependent_env().bottom
        with pytest.raises(ConfigurationError,
                           match=r'^Bottom\.column_index_at: range=.* is not '
                                 r'one value'):
            bottom.column_index_at(range=np.array([0.0, 1.0]))


class TestAtAndIselReturnCopies:
    """What ``at`` and ``isel`` hand back is a copy: mutating the result
    cannot reach the carrier's own column. That is the contract making
    ``column_index_at`` a read-only counterpart rather than a replacement."""

    def test_mutating_an_at_result_leaves_the_carrier_alone(self):
        bottom = wide_range_dependent_env().bottom
        before = copy.deepcopy(bottom.columns[3])
        got = bottom.at(range=float(bottom.ranges[3]))
        got.layers[0].thickness = 12345.0
        got.halfspace.sound_speed = 4321.0
        got.layers.append(SedimentLayer(thickness=1.0, sound_speed=1500.0,
                                        density=1.0, attenuation=0.0))
        assert bottom.columns[3].layers[0].thickness == \
            before.layers[0].thickness
        assert bottom.columns[3].halfspace.sound_speed == \
            before.halfspace.sound_speed
        assert len(bottom.columns[3].layers) == len(before.layers)

    def test_isel_hands_back_a_copy_too(self):
        bottom = wide_range_dependent_env().bottom
        before = float(bottom.columns[2].layers[0].thickness)
        bottom.isel(range=2).layers[0].thickness = 999.0
        assert float(bottom.columns[2].layers[0].thickness) == before


class TestConstructionNeverAliasesTheCallersObjects:
    """A seabed or surface carrier holds copies of the nodes it is built
    from, so an edit the caller makes to a layer, a half-space or a column
    afterwards never reaches the carrier."""

    def test_a_column_copies_its_layers_and_half_space(self):
        layer = SedimentLayer(thickness=10.0, sound_speed=1650.0, density=1.9)
        halfspace = _hs()
        column = SeabedColumn(layers=[layer], halfspace=halfspace)
        layer.thickness = 99.0
        halfspace.density = 2.5
        assert column.layers[0].thickness == 10.0
        assert column.halfspace.density == pytest.approx(1.9)
        assert column.layers[0] is not layer
        assert column.halfspace is not halfspace

    def test_a_bottom_copies_its_columns(self):
        column = SeabedColumn(layers=[], halfspace=_hs())
        bottom = Bottom.from_column(column)
        column.halfspace.density = 2.5
        assert bottom.columns[0].halfspace.density == pytest.approx(1.9)
        assert bottom.columns[0] is not column

    def test_a_surface_copies_its_nodes(self):
        from uacpy.core.surface import Surface
        node = BoundaryProperties(roughness=0.5)
        surface = Surface(nodes=[node])
        node.roughness = 3.0
        assert surface.nodes[0].roughness == 0.5
        assert surface.nodes[0] is not node

    def test_an_assignment_copies_too(self):
        """Assigning a node rebuilds the carrier through its constructor, which
        copies it like any other."""
        column = SeabedColumn(layers=[], halfspace=_hs())
        halfspace = _hs(cp=1700.0)
        column.halfspace = halfspace
        halfspace.density = 2.5
        assert column.halfspace.sound_speed == pytest.approx(1700.0)
        assert column.halfspace.density == pytest.approx(1.9)


class TestBottomDelegatedWritesReachTheHalfspaces:
    """``bottom.sound_speed = 1610`` used to land in ``__dict__`` where
    nothing reads it: ``halfspace_at`` — and every writer and model behind
    it — reads ``columns``, so the attribute echoed 1610 back while every
    engine kept the stored half-spaces. The write now follows
    ``Surface.__setattr__``'s contract: it is validated, propagates to
    every column's half-space, and warns on a multi-column bottom that the
    broadcast flattens range dependence."""

    def test_a_write_lands_where_halfspace_at_reads(self):
        b = Bottom.from_halfspace(_hs())
        b.sound_speed = 1610.0
        assert b.columns[0].halfspace.sound_speed == pytest.approx(1610.0)
        assert b.halfspace_at(range=0.0).sound_speed == pytest.approx(1610.0)
        assert 'sound_speed' not in vars(b)

    def test_a_multi_column_write_warns_and_reaches_every_column(self):
        b = Bottom.from_halfspaces([0.0, 5000.0],
                                   sound_speed=[1600.0, 1700.0],
                                   density=1.8, attenuation=0.4)
        with pytest.warns(UserWarning, match=r"sets all 2 range columns"):
            b.sound_speed = 1650.0
        assert [c.halfspace.sound_speed for c in b.columns] == [1650.0, 1650.0]
        assert b.halfspace_at(
            range=5000.0).sound_speed == pytest.approx(1650.0)

    def test_the_multi_column_warning_names_the_callers_file(self):
        """The write is delegated through a shared helper, so the warning
        walks out of the package to the assigning line rather than counting
        frames to it."""
        b = Bottom.from_halfspaces([0.0, 5000.0],
                                   sound_speed=[1600.0, 1700.0],
                                   density=1.8, attenuation=0.4)
        with recorded_warnings() as caught:
            b.sound_speed = 1650.0
        (w,) = [w for w in caught if 'sets all 2 range' in str(w.message)]
        assert w.filename == __file__

    def test_the_multi_column_warning_points_at_columns(self):
        b = Bottom.from_halfspaces([0.0, 5000.0],
                                   sound_speed=[1600.0, 1700.0],
                                   density=1.8, attenuation=0.4)
        with pytest.warns(UserWarning, match=r"\.columns\[i\]\.halfspace"):
            b.roughness = 0.3

    def test_a_single_column_write_is_silent(self):
        b = Bottom.from_halfspace(_hs())
        with recorded_warnings() as caught:
            b.roughness = 0.5
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert b.halfspace_at(range=0.0).roughness == pytest.approx(0.5)

    def test_a_type_field_write_rebuilds_every_half_space(self):
        """``acoustic_type`` and ``reflection_file`` couple to the other
        fields, so a delegated write goes through the ``BoundaryProperties``
        constructor on every node: a rigid type drops the half-space
        parameters, and a reflection file on a rigid node is the conflict
        the constructor refuses, which leaves the node as it was."""
        b = Bottom.from_halfspace(_hs())
        b.acoustic_type = 'rigid'
        assert repr(b.columns[0].halfspace) == 'BoundaryProperties(rigid)'
        with pytest.raises(ConfigurationError, match='ignores half-space'):
            b.reflection_file = 'bottom.brc'
        assert b.columns[0].halfspace.reflection_file is None

    def test_a_write_one_node_refuses_changes_no_node(self):
        """Every node is rebuilt before any is changed: a density write a
        rigid column refuses leaves the half-space column beside it as it
        was, not half-written."""
        b = Bottom.from_columns(
            [SeabedColumn(layers=[], halfspace=_hs()),
             SeabedColumn(layers=[], halfspace=BoundaryProperties(
                 acoustic_type='rigid'))],
            ranges=[0.0, 1000.0])
        with pytest.raises(ConfigurationError, match='Bottom.density = 2.5'):
            b.density = 2.5
        assert b.columns[0].halfspace.density == pytest.approx(1.9)
        assert repr(b.columns[1].halfspace) == 'BoundaryProperties(rigid)'

    def test_numeric_rules_mirror_the_constructor(self):
        b = Bottom.from_halfspace(_hs())
        with pytest.raises(ConfigurationError, match='must be positive'):
            b.density = -3.0
        with pytest.raises(ConfigurationError, match='must be positive'):
            b.sound_speed = 0.0
        with pytest.warns(ValidityWarning, match='exceeds'):
            b.attenuation = 500.0
        with pytest.raises(ConfigurationError, match='non-negative'):
            b.roughness = -1.0
        assert b.columns[0].halfspace.sound_speed == pytest.approx(1800.0)
        assert b.columns[0].halfspace.density == pytest.approx(1.9)

    def test_grain_size_phi_keeps_its_sign_and_its_unset_value(self):
        # phi = -log2(d/mm) is signed (gravel is negative), so the
        # non-negative rule the other fields take must not reach it, and
        # None is the field's own unset value.
        b = Bottom.from_halfspace(_hs())
        b.grain_size_phi = -1.5
        assert b.halfspace_at(range=0.0).grain_size_phi == pytest.approx(-1.5)
        b.grain_size_phi = None
        assert b.halfspace_at(range=0.0).grain_size_phi is None

    def test_a_layered_bottom_refuses_the_flat_write(self):
        b = Bottom.from_column(SeabedColumn(layers=_layers(), halfspace=_hs()))
        with pytest.raises(ConfigurationError, match='layer'):
            b.sound_speed = 1610.0
        assert b.columns[0].halfspace.sound_speed == pytest.approx(1800.0)
        assert 'sound_speed' not in vars(b)

    def test_a_rigid_bottom_rejects_halfspace_params_but_takes_roughness(self):
        b = Bottom.from_halfspace(BoundaryProperties(acoustic_type='rigid'))
        with pytest.raises(ConfigurationError, match='rigid'):
            b.sound_speed = 1700.0
        b.roughness = 0.5
        assert b.halfspace_at(range=0.0).roughness == pytest.approx(0.5)


class TestSeabedColumnDelegatedWritesReachTheHalfspace:
    """The same shadow-write hazard one level down: ``at`` / ``collapse`` /
    RAM's seabed samples read ``layers`` / ``halfspace``, never a flat
    instance attribute, so ``column.sound_speed = …`` delegates to the
    half-space under the same rules as the ``Bottom`` write."""

    def test_a_pure_halfspace_column_write_reaches_its_halfspace(self):
        col = SeabedColumn(layers=[], halfspace=_hs())
        col.sound_speed = 1610.0
        assert col.halfspace.sound_speed == pytest.approx(1610.0)
        assert col.at(depth=0.0).sound_speed == pytest.approx(1610.0)
        assert 'sound_speed' not in vars(col)

    def test_a_layered_column_refuses_the_flat_write(self):
        col = SeabedColumn(layers=_layers(), halfspace=_hs())
        with pytest.raises(ConfigurationError, match='layer'):
            col.sound_speed = 1610.0
        assert col.halfspace.sound_speed == pytest.approx(1800.0)
        assert 'sound_speed' not in vars(col)


@pytest.mark.parametrize('field', ['sound_speed', 'density', 'attenuation',
                                   'roughness', 'grain_size_phi'])
@pytest.mark.parametrize('value, what', [
    ('1600', 'a number, not text'), (True, 'a number, not a bool'),
    (np.complex128(1.0), 'a real number, not complex')])
def test_a_boundary_field_that_is_not_one_real_number_is_refused(field, value,
                                                                 what):
    """BoundaryProperties stores each number as the float it reads as, by
    the package's one rule for a scalar."""
    kw = dict(acoustic_type='half-space', sound_speed=1600.0, density=1.8)
    kw[field] = value
    with pytest.raises(ConfigurationError,
                       match=f'^BoundaryProperties {field} must be {what}'):
        BoundaryProperties(**kw)


class TestGrainSizeMustBeAFiniteNumberEverywhere:
    """ϕ is signed metadata, so it has no sign rule — but every carrier must
    agree that it is a finite NUMBER: a NaN/inf/str ϕ stored on one carrier and
    refused by another reads back as a measurement on the first."""

    @pytest.mark.parametrize('bad', [float('nan'), float('inf'), 'abc'])
    def test_the_constructor_refuses_it(self, bad):
        from uacpy.core.boundary import BoundaryProperties
        with pytest.raises(
                (ConfigurationError, ValueError),
                match='grain_size_phi must be (finite|a number, not text)'):
            BoundaryProperties(acoustic_type='half-space', sound_speed=1600.0,
                               grain_size_phi=bad)

    def test_a_delegated_write_refuses_it(self):
        # The SeabedColumn/Bottom/Surface writes rebuild the node through
        # the BoundaryProperties constructor, so they refuse what it refuses.
        from uacpy.core.surface import Surface
        node = BoundaryProperties(acoustic_type='half-space', sound_speed=1600.0)
        bottom = Bottom.from_halfspace(node)
        with pytest.raises(ConfigurationError, match='grain_size_phi'):
            bottom.grain_size_phi = float('nan')
        bottom.grain_size_phi = 2.5
        assert bottom.columns[0].halfspace.grain_size_phi == 2.5
        surface = Surface(nodes=[node])
        surface.grain_size_phi = None
        assert surface.nodes[0].grain_size_phi is None

    def test_a_surface_node_refuses_it_at_construction(self):
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.surface import Surface
        with pytest.raises(ConfigurationError, match='grain_size_phi'):
            Surface(nodes=[BoundaryProperties(
                acoustic_type='half-space', sound_speed=1600.0,
                grain_size_phi=float('inf'))])


class TestTheAttenuationCeilingAdvisesShearOnItsOwnScale:
    """The ceiling is one number for both attenuations; the advice is not.

    ``_require_attenuation_in_range`` guards ``attenuation`` and
    ``shear_attenuation`` against the same 54.5751 dB/wavelength ``CRCI``
    abort, and told both "Real seabeds are well under 2 dB/wavelength". JKPS
    Table 1.3 gives α_p from 0.1 (basalt) to 1.0 (silt) but α_s from 0.2 to
    2.5, and uacpy ships that 2.5 as its own ``sand`` preset — so on the shear
    field the sentence contradicted a value the package hands the user. The
    guard's threshold is unchanged; only which sentence is printed."""

    @staticmethod
    def _remediation(field):
        from uacpy.core._validate import require_attenuation_in_range
        with pytest.raises(ConfigurationError,
                           match='dB/wavelength exceeds') as exc:
            require_attenuation_in_range(1000.0, f"BoundaryProperties {field}")
        return exc.value.remediation

    def test_the_shipped_sand_preset_carries_the_shear_value_the_advice_denied(self):
        assert get_material('sand')['shear_attenuation'] == 2.5

    def test_the_shear_advice_does_not_claim_seabeds_are_under_two(self):
        assert 'well under 2 dB/wavelength' not in self._remediation(
            'shear_attenuation')

    def test_the_shear_advice_names_the_table_range_that_covers_sand(self):
        remediation = self._remediation('shear_attenuation')
        assert '0.2-2.5 dB/wavelength' in remediation
        assert 'sand' in remediation

    def test_the_compressional_advice_keeps_its_own_sentence(self):
        # Unchanged where it was already right: no compressional entry in
        # Table 1.3 reaches 2 dB/wavelength.
        assert 'well under 2 dB/wavelength' in self._remediation('attenuation')

    def test_both_fields_refuse_the_same_value_at_the_same_bound(self):
        # The remedy text branched; the threshold did not.
        from uacpy.core.deck_limits import MAX_ATTENUATION
        from uacpy.core._validate import require_attenuation_in_range
        for field in ('attenuation', 'shear_attenuation'):
            label = f"BoundaryProperties {field}"
            require_attenuation_in_range(
                MAX_ATTENUATION, label)
            with pytest.raises(ConfigurationError,
                               match='dB/wavelength exceeds'):
                require_attenuation_in_range(
                    float(np.nextafter(MAX_ATTENUATION,
                                       np.inf)),
                    label)

    def test_a_sand_halfspace_constructs_without_tripping_the_guard(self):
        # The end-to-end statement: the preset the advice contradicted is a
        # legal boundary.
        sand = get_material('sand')
        hs = BoundaryProperties(
            acoustic_type='half-space',
            **{k: v for k, v in sand.items()
               if k in ('sound_speed', 'density', 'attenuation',
                        'shear_speed', 'shear_attenuation')})
        assert hs.shear_attenuation == 2.5


class TestTheAcousticTypeGuardCatchesOnlyWhatFromStringRaises:
    """``_validate_acoustic_type`` wraps ``BoundaryType.from_string`` to turn a
    typo into a message naming the carrier. Its ``except`` listed
    ``ValueError``, ``KeyError`` and ``AttributeError`` alongside
    ``ConfigurationError``, none of which ``from_string`` can produce: it
    type-checks its argument before calling ``.lower()`` (so no
    AttributeError), and catches its own name-lookup ``KeyError`` internally.
    The three extra names could only ever have caught an unrelated failure
    inside the enum and mislabelled it a bad ``acoustic_type``."""

    _BAD = ['halfspace!', '', 'HALFSPACE ', 42, None, 3.7, [], {}, b'v', True]

    @pytest.mark.parametrize('value', _BAD, ids=[repr(v) for v in _BAD])
    def test_from_string_refuses_it_as_a_configuration_error(self, value):
        from uacpy.core.boundary import BoundaryType
        # The narrow clause is only correct while this is the sole type that
        # escapes, so the sweep is the pin, not the narrowing itself.
        with pytest.raises(ConfigurationError, match='invalid boundary type'):
            BoundaryType.from_string(value)

    @pytest.mark.parametrize('value', _BAD, ids=[repr(v) for v in _BAD])
    def test_the_wrapper_relabels_every_one_of_them(self, value):
        from uacpy.core.boundary import _validate_acoustic_type
        with pytest.raises(ConfigurationError,
                           match='is not recognized') as exc:
            _validate_acoustic_type(value, 'BoundaryProperties')
        # The wrapper's whole job: the carrier's name, and the original
        # verdict kept as the cause.
        assert 'BoundaryProperties' in str(exc.value)
        assert isinstance(exc.value.__cause__, ConfigurationError)

    def test_a_valid_type_passes_through_silently(self):
        from uacpy.core.boundary import _validate_acoustic_type
        for value in ('half-space', 'HALF-SPACE', 'vacuum', 'rigid', 'file'):
            assert _validate_acoustic_type(value, 'BoundaryProperties') is None


class TestEachBoundaryTypeSaysWhatItCarries:
    """Every writer, wrapper and reduction asks the type whether its numbers
    are geoacoustics and whether it takes parameters at all, so each member's
    answer is pinned: only a half-space carries geoacoustics, and only vacuum
    and rigid are parameter-free (a reflection table has a file)."""

    def test_only_a_half_space_is_geoacoustic(self):
        from uacpy.core.boundary import BoundaryType
        assert {t for t in BoundaryType if t.is_geoacoustic} == {
            BoundaryType.HALF_SPACE}

    def test_only_vacuum_and_rigid_are_parameter_free(self):
        from uacpy.core.boundary import BoundaryType
        assert {t for t in BoundaryType if t.is_parameter_free} == {
            BoundaryType.VACUUM, BoundaryType.RIGID}


def test_seabed_column_from_halfspace_takes_only_the_halfspace():
    """``from_halfspace`` builds a pure half-space column over a copy: it
    takes no layer-synthesis keywords (a layer above the half-space is built
    explicitly with ``SeabedColumn(layers=[...], halfspace=...)``)."""
    import inspect
    assert list(inspect.signature(
        SeabedColumn.from_halfspace).parameters) == ['halfspace']
    hs = BoundaryProperties(sound_speed=1650.0, density=1.7, attenuation=0.3)
    col = SeabedColumn.from_halfspace(hs)
    assert col.layers == [] and col.halfspace is not hs
    assert col.halfspace == hs


@pytest.mark.parametrize('hamilton_fit', ['abyssal-hill', 'abyssal-plain'])
def test_bottom_from_grain_size_reaches_every_hamilton_fit(hamilton_fit):
    """``Bottom.from_grain_size`` wraps ``BoundaryProperties.from_grain_size``
    and forwards ``hamilton_fit=``: a deep-ocean seabed built from the Bottom
    factory gets the abyssal fit it names, not the continental-terrace one."""
    phi = 6.0
    want = BoundaryProperties.from_grain_size(phi, hamilton_fit=hamilton_fit)
    shelf = BoundaryProperties.from_grain_size(phi)
    got = Bottom.from_grain_size(phi, hamilton_fit=hamilton_fit).halfspace_at(range=0.0)
    for name in ('sound_speed', 'density', 'attenuation'):
        assert getattr(got, name) == getattr(want, name), name
    assert (got.sound_speed, got.density) != (shelf.sound_speed, shelf.density)


def test_the_acoustic_properties_are_keyword_only():
    """Only ``thickness`` and ``acoustic_type`` are positional: the two
    carriers list density and sound speed in different orders, so a
    positional call could swap them."""
    with pytest.raises(TypeError, match='positional'):
        SedimentLayer(5.0, 1600.0, 1.8)
    with pytest.raises(TypeError, match='positional'):
        BoundaryProperties('half-space', 1.8, 1600.0)
    layer = SedimentLayer(5.0, sound_speed=1600.0, density=1.8)
    assert (layer.thickness, layer.sound_speed) == (5.0, 1600.0)
    half = BoundaryProperties('half-space', density=1.8, sound_speed=1600.0)
    assert half.acoustic_type == 'half-space'


# ── seabed axes, acoustic_type, half-space limits and the attenuation ceiling ──

def test_rd_bottom_ranges_must_be_strictly_increasing():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        Bottom.from_halfspaces(
            np.array([0.0, 5000.0, 3000.0]),
            sound_speed=np.array([1600.0, 1700.0, 1800.0]),
            density=np.array([1.5, 1.6, 1.7]),
            attenuation=np.array([0.3, 0.4, 0.5]),
            acoustic_type='half-space',
        )


def test_rd_bottom_shear_array_length_validated():
    # A mismatched explicit shear array must raise ConfigurationError at
    # construction (not a bare numpy ValueError later inside at()).
    with pytest.raises(ConfigurationError, match="shear_speed length"):
        Bottom.from_halfspaces(
            np.array([0.0, 1000.0, 2000.0]),
            sound_speed=np.array([1600.0, 1700.0, 1800.0]),
            density=np.array([1.5, 1.6, 1.7]),
            attenuation=np.array([0.3, 0.4, 0.5]),
            shear_speed=np.array([200.0, 300.0]),     # length 2 != 3
        )


def test_sediment_layer_rejects_negative_attenuation():
    with pytest.raises(ConfigurationError, match="attenuation must be .*non-negative"):
        SedimentLayer(thickness=5, sound_speed=1600, density=1.6, attenuation=-0.1)


def test_rd_layered_bottom_ranges_must_be_strictly_increasing():
    layer = SedimentLayer(thickness=5, sound_speed=1600, density=1.6, attenuation=0.4)
    hs = BoundaryProperties(acoustic_type='half-space',
                            sound_speed=1800, density=2.0, attenuation=0.1)
    lb = SeabedColumn(layers=[layer], halfspace=hs)
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        Bottom.from_columns([lb, lb, lb], ranges=np.array([0.0, 1000.0, 500.0]))


def test_acoustic_type_takes_each_value_in_any_case():
    assert BoundaryProperties(acoustic_type='HALF-SPACE').acoustic_type \
        == 'half-space'
    assert BoundaryProperties(acoustic_type='Rigid').acoustic_type == 'rigid'


@pytest.mark.parametrize('alias', ['halfspace', 'elastic', 'half_space',
                                   'HALF_SPACE', 'A', 'v', 'R', 'f', 'p'])
def test_acoustic_type_refuses_every_other_spelling(alias):
    with pytest.raises(ConfigurationError, match="not recognized"):
        BoundaryProperties(acoustic_type=alias)


def test_acoustic_type_typo_rejected():
    with pytest.raises(ConfigurationError, match="not recognized"):
        BoundaryProperties(acoustic_type='vaccum')


def test_rd_bottom_acoustic_type_validated():
    with pytest.raises(ConfigurationError, match="not recognized"):
        Bottom.from_halfspaces(
            np.array([0.0, 1000.0]),
            sound_speed=np.array([1600.0, 1700.0]),
            density=np.array([1.5, 1.6]),
            attenuation=np.array([0.3, 0.4]),
            acoustic_type='spam-eggs',
        )


def test_rd_bottom_halfspace_at_steps_to_the_nearest_column_at_the_midpoint():
    rd = Bottom.from_halfspaces(
        np.array([0.0, 5_000.0]),
        sound_speed=np.array([1600.0, 1800.0]),
        density=np.array([1.5, 1.9]),
        attenuation=np.array([0.3, 0.5]),
        acoustic_type='half-space',
    )
    below = rd.halfspace_at(range=2_500.0 - 1e-6)
    above = rd.halfspace_at(range=2_500.0 + 1e-6)
    assert (below.sound_speed, below.density) == (1600.0, 1.5)
    assert (above.sound_speed, above.density) == (1800.0, 1.9)


class TestHalfSpaceSoundSpeedMustBePositive:
    """``misc/ReadEnvironmentMod.f90:292`` aborts a ``'A'`` half-space whose
    compressional speed *or* density vanishes. uacpy mirrored only the density
    half, so ``sound_speed=0`` gave a Kraken ``ModelExecutionError`` (``TopBot:
    Sound speed or density vanishes in halfspace``) and Bellhop an all-NaN field
    at exit 0 — the same carrier, two different wrong outcomes."""

    def test_zero_sound_speed_on_a_half_space_is_refused(self):
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='sound_speed'):
            uacpy.core.BoundaryProperties(sound_speed=0.0, density=1.7)

    def test_a_real_half_space_is_untouched(self):
        bp = uacpy.core.BoundaryProperties(sound_speed=1600.0, density=1.7)
        assert bp.acoustic_type == 'half-space'

    @pytest.mark.parametrize('kind', ['vacuum', 'rigid'])
    def test_types_that_never_use_the_speed_are_untouched(self, kind):
        """vacuum/rigid carry placeholder speeds the deck never emits, so the
        guard must be keyed on the resolved acoustic_type, not on the field."""
        assert uacpy.core.BoundaryProperties(
            acoustic_type=kind).acoustic_type == kind


class TestAttenuationCeiling:
    """``misc/AttenMod.f90`` converts attenuation to an imaginary sound speed
    (:73 for ``AttenUnit 'W'``, which uacpy always writes, then :113) and aborts
    at :116 once that exceeds the real part. Substituting one into the other
    leaves a bound on alpha alone, independent of frequency and sound speed:
    ``8.6858896 * 2*pi``. The Acoustics-Toolbox solvers (Kraken, Scooter,
    SPARC, Bounce, Bellhop-Fortran) abort above it, so their deck writers
    refuse it; OASES (``oaseun31.f:1522-1523``) and RAM (``ramgeo1.5.f:199``)
    take any attenuation, so the carriers keep the value and warn."""

    @staticmethod
    def _env(**bottom):
        from uacpy.core.boundary import BoundaryProperties
        with recorded_warnings():
            hs = BoundaryProperties(sound_speed=1800.0, density=2.0,
                                    shear_speed=bottom.pop('shear_speed', 0.0),
                                    **bottom)
        return uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=hs)

    @staticmethod
    def _scooter_deck(env, path):
        from uacpy.io.oalib_writer import write_scooter_env_file
        write_scooter_env_file(
            path, env, uacpy.Source(depths=50.0, frequencies=100.0),
            uacpy.Receiver(depths=[50.0], ranges=[1000.0]),
            interp_ssp='linear', n_mesh=0, rmax=5000.0, c_low=1400.0,
            c_high=2000.0)

    def test_the_constant_is_the_one_the_fortran_implies(self):
        from uacpy.core.deck_limits import MAX_ATTENUATION
        assert MAX_ATTENUATION == pytest.approx(54.57505391,
                                                                 abs=1e-7)

    @pytest.mark.parametrize('alpha', [54.6, 60.0, 1e6])
    def test_above_the_ceiling_a_carrier_warns_and_an_at_deck_refuses(
            self, alpha, tmp_path):
        with pytest.warns(ValidityWarning, match='OASES and RAM take it'):
            uacpy.core.BoundaryProperties(sound_speed=1800.0, density=2.0,
                                          attenuation=alpha)
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='bottom half-space attenuation = .* exceeds'):
            self._scooter_deck(self._env(attenuation=alpha),
                               tmp_path / 's.env')

    def test_an_oases_deck_takes_an_attenuation_past_the_at_ceiling(
            self, tmp_path):
        from uacpy.io.oases_writer import write_oast_input
        out = tmp_path / 'o.dat'
        write_oast_input(out, self._env(attenuation=60.0),
                         uacpy.Source(depths=50.0, frequencies=100.0),
                         uacpy.Receiver(depths=[50.0], ranges=[1000.0]))
        assert '60' in out.read_text()

    def test_the_at_deck_takes_the_ceiling_itself(self, tmp_path):
        from uacpy.core.deck_limits import MAX_ATTENUATION
        self._scooter_deck(
            self._env(attenuation=MAX_ATTENUATION),
            tmp_path / 's.env')

    @pytest.mark.parametrize('alpha', [0.0, 0.5, 2.0, 54.0])
    def test_below_the_ceiling_is_accepted(self, alpha):
        """54.0 must still pass: the measured Kraken/Scooter transition sits
        between 54.0 and 54.6, so a rounder bound would reject legal input."""
        assert uacpy.core.BoundaryProperties(
            sound_speed=1800.0, density=2.0, attenuation=alpha) is not None

    @pytest.mark.parametrize('channel', ['attenuation', 'shear_attenuation'])
    @pytest.mark.parametrize('alpha, warns', [(10.0, False), (10.5, True),
                                              (50.0, True)])
    def test_a_value_past_every_seabed_warns_of_its_unit(self, channel,
                                                         alpha, warns):
        """JKPS Table 1.3 tops out at 1.0 dB/wavelength compressional and
        2.5 shear; past ten, a dB/km or dB/m value typed as dB/wavelength is
        the likelier reading. Accepted (under the solver ceiling), with a
        warning naming the unit and the converter; 10.0 is silent."""
        from uacpy.core.boundary import SedimentLayer
        for build in (
                lambda: uacpy.core.BoundaryProperties(
                    sound_speed=1800.0, density=2.0, shear_speed=400.0,
                    **{channel: alpha}),
                lambda: SedimentLayer(thickness=1.0, sound_speed=1600.0,
                                      density=1.7, shear_speed=300.0,
                                      **{channel: alpha})):
            with recorded_warnings() as record:
                build()
            said = [str(w.message) for w in record
                    if 'JKPS Table 1.3' in str(w.message)]
            assert bool(said) is warns, said
            if warns:
                assert 'convert_attenuation_units' in said[0]

    def test_every_material_preset_is_silent(self):
        from uacpy.core.materials import MATERIALS
        with recorded_warnings() as record:
            for name in MATERIALS:
                uacpy.core.BoundaryProperties.from_preset(name)
        assert not [w for w in record if 'JKPS Table 1.3' in str(w.message)]

    def test_the_shear_channel_is_bounded_too(self, tmp_path):
        from uacpy.core.boundary import SedimentLayer
        with pytest.warns(ValidityWarning, match='shear_attenuation'):
            SedimentLayer(thickness=1.0, sound_speed=1600.0, density=1.7,
                          attenuation=0.5, shear_attenuation=100.0)
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='half-space shear_attenuation = 100'):
            self._scooter_deck(self._env(shear_speed=400.0,
                                         shear_attenuation=100.0),
                               tmp_path / 's.env')

    def test_sediment_layers_are_bounded_too(self, tmp_path):
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        from uacpy.core.bottom import SeabedColumn
        with recorded_warnings():
            layer = SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                  density=1.7, attenuation=1e6)
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=SeabedColumn(
            layers=[layer], halfspace=BoundaryProperties(
                sound_speed=1800.0, density=2.0, attenuation=0.5)))
        with pytest.raises(uacpy.core.exceptions.ConfigurationError,
                           match='bottom layer 0 attenuation = 1e\\+06'):
            self._scooter_deck(env, tmp_path / 's.env')
