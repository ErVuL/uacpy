"""Tests for the geoacoustic material preset catalog
(:mod:`uacpy.core.materials`) and the ``from_preset`` factories on
:class:`BoundaryProperties` / :class:`SedimentLayer`."""

import pytest

import uacpy
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.environment import (
    BoundaryProperties, SedimentLayer, SeabedColumn, Bottom, Environment,
)
from uacpy.core.constants import DEFAULT_WATER_DENSITY
from uacpy.core.materials import MATERIALS, list_materials, get_material


class TestMaterialsCatalog:
    def test_canonical_values_pinned(self):
        # Spot-check a few entries against the canonical class-typical values.
        sand = get_material('sand')
        assert sand['sound_speed'] == 1650.0
        # Table 1.3's ratio 1.9 against the package's one water density.
        assert sand['density'] / DEFAULT_WATER_DENSITY == pytest.approx(1.9)
        assert sand['attenuation'] == 0.8
        assert sand['shear_speed'] == 110.0
        assert sand['porosity'] == 45.0

        clay = get_material('clay')
        assert clay['sound_speed'] == 1500.0
        assert clay['attenuation'] == 0.2

        basalt = get_material('basalt')
        assert basalt['sound_speed'] == 5250.0
        assert basalt['shear_speed'] == 2500.0

    # The full nine-row catalog (docs/guide/environment.md table plus the
    # porosity/roughness columns), keyed (c_p, ρ, α_p, c_s, α_s, porosity,
    # ϕ, roughness). Rows clay..basalt are JKPS *Computational Ocean
    # Acoustics* Table 1.3 (c_p = ratio × 1500 m/s; clay c_s "<100" and the
    # depth-dependent silt/sand/gravel c_s(z̄) take the catalog's single
    # value); granite is Ainslie (2010) Table 4.20 instead, Table 1.3 having
    # no granite row (see core/materials.py). ϕ is
    # Hamilton & Bachman (1982) per the module comment, except gravel's
    # −1.0, which is TR 9407 Table 2's "Sandy Gravel" row. Roughness is 0.0
    # by construction unless overridden.
    _FULL_TABLE = {
        'clay':      (1500.0, 1.5, 0.2, 80.0, 1.0, 70.0, 8.80, 0.0),
        'silt':      (1575.0, 1.7, 1.0, 80.0, 1.5, 55.0, 5.40, 0.0),
        'sand':      (1650.0, 1.9, 0.8, 110.0, 2.5, 45.0, 3.34, 0.0),
        'gravel':    (1800.0, 2.0, 0.6, 180.0, 1.5, 35.0, -1.0, 0.0),
        'moraine':   (1950.0, 2.1, 0.4, 600.0, 1.0, 25.0, None, 0.0),
        'chalk':     (2400.0, 2.2, 0.2, 1000.0, 0.5, None, None, 0.0),
        'limestone': (3000.0, 2.4, 0.1, 1500.0, 0.2, None, None, 0.0),
        'basalt':    (5250.0, 2.7, 0.1, 2500.0, 0.2, None, None, 0.0),
        'granite':   (5750.0, 2.65, 0.1, 3000.0, 0.2, None, None, 0.0),
    }

    @pytest.mark.parametrize('name', sorted(_FULL_TABLE))
    def test_full_catalog_row_pinned(self, name):
        cp, rho, ap, cs, a_s, poro, phi, rough = self._FULL_TABLE[name]
        m = get_material(name)
        assert m['sound_speed'] == cp
        # Table 1.3 rows tabulate rho_b/rho_w; they are stored against the
        # package's one water density. Granite (Ainslie) is absolute.
        want = rho if name == 'granite' else rho * DEFAULT_WATER_DENSITY
        assert m['density'] == pytest.approx(want, rel=1e-12)
        assert m['attenuation'] == ap
        assert m['shear_speed'] == cs
        assert m['shear_attenuation'] == a_s
        assert m['porosity'] == poro
        assert m['grain_size_phi'] == phi
        assert m['roughness'] == rough

    def test_catalog_holds_exactly_the_nine_documented_rows(self):
        assert set(MATERIALS) == set(self._FULL_TABLE)

    def test_get_material_is_case_insensitive(self):
        assert get_material('Sand')['sound_speed'] == get_material('sand')['sound_speed']
        assert get_material('  GRAVEL  ')['sound_speed'] == 1800.0

    def test_get_material_unknown_lists_options(self):
        with pytest.raises(ConfigurationError, match="Available"):
            get_material('not_a_real_material')

    def test_the_catalogue_cannot_be_changed_in_place(self):
        """A write into the shared catalogue raises instead of changing every
        later preset; an edited copy leaves it as it was."""
        with pytest.raises(TypeError, match='does not support item'):
            uacpy.MATERIALS['sand']['density'] = 3.0
        with pytest.raises(TypeError, match='does not support item'):
            uacpy.MATERIALS['mud'] = {'sound_speed': 1500.0}
        copy = get_material('sand')
        copy['density'] = 3.0
        assert MATERIALS['sand']['density'] == pytest.approx(
            1.9 * DEFAULT_WATER_DENSITY)
        assert BoundaryProperties.from_preset('sand').density == \
            pytest.approx(1.9 * DEFAULT_WATER_DENSITY)

    def test_materials_table_is_the_catalogue_row_by_row(self):
        pytest.importorskip('pandas')
        table = uacpy.materials_table()
        assert list(table.index) == list_materials()
        assert table.index.name == 'material'
        for name in list_materials():
            row = table.loc[name].to_dict()
            assert set(row) == set(MATERIALS[name])
            for key, value in MATERIALS[name].items():
                if value is None:
                    assert row[key] is None or row[key] != row[key]
                else:
                    assert row[key] == value
        table.loc['sand', 'density'] = 3.0
        assert MATERIALS['sand']['density'] != 3.0

    def test_materials_table_states_each_columns_unit(self):
        pytest.importorskip('pandas')
        units = uacpy.materials_table().attrs['units']
        assert set(units) == set(MATERIALS['sand'])
        assert (units['sound_speed'], units['density'], units['attenuation'],
                units['porosity']) == ('m/s', 'g/cm³', 'dB/λ', '%')

    def test_materials_table_without_pandas_names_the_xarray_extra(
            self, monkeypatch):
        """Without pandas the call refuses with a ConfigurationError whose
        remedy is the ``xarray`` extra (xarray requires pandas), so the
        install it names is one the package declares."""
        import sys
        monkeypatch.setitem(sys.modules, 'pandas', None)
        with pytest.raises(ConfigurationError,
                           match='pandas is not installed') as info:
            uacpy.materials_table()
        assert "pip install 'uacpy[xarray]'" in info.value.remediation

    def test_list_materials_sorted(self):
        names = list_materials()
        assert names == sorted(names)
        assert 'sand' in names and 'granite' in names

    def test_the_granite_row_is_ainslies_tabulated_granite(self):
        """The one row Jensen, Kuperman, Porter & Schmidt Table 1.3 does not
        carry. It is Ainslie, *Principles of Sonar Performance Modelling*
        (2010), Table 4.20 p. 183, whose granite is rho 2650 kg/m³, c_p 5750
        m/s, alpha_p 0.10 dB/λ, c_s 3000 m/s, alpha_s 0.20 dB/λ — all five, so
        the row is one source's and not a blend."""
        granite = get_material('granite')
        assert granite['density'] == 2.65          # 2650 kg/m³
        assert granite['sound_speed'] == 5750.0
        assert granite['attenuation'] == 0.10
        assert granite['shear_speed'] == 3000.0
        assert granite['shear_attenuation'] == 0.20
        # A different compilation from basalt's row, and it differs in density
        # and both wave speeds, not in c_p alone.
        basalt = get_material('basalt')
        assert granite['density'] != basalt['density']
        assert granite['shear_speed'] != basalt['shear_speed']

    def test_every_preset_grain_size_is_one_a_conversion_model_is_fitted_at(self):
        """``grain_size_phi`` is documented as the input to
        ``BoundaryProperties.from_grain_size``, so it has to be a ϕ some model
        in :mod:`uacpy.core.sediment` covers. Outside every model's range the
        conversion answers with an end row — the coarse end returns the
        0.92 ϕ coarse-sand row — which is not the material the preset names."""
        from uacpy.core.sediment import GRAIN_SIZE_MODEL_RANGES

        def fitted(phi):
            return any(lo <= phi <= hi
                       for lo, hi in GRAIN_SIZE_MODEL_RANGES.values())

        for name, m in MATERIALS.items():
            if m['grain_size_phi'] is not None:
                assert fitted(m['grain_size_phi']), name
        # Both sides of each edge of that union, so the rule above is pinned to
        # the models' own limits rather than to the values it happens to admit.
        assert fitted(-1.0) and not fitted(-1.0 - 1e-9)
        assert fitted(9.5) and not fitted(9.5 + 1e-9)

    def test_the_gravel_phi_is_converted_by_apl_uw_without_substitution(self):
        """Gravel is the only preset coarser than the Hamilton fits, so its ϕ
        is the one that has to reach a model unclamped: ``'apl-uw'`` is fitted
        to −1 ϕ and returns gravel's own speed there."""
        import warnings

        from uacpy.core.sediment import grain_size_to_geoacoustics
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = grain_size_to_geoacoustics(
                MATERIALS['gravel']['grain_size_phi'], model='apl-uw')
        assert out['sound_speed'] > 1900.0
        assert out['density'] > 2.4

    def test_every_preset_has_required_keys(self):
        required = {
            'sound_speed', 'density', 'attenuation',
            'shear_speed', 'shear_attenuation',
            'porosity', 'grain_size_phi', 'roughness',
        }
        for name, m in MATERIALS.items():
            assert set(m).issuperset(required), f"{name} missing keys"
            assert m['sound_speed'] > 0
            assert m['density'] > 0
            assert m['attenuation'] >= 0


class TestBoundaryPropertiesFromPreset:
    def test_sand_halfspace_keeps_its_shear_by_default(self):
        bp = BoundaryProperties.from_preset('sand')
        assert bp.acoustic_type == 'half-space'
        assert bp.sound_speed == 1650.0
        assert bp.density == pytest.approx(1.9 * DEFAULT_WATER_DENSITY)
        assert bp.attenuation == 0.8
        assert bp.shear_speed == 110.0
        assert bp.shear_attenuation == 2.5
        assert bp.grain_size_phi == 3.34

    @pytest.mark.parametrize('name', ['sand', 'limestone'])
    def test_every_preset_door_keeps_the_shear_unless_elastic_is_false(
            self, name):
        """JKPS §1.6: rock "must be modeled as elastic"; every preset door
        keeps the table's shear by default and ``elastic=False`` drops it."""
        m = get_material(name)
        doors = {
            'BoundaryProperties': lambda **kw: BoundaryProperties.from_preset(
                name, **kw),
            'SedimentLayer': lambda **kw: SedimentLayer.from_preset(
                name, thickness=5.0, **kw),
            'SeabedColumn': lambda **kw: SeabedColumn.from_presets(
                [(name, 5.0)], halfspace=name, **kw).halfspace,
            'Bottom': lambda **kw: Bottom.from_presets(
                [(name, 5.0)], halfspace=name, **kw).columns[0].layers[0],
            'Environment': lambda **kw: (
                Environment(bathymetry=100.0, bottom=name)
                if not kw else Environment(
                    bathymetry=100.0,
                    bottom=BoundaryProperties.from_preset(name, **kw))
            ).bottom.columns[0].halfspace,
        }
        for door, build in doors.items():
            elastic, fluid = build(), build(elastic=False)
            assert (elastic.shear_speed, elastic.shear_attenuation) == (
                m['shear_speed'], m['shear_attenuation']), door
            assert (fluid.shear_speed, fluid.shear_attenuation) == (
                0.0, 0.0), door

    def test_elastic_false_gives_the_fluid(self):
        bp = BoundaryProperties.from_preset('sand', elastic=False)
        assert bp.shear_speed == 0.0
        assert bp.shear_attenuation == 0.0

    def test_shear_override_wins_over_the_preset(self):
        bp = BoundaryProperties.from_preset('sand', shear_speed=300.0)
        assert bp.shear_speed == 300.0
        bp = BoundaryProperties.from_preset('sand', elastic=False,
                                            shear_speed=300.0)
        assert bp.shear_speed == 300.0

    def test_overrides_apply_last(self):
        bp = BoundaryProperties.from_preset('sand', sound_speed=1700.0, roughness=0.05)
        assert bp.sound_speed == 1700.0
        assert bp.roughness == 0.05
        assert bp.density == pytest.approx(1.9 * DEFAULT_WATER_DENSITY)


class TestSedimentLayerFromPreset:
    def test_thickness_required(self):
        layer = SedimentLayer.from_preset('silt', thickness=15.0)
        assert layer.thickness == 15.0
        assert layer.sound_speed == 1575.0
        assert layer.density == pytest.approx(1.7 * DEFAULT_WATER_DENSITY)

    def test_thickness_kwarg_only(self):
        with pytest.raises(
                TypeError,
                match="required keyword-only argument: 'thickness'"):
            SedimentLayer.from_preset('silt')

    def test_overrides(self):
        layer = SedimentLayer.from_preset(
            'sand', thickness=5.0, attenuation=0.5,
        )
        assert layer.attenuation == 0.5
        assert layer.sound_speed == 1650.0


class TestPublicReexports:
    def test_top_level(self):
        assert uacpy.materials.__name__ == 'uacpy.materials'
        assert uacpy.materials.get_material is uacpy.core.materials.get_material
        assert 'sand' in uacpy.materials.list_materials()


class TestLayeredBottomFromPresets:
    def test_from_presets_stacks_layers_in_order_with_catalog_values(self):
        bot = SeabedColumn.from_presets(
            layers=[('clay', 5.0), ('silt', 15.0), ('sand', 30.0)],
            halfspace='limestone',
        )
        assert isinstance(bot, SeabedColumn)
        assert len(bot.layers) == 3
        assert [layer.thickness for layer in bot.layers] == [5.0, 15.0, 30.0]
        assert bot.layers[0].sound_speed == 1500.0  # clay c_p
        assert bot.layers[2].sound_speed == 1650.0  # sand c_p
        assert bot.halfspace.sound_speed == 3000.0  # limestone c_p

    def test_layer_overrides(self):
        bot = SeabedColumn.from_presets(
            layers=[('silt', 10.0, {'attenuation': 1.5})],
            halfspace='sand',
        )
        assert bot.layers[0].attenuation == 1.5
        assert bot.layers[0].sound_speed == 1575.0  # silt baseline kept

    def test_halfspace_overrides(self):
        bot = SeabedColumn.from_presets(
            layers=[('sand', 5.0)],
            halfspace='limestone',
            halfspace_overrides={'attenuation': 0.05},
        )
        assert bot.halfspace.attenuation == 0.05
        assert bot.halfspace.sound_speed == 3000.0

    def test_bad_entry_shape_raises(self):
        with pytest.raises(ConfigurationError, match="(name, thickness)"):
            SeabedColumn.from_presets(
                layers=[('sand',)],
                halfspace='limestone',
            )


class TestHamiltonAttenuationFollowsThe1972GrainSizeRegressions:
    """``k_p`` is the Fig. 3 caption of Hamilton (1972), Geophysics 37, p. 636."""

    @pytest.mark.parametrize('phi, expected', [
        (0.92, 0.4556 + 0.0245 * 0.92),
        (4.24, 0.1978 + 0.1245 * 4.24),
        (5.40, 8.0399 - 2.5228 * 5.40 + 0.20098 * 5.40 ** 2),
        (8.80, 0.9431 - 0.2041 * 8.80 + 0.0117 * 8.80 ** 2),
    ])
    def test_each_branch_reproduces_the_printed_regression(self, phi, expected):
        from uacpy.core.sediment import hamilton_attenuation
        assert hamilton_attenuation(phi) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize('join', [2.6, 4.5, 6.0])
    def test_the_branches_meet_at_their_joins(self, join):
        from uacpy.core.sediment import hamilton_attenuation
        assert abs(hamilton_attenuation(join - 1e-9) - hamilton_attenuation(join + 1e-9)) < 0.005

    def test_grain_sizes_outside_the_recommended_limits_hold_the_end_values(self):
        from uacpy.core.sediment import hamilton_attenuation
        assert hamilton_attenuation(-1.0) == hamilton_attenuation(0.0)
        assert hamilton_attenuation(12.0) == hamilton_attenuation(9.5)

    def test_the_peak_sits_at_four_and_a_half_phi(self):
        import numpy as np
        from uacpy.core.sediment import hamilton_attenuation
        phi = np.linspace(0.0, 9.5, 951)
        k = np.array([hamilton_attenuation(p) for p in phi])
        assert phi[int(np.argmax(k))] == pytest.approx(4.5, abs=0.02)
        assert k.max() == pytest.approx(0.758, abs=0.002)

    def test_attenuation_in_dB_per_wavelength_is_k_p_times_c_over_1000(self):
        from uacpy.core.sediment import hamilton_attenuation, grain_size_to_geoacoustics
        props = grain_size_to_geoacoustics(5.4, model='hamilton')
        assert props['attenuation'] == pytest.approx(hamilton_attenuation(5.4) * props['sound_speed'] / 1000.0, rel=1e-9)


# ── get_material refuses a name outside the presets ───────────────────────────

@pytest.mark.parametrize('name, says', [('wood', "preset 'wood'"),
                                        (5, 'got int 5'),
                                        (None, 'got NoneType None')])
def test_get_material_refuses_a_name_that_is_not_a_preset_typed(name, says):
    # get_material(5) raised AttributeError ('int' has no 'strip').
    from uacpy.core.materials import get_material
    with pytest.raises(ConfigurationError, match=says):
        get_material(name)
