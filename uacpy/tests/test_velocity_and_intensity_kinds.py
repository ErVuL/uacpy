"""The particle-velocity and intensity kinds of a Field.

Each component of a particle velocity, an active intensity and a reactive
intensity is its own registered kind, with a linear unit and a dB view. That
dB view is a LEVEL re the registry's reference (1 nm/s, 1 pW/m²), not the
transmission loss a complex pressure Field's is, and the Field methods that
only mean something on pressure refuse these kinds rather than retag their
values as a pressure quantity.

The kinds a VectorField method returns (a length, an angle, an energy
density) keep a plot scale of their own, and the kinds with no level (``ρc·v``
in pascals, the specific and the characteristic impedance) have no dB form.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.results import Field, quantities
from uacpy.core.results.quantities import is_loss, label, level_dB, quantity
from uacpy.tests._synthetic_fields import _two_path_grid
from uacpy.tests.test_vector_field import BAND, _derived, _plane_wave

#: The labels every new kind carries, (linear unit label, dB label), spelled
#: out rather than rebuilt from the words the registry builds them from.
_LABELS = {
    'velocity_radial': ('Radial particle velocity (m/s)',
                        'Radial velocity level (dB re 1 nm/s)'),
    'velocity_vertical': ('Vertical (down) particle velocity (m/s)',
                          'Vertical (down) velocity level (dB re 1 nm/s)'),
    'velocity_x': ('x particle velocity (m/s)',
                   'x velocity level (dB re 1 nm/s)'),
    'velocity_y': ('y particle velocity (m/s)',
                   'y velocity level (dB re 1 nm/s)'),
    'velocity_z': ('z (down) particle velocity (m/s)',
                   'z (down) velocity level (dB re 1 nm/s)'),
    'intensity_radial': ('Radial intensity (W/m²)',
                         'Radial intensity level (dB re 1 pW/m²)'),
    'intensity_vertical': ('Vertical (down) intensity (W/m²)',
                           'Vertical (down) intensity level (dB re 1 pW/m²)'),
    'intensity_x': ('x intensity (W/m²)',
                    'x intensity level (dB re 1 pW/m²)'),
    'intensity_y': ('y intensity (W/m²)',
                    'y intensity level (dB re 1 pW/m²)'),
    'intensity_z': ('z (down) intensity (W/m²)',
                    'z (down) intensity level (dB re 1 pW/m²)'),
    'reactive_intensity_radial': (
        'Radial reactive intensity (W/m²)',
        'Radial reactive intensity level (dB re 1 pW/m²)'),
    'reactive_intensity_vertical': (
        'Vertical (down) reactive intensity (W/m²)',
        'Vertical (down) reactive intensity level (dB re 1 pW/m²)'),
    'reactive_intensity_x': ('x reactive intensity (W/m²)',
                             'x reactive intensity level (dB re 1 pW/m²)'),
    'reactive_intensity_y': ('y reactive intensity (W/m²)',
                             'y reactive intensity level (dB re 1 pW/m²)'),
    'reactive_intensity_z': (
        'z (down) reactive intensity (W/m²)',
        'z (down) reactive intensity level (dB re 1 pW/m²)'),
}
_COMPONENT_KINDS = tuple(_LABELS)

_FS = 2000.0
_BURST = np.sin(2 * np.pi * 200.0 * np.arange(0.0, 0.02, 1 / _FS))


def _velocity_grid(kind='velocity_radial'):
    """A ``(depth, range, frequency)`` H(f) tagged as a velocity component:
    the two-path pressure grid's numbers, which are all a guard reads."""
    return _two_path_grid().replace(kind=kind, unit='m/s')


def _map(data, kind):
    return Field(data=np.asarray(data),
                 coords={'depth': np.array([10.0, 20.0]),
                         'range': np.array([100.0, 200.0, 300.0])},
                 kind=kind)


#: The symbol of each vector family's components, the mathtext a label
#: names a component by, ``{}`` its axis.
_SYMBOLS = {'velocity': '$v_{}$', 'intensity': '$I_{}$',
            'reactive_intensity': '$J_{}$', 'rho_c_velocity': 'ρc·$v_{}$'}


def test_a_component_kind_names_its_family_component_and_symbol():
    # The components of a velocity and an intensity are the fifteen kinds
    # labelled above, radial, vertical, x, y and z of each family.
    assert {k for k, q in quantities.QUANTITIES.items()
            if q.component is not None and q.family in (
                'velocity', 'intensity', 'reactive_intensity')} == set(_LABELS)
    for family, symbol in _SYMBOLS.items():
        for component in ('radial', 'vertical', 'x', 'y', 'z'):
            q = quantity(f'{family}_{component}')
            assert (q.family, q.component, q.symbol) == (family, component,
                                                         symbol)
    for component in ('radial', 'vertical'):
        q = quantity(f'specific_impedance_{component}')
        assert (q.family, q.component, q.symbol) == (
            'specific_impedance', component, '$Z_{}$')
    # A vector's length is of its family, with no component.
    for family in _SYMBOLS:
        q = quantity(f'{family}_magnitude')
        assert (q.family, q.component) == (family, None)
    # Every other kind is its own family, named in a label by p or nothing.
    for kind in ('pressure', 'level', 'signal_excess', 'impulse_response',
                 'characteristic_impedance', 'probability_of_detection',
                 'declination', 'azimuth', 'bearing'):
        q = quantity(kind)
        assert (q.family, q.component) == (kind, None)
    assert quantity('pressure').symbol == 'p'
    assert quantity('level').symbol is None


def test_the_registry_says_how_each_kind_is_drawn():
    """Which dB views are losses, which linear views keep a colour class
    and a window of their own, and which kinds draw their magnitude on a
    log scale with no carrier in their phase: the registry's fields, read
    by the plotters and by ``is_loss``."""
    registry = quantities.QUANTITIES
    assert {k for k, q in registry.items() if q.loss} == {'pressure',
                                                          'reverberation'}
    assert all(is_loss(k) == q.loss for k, q in registry.items())
    unsigned = ('sequential', (0.0, None))
    assert {k: (q.scale, q.limits) for k, q in registry.items()
            if q.scale is not None} == {
        **dict.fromkeys(('velocity_magnitude', 'intensity_magnitude',
                         'reactive_intensity_magnitude',
                         'rho_c_velocity_magnitude', 'energy_density',
                         'potential_energy_density',
                         'kinetic_energy_density'), unsigned),
        'declination': ('diverging', (-90.0, 90.0)),
        'azimuth': ('cyclic', (-180.0, 180.0)),
        'bearing': ('cyclic', (0.0, 360.0)),
    }
    assert {k: q.limits for k, q in registry.items()
            if q.limits is not None and q.scale is None} == {
        'probability_of_detection': (0.0, 1.0)}
    impedances = {'specific_impedance_radial', 'specific_impedance_vertical'}
    assert {k for k, q in registry.items() if q.log_scale} == impedances
    assert {k for k, q in registry.items()
            if not q.carrier_phase} == impedances


@pytest.mark.parametrize('kind', _COMPONENT_KINDS)
def test_every_new_kind_has_a_linear_and_a_dB_label(kind):
    linear_label, dB_label = _LABELS[kind]
    velocity = quantity(kind).family == 'velocity'
    linear = 'm/s' if velocity else 'W/m²'
    q = quantity(kind)
    assert list(q.units) == [linear, 'dB']
    assert label(kind, linear) == linear_label
    assert label(kind, 'dB') == dB_label
    # The CF long_name is the label without its unit, opening in lower
    # case like every other long_name of the registry.
    def long_name(text):
        name = text.rsplit(' (', 1)[0]
        return name[:1].lower() + name[1:]

    assert q.long_names == {linear: long_name(linear_label),
                            'dB': long_name(dB_label)}
    assert quantity('pressure').long_names['Pa'] == 'acoustic pressure'
    # A level, not a loss: a 1-D cut reads upward and max() is the largest.
    assert not is_loss(kind)
    assert q.level == ((1e-9, 20.0) if velocity else (1e-12, 10.0))


def test_velocity_dB_is_a_level_re_one_nanometre_per_second():
    field = Field(data=np.array([1e-9 + 0j, 1e-6j, -1e-3 + 0j]),
                  coords={'range': np.array([100.0, 200.0, 300.0])},
                  kind='velocity_vertical')
    np.testing.assert_allclose(field.dB, [0.0, 60.0, 120.0], atol=1e-9)
    np.testing.assert_allclose(level_dB('velocity_x', [1e-9, 1e-8]),
                               [0.0, 20.0], atol=1e-9)
    assert level_dB('pressure', [1e-9]) is None


def test_intensity_dB_is_a_level_re_one_picowatt_per_square_metre():
    for kind in ('intensity_radial', 'reactive_intensity_z'):
        field = Field(data=np.array([1e-12, -1e-12, 1e-10]),
                      coords={'range': np.array([100.0, 200.0, 300.0])},
                      kind=kind)
        assert field.unit == 'W/m²'
        # The level of the magnitude: a negative flow is as loud.
        np.testing.assert_allclose(field.dB, [0.0, 0.0, 20.0], atol=1e-9)


def test_a_zero_cell_is_minus_infinity_on_a_level():
    for kind in ('velocity_radial', 'intensity_x'):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            levels = level_dB(kind, np.array([0.0, 1.0]))
        assert levels[0] == -np.inf and np.isfinite(levels[1])


def test_a_new_kind_built_without_unit_takes_its_first_unit():
    real = np.ones((2, 3))
    assert _map(real + 0j, 'velocity_radial').unit == 'm/s'
    # Real data does not read as dB the way a real pressure grid does.
    assert _map(real, 'velocity_x').unit == 'm/s'
    assert _map(real, 'intensity_vertical').unit == 'W/m²'
    assert _map(real, 'reactive_intensity_y').unit == 'W/m²'
    # The pressure rule is unchanged: real data is a level in dB.
    assert _map(real, 'pressure').unit == 'dB'


def test_to_dB_keeps_the_kind_and_max_picks_the_largest_level():
    data = np.array([[1e-9, 2e-9, 1e-8], [1e-6, 5e-7, 1e-9]]) * (1 + 1j)
    field = _map(data, 'velocity_vertical')
    level = field.to_dB()
    assert (level.kind, level.unit) == ('velocity_vertical', 'dB')
    assert not level.is_complex and level.phase_reference is None
    np.testing.assert_allclose(level.data, field.dB)
    # Its own dB view is the stored level.
    np.testing.assert_array_equal(level.dB, level.data)
    loudest = {'depth': 20.0, 'range': 100.0}
    assert level.max().pinned == loudest
    assert field.max().pinned == loudest
    np.testing.assert_array_equal(level.loudest_along('depth').data,
                                  level.data.max(axis=0))
    # A real intensity map converts too: it is no level until it is dB.
    flow = _map([[1e-12, -1e-10, 1e-11], [0.5e-12, 1e-12, 1e-12]],
                'intensity_radial')
    flow_dB = flow.to_dB()
    assert (flow_dB.kind, flow_dB.unit) == ('intensity_radial', 'dB')
    np.testing.assert_allclose(flow_dB.data, [[0.0, 20.0, 10.0],
                                              [10 * np.log10(0.5), 0.0, 0.0]],
                               atol=1e-9)
    assert flow_dB.max().pinned == {'depth': 10.0, 'range': 200.0}
    assert flow.max().pinned == {'depth': 10.0, 'range': 200.0}


def test_the_level_view_is_the_kinds_own_level():
    """``view('level')`` is the field's dB form, the level re the kind's
    registered reference: the numbers of ``.dB``, complex or real."""
    velocity = _map(np.full((2, 3), 1e-6 * (1 + 1j)), 'velocity_radial')
    np.testing.assert_allclose(velocity.view('level'),
                               20 * np.log10(np.sqrt(2.0) * 1e-6 / 1e-9),
                               atol=1e-9)
    np.testing.assert_array_equal(velocity.view('level'), velocity.dB)
    intensity = _map(np.full((2, 3), 1e-6 + 0j), 'intensity_radial')
    np.testing.assert_allclose(intensity.view('level'), 60.0, atol=1e-9)
    np.testing.assert_array_equal(intensity.view('level'), intensity.dB)
    # An active intensity is real, its sign the direction of the flow.
    flow = _map(np.full((2, 3), -1e-6), 'intensity_radial')
    np.testing.assert_allclose(flow.view('level'), 60.0, atol=1e-9)
    with pytest.raises(ValueError, match='read-only'):
        velocity.view('level')[0, 0] = 0.0


def test_pressure_dB_is_transmission_loss():
    data = np.array([[1e-3, 0.1, 1.0], [0.5, 1e-2, 2.0]]) * np.exp(0.3j)
    field = _map(data, 'pressure')
    tl = -20 * np.log10(np.abs(data))
    assert field.unit == 'Pa'
    np.testing.assert_allclose(field.dB, tl)
    np.testing.assert_allclose(field.tl, tl)
    np.testing.assert_allclose(field.view('level'), -tl)
    loss = field.to_dB()
    assert (loss.kind, loss.unit) == ('pressure', 'dB')
    np.testing.assert_allclose(loss.data, tl)
    # The least loss is the loudest cell.
    assert loss.max().pinned == {'depth': 20.0, 'range': 300.0}
    assert quantity('pressure').level is None
    assert label('pressure', 'dB') == 'TL (dB)'


@pytest.mark.parametrize('call', [
    lambda grid, trace: grid.broadband_loss(),
    lambda grid, trace: grid.sound_exposure_level(source_waveform=_BURST,
                                                  sample_rate=_FS),
    lambda grid, trace: trace.sound_exposure_level(),
    lambda grid, trace: grid.peak_sound_pressure_level(
        source_waveform=_BURST, sample_rate=_FS),
    lambda grid, trace: trace.peak_sound_pressure_level(),
    lambda grid, trace: grid.impulse_response(sample_rate=_FS),
    lambda grid, trace: trace.to_transfer_function(),
    lambda grid, trace: grid.to_time_trace(depth=10.0, range=150.0,
                                           sample_rate=_FS),
], ids=['broadband_loss', 'sound_exposure_level', 'sound_exposure_level-trace',
        'peak_sound_pressure_level', 'peak_sound_pressure_level-trace',
        'impulse_response', 'to_transfer_function', 'to_time_trace'])
def test_pressure_only_methods_refuse_a_velocity_field(call):
    grid = _velocity_grid()
    trace = grid.synthesize_time_series(source_waveform=_BURST,
                                        sample_rate=_FS, t_start=0.0)
    with pytest.raises(ConfigurationError) as excinfo:
        call(grid, trace)
    assert excinfo.value.code == 'field.not_pressure'
    assert excinfo.value.parameter == 'kind'
    assert "'velocity_radial'" in excinfo.value.message
    remedy = excinfo.value.remediation
    assert 'VectorField.synthesize_time_series' in remedy
    assert ' Field.synthesize_time_series' in remedy
    assert 'intensity(' not in remedy


def test_every_component_kind_meets_the_pressure_only_refusal():
    """Real data too: an active intensity has no phase, but what it lacks
    first is being a pressure. An intensity is not synthesised from, so its
    remediation names where its own form comes from instead: for an active
    intensity the time average of traces, for a reactive one, which exists
    only in the frequency domain, the spectrum's reactive intensity, the
    time average named as the active intensity it is."""
    grid = _two_path_grid()
    for kind in _COMPONENT_KINDS:
        velocity = quantity(kind).family == 'velocity'
        reactive = quantity(kind).family == 'reactive_intensity'
        component = grid.replace(
            kind=kind, unit='m/s' if velocity else 'W/m²',
            data=grid.data if velocity else grid.data.real)
        with pytest.raises(ConfigurationError) as excinfo:
            component.broadband_loss()
        assert excinfo.value.code == 'field.not_pressure'
        remedy = excinfo.value.remediation
        assert ('synthesize_time_series' in remedy) == velocity
        assert ("VectorField.intensity(average='time')" in remedy) == (
            not velocity and not reactive), kind
        assert ('VectorField.reactive_intensity()' in remedy) == reactive
        if reactive:
            assert 'only in the frequency domain' in remedy
            assert 'is the active intensity, not the reactive one' in remedy
        if not velocity:
            assert 'does not apply to an intensity' in remedy


def test_incoherent_superpose_and_at_source_level_refuse_velocity():
    """The refusals that already turn a velocity away, each of a call
    defined on a loss, a level map or an impulse response only."""
    # Two source depths, so an incoherent sum has planes to add.
    field = Field(data=np.ones((2, 2, 3)) * 1e-6j,
                  coords={'source_depth': np.array([5.0, 15.0]),
                          'depth': np.array([10.0, 20.0]),
                          'range': np.array([100.0, 200.0, 300.0])},
                  kind='velocity_vertical')
    calls = [
        (lambda f: f.superpose(coherent=False), 'does not add as intensities'),
        (lambda f: f.at_source_level(170.0), 'not a transmission loss'),
        (lambda f: f.track_exposure([0.0], closest_approach=[100.0]),
         'needs a single-event SEL map'),
    ]
    for each in (field, field.to_dB()):
        for call, refusal in calls:
            with pytest.raises(ConfigurationError, match=refusal):
                call(each)
    with pytest.raises(AttributeError, match="not 'pressure'"):
        field.tl
    # A velocity trace is no impulse response to play a signal through.
    trace = _velocity_grid().synthesize_time_series(
        source_waveform=_BURST, sample_rate=_FS, t_start=0.0)
    with pytest.raises(ConfigurationError, match='needs an impulse response'):
        trace.apply(source_waveform=_BURST, sample_rate=_FS)


def test_p_refuses_every_kind_but_pressure_and_names_data():
    """``.p`` is the complex pressure, so it refuses as ``.tl`` does: any
    kind but ``'pressure'`` raises ``AttributeError``, complex data or not,
    naming the kind and ``.data``, where the component's own values are."""
    grid = _two_path_grid()
    for kind in _COMPONENT_KINDS + ('reverberation',):
        component = grid.replace(kind=kind,
                                 unit=next(iter(quantity(kind).units)))
        with pytest.raises(AttributeError,
                           match=rf"kind is '{kind}'.*\.data"):
            component.p
        assert not hasattr(component, 'p')
    # A pressure field keeps its view; a real one still has no phase.
    assert grid.p.shape == grid.data.shape
    with pytest.raises(AttributeError, match='data is real'):
        grid.to_dB().p


def test_synthesize_time_series_keeps_a_velocity_kind_in_metres_per_second():
    grid = _velocity_grid('velocity_vertical')
    trace = grid.synthesize_time_series(source_waveform=_BURST,
                                        sample_rate=_FS, t_start=0.0)
    assert (trace.kind, trace.unit) == ('velocity_vertical', 'm/s')
    assert 'time' in trace.coords and not trace.is_complex
    # The same numbers as the pressure grid's trace: synthesis is linear.
    pressure = _two_path_grid().synthesize_time_series(
        source_waveform=_BURST, sample_rate=_FS, t_start=0.0)
    np.testing.assert_array_equal(trace.data, pressure.data)
    cell = grid.to_time_trace(depth=10.0, range=150.0, source_waveform=_BURST,
                              sample_rate=_FS, t_start=0.0)
    assert (cell.kind, cell.unit) == ('velocity_vertical', 'm/s')
    # A trace is a signal, not a level, and the refusal says of what.
    with pytest.raises(AttributeError,
                       match=r'trace holds samples of vertical \(down\) '
                             r'particle velocity, not a level'):
        trace.dB
    with pytest.raises(ConfigurationError,
                       match=r'trace holds samples of vertical \(down\) '
                             r'particle velocity, not a level'):
        trace.view('dB')
    with pytest.raises(AttributeError,
                       match='trace holds samples of pressure, not a level'):
        pressure.dB


def test_a_complex_velocity_field_plots_with_its_level_label():
    data = (np.array([[1e-9, 1e-8, 1e-7], [1e-6, 1e-7, 1e-8]])
            * np.exp(0.7j))
    field = _map(data, 'velocity_vertical')
    want = 'Vertical (down) velocity level (dB re 1 nm/s)'
    fig, ax = field.plot()
    try:
        bars = [im.colorbar for a in fig.axes for im in a.get_children()
                if getattr(im, 'colorbar', None) is not None]
        assert [bar.ax.get_ylabel() for bar in bars] == [want]
        np.testing.assert_allclose(
            np.asarray(ax.collections[0].get_array()).ravel(),
            np.ravel(field.dB))
    finally:
        plt.close(fig)
    fig, ax = field.at(depth=10.0).plot()
    try:
        assert ax.get_ylabel() == want
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.0, 20.0, 40.0],
                                   atol=1e-9)
        # A level reads upward, as a TL cut does not.
        assert not ax.yaxis_inverted()
    finally:
        plt.close(fig)


#: The kinds a VectorField method returns, spelled out:
#: ``(unit, linear label, dB label or None, level or None)``.
_DERIVED_LABELS = {
    'velocity_magnitude': ('m/s', 'Particle velocity magnitude (m/s)',
                           'Velocity level (dB re 1 nm/s)', (1e-9, 20.0)),
    'intensity_magnitude': ('W/m²', 'Intensity magnitude (W/m²)',
                            'Intensity level (dB re 1 pW/m²)',
                            (1e-12, 10.0)),
    'reactive_intensity_magnitude': (
        'W/m²', 'Reactive intensity magnitude (W/m²)',
        'Reactive intensity level (dB re 1 pW/m²)', (1e-12, 10.0)),
    'declination': ('deg', 'Declination (deg)', None, None),
    'azimuth': ('deg', 'Azimuth (deg)', None, None),
    'bearing': ('deg', 'Bearing (deg)', None, None),
    'energy_density': ('J/m³', 'Energy density (J/m³)',
                       'Energy density level (dB re 1 pJ/m³)',
                       (1e-12, 10.0)),
    'potential_energy_density': (
        'J/m³', 'Potential energy density (J/m³)',
        'Potential energy density level (dB re 1 pJ/m³)', (1e-12, 10.0)),
    'kinetic_energy_density': (
        'J/m³', 'Kinetic energy density (J/m³)',
        'Kinetic energy density level (dB re 1 pJ/m³)', (1e-12, 10.0)),
}


@pytest.mark.parametrize('kind', _DERIVED_LABELS)
def test_every_derived_kind_has_its_labels(kind):
    unit, linear_label, dB_label, level = _DERIVED_LABELS[kind]
    q = quantity(kind)
    assert list(q.units) == ([unit, 'dB'] if dB_label else [unit])
    assert label(kind, unit) == linear_label
    expected = {unit: linear_label}
    if dB_label:
        assert label(kind, 'dB') == dB_label
        expected['dB'] = dB_label

    def long_name(text):
        name = text.rsplit(' (', 1)[0]
        return name[:1].lower() + name[1:]

    assert q.long_names == {u: long_name(t) for u, t in expected.items()}
    assert q.level == level
    assert not is_loss(kind)


def test_an_energy_density_level_is_re_one_picojoule_per_cubic_metre():
    field = Field(data=np.array([1e-12, 1e-10, 0.0]),
                  coords={'range': np.array([1.0, 2.0, 3.0])},
                  kind='energy_density', pinned={'depth': 10.0})
    np.testing.assert_allclose(field.dB, [0.0, 20.0, -np.inf],
                               atol=1e-12)


def test_an_angle_has_no_dB_view():
    field = Field(data=np.array([10.0, -20.0, 30.0]),
                  coords={'range': np.array([1.0, 2.0, 3.0])},
                  kind='azimuth', pinned={'depth': 10.0})
    assert field.unit == 'deg'
    with pytest.raises(AttributeError,
                       match="kind 'azimuth' has no level in dB"):
        field.dB
    with pytest.raises(ConfigurationError) as excinfo:
        field.to_dB()
    assert excinfo.value.code == 'field.no_level'
    assert excinfo.value.parameter == 'kind'


def test_a_derived_kind_round_trips_through_its_exports():
    field = Field(data=np.array([1e-12, 1e-10, 3e-9]),
                  coords={'range': np.array([1.0, 2.0, 3.0])},
                  kind='energy_density', pinned={'depth': 10.0})
    back = Field.from_dict(field.to_dict())
    assert (back.kind, back.unit) == ('energy_density', 'J/m³')
    attrs = field.to_xarray().attrs
    assert attrs['long_name'] == 'energy density'
    assert attrs['units'] == 'J/m³'
    angle = field.replace(kind='declination', unit='deg')
    assert angle.to_xarray().attrs['units'] == 'deg'
    assert angle.to_xarray().attrs['long_name'] == 'declination'


def test_every_derived_kind_meets_the_pressure_only_refusal():
    grid = _two_path_grid()
    for kind, (unit, *_) in _DERIVED_LABELS.items():
        derived = grid.replace(kind=kind, unit=unit, data=np.abs(grid.data))
        with pytest.raises(ConfigurationError) as excinfo:
            derived.broadband_loss()
        assert excinfo.value.code == 'field.not_pressure'
        assert excinfo.value.parameter == 'kind'
        assert ('a quantity a VectorField method returns'
                in excinfo.value.remediation)
        trace = Field(data=np.cos(np.arange(64.0)),
                      coords={'time': np.arange(64) / 1000.0},
                      kind=kind, unit=unit,
                      pinned={'depth': 10.0, 'range': 150.0})
        with pytest.raises(ConfigurationError) as excinfo:
            trace.to_transfer_function()
        assert excinfo.value.code == 'field.not_pressure'
        assert excinfo.value.parameter == 'kind'


class TestPlotScale:
    """The linear view of a length, an angle or an energy density keeps a
    scale of its own."""

    COORDS = {'depth': np.array([10.0, 20.0, 30.0]),
              'range': np.array([100.0, 200.0])}
    ANGLES = [[-170, 10], [90, 179], [-5, 0]]
    LENGTHS = np.array([[1, 2], [3, 4], [5, 6]]) * 1e-12

    def _plot(self, kind, unit, **kw):
        import matplotlib.pyplot as plt
        data = self.ANGLES if unit == 'deg' else self.LENGTHS
        field = Field(data=np.array(data, float), coords=self.COORDS,
                      kind=kind, unit=unit)
        fig, ax = field.plot(**kw)
        mesh = ax.collections[0]
        out = (mesh.get_cmap().name, mesh.get_clim(),
               fig.axes[-1].get_ylabel())
        plt.close(fig)
        return out

    @pytest.mark.parametrize('kind, unit, cmap, clim', [
        ('azimuth', 'deg', 'twilight', (-180.0, 180.0)),
        ('bearing', 'deg', 'twilight', (0.0, 360.0)),
        ('declination', 'deg', 'RdBu_r', (-90.0, 90.0)),
        ('intensity_magnitude', 'W/m²', 'viridis', (0.0, 6e-12)),
        ('energy_density', 'J/m³', 'viridis', (0.0, 6e-12)),
    ])
    def test_a_length_angle_or_energy_takes_its_own_scale(self, kind, unit, cmap, clim):
        name, got, _ = self._plot(kind, unit)
        assert name == cmap
        assert got == pytest.approx(clim, rel=1e-12, abs=1e-30)

    def test_a_length_in_dB_is_its_level(self):
        _, got, label = self._plot('intensity_magnitude', 'W/m²', value='dB')
        assert label == 'Intensity level (dB re 1 pW/m²)'
        assert got == pytest.approx((0.0, 10 * np.log10(6)), abs=1e-9)


# ── ρc·v and the impedances ────────────────────────────────────────────────

def test_the_new_kinds_are_registered_with_their_units_and_labels():
    for component in ('radial', 'vertical', 'x', 'y', 'z'):
        q = quantities.quantity(f'rho_c_velocity_{component}')
        assert list(q.units) == ['Pa']
        assert quantities.label(q.name, 'Pa') == f'ρc·v_{component} (Pa)'
        assert q.level is None and not quantities.is_loss(q.name)
    for component in ('radial', 'vertical'):
        q = quantities.quantity(f'specific_impedance_{component}')
        assert list(q.units) == ['Pa·s/m']
        assert quantities.label(q.name, 'Pa·s/m') == (
            f'p/v_{component} (Pa·s/m)')
    q = quantities.quantity('characteristic_impedance')
    assert list(q.units) == ['Pa·s/m']
    assert q.long_names == {'Pa·s/m': 'characteristic impedance'}
    with pytest.raises(ConfigurationError, match='unknown Field kind'):
        quantities.quantity('specific_impedance_x')


def test_no_pressure_metric_reads_these_quantities_as_a_pressure():
    q = _derived(frequencies=BAND).in_pressure_units()
    z = _derived(frequencies=BAND).characteristic_impedance()
    for field in (q.radial, z, _derived().specific_impedance()['radial']):
        with pytest.raises(ConfigurationError) as excinfo:
            field.broadband_loss()
        assert excinfo.value.code == 'field.not_pressure'
        assert excinfo.value.parameter == 'kind'


def test_the_phase_of_an_impedance_has_no_carrier_to_alias():
    """p/v is a ratio in which the carrier cancels, so its phase view is not
    checked against the half wavelength of a grid on which the phase of its
    pressure and of its velocity are aliased."""
    vf = _plane_wave()
    for field in (vf.pressure, vf.radial):
        with pytest.warns(NumericsWarning, match='half wavelength'):
            field.check_sampling('phase')
    with warnings.catch_warnings():
        warnings.simplefilter('error', NumericsWarning)
        vf.specific_impedance()['radial'].check_sampling('phase')


def test_a_complex_part_of_a_kind_with_no_level_has_no_dB_form():
    z = _plane_wave().specific_impedance()
    scaled = _plane_wave().in_pressure_units()
    for part in (z['radial'], scaled.radial):
        with pytest.raises(ConfigurationError,
                           match=r'^Field\.to_dB') as excinfo:
            part.to_dB()
        assert excinfo.value.code == 'field.no_level'
        assert excinfo.value.parameter == 'kind'
        assert part.kind in str(excinfo.value)
        assert "plot(value='magnitude')" in excinfo.value.remediation


def test_an_impedance_complex_or_real_has_no_dB_form():
    part = _plane_wave().specific_impedance()['radial']
    for f in (part, part.replace(data=np.abs(part.data))):
        with pytest.raises(ConfigurationError) as excinfo:
            f.to_dB()
        assert excinfo.value.code == 'field.no_level'
        assert excinfo.value.parameter == 'kind'
        # The dB view and a dB plot refuse the same field, and read no
        # impedance as a transmission loss.
        with pytest.raises(AttributeError, match='has no level in dB'):
            f.dB
        with pytest.raises(ConfigurationError) as excinfo:
            f.plot(value='dB')
        assert excinfo.value.code == 'field.no_level'
        assert excinfo.value.parameter == 'kind'
        # The level view is that dB form, so it is refused with it.
        with pytest.raises(ConfigurationError) as excinfo:
            f.view('level')
        assert excinfo.value.code == 'field.no_level'
        assert excinfo.value.parameter == 'kind'
        assert str(excinfo.value).startswith('Field.view: ')
        with pytest.raises(ConfigurationError) as excinfo:
            f.plot(value='level')
        assert excinfo.value.code == 'field.no_level'
        assert excinfo.value.parameter == 'kind'
