"""The particle-velocity and intensity kinds of a Field.

Each component of a particle velocity, an active intensity and a reactive
intensity is its own registered kind, with a linear unit and a dB view. That
dB view is a LEVEL re the registry's reference (1 nm/s, 1 pW/m²), not the
transmission loss a complex pressure Field's is, and the Field methods that
only mean something on pressure refuse these kinds rather than retag their
values as a pressure quantity.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field
from uacpy.core.results.quantities import (COMPONENT_KINDS, INTENSITY_KINDS,
                                           REACTIVE_INTENSITY_KINDS,
                                           VELOCITY_KINDS, is_loss, label,
                                           level_dB, quantity)
from uacpy.tests._synthetic_fields import _two_path_grid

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


def test_the_kind_tuples_run_radial_vertical_x_y_z():
    assert VELOCITY_KINDS == ('velocity_radial', 'velocity_vertical',
                              'velocity_x', 'velocity_y', 'velocity_z')
    assert INTENSITY_KINDS == ('intensity_radial', 'intensity_vertical',
                               'intensity_x', 'intensity_y', 'intensity_z')
    assert REACTIVE_INTENSITY_KINDS == tuple(
        f'reactive_{kind}' for kind in INTENSITY_KINDS)
    assert COMPONENT_KINDS == (VELOCITY_KINDS + INTENSITY_KINDS
                               + REACTIVE_INTENSITY_KINDS)
    assert set(COMPONENT_KINDS) == set(_LABELS)


@pytest.mark.parametrize('kind', COMPONENT_KINDS)
def test_every_new_kind_has_a_linear_and_a_dB_label(kind):
    linear_label, dB_label = _LABELS[kind]
    linear = 'm/s' if kind in VELOCITY_KINDS else 'W/m²'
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
    assert q.level == ((1e-9, 20.0) if kind in VELOCITY_KINDS
                       else (1e-12, 10.0))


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


def test_a_zero_cell_is_the_no_energy_marker_on_a_level():
    from uacpy.core.acoustics import no_energy_mask
    for kind in ('velocity_radial', 'intensity_x'):
        levels = level_dB(kind, np.array([0.0, 1.0]))
        assert np.isfinite(levels).all()
        np.testing.assert_array_equal(no_energy_mask(levels), [True, False])
        assert levels[0] < 0.0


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


def test_the_level_view_is_the_modulus_in_dB_whatever_the_reference():
    field = _map(np.array([[1e-9, 1e-6, 1.0], [1.0, 1.0, 1.0]]) + 0j,
                 'velocity_radial')
    np.testing.assert_allclose(field.view('level'),
                               20 * np.log10(np.abs(field.data)), atol=1e-9)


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
    for kind in COMPONENT_KINDS:
        velocity = kind in VELOCITY_KINDS
        reactive = kind in REACTIVE_INTENSITY_KINDS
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
    for kind in COMPONENT_KINDS + ('reverberation',):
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
