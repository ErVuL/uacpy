"""The :class:`~uacpy.core.results.VectorField` result: one Field per
component of a particle velocity or an intensity, with the pressure beside a
velocity, passed through every extraction a Field takes, rotated to a
sensor's axes, synthesised to time series, saved, printed and drawn."""

import inspect
import warnings
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pytest

import uacpy
from uacpy.analytic import free_field
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.results import Field, ReflectionCoefficient, VectorField


def _pressure(source_depths=(20.0,)):
    """The analytic free field of a source at 100 and 200 Hz, on a 5 × 5
    stencil about (50 m, 1000 m)."""
    source = uacpy.Source(depths=list(source_depths),
                          frequencies=[100.0, 200.0])
    receiver = uacpy.Receiver(depths=np.linspace(30.0, 70.0, 5),
                              ranges=np.linspace(900.0, 1100.0, 5))
    return free_field(source, receiver)


def _vf(pressure=None):
    """A cylindrical-frame velocity built by hand: the free field and two
    scaled copies of it tagged as the radial and vertical components."""
    p = _pressure() if pressure is None else pressure
    radial = p.replace(data=p.data * 6.5e-4, kind='velocity_radial',
                       unit='m/s')
    vertical = p.replace(data=p.data * -1.5e-4j, kind='velocity_vertical',
                         unit='m/s')
    return VectorField({'pressure': p, 'radial': radial,
                        'vertical': vertical}, frame='cylindrical')


def _assert_same(a, b, where='value'):
    """``a`` and ``b`` are the same plain data: arrays by value, shape and
    dtype (NaN equal to NaN), containers entry by entry, every other value
    equal."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=where, strict=True)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for key in a:
            _assert_same(a[key], b[key], f'{where}[{key!r}]')
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f'{where}[{i}]')
    else:
        assert a == b, (where, a, b)


def _assert_same_parts(got, want):
    assert type(got) is VectorField
    assert got.frame == want.frame
    assert list(got.parts) == list(want.parts)
    for name in want.parts:
        assert type(got.parts[name]) is Field
        _assert_same(got.parts[name].to_dict(), want.parts[name].to_dict(),
                     name)


def test_parts_on_different_grids_are_refused():
    vf = _vf()
    narrower = vf.vertical.window(range=(950.0, 1050.0))
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'pressure': vf.pressure, 'radial': vf.radial,
                     'vertical': narrower}, frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


def test_an_unknown_part_name_is_refused():
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({**vf.parts, 'transverse': vf.radial},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.unknown_part'


def test_a_component_the_frame_needs_is_required():
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'pressure': vf.pressure, 'radial': vf.radial},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.missing_part'


@pytest.mark.parametrize('kinds', [
    ('intensity_radial', 'velocity_vertical'),     # two families
    ('velocity_x', 'velocity_vertical'),           # a sensor-frame kind
    ('pressure', 'velocity_vertical'),             # no component at all
], ids=['two families', 'another frame', 'a pressure'])
def test_kinds_that_do_not_match_the_frame_are_refused(kinds):
    p = _pressure()
    radial, vertical = (p.replace(data=p.data * 1e-3, kind=kind,
                                  unit=('Pa' if kind == 'pressure' else
                                        'W/m²' if 'intensity' in kind
                                        else 'm/s'))
                        for kind in kinds)
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'radial': radial, 'vertical': vertical},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


def test_parts_stored_two_ways_are_refused():
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'pressure': vf.pressure, 'radial': vf.radial,
                     'vertical': vf.vertical.replace(
                         data=vf.vertical.data.real)}, frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


def test_parts_given_without_their_names_are_refused():
    vf = _vf()
    for parts in ([vf.pressure, vf.radial, vf.vertical], None):
        with pytest.raises(ConfigurationError) as excinfo:
            VectorField(parts, frame='cylindrical')
        assert excinfo.value.code == 'vector.unnamed_parts'
        assert excinfo.value.parameter == 'parts'


def test_a_part_that_is_not_a_field_is_refused():
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'radial': vf.radial, 'vertical': vf.vertical.data},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


@pytest.mark.parametrize('change', [
    dict(model='Bellhop'), dict(run_mode='coherent_tl'),
    dict(removed_delay={'delay': 0.01, 'sound_speed': None}),
], ids=['model', 'run mode', 'derivation record'])
def test_parts_of_two_results_are_refused(change):
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'pressure': vf.pressure, 'radial': vf.radial,
                     'vertical': vf.vertical.replace(**change)},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


def test_a_pressure_beside_an_intensity_is_refused():
    """An intensity is the product of the pressure and the velocity, so it
    holds no pressure of its own: one beside it would be taken for the
    pressure of a velocity."""
    vf = _vf()
    iv = vf.intensity()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'pressure': vf.pressure, **iv.parts},
                    frame='cylindrical')
    assert excinfo.value.code == 'vector.mismatched_parts'


def test_the_properties_name_what_the_vector_holds():
    vf = _vf()
    assert vf.frame == 'cylindrical' and vf.quantity == 'velocity'
    assert vf.pressure is vf.parts['pressure']
    assert vf.radial is vf.parts['radial']
    assert vf.vertical is vf.parts['vertical']
    assert vf.axes == ['depth', 'range', 'frequency']
    np.testing.assert_array_equal(vf.coords['range'], vf.radial.ranges)
    assert vf.average is None
    assert vf.model == 'analytic'
    np.testing.assert_array_equal(vf.frequencies, [100.0, 200.0])
    with pytest.raises(TypeError, match='does not support item assignment'):
        vf.parts['radial'] = vf.vertical


def test_a_component_the_frame_lacks_is_an_attribute_error():
    vf = _vf()
    with pytest.raises(AttributeError, match="cylindrical"):
        vf.x
    velocity = VectorField({'radial': vf.radial, 'vertical': vf.vertical},
                           frame='cylindrical')
    assert velocity.pressure is None


_CALLS = {
    'at': lambda: dict(frequency=200.0),
    'isel': lambda: dict(range=2),
    'window': lambda: dict(range=(950.0, 1050.0)),
    'eval': lambda: dict(depth=45.0, method='nearest'),
    'reindex': lambda: dict(range=np.linspace(850.0, 1150.0, 7)),
    'shift': lambda: dict(depth=5.0),
    'remove_delay': lambda: dict(sound_speed=1500.0),
    'mask_below_seafloor': lambda: dict(
        bathymetry=np.array([[0.0, 55.0], [2000.0, 55.0]])),
}


@pytest.mark.parametrize('call', ['at', 'isel', 'window', 'eval', 'reindex',
                                  'shift', 'remove_delay',
                                  'mask_below_seafloor'])
def test_each_extraction_equals_the_same_call_on_every_part(call):
    vf = _vf()
    got = getattr(vf, call)(**_CALLS[call]())
    want = {name: getattr(part, call)(**_CALLS[call]())
            for name, part in vf.parts.items()}
    _assert_same_parts(got, VectorField(want, frame='cylindrical'))


@pytest.mark.parametrize('call, kwargs', [
    ('remove_delay', dict(delay=0.01)),       # real traces: no phase
    ('at', dict(bearing=1.0)),                # no such axis
    ('isel', dict(range=1.5)),                # not an integer
    ('superpose', dict()),                    # no source_depth axis
], ids=['remove_delay', 'at', 'isel', 'superpose'])
def test_a_refusal_from_the_parts_names_the_vector_call(call, kwargs):
    vf = _vf().isel(frequency=0)
    real = VectorField({name: part.replace(data=part.data.real)
                        for name, part in vf.parts.items()},
                       frame='cylindrical')
    with pytest.raises(ConfigurationError,
                       match=rf'^VectorField\.{call}\b'):
        getattr(real, call)(**kwargs)


def test_the_metadata_of_the_vector_follows_each_extraction():
    vf = _vf()
    vf.metadata['global_attrs'] = {'title': 'T'}
    assert vf.at(frequency=100.0).metadata['global_attrs'] == {'title': 'T'}
    assert vf.to_sensor_axes(30.0).metadata['global_attrs'] == {
        'title': 'T'}


def test_coherent_superpose_passes_through_and_incoherent_is_refused():
    vf = _vf(_pressure(source_depths=(20.0, 30.0)))
    weights = [1.0, -0.5]
    got = vf.superpose(weights)
    _assert_same_parts(got, VectorField(
        {name: part.superpose(weights) for name, part in vf.parts.items()},
        frame='cylindrical'))
    assert 'source_depth' not in got.axes
    with pytest.raises(ConfigurationError) as excinfo:
        vf.superpose(weights, coherent=False)
    assert excinfo.value.code == 'vector.incoherent_superpose'


def test_to_sensor_axes_rotates_the_horizontal_component():
    vf = _vf()
    beta = np.deg2rad(30.0)
    xyz = vf.to_sensor_axes(30.0)
    assert xyz.frame == 'sensor' and xyz.quantity == 'velocity'
    assert list(xyz.parts) == ['pressure', 'x', 'y', 'z']
    np.testing.assert_allclose(xyz.x.data, vf.radial.data * np.cos(beta))
    np.testing.assert_allclose(xyz.y.data, vf.radial.data * np.sin(beta))
    np.testing.assert_array_equal(xyz.z.data, vf.vertical.data)
    assert [xyz.x.kind, xyz.y.kind, xyz.z.kind] == [
        'velocity_x', 'velocity_y', 'velocity_z']
    assert all(part.unit == 'm/s' for part in (xyz.x, xyz.y, xyz.z))
    _assert_same(xyz.pressure.to_dict(), vf.pressure.to_dict())
    with pytest.raises(AttributeError, match="sensor"):
        xyz.radial


def test_a_trace_rotates_as_a_spectrum_does():
    """Real time-domain storage rotates by the same factors."""
    vf = _vf().isel(frequency=0)
    real = VectorField({name: part.replace(data=part.data.real)
                        for name, part in vf.parts.items()},
                       frame='cylindrical')
    xyz = real.to_sensor_axes(-120.0)
    np.testing.assert_allclose(
        xyz.y.data, real.radial.data * np.sin(np.deg2rad(-120.0)))


def test_a_sensor_frame_vector_refuses_a_rotation():
    xyz = _vf().to_sensor_axes(30.0)
    with pytest.raises(ConfigurationError) as excinfo:
        xyz.to_sensor_axes(30.0)
    assert excinfo.value.code == 'vector.already_sensor_frame'


@pytest.mark.parametrize('bearing', [np.nan, np.inf])
def test_a_bearing_that_is_not_finite_is_refused(bearing):
    with pytest.raises(ConfigurationError) as excinfo:
        _vf().to_sensor_axes(bearing)
    assert excinfo.value.code == 'value.not_finite'
    assert excinfo.value.parameter == 'bearing_deg'


def test_components_held_as_levels_are_not_rotated():
    levels = VectorField({name: part.to_dB()
                          for name, part in _vf().parts.items()},
                         frame='cylindrical')
    with pytest.raises(ConfigurationError) as excinfo:
        levels.to_sensor_axes(30.0)
    assert excinfo.value.code == 'vector.level_not_rotated'


def test_dict_npz_netcdf_and_xarray_round_trips_keep_every_part(tmp_path):
    vf = _vf()
    _assert_same_parts(VectorField.from_dict(vf.to_dict()), vf)
    np.savez(tmp_path / 'plain.npz', **vf.to_dict())
    with np.load(tmp_path / 'plain.npz', allow_pickle=True) as saved:
        _assert_same_parts(VectorField.from_dict(dict(saved)), vf)
    _assert_same_parts(uacpy.load(vf.save(tmp_path / 'vf.npz')), vf)

    pytest.importorskip('xarray')
    ds = vf.to_xarray()
    assert list(ds.data_vars) == ['pressure', 'radial', 'vertical']
    assert ds['radial'].attrs['kind'] == 'velocity_radial'
    assert ds['radial'].attrs['units'] == 'm/s'
    assert ds['pressure'].attrs['units'] == 'Pa'
    assert ds.attrs['frame'] == 'cylindrical'
    _assert_same_parts(VectorField.from_xarray(ds), vf)

    pytest.importorskip('h5netcdf')
    _assert_same_parts(uacpy.load(vf.save(tmp_path / 'vf.nc')), vf)


def _burst_traces():
    """The velocity traces of a 20 ms burst of 100 Hz received over
    80-120 Hz (Δf = 5 Hz, a 0.2 s record) on :func:`_vf`'s grid."""
    band = uacpy.Source(depths=[20.0],
                        frequencies=list(np.arange(80.0, 122.5, 5.0)))
    vf = _vf(free_field(band, uacpy.Receiver(
        depths=np.linspace(30.0, 70.0, 5),
        ranges=np.linspace(900.0, 1100.0, 5))))
    burst = np.sin(2 * np.pi * 100.0 * np.arange(0.0, 0.02, 1 / 2000.0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return vf.synthesize_time_series(source_waveform=burst,
                                         sample_rate=2000.0)


def _averaged(average):
    """An intensity averaged over ``average``: the band of :func:`_vf`, or
    the record of :func:`_burst_traces`."""
    if average == 'band':
        return _vf().intensity(average='band')
    return _burst_traces().intensity(average='time')


@pytest.mark.parametrize('average', ['band', 'time'])
def test_the_average_is_a_constructor_keyword(average):
    """An averaged intensity built of its parts states its average as
    intensity() does, in any case, the parts' own record kept."""
    iv = _averaged(average)
    built = VectorField(dict(iv.parts), frame=iv.frame,
                        average=average.upper())
    assert built.average == average
    assert repr(built) == repr(iv)
    assert VectorField(dict(iv.parts), frame=iv.frame).average is None


_UNHELD_AVERAGES = {
    'a velocity': (lambda: _vf().at(frequency=100.0), 'band'),
    'a band still on its axis': (lambda: _vf().intensity(), 'band'),
    'a record still on its axis': (lambda: _burst_traces().intensity(),
                                   'time'),
    'a time average of a spectrum': (lambda: _vf().intensity(), 'time'),
    'a band average of traces': (lambda: _burst_traces().intensity(),
                                 'band'),
    'a band average of a snapshot': (
        lambda: _burst_traces().intensity().isel(time=3), 'band'),
    'a time average of a snapshot': (
        lambda: _burst_traces().intensity().isel(time=3), 'time'),
}


@pytest.mark.parametrize('make, average', list(_UNHELD_AVERAGES.values()),
                         ids=list(_UNHELD_AVERAGES))
def test_an_average_the_parts_do_not_carry_is_refused(make, average):
    vf = make()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(dict(vf.parts), frame=vf.frame, average=average)
    assert excinfo.value.code == 'intensity.average_mismatch'
    assert excinfo.value.parameter == 'average'


_UNAVERAGED = {
    'one frequency as a band average': (
        lambda: _vf().at(frequency=100.0).intensity(), 'band',
        'intensity.not_a_band_average'),
    'a time average as a band average': (
        lambda: _averaged('time'), 'band', 'intensity.not_a_band_average'),
    'one frequency as a time average': (
        lambda: _vf().at(frequency=100.0).intensity(), 'time',
        'intensity.not_a_time_average'),
    'a band average as a time average': (
        lambda: _averaged('band'), 'time', 'intensity.not_a_time_average'),
}


@pytest.mark.parametrize('make, average, code', list(_UNAVERAGED.values()),
                         ids=list(_UNAVERAGED))
def test_an_average_the_parts_were_not_made_by_is_refused(make, average,
                                                          code):
    """A band average carries the band it spans, pinned at its centre; a
    time average pins no frequency, where one frequency's values or a band's
    mean are pinned at it. Parts that were neither are values per sample."""
    iv = make()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(dict(iv.parts), frame=iv.frame, average=average)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == 'average'


@pytest.mark.parametrize('frequencies', [None, [100.0]],
                         ids=['no band', 'one frequency'])
def test_traces_with_no_band_take_their_time_average(frequencies):
    """A record built by hand or read from elsewhere carries no band, or
    one frequency in its identity: its time average is the mean of its
    traces all the same, and the vector it returns is accepted."""
    t = np.arange(0.0, 0.1, 1e-4)
    rng = np.random.default_rng(0)

    def part(kind, unit):
        return Field(data=rng.standard_normal((2, 2, t.size)),
                     coords={'depth': np.array([10.0, 20.0]),
                             'range': np.array([100.0, 200.0]), 'time': t},
                     kind=kind, unit=unit, frequencies=frequencies)

    vf = VectorField({'pressure': part('pressure', 'Pa'),
                      'radial': part('velocity_radial', 'm/s'),
                      'vertical': part('velocity_vertical', 'm/s')},
                     frame='cylindrical')
    iv = vf.intensity(average='time')
    assert iv.average == 'time' and 'time' not in iv.axes
    np.testing.assert_allclose(
        iv.radial.data, np.mean(vf.pressure.data * vf.radial.data, axis=-1))


def test_an_unknown_average_is_refused_by_the_constructor():
    iv = _averaged('band')
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(dict(iv.parts), frame=iv.frame, average='weekly')
    assert excinfo.value.code == 'choice.unknown'
    assert excinfo.value.parameter == 'average'


@pytest.mark.parametrize('average', ['band', 'time'])
def test_every_round_trip_keeps_what_an_intensity_was_averaged_over(
        average, tmp_path):
    iv = _averaged(average)
    assert iv.average == average
    assert iv.to_dict()['average'] == average
    copies = [VectorField.from_dict(iv.to_dict())]
    np.savez(tmp_path / 'plain.npz', **iv.to_dict())
    with np.load(tmp_path / 'plain.npz', allow_pickle=True) as saved:
        copies.append(VectorField.from_dict(dict(saved)))
    copies.append(uacpy.load(iv.save(tmp_path / 'iv.npz')))
    pytest.importorskip('xarray')
    ds = iv.to_xarray()
    assert ds.attrs['average'] == average
    copies.append(VectorField.from_xarray(ds))
    pytest.importorskip('h5netcdf')
    copies.append(uacpy.load(iv.save(tmp_path / 'iv.nc')))
    for back in copies:
        _assert_same_parts(back, iv)
        assert back.average == average
        assert repr(back) == repr(iv)


def test_a_vector_per_sample_saves_no_average(tmp_path):
    vf = _vf()
    assert vf.to_dict()['average'] is None
    assert VectorField.from_dict(vf.to_dict()).average is None
    pytest.importorskip('xarray')
    assert 'average' not in vf.to_xarray().attrs
    assert VectorField.from_xarray(vf.to_xarray()).average is None


@pytest.mark.parametrize('saved', ['weekly', 3])
def test_a_saved_average_that_names_no_average_is_refused(saved):
    d = _averaged('band').to_dict()
    d['average'] = saved
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_dict(d)
    assert excinfo.value.code == 'choice.unknown'
    assert excinfo.value.parameter == 'average'


def test_a_parts_components_travel_through_a_netcdf_file(tmp_path):
    pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    bounce = ReflectionCoefficient(
        angles_deg=[10.0, 20.0], magnitude=[0.9, 0.8], phase=[0.1, 0.2],
        frequencies=100.0, model='Bounce')
    p = _pressure()
    vf = _vf(p.replace(components={'bounce': bounce}))
    assert list(vf.pressure.components) == ['bounce']
    back = uacpy.load(vf.save(tmp_path / 'vf.nc'))
    assert type(back.pressure.components['bounce']) is ReflectionCoefficient
    _assert_same(back.pressure.components['bounce'].to_dict(),
                 bounce.to_dict())
    assert not back.radial.components


def test_an_object_that_is_no_vector_dataset_is_refused():
    pytest.importorskip('xarray')
    vf = _vf()
    no_frame = vf.to_xarray()
    del no_frame.attrs['frame']
    for obj in (vf.pressure.to_xarray(), no_frame):
        with pytest.raises(ConfigurationError) as excinfo:
            VectorField.from_xarray(obj)
        assert excinfo.value.code == 'vector.not_a_vector'


class _FieldOfAnotherPackage(Field):
    """A user's own Field subclass: no file names this module."""


def test_a_part_of_a_class_no_file_names_is_refused_at_save(tmp_path):
    vf = _vf()
    foreign = _FieldOfAnotherPackage.from_dict(vf.radial.to_dict())
    held = VectorField({**vf.parts, 'radial': foreign}, frame='cylindrical')
    with pytest.raises(ConfigurationError,
                       match='is not a result class of uacpy'):
        held.save(tmp_path / 'vf.npz')
    assert not (tmp_path / 'vf.npz').exists()


def test_repr_is_one_line_naming_frame_quantity_and_axes():
    text = repr(_vf().at(frequency=200.0))
    assert '\n' not in text and text.startswith('VectorField(')
    assert 'pressure Pa + velocity radial/vertical m/s' in text
    assert '5 depths 30–70 m × 5 ranges 900–1100 m' in text
    assert 'velocity x/y/z m/s' in repr(_vf().to_sensor_axes(30.0))


def _each_part(vf, **change):
    return VectorField({name: part.replace(**change)
                        for name, part in vf.parts.items()}, frame=vf.frame)


_DERIVED = {
    'removed delay': lambda: _vf().remove_delay(sound_speed=1500.0),
    'pinned': lambda: _vf().at(frequency=100.0),
    'band': lambda: _each_part(_vf().at(frequency=100.0), band=(90.0, 110.0)),
    'weighting': lambda: _each_part(_vf().at(frequency=100.0),
                                    weighting='A'),
    'reduced time': lambda: _each_part(_vf(), reduction_speed=1480.0),
    'sources summed': lambda: _vf(_pressure((20.0, 30.0))).superpose(
        [1.0, -0.5]),
    'read back from a .shd': lambda: _each_part(
        _vf(), backend='shd file', phase_reference=None),
}


@pytest.mark.parametrize('derived', sorted(_DERIVED))
def test_the_repr_states_what_the_parts_were_made_by_as_a_field_does(
        derived):
    """After what the values are, the vector's repr reads as each part's:
    the band, the weighting, the axes, the reduced time, the removed delay
    and the pinned coordinates, in a Field's words."""
    vf = _DERIVED[derived]()
    head = 'VectorField(analytic, pressure Pa + velocity radial/vertical m/s'
    part_head = 'Field(analytic, velocity_radial m/s'
    assert repr(vf).startswith(head)
    assert repr(vf.radial).startswith(part_head)
    assert repr(vf)[len(head):] == repr(vf.radial)[len(part_head):]


@pytest.mark.parametrize('call, kwargs', [
    ('at', {'range': 5000.0}),
    ('eval', {'range': 5000.0}),
    ('eval', {'range': 5000.0, 'method': 'nearest'}),
])
def test_a_pass_through_warns_once_in_the_vectors_name(call, kwargs):
    """Each part's diagnostic is said once, as the vector's call: the
    parts share their axes, so what one finds the others repeat. No
    warnings window is opened to gather them."""
    from uacpy.tests.conftest import recorded_warnings
    vf = _vf()
    alone = list(_said(lambda: getattr(vf.radial, call)(**dict(kwargs))))
    window = AssertionError('a warnings.catch_warnings window')
    with recorded_warnings() as record:
        with mock.patch.object(warnings, 'catch_warnings',
                               side_effect=window):
            getattr(vf, call)(**dict(kwargs))
    said = [(w.category, str(w.message)) for w in record]
    assert said and len(said) == len(alone)
    for (category, message), (own_category, own) in zip(said, alone):
        assert category is own_category
        assert message == own.replace(f'Field.{call}:',
                                      f'VectorField.{call}:', 1)


def _said(call):
    """``(category, message)`` of each warning ``call()`` gives."""
    from uacpy.tests.conftest import recorded_warnings
    with recorded_warnings() as record:
        call()
    return [(w.category, str(w.message)) for w in record]


def test_summed_sources_in_db_are_a_total_propagation_loss():
    summed = _vf(_pressure((20.0, 30.0))).superpose([1.0, -0.5])
    levels = VectorField({name: part.to_dB()
                          for name, part in summed.parts.items()},
                         frame='cylindrical')
    assert 'total propagation loss dB' in repr(levels.pressure)
    assert repr(levels).startswith(
        'VectorField(analytic, total propagation loss dB + velocity '
        'radial/vertical dB')


def test_plot_draws_one_panel_per_part():
    vf = _vf().at(frequency=100.0)
    try:
        # The default style draws a velocity section as its arrows; this
        # test is about the level maps, so it asks for them.
        fig, axes = vf.plot(style='levels')
        assert len(axes) == 3
        assert all(ax.collections for ax in axes)
        assert [ax.get_title() for ax in axes] == [
            'Acoustic pressure', 'Radial particle velocity',
            'Vertical (down) particle velocity']
        # A map shares both coordinate axes.
        assert axes[0].get_shared_x_axes().joined(axes[0], axes[2])
        assert axes[0].get_shared_y_axes().joined(axes[0], axes[2])
        fig, axes = uacpy.plot.plot_vector_field(vf.to_sensor_axes(30.0))
        assert len(axes) == 4
    finally:
        plt.close('all')


@pytest.mark.parametrize('cut, coordinate', [
    (dict(depth=50.0), 'x'),      # a range cut: range on x, values on y
    (dict(range=1000.0), 'y'),    # a depth cut: depth on y, values on x
], ids=['range cut', 'depth cut'])
def test_a_line_cut_shares_its_coordinate_axis_never_its_values(
        cut, coordinate):
    """Each panel scales its own quantity: the loss of the pressure runs
    down, the level of a velocity up, on limits that hold its own values."""
    vf = _vf().at(frequency=100.0).at(**cut)
    values = 'y' if coordinate == 'x' else 'x'
    try:
        fig, axes = vf.plot()
        shared = getattr(axes[0], f'get_shared_{coordinate}_axes')()
        assert shared.joined(axes[0], axes[1]) and shared.joined(axes[0],
                                                                 axes[2])
        for ax, part in zip(axes, vf.parts.values()):
            others = [a for a in axes if a is not ax]
            assert not any(getattr(ax, f'get_shared_{values}_axes')()
                           .joined(ax, other) for other in others)
            low, high = sorted(getattr(ax, f'get_{values}lim')())
            assert low <= part.dB.min() and part.dB.max() <= high
        inverted = [getattr(ax, f'{values}axis_inverted')() for ax in axes]
        if values == 'y':
            assert inverted == [True, False, False]
        assert (sorted(getattr(axes[0], f'get_{values}lim')())
                != sorted(getattr(axes[1], f'get_{values}lim')()))
    finally:
        plt.close('all')


def test_ax_takes_one_axes_per_part():
    vf = _vf().at(frequency=100.0)
    try:
        _, pair = plt.subplots(1, 2)
        with pytest.raises(ConfigurationError) as excinfo:
            uacpy.plot.plot_vector_field(vf, ax=pair, style='levels')
        assert excinfo.value.code == 'plot.axes_count'
        own, three = plt.subplots(1, 3)
        fig, axes = uacpy.plot.plot_vector_field(vf, ax=three,
                                                 style='levels')
        assert fig is own and list(axes) == list(three)
    finally:
        plt.close('all')


def test_a_style_the_plotter_does_not_draw_is_refused():
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.plot.plot_vector_field(_vf().at(frequency=100.0),
                                     style='streamlines')
    assert excinfo.value.code == 'choice.unknown'
    assert not plt.get_fignums()


class TestTimeSeries:
    """A vector's time series: every part, the pressure and each velocity
    component, through the same source waveform onto one time axis, each
    diagnostic said once."""

    #: The rate and the grid: Δf = 5 Hz, a 0.2 s record of 400 samples.
    FS, DF = 2000.0, 5.0
    BAND = np.arange(80.0, 120.0 + DF / 2, DF)
    #: A 20 ms burst of 100 Hz, its spectrum wider than the band.
    BURST = np.sin(2 * np.pi * 100.0 * np.arange(0.0, 0.02, 1 / FS))

    def _vf(self, source_depth=20.0, sound_speed=1500.0, density=1000.0,
            ranges=np.linspace(900.0, 1100.0, 5)):
        """The free field of a source over the band, on 5 depths of 30-70 m
        by ``ranges`` (the module's ``_pressure`` grid by default), with
        its exact particle velocity
        ``v_R = p/(ρc)·(1 + 1/(ikR))`` along the outward direction (Butler
        & Sherman, *Transducers and Arrays for Underwater Sound*, §13.3.5, in
        uacpy's ``exp(+iωt)``), projected on range (radial, away from the
        source) and on depth (vertical, down)."""
        source = uacpy.Source(depths=[source_depth],
                              frequencies=list(self.BAND))
        receiver = uacpy.Receiver(depths=np.linspace(30.0, 70.0, 5),
                                  ranges=ranges)
        p = free_field(source, receiver, sound_speed=sound_speed)
        dz = p.coords['depth'][:, None, None] - source_depth
        r = p.coords['range'][None, :, None]
        big_r = np.hypot(dz, r)
        k = 2 * np.pi * p.coords['frequency'] / sound_speed
        v = p.data / (density * sound_speed) * (1 + 1 / (1j * k * big_r))
        radial = p.replace(data=v * r / big_r, kind='velocity_radial',
                           unit='m/s')
        vertical = p.replace(data=v * dz / big_r, kind='velocity_vertical',
                             unit='m/s')
        return VectorField({'pressure': p, 'radial': radial,
                            'vertical': vertical}, frame='cylindrical')

    def _quiet(self, call, *args, **kwargs):
        """``call(*args, **kwargs)`` with its warnings not shown."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return call(*args, **kwargs)

    @pytest.mark.parametrize('t_start', [None, 0.3, 'reduced'])
    def test_every_channel_shares_one_time_axis(self, t_start):
        vf = self._vf()
        kwargs = dict(source_waveform=self.BURST, sample_rate=self.FS)
        traces = self._quiet(vf.synthesize_time_series, t_start=t_start,
                             **kwargs)
        own = self._quiet(vf.pressure.synthesize_time_series,
                          t_start=t_start, **kwargs)
        assert type(traces) is VectorField and traces.frame == 'cylindrical'
        assert [(name, part.kind, part.unit)
                for name, part in traces.parts.items()] == [
            ('pressure', 'pressure', 'Pa'),
            ('radial', 'velocity_radial', 'm/s'),
            ('vertical', 'velocity_vertical', 'm/s')]
        for part in traces.parts.values():
            assert part.axes == ['depth', 'range', 'time']
            np.testing.assert_array_equal(part.coords['time'],
                                          own.coords['time'], strict=True)
            assert part.reduction_speed == own.reduction_speed
        assert (own.reduction_speed is not None) is (t_start == 'reduced')
        np.testing.assert_array_equal(traces.pressure.data, own.data)
        # Each component is its own Field's synthesis on the record the
        # pressure's placed: the start it resolved, or 'reduced' again.
        start = (float(own.coords['time'][0]) if t_start is None
                 else t_start)
        for name in ('radial', 'vertical'):
            np.testing.assert_array_equal(
                traces.parts[name].data,
                self._quiet(vf.parts[name].synthesize_time_series,
                            t_start=start, **kwargs).data)

    def _holed(self, vf, parts):
        """``vf`` with bin 3 of the cell (30 m, 900 m) unsolved (NaN) in
        each part named in ``parts``."""
        hole = np.zeros(vf.pressure.data.shape, dtype=bool)
        hole[0, 0, 3] = True
        return VectorField(
            {name: (part.replace(data=np.where(hole, np.nan, part.data))
                    if name in parts else part)
             for name, part in vf.parts.items()}, frame='cylindrical')

    @pytest.mark.parametrize('call, cell', [
        ('synthesize_time_series', dict(t_start=None)),
        ('synthesize_time_series', dict(t_start='reduced')),
        # 20 m lies past the depth axis (30-70 m): the nearest cell is 30 m,
        # with a warning, and the cell holds the unsolved bin.
        ('to_time_trace', dict(depth=20.0, range=900.0)),
    ], ids=['grid', 'grid reduced', 'one cell'])
    def test_the_diagnostics_are_said_once(self, recwarn, call, cell):
        vf = self._holed(self._vf(), ('pressure', 'radial', 'vertical'))
        kwargs = dict(source_waveform=self.BURST, sample_rate=self.FS,
                      **cell)
        with warnings.catch_warnings(record=True) as own:
            warnings.simplefilter('always')
            getattr(vf.pressure, call)(**kwargs)
        # What the pressure's own call says, said by the vector's call.
        want = [(w.category, str(w.message).replace(f'Field.{call}',
                                                    f'VectorField.{call}'))
                for w in own]
        assert all(message.startswith(f'VectorField.{call}: ')
                   for _, message in want), want
        getattr(vf, call)(**kwargs)
        said = [(w.category, str(w.message)) for w in recwarn]
        assert said == want
        assert len(set(said)) == len(said)
        texts = ' '.join(message for _, message in said)
        for diagnostic in ('cuts the source waveform',    # the band edge
                           'stamped no sound speed',      # the placement
                           'did not solve'):              # the unsolved bin
            assert texts.count(diagnostic) == 1, diagnostic
        if call == 'to_time_trace':
            assert texts.count("outside the 'depth' axis") == 1

    @pytest.mark.parametrize('holed, named', [
        (('radial',), "part 'radial'"),
        (('radial', 'vertical'), "parts 'radial' and 'vertical'"),
    ])
    def test_a_diagnostic_not_every_part_raises_names_its_parts(
            self, recwarn, holed, named):
        vf = self._holed(self._vf(), holed)
        vf.synthesize_time_series(source_waveform=self.BURST,
                                  sample_rate=self.FS)
        unsolved = [str(w.message) for w in recwarn
                    if 'did not solve' in str(w.message)]
        assert len(unsolved) == 1
        assert unsolved[0].startswith(
            f'VectorField.synthesize_time_series, {named}: 1 of 25 cell(s)')
        # What every part meets, the band, keeps the vector's own wording.
        assert [str(w.message) for w in recwarn
                if 'cuts the source waveform' in str(w.message)][0] \
            .startswith('VectorField.synthesize_time_series: the band')

    def test_a_tone_velocity_trace_matches_its_narrowband_phasor(self):
        """A tone on a bin of the grid, as long as the record (20 periods
        of 100 Hz), is periodic on it: every sample of the trace is the
        steady state ``Re(V e^{iωt})`` of the phasor at that bin, on the
        absolute time the record starts at (5.12 periods in, so the clock
        phase moves across the record and the start counts)."""
        vf = self._vf()
        f0, t_start = 100.0, 0.0512
        tone = np.cos(2 * np.pi * f0
                      * np.arange(int(self.FS / self.DF)) / self.FS)
        # Its spectrum, on a finer grid than the band's, has the sidelobes
        # of a cut tone, which the band cuts.
        with pytest.warns(NumericsWarning, match='cuts the source waveform'):
            traces = vf.synthesize_time_series(source_waveform=tone,
                                               sample_rate=self.FS,
                                               t_start=t_start)
        time = traces.coords['time']
        assert time[0] == t_start
        clock = np.exp(2j * np.pi * f0 * time)
        bin0 = int(np.flatnonzero(self.BAND == f0)[0])
        for name in ('pressure', 'radial', 'vertical'):
            phasor = vf.parts[name].data[..., bin0, None]
            got = traces.parts[name].data
            tolerance = 1e-3 * np.abs(phasor)
            assert np.all(np.abs(got - (phasor * clock).real)
                          <= tolerance), name
            # exp(−iωt) reads the same phasor as another signal.
            assert not np.all(np.abs(got - (phasor * np.conj(clock)).real)
                              <= tolerance), name
        assert traces.radial.unit == traces.vertical.unit == 'm/s'

    @pytest.mark.parametrize('call, cell', [
        ('synthesize_time_series', {}),
        ('to_time_trace', dict(depth=20.0, range=900.0)),
    ], ids=['grid', 'one cell'])
    def test_each_notice_names_the_callers_line(self, recwarn, call, cell):
        vf = self._vf()
        kwargs = dict(source_waveform=self.BURST, sample_rate=self.FS, **cell)
        line = inspect.currentframe().f_lineno + 1
        getattr(vf, call)(**kwargs)
        assert len(recwarn) >= 2
        assert {(Path(w.filename).resolve(), w.lineno)
                for w in recwarn} == {(Path(__file__).resolve(), line)}

    def test_an_error_filter_of_the_callers_raises_the_notice(self):
        vf = self._vf()
        with warnings.catch_warnings():
            warnings.simplefilter('error', NumericsWarning)
            with pytest.raises(NumericsWarning,
                               match='cuts the source waveform'):
                vf.synthesize_time_series(source_waveform=self.BURST,
                                          sample_rate=self.FS, t_start=0.0)

    def test_a_loop_shows_each_warning_once_under_the_default_filter(self):
        """The once-per-location filter holds across the calls: a vector
        opens no process-global warnings window, whose entry and exit would
        reset every module's record of what it has shown."""
        vf = self._vf()
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter('default')
            for _ in range(3):
                warnings.warn("the caller's own", RuntimeWarning)
                vf.synthesize_time_series(source_waveform=self.BURST,
                                          sample_rate=self.FS, t_start=0.0)
        messages = [str(w.message) for w in shown]
        assert messages.count("the caller's own") == 1
        assert sum('cuts the source waveform' in m for m in messages) == 1

    def test_the_synthesis_opens_no_warnings_window(self):
        """A ``warnings.catch_warnings`` window would hold every thread's
        warnings while it is open."""
        vf = self._vf()
        window = AssertionError('a warnings.catch_warnings window')
        with mock.patch.object(warnings, 'catch_warnings',
                               side_effect=window):
            vf.synthesize_time_series(source_waveform=self.BURST,
                                      sample_rate=self.FS)
            vf.to_time_trace(source_waveform=self.BURST,
                             sample_rate=self.FS, depth=50.0, range=1000.0)

    def test_the_range_span_remedy_names_the_vector_call(self, recwarn):
        vf = self._vf(ranges=np.linspace(900.0, 1300.0, 5))
        vf.synthesize_time_series(source_waveform=self.BURST,
                                  sample_rate=self.FS, t_start=0.0)
        wraps = [str(w.message) for w in recwarn
                 if 'far-range arrivals wrap' in str(w.message)]
        assert len(wraps) == 1
        assert ("VectorField.synthesize_time_series(..., t_start='reduced') "
                "on a BROADBAND result") in wraps[0]

    def test_to_time_trace_gives_every_channel_of_one_cell_on_one_axis(self):
        vf = self._vf()
        kwargs = dict(source_waveform=self.BURST, sample_rate=self.FS,
                      depth=50.0, range=1000.0)
        cell = self._quiet(vf.to_time_trace, **kwargs)
        own = self._quiet(vf.pressure.to_time_trace, **kwargs)
        assert type(cell) is VectorField and cell.axes == ['time']
        np.testing.assert_array_equal(cell.pressure.data, own.data)
        for name, part in cell.parts.items():
            assert part.pinned == {'depth': 50.0, 'range': 1000.0}, name
            np.testing.assert_array_equal(part.coords['time'],
                                          own.coords['time'], strict=True)
        radial = self._quiet(
            vf.radial.at(depth=50.0, range=1000.0).synthesize_time_series,
            source_waveform=self.BURST, sample_rate=self.FS,
            t_start=float(own.coords['time'][0]))
        np.testing.assert_array_equal(cell.radial.data, radial.data)

    def test_to_time_trace_refuses_a_missing_waveform(self):
        # An impulse response is a trace of no velocity kind, so the
        # waveform is a required keyword.
        with pytest.raises(TypeError, match='source_waveform'):
            self._vf().to_time_trace(sample_rate=self.FS, depth=50.0,
                                     range=1000.0)

    def test_a_refusal_of_the_synthesis_names_the_vector_call(self):
        vf = self._vf().isel(frequency=0)
        with pytest.raises(ConfigurationError,
                           match=r"^VectorField\.synthesize_time_series: "
                                 r"needs the transfer function"):
            vf.synthesize_time_series(source_waveform=self.BURST,
                                      sample_rate=self.FS)

    def test_rotating_the_traces_equals_rotating_the_spectra_first(self):
        vf = self._vf()
        kwargs = dict(source_waveform=self.BURST, sample_rate=self.FS)
        rotated_traces = self._quiet(vf.synthesize_time_series,
                                     **kwargs).to_sensor_axes(30.0)
        traces_of_rotated = self._quiet(
            vf.to_sensor_axes(30.0).synthesize_time_series, **kwargs)
        assert list(rotated_traces.parts) == list(traces_of_rotated.parts) \
            == ['pressure', 'x', 'y', 'z']
        for name, want in traces_of_rotated.parts.items():
            got = rotated_traces.parts[name]
            assert (got.kind, got.unit) == (want.kind, want.unit)
            np.testing.assert_array_equal(got.coords['time'],
                                          want.coords['time'], strict=True)
            np.testing.assert_allclose(
                got.data, want.data, rtol=1e-12,
                atol=1e-12 * np.max(np.abs(want.data)), err_msg=name)
