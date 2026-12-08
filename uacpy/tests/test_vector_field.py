"""The :class:`~uacpy.core.results.VectorField` result: one Field per
component of a particle velocity or an intensity, with the pressure beside a
velocity, passed through every extraction a Field takes, rotated to a
sensor's axes, to north, east and down and by a sensor's attitude, with the
orientation and the medium it records, its length, direction, energy density
and impedances, synthesised to time series, saved, printed and drawn."""

import copy
import inspect
import pickle
import warnings
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pytest

import uacpy
from uacpy.acoustics import complex_intensity
from uacpy.analytic import free_field, lloyd_mirror
from uacpy.core.boundary import BoundaryProperties
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   NumericsWarning, ValidityWarning)
from uacpy.core.geo import _transect_bearings_deg
from uacpy.core.receiver import Receiver
from uacpy.core.results import Field, ReflectionCoefficient, VectorField
from uacpy.core.source import Source
from uacpy.core.ssp import SoundSpeedProfile
from uacpy.tests.test_acoustic_intensity import (
    RHO, _broadband_velocity, _complex_traces, _deep_water,
    _levels as _in_dB, _magnitudes, _no_pressure, _tone_traces)
from uacpy.tests.test_data_geo import END, START, _length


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


#: The free field's medium: water at 1500 m/s and 1000 kg/m³.
_C, _RHO = 1500.0, 1000.0
#: The source the free fields are radiated from.
_SOURCE_DEPTH = 50.0
#: The traces' rate and burst: a 20 ms burst of 100 Hz over 80-120 Hz.
_FS = 2000.0
_BURST = np.sin(2 * np.pi * 100.0 * np.arange(0.0, 0.02, 1 / _FS))


def _velocity(frequencies=(200.0,), depths=np.linspace(5.0, 95.0, 19),
              ranges=np.linspace(20.0, 400.0, 20)):
    """The free field of a source at 50 m and its exact particle velocity,
    ``v_R = p/(ρc)·(1 + 1/(ikR))`` along the outward direction (Butler &
    Sherman, *Transducers and Arrays for Underwater Sound*, §13.3.5, in
    uacpy's ``exp(+iωt)``), projected on range (radial, away from the
    source) and on depth (vertical, down): energy flows away from the
    source, down below it and up above it."""
    source = uacpy.Source(depths=[_SOURCE_DEPTH],
                          frequencies=list(frequencies))
    p = free_field(source, uacpy.Receiver(depths=depths, ranges=ranges),
                   sound_speed=_C)
    dz = p.coords['depth'][:, None] - _SOURCE_DEPTH
    r = p.coords['range'][None, :]
    frequency = frequencies[0]
    if 'frequency' in p.coords:
        dz, r = dz[..., None], r[..., None]
        frequency = p.coords['frequency']
    big_r = np.hypot(dz, r)
    k = 2 * np.pi * frequency / _C
    v = p.data / (_RHO * _C) * (1 + 1 / (1j * k * big_r))
    return VectorField({
        'pressure': p,
        'radial': p.replace(data=v * r / big_r, kind='velocity_radial',
                            unit='m/s'),
        'vertical': p.replace(data=v * dz / big_r, kind='velocity_vertical',
                              unit='m/s')}, frame='cylindrical')


def _band():
    """The free field over 80-120 Hz (Δf = 5 Hz) on 5 × 5 cells about
    (50 m, 1000 m)."""
    return _velocity(frequencies=np.arange(80.0, 122.5, 5.0),
                     depths=np.linspace(30.0, 70.0, 5),
                     ranges=np.linspace(900.0, 1100.0, 5))


def _trace(vector):
    """What a vector sensor at (50 m, 1000 m) receives of the burst."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return vector.to_time_trace(depth=50.0, range=1000.0,
                                    source_waveform=_BURST, sample_rate=_FS)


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


# ═══════════════════════════════════════════════════════════════════════════
# North, east and down
# ═══════════════════════════════════════════════════════════════════════════

# ``to_north_east_down`` turns a 2-D vector into north, east and down, each
# range by the compass bearing of the transect at that range
# (``uacpy.core.geo._transect_bearings_deg``).


def _transect_env(transect=(START, END)):
    return uacpy.Environment(bathymetry=100.0, transect=transect)


def _on_transect(vf, transect=(START, END)):
    """``vf`` as a run on ``transect`` stamps it (``None``: a run that
    recorded none)."""
    return VectorField({name: part.replace(transect=transect)
                        for name, part in vf.parts.items()},
                       frame=vf.frame, average=vf.average,
                       orientation=vf.orientation, density=vf.density,
                       sound_speed=vf.sound_speed)


def _hand_built(axes, *, pinned=None, real=False, seed=0,
                transect=(START, END)):
    """A cylindrical velocity with its pressure on ``axes`` (a dict of axis
    name to values, in the data's axis order), random but fixed values, as
    a run on ``transect`` stamps it."""
    rng = np.random.default_rng(seed)
    shape = tuple(len(v) for v in axes.values())

    def values():
        data = rng.normal(size=shape)
        return data if real else data + 1j * rng.normal(size=shape)

    def part(kind):
        return Field(data=values(), coords=dict(axes), pinned=pinned,
                     kind=kind)

    return _on_transect(VectorField(
        {'pressure': part('pressure'), 'radial': part('velocity_radial'),
         'vertical': part('velocity_vertical')}, frame='cylindrical'),
        transect)


def _along_the_transect(order=('depth', 'range')):
    axes = {'depth': np.array([10.0, 20.0, 30.0]),
            'range': np.linspace(0.0, _length(), 5)}
    return _hand_built({name: axes[name] for name in order},
                       pinned={'frequency': 100.0})


# ── north, east and down: the rotation ─────────────────────────────────────

def _assert_cell_by_cell(ned, vf):
    """``ned`` equals ``vf.to_sensor_axes(B(r))`` at every range."""
    ranges = vf.parts['radial'].coords['range']
    bearings = _transect_bearings_deg(*vf.transect, ranges)
    assert ned.frame == 'sensor'
    assert list(ned.parts) == ['pressure', 'x', 'y', 'z']
    for i, bearing in enumerate(bearings):
        cell = vf.isel(range=i).to_sensor_axes(bearing)
        got = ned.isel(range=i)
        for name in ('x', 'y', 'z'):
            np.testing.assert_array_equal(got.parts[name].data,
                                          cell.parts[name].data)
            assert got.parts[name].kind == cell.parts[name].kind


@pytest.mark.parametrize('order', [('depth', 'range'), ('range', 'depth')])
def test_each_range_of_a_spectrum_is_rotated_by_its_own_bearing(order):
    vf = _along_the_transect(order)
    _assert_cell_by_cell(vf.to_north_east_down(), vf)


def test_a_range_axis_after_the_other_axes_is_rotated_the_same():
    axes = {'depth': np.array([10.0, 20.0]),
            'time': np.linspace(0.0, 0.05, 6),
            'range': np.linspace(0.0, _length(), 4)}
    vf = _hand_built(axes, real=True)
    _assert_cell_by_cell(vf.to_north_east_down(), vf)
    assert vf.to_north_east_down().x.data.dtype == float


def test_traces_of_a_sensor_cell_are_rotated_by_the_bearing_at_its_range():
    length = _length()
    vf = _hand_built({'time': np.linspace(0.0, 0.05, 6)}, real=True,
                     pinned={'depth': 20.0, 'range': 0.75 * length})
    ned = vf.to_north_east_down()
    bearing = _transect_bearings_deg(START, END, 0.75 * length)
    want = vf.to_sensor_axes(float(bearing))
    for name in ('x', 'y', 'z'):
        np.testing.assert_array_equal(ned.parts[name].data,
                                      want.parts[name].data)
    assert ned.x.pinned['range'] == 0.75 * length


def test_a_pinned_range_on_a_depth_axis_is_one_bearing():
    length = _length()
    vf = _along_the_transect().at(range=length)
    ned = vf.to_north_east_down()
    want = vf.to_sensor_axes(float(_transect_bearings_deg(START, END,
                                                          length)))
    np.testing.assert_array_equal(ned.y.data, want.y.data)
    assert ned.x.data.shape == (3,)


def test_an_intensity_is_rotated_to_the_same_cells_as_a_velocity():
    vf = _along_the_transect()
    first = vf.intensity().to_north_east_down().y.data
    second = vf.to_north_east_down().intensity().y.data
    np.testing.assert_allclose(first, second, atol=1e-12)
    assert vf.intensity().to_north_east_down().y.kind == 'intensity_y'


def test_the_azimuth_of_an_outgoing_intensity_is_the_transect_bearing():
    """Energy leaves along the range axis, so its compass direction is the
    bearing of the transect there, a bearing in [0, 360) as the transect's
    is; where no energy flows there is no direction (NaN)."""
    transect = ((45.0, -5.0), (45.0, -7.0))
    ranges = np.linspace(0.0, 1.5e5, 6)
    flow = np.ones((1, 6))
    flow[0, -1] = 0.0
    parts = {name: Field(data=flow.astype(complex), coords={
        'depth': np.array([10.0]), 'range': ranges},
        pinned={'frequency': 100.0}, kind=kind)
        for name, kind in (('radial', 'intensity_radial'),
                           ('vertical', 'intensity_vertical'))}
    parts['vertical'] = parts['vertical'].replace(data=0 * flow)
    parts['radial'] = parts['radial'].replace(data=flow)
    intensity = _on_transect(VectorField(parts, frame='cylindrical'),
                             transect)
    azimuth = intensity.to_north_east_down().azimuth()
    bearing = _transect_bearings_deg(*transect, ranges)
    np.testing.assert_allclose(azimuth.data[0, :-1], bearing[:-1], atol=1e-9)
    assert np.isnan(azimuth.data[0, -1])
    assert (azimuth.kind, azimuth.unit) == ('bearing', 'deg')
    # A westward path, whose bearings lie past 180 in [0, 360).
    assert (bearing > 180.0).all()


def test_the_length_and_the_declination_are_those_of_the_cylindrical_vector():
    vf = _along_the_transect()
    ned = vf.to_north_east_down()
    np.testing.assert_allclose(ned.norm().data, vf.norm().data, rtol=1e-12)
    np.testing.assert_allclose(ned.intensity().declination().data,
                               vf.intensity().declination().data,
                               atol=1e-9)


def test_the_pressure_part_and_the_vertical_part_are_left_alone():
    vf = _along_the_transect()
    ned = vf.to_north_east_down()
    np.testing.assert_array_equal(ned.pressure.data, vf.pressure.data)
    np.testing.assert_array_equal(ned.z.data, vf.vertical.data)
    assert ned.z.kind == 'velocity_z'


# ── north, east and down: the refusals ─────────────────────────────────────

def _levels():
    vf = _along_the_transect()
    return VectorField({name: part.to_dB() for name, part in vf.parts.items()
                        if name != 'pressure'}, frame='cylindrical')


def _unknown_axes(vf):
    """``vf`` on sensor axes that its orientation does not tie to anything."""
    return VectorField(vf.to_sensor_axes(10.0).parts, frame='sensor')


@pytest.mark.parametrize('build, code, parameter', [
    (lambda: _hand_built({'depth': np.array([10.0]),
                          'range': np.array([0.0, 1.0e3])}, transect=None),
     'vector.no_transect', 'transect'),
    (lambda: _unknown_axes(_along_the_transect()),
     'vector.orientation_not_known', 'orientation'),
    (_levels, 'vector.level_not_rotated', 'parts'),
    (lambda: _hand_built({'time': np.linspace(0.0, 0.05, 6)}, real=True,
                         pinned={'depth': 20.0}),
     'vector.no_range', 'coords'),
    (lambda: _hand_built({'depth': np.array([10.0]),
                          'range': np.array([0.0, 1.0e3])},
                         transect=(START, START)),
     'transect.coincident_endpoints', 'transect'),
])
def test_to_north_east_down_refuses(build, code, parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        build().to_north_east_down()
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter
    assert str(excinfo.value).startswith('VectorField.to_north_east_down:')


def test_the_missing_transect_refusal_names_the_three_ways_out():
    vf = _along_the_transect()
    with pytest.raises(ConfigurationError) as excinfo:
        _on_transect(vf, None).to_north_east_down()
    text = str(excinfo.value)
    assert excinfo.value.code == 'vector.no_transect'
    assert excinfo.value.parameter == 'transect'
    for way in ('fetch_environment(A, transect_to=B', 'transect=(A, B)',
                'to_sensor_axes(bearing_deg)'):
        assert way in text


def test_the_unknown_orientation_is_refused_before_the_missing_transect():
    vf = _on_transect(_along_the_transect(), None)
    unknown = VectorField(vf.to_sensor_axes(10.0).parts, frame='sensor')
    with pytest.raises(ConfigurationError) as excinfo:
        unknown.to_north_east_down()
    assert excinfo.value.code == 'vector.orientation_not_known'
    assert excinfo.value.parameter == 'orientation'


# ── north, east and down: save and load ────────────────────────────────────

def _env_and_ned():
    return _transect_env(), _on_transect(_velocity()).to_north_east_down()


def test_a_vector_in_north_east_down_survives_every_round_trip(tmp_path):
    pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    _, ned = _env_and_ned()
    copies = [VectorField.from_dict(ned.to_dict()),
              VectorField.from_xarray(ned.to_xarray()),
              uacpy.load(ned.save(tmp_path / 'ned.npz')),
              uacpy.load(ned.save(tmp_path / 'ned.nc'))]
    for copy in copies:
        assert type(copy) is VectorField and copy.frame == 'sensor'
        assert list(copy.parts) == ['pressure', 'x', 'y', 'z']
        for name in ned.parts:
            np.testing.assert_array_equal(copy.parts[name].data,
                                          ned.parts[name].data)
            assert copy.parts[name].kind == ned.parts[name].kind
    assert 'x/y/z' in repr(ned)


# ═══════════════════════════════════════════════════════════════════════════
# Orientation
# ═══════════════════════════════════════════════════════════════════════════

# ``VectorField.orientation`` says which axes a rotated vector is on: the two
# rotations set it, every vector derived from one keeps it, the repr shows it
# and save, load and xarray keep it.


NED = 'north_east_down'


def _ned(vector=None):
    return _on_transect(
        _vf() if vector is None else vector).to_north_east_down()


# ── orientation: the record ────────────────────────────────────────────────

def test_the_rotations_record_their_axes_and_a_cylindrical_vector_has_none():
    vf = _vf()
    assert vf.orientation is None
    assert _ned().orientation == NED
    rotated = vf.to_sensor_axes(30.0)
    assert rotated.orientation == 30.0
    assert type(rotated.orientation) is float
    assert vf.to_sensor_axes(np.float32(10.0)).orientation == 10.0
    assert type(vf.to_sensor_axes(45).orientation) is float


def test_one_state_of_the_axes_has_one_record():
    ned = _ned()
    for back in (ned.rotate_axes(yaw_deg=10.0).rotate_axes(yaw_deg=-10.0),
                 ned.rotate_axes(pitch_deg=10.0).rotate_axes(pitch_deg=-10.0)):
        assert back.orientation == NED
        saved = back.to_xarray()
        assert saved.attrs['orientation'] == NED
        assert 'attitude_reference' not in saved.attrs
        assert saved['x'].attrs['long_name'] == 'north particle velocity'
    turned = _vf().rotate_axes(yaw_deg=-30.0)
    assert turned.orientation == 30.0
    assert type(turned.orientation) is float
    vf = _vf()
    there_and_back = (vf.to_sensor_axes(270.0).rotate_axes(yaw_deg=10.0)
                      .rotate_axes(yaw_deg=-10.0))
    assert there_and_back.orientation == vf.to_sensor_axes(270.0).orientation
    assert vf.rotate_axes(yaw_deg=90.0).orientation == 270.0
    assert (vf.to_sensor_axes(-180.0).orientation
            == vf.to_sensor_axes(180.0).orientation == 180.0)


@pytest.mark.parametrize('orientation, expected', [
    (None, None), (NED, NED), (30.0, 30.0), (30, 30.0), (-90.0, 270.0), (360.0, 0.0),
    (np.float64(12.5), 12.5)])
def test_a_hand_built_sensor_vector_accepts_none_the_string_or_a_bearing(
        orientation, expected):
    base = _vf().to_sensor_axes(0.0)
    vf = VectorField(base.parts, frame='sensor', orientation=orientation)
    assert vf.orientation == expected
    assert vf.orientation is None or type(vf.orientation) is type(expected)


def test_an_orientation_on_a_cylindrical_vector_is_refused():
    vf = _vf()
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(vf.parts, frame='cylindrical', orientation=30.0)
    assert excinfo.value.code == 'vector.orientation_not_sensor'
    assert excinfo.value.parameter == 'orientation'


@pytest.mark.parametrize('orientation', [
    'up', 'north', 'North_East_Down', True, np.nan, np.inf, [30.0], 1j,
    np.array([30.0, 40.0])])
def test_an_orientation_that_is_neither_the_string_nor_a_bearing_is_refused(
        orientation):
    base = _vf().to_sensor_axes(0.0)
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(base.parts, frame='sensor', orientation=orientation)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'
    assert 'north_east_down' in str(excinfo.value)


def test_the_property_is_read_only():
    vf = _vf()
    with pytest.raises(AttributeError, match='orientation'):
        vf.orientation = NED


# ── orientation: carried forward ───────────────────────────────────────────

@pytest.mark.parametrize('rotated', [
    lambda: _ned(),
    lambda: _vf().to_sensor_axes(30.0)], ids=['north_east_down', 'bearing'])
def test_every_vector_derived_from_a_rotated_one_keeps_its_orientation(
        rotated):
    vf = rotated()
    want = vf.orientation
    assert want is not None
    derived = {
        'at': vf.at(depth=50.0),
        'isel': vf.isel(depth=0),
        'window': vf.window(depth=(30.0, 60.0)),
        'eval': vf.eval(depth=45.0),
        'reindex': vf.reindex(depth=vf.coords['depth']),
        'shift': vf.shift(depth=1.0),
        'intensity': vf.intensity(),
        'reactive_intensity': vf.reactive_intensity(),
        'remove_delay': vf.remove_delay(0.0),
        'mask_below_seafloor': vf.mask_below_seafloor(
            np.array([[0.0, 1.0e4], [1.0e5, 1.0e4]])),
    }
    for call, got in derived.items():
        assert got.orientation == want, call
        assert type(got.orientation) is type(want), call


@pytest.mark.parametrize('rotate', [
    lambda vf: _on_transect(vf).to_north_east_down(),
    lambda vf: vf.to_sensor_axes(30.0)], ids=['north_east_down', 'bearing'])
def test_the_coherent_sum_over_source_depths_keeps_the_orientation(rotate):
    vf = rotate(_vf(_pressure(source_depths=(20.0, 30.0))))
    assert vf.superpose([1.0, -0.5]).orientation == vf.orientation


@pytest.mark.parametrize('rotate', [
    lambda vf: _on_transect(vf).to_north_east_down(),
    lambda vf: vf.to_sensor_axes(30.0)], ids=['north_east_down', 'bearing'])
def test_the_band_average_and_the_time_series_keep_the_orientation(rotate):
    band = rotate(_band())
    want = band.orientation
    assert band.intensity(average='band').orientation == want
    assert band.window(frequency=(90.0, 110.0)).orientation == want
    traces = _trace(band)
    assert traces.orientation == want
    assert traces.intensity().orientation == want
    assert traces.intensity(average='time').orientation == want
    burst = np.sin(2 * np.pi * 100.0 * np.arange(0.0, 0.02, 1 / 2000.0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        synthesised = band.synthesize_time_series(source_waveform=burst,
                                                  sample_rate=2000.0)
    assert synthesised.orientation == want
    assert synthesised.intensity().orientation == want


def test_a_cylindrical_vector_cut_before_its_rotation_records_the_rotation():
    cut = _vf().at(depth=50.0)
    assert cut.orientation is None
    assert cut.to_sensor_axes(30.0).orientation == 30.0
    assert _on_transect(cut).to_north_east_down().orientation == NED


# ── orientation: repr ──────────────────────────────────────────────────────

def test_the_repr_names_the_axes_of_a_rotated_vector_only():
    assert 'velocity radial/vertical m/s,' in repr(_vf())
    assert 'velocity x/y/z m/s (north, east, down),' in repr(_ned())
    assert ('velocity x/y/z m/s (propagation at 30° from x),'
            in repr(_vf().to_sensor_axes(30.0)))
    assert 'velocity x/y/z m/s,' in repr(
        VectorField(_vf().to_sensor_axes(0.0).parts, frame='sensor'))
    assert ('intensity x/y/z W/m² (north, east, down)'
            in repr(_ned().intensity()))


@pytest.mark.parametrize('bearing, text', [
    (30.0, '30°'), (12.5, '12.5°'), (-0.0, '0°'), (1e-7, '0°'),
    (-1e-9, '0°'), (-1e-7, '0°'), (-45.25, '314.75°')])
def test_the_repr_prints_a_bearing_in_plain_fixed_form(bearing, text):
    rotated = _vf().to_sensor_axes(bearing)
    assert f'(propagation at {text} from x)' in repr(rotated)


# ── orientation: save and load ─────────────────────────────────────────────

def _copies(vf, tmp_path):
    """The vector read back through every route: dict, npz, the saved
    file, xarray and a NetCDF file."""
    copies = [VectorField.from_dict(vf.to_dict())]
    np.savez(tmp_path / 'plain.npz', **vf.to_dict())
    with np.load(tmp_path / 'plain.npz', allow_pickle=True) as saved:
        copies.append(VectorField.from_dict(dict(saved)))
    copies.append(uacpy.load(vf.save(tmp_path / 'vf.npz')))
    pytest.importorskip('xarray')
    copies.append(VectorField.from_xarray(vf.to_xarray()))
    pytest.importorskip('h5netcdf')
    copies.append(uacpy.load(vf.save(tmp_path / 'vf.nc')))
    return copies


@pytest.mark.parametrize('rotate, want', [
    (lambda vf: _on_transect(vf).to_north_east_down(), NED),
    (lambda vf: vf.to_sensor_axes(30.5), 30.5),
    (lambda vf: vf, None)], ids=['north_east_down', 'bearing', 'none'])
def test_every_round_trip_keeps_the_orientation_as_the_same_python_value(
        rotate, want, tmp_path):
    vf = rotate(_vf())
    assert vf.orientation == want
    for back in _copies(vf, tmp_path):
        _assert_same_parts(back, vf)
        assert back.orientation == want
        assert type(back.orientation) is type(want)
        assert repr(back) == repr(vf)


def test_the_xarray_attribute_is_written_only_when_there_is_an_orientation():
    pytest.importorskip('xarray')
    assert 'orientation' not in _vf().to_xarray().attrs
    assert _ned().to_xarray().attrs['orientation'] == NED
    assert _vf().to_sensor_axes(30.0).to_xarray().attrs['orientation'] == 30.0


def test_a_saved_record_without_the_key_reads_as_none():
    saved = _ned().to_dict()
    del saved['orientation']
    assert VectorField.from_dict(saved).orientation is None


@pytest.mark.parametrize('saved', [
    'up', True, np.False_, [30.0], np.array([30.0, 40.0]), 1j, b'x'])
def test_a_saved_orientation_the_constructor_refuses_is_refused_on_load(
        saved):
    record = _ned().to_dict()
    record['orientation'] = saved
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_dict(record)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'
    pytest.importorskip('xarray')
    dataset = _ned().to_xarray()
    dataset.attrs['orientation'] = saved
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_xarray(dataset)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'


# ── orientation: rotations compose ─────────────────────────────────────────

def _spectrum():
    return _along_the_transect()


def _range_first_spectrum():
    return _along_the_transect(('range', 'depth'))


def _traces_with_range_last():
    axes = {'depth': np.array([10.0, 20.0]),
            'time': np.linspace(0.0, 0.05, 6),
            'range': np.linspace(0.0, _length(), 4)}
    return _hand_built(axes, real=True)


def _traces_with_range_first():
    axes = {'range': np.linspace(0.0, _length(), 4),
            'time': np.linspace(0.0, 0.05, 6),
            'depth': np.array([10.0, 20.0])}
    return _hand_built(axes, real=True)


def _pinned_range():
    return _along_the_transect().at(range=0.6 * _length())


def _pinned_range_traces():
    return _hand_built({'time': np.linspace(0.0, 0.05, 6)}, real=True,
                       pinned={'depth': 20.0, 'range': 0.6 * _length()})


def _free_field_spectrum():
    return _on_transect(_vf())


_BUILDERS = {
    'spectrum': _spectrum,
    'range_first_spectrum': _range_first_spectrum,
    'traces_range_last': _traces_with_range_last,
    'traces_range_first': _traces_with_range_first,
    'pinned_range': _pinned_range,
    'pinned_range_traces': _pinned_range_traces,
    'free_field_spectrum': _free_field_spectrum,
}
_ON_RUN = pytest.mark.parametrize('build', list(_BUILDERS.values()),
                                  ids=list(_BUILDERS))


def _assert_same_axes(got, want):
    """``got`` holds ``want``'s x, y and z to 1e-12 of the largest of them
    (a component near zero has no relative scale of its own), the same
    orientation and the same kinds."""
    assert got.orientation == want.orientation
    assert type(got.orientation) is type(want.orientation)
    scale = max(float(np.max(np.abs(want.parts[name].data)))
                for name in ('x', 'y', 'z'))
    for name in ('x', 'y', 'z'):
        np.testing.assert_allclose(got.parts[name].data,
                                   want.parts[name].data,
                                   rtol=1e-12, atol=1e-12 * scale)
        assert got.parts[name].kind == want.parts[name].kind
        assert got.parts[name].coords.keys() == want.parts[name].coords.keys()


@_ON_RUN
def test_north_east_down_then_a_bearing_is_the_bearing_from_the_start(build):
    vf = build()
    got = vf.to_north_east_down().to_sensor_axes(30.0)
    assert got.orientation == 30.0
    _assert_same_axes(got, vf.to_sensor_axes(30.0))


@_ON_RUN
def test_a_bearing_then_north_east_down_is_north_east_down_from_the_start(
        build):
    vf = build()
    got = vf.to_sensor_axes(30.0).to_north_east_down()
    assert got.orientation == NED
    _assert_same_axes(got, vf.to_north_east_down())


@_ON_RUN
def test_a_chain_of_rotations_that_returns_to_its_axes_returns_the_vector(
        build):
    ned = build().to_north_east_down()
    _assert_same_axes(ned.to_sensor_axes(30.0).to_north_east_down(), ned)
    bearing = build().to_sensor_axes(30.0)
    _assert_same_axes(bearing.to_sensor_axes(75.0).to_sensor_axes(30.0),
                      bearing)


@_ON_RUN
def test_a_rotation_to_the_axes_a_vector_is_on_changes_nothing(build):
    ned = build().to_north_east_down()
    bearing = build().to_sensor_axes(30.0)
    for same, again in ((ned, ned.to_north_east_down()),
                        (bearing, bearing.to_sensor_axes(30.0))):
        for name in ('x', 'y', 'z'):
            np.testing.assert_array_equal(again.parts[name].data,
                                          same.parts[name].data)
        assert again.orientation == same.orientation


@_ON_RUN
def test_the_intensity_of_a_rotated_vector_is_that_of_the_intensity_rotated(
        build):
    vf = build()
    chain = vf.to_north_east_down().to_sensor_axes(30.0)
    _assert_same_axes(chain.intensity(), vf.intensity().to_sensor_axes(30.0))


@_ON_RUN
def test_no_rotation_changes_the_length_or_the_declination(build):
    vf = build()
    flux = vf.intensity()
    for rotated in (vf.to_north_east_down().to_sensor_axes(30.0),
                    vf.to_sensor_axes(30.0).to_sensor_axes(-75.0),
                    vf.to_sensor_axes(30.0).to_north_east_down()):
        np.testing.assert_allclose(rotated.norm().data, vf.norm().data,
                                   rtol=1e-12)
        np.testing.assert_allclose(rotated.intensity().norm().data,
                                   flux.norm().data, rtol=1e-12, atol=1e-30)
        np.testing.assert_allclose(rotated.intensity().declination().data,
                                   flux.declination().data, atol=1e-9)


def _outgoing_intensity():
    """An active intensity that leaves along the range axis, up and down."""
    ranges = np.linspace(0.0, 1.5e5, 6)
    flow = np.ones((2, 6))
    coords = {'depth': np.array([10.0, 20.0]), 'range': ranges}
    parts = {name: Field(data=data, coords=coords, kind=kind,
                         pinned={'frequency': 100.0})
             for name, kind, data in (
                 ('radial', 'intensity_radial', flow),
                 ('vertical', 'intensity_vertical', 0.25 * flow))}
    return _on_transect(VectorField(parts, frame='cylindrical'),
                        ((45.0, -5.0), (45.0, -7.0)))


def test_the_azimuth_of_an_outgoing_intensity_is_the_axes_it_was_turned_to():
    """On a sensor's axes the azimuth from x toward y, in (-180, 180]; on
    north, east, down axes the compass bearing, in [0, 360)."""
    flux = _outgoing_intensity()
    ranges = flux.radial.coords['range']
    bearing = _transect_bearings_deg(*flux.transect, ranges)
    ned = flux.to_north_east_down()
    np.testing.assert_allclose(ned.azimuth().data[0], bearing, atol=1e-9)
    for rotated, want in (
            (flux.to_sensor_axes(30.0), 30.0),
            (flux.to_sensor_axes(-170.0), -170.0),
            (flux.to_sensor_axes(190.0), -170.0),
            (ned.to_sensor_axes(30.0), 30.0),
            (ned.to_sensor_axes(75.0).to_sensor_axes(-150.0), -150.0),
            (flux.to_sensor_axes(30.0).to_north_east_down(), None)):
        target = bearing if want is None else want
        np.testing.assert_allclose(rotated.azimuth().data[0], target,
                                   atol=1e-9)
        assert rotated.azimuth().kind == (
            'bearing' if want is None else 'azimuth')
        np.testing.assert_allclose(rotated.declination().data,
                                   flux.declination().data, atol=1e-9)


# ── orientation: what a rotation refuses ───────────────────────────────────

def _on_sensor_axes(orientation, transect=(START, END)):
    """A vector on sensor axes that hold ``orientation``, as a run on
    ``transect`` stamped it."""
    vf = _on_transect(_hand_built({
        'depth': np.array([10.0, 20.0]),
        'range': np.array([0.0, 1.0e3])}), transect)
    return VectorField(vf.to_sensor_axes(0.0).parts, frame='sensor',
                       orientation=orientation)


def _sensor_levels():
    vf = _on_sensor_axes(30.0)
    return VectorField({name: part.to_dB() for name, part in vf.parts.items()
                        if name != 'pressure'}, frame='sensor',
                       orientation=30.0)


def _north_east_down_without_range():
    cell = _hand_built({'time': np.linspace(0.0, 0.05, 6)}, real=True,
                       pinned={'depth': 20.0})
    return VectorField(cell.to_sensor_axes(0.0).parts, frame='sensor',
                       orientation=NED)


@pytest.mark.parametrize('rotate', [
    lambda vf: vf.to_sensor_axes(30.0), lambda vf: vf.to_north_east_down()],
    ids=['bearing', 'north_east_down'])
@pytest.mark.parametrize('build, code, parameter', [
    (lambda: _on_sensor_axes(None), 'vector.orientation_not_known',
     'orientation'),
    (lambda: _on_sensor_axes(None, None), 'vector.orientation_not_known',
     'orientation'),
    (_sensor_levels, 'vector.level_not_rotated', 'parts'),
], ids=['unknown_axes', 'unknown_axes_no_transect', 'levels'])
def test_a_rotation_of_a_sensor_vector_refuses(rotate, build, code,
                                               parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        rotate(build())
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter
    assert str(excinfo.value).startswith('VectorField.to_')


@pytest.mark.parametrize('build, code, parameter', [
    (lambda: _on_sensor_axes(NED, None), 'vector.no_transect', 'transect'),
    (_north_east_down_without_range, 'vector.no_range', 'coords'),
], ids=['no_transect', 'no_range'])
def test_a_bearing_from_north_east_down_needs_the_transect_and_the_range(
        build, code, parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        build().to_sensor_axes(30.0)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter
    assert str(excinfo.value).startswith('VectorField.to_sensor_axes')


def test_north_east_down_to_north_east_down_needs_neither():
    vf = _north_east_down_without_range()
    assert vf.to_north_east_down().orientation == NED
    assert _on_sensor_axes(NED, None).to_north_east_down().orientation == NED


def test_a_bearing_vector_needs_a_transect_only_to_reach_north():
    vf = _on_sensor_axes(30.0, None)
    assert vf.to_sensor_axes(75.0).orientation == 75.0
    with pytest.raises(ConfigurationError) as excinfo:
        vf.to_north_east_down()
    assert excinfo.value.code == 'vector.no_transect'
    assert excinfo.value.parameter == 'transect'


def test_a_bearing_vector_needs_no_range_to_take_another_bearing():
    cell = _hand_built({'time': np.linspace(0.0, 0.05, 6)}, real=True,
                       pinned={'depth': 20.0}).to_sensor_axes(30.0)
    assert cell.to_sensor_axes(75.0).orientation == 75.0


def test_the_refusal_to_turn_unknown_axes_says_how_to_know_them():
    with pytest.raises(ConfigurationError) as excinfo:
        _on_sensor_axes(None).to_sensor_axes(30.0)
    assert excinfo.value.code == 'vector.orientation_not_known'
    assert excinfo.value.parameter == 'orientation'
    assert 'orientation=' in excinfo.value.remediation


# ═══════════════════════════════════════════════════════════════════════════
# Attitude
# ═══════════════════════════════════════════════════════════════════════════

# ``rotate_axes`` puts a sensor's attitude (yaw, pitch, roll, the IMU
# convention) on top of its heading, recorded in ``orientation`` as
# ``(reference, yaw, pitch, roll)`` and read back by ``to_north_east_down``
# and ``to_sensor_axes``.


PROP = 'propagation'


def _cell(x, y, z, orientation, transect=None):
    """One sensor reading, a velocity on its own axes."""
    def part(kind, value):
        return Field(data=np.array([value]),
                     coords={'depth': np.array([10.0])},
                     pinned={'frequency': 100.0}, kind=kind,
                     transect=transect)
    return VectorField({'x': part('velocity_x', x), 'y': part('velocity_y', y),
                        'z': part('velocity_z', z)}, frame='sensor',
                       orientation=orientation)


def _components(vf):
    return np.stack([vf.x.data, vf.y.data, vf.z.data])


def _matrix(yaw, pitch, roll):
    """``Rz(yaw) Ry(pitch) Rx(roll)`` written out, for the check."""
    y, p, r = np.deg2rad([yaw, pitch, roll])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0],
                   [0, 0, 1]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0],
                   [-np.sin(p), 0, np.cos(p)]])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)],
                   [0, np.sin(r), np.cos(r)]])
    return rz @ ry @ rx


def _assert_same_components(got, want):
    """``got`` holds ``want``'s x, y and z to 1e-12 of the largest one."""
    scale = float(np.max(np.abs(_components(want))))
    np.testing.assert_allclose(_components(got), _components(want),
                               rtol=1e-12, atol=1e-12 * scale)


ATTITUDES = [(45.0, -5.0, 2.0), (-170.0, 80.0, 179.0), (10.0, 0.0, 0.0),
             (0.0, 30.0, 0.0), (0.0, 0.0, -45.0), (200.0, -100.0, 300.0)]


# ── attitude: the convention ───────────────────────────────────────────────

def test_a_pitch_of_a_sensor_facing_north_is_positive_nose_up():
    body = _cell(1.0, 0.0, 0.0, NED).rotate_axes(pitch_deg=10.0)
    np.testing.assert_allclose(
        _components(body)[:, 0],
        [np.cos(np.deg2rad(10)), 0.0, np.sin(np.deg2rad(10))], atol=1e-15)
    np.testing.assert_allclose(body.declination().data, 10.0, atol=1e-12)
    assert body.orientation == (NED, 0.0, 10.0, 0.0)


def test_a_roll_is_positive_with_the_starboard_side_down():
    body = _cell(0.0, 1.0, 0.0, NED).rotate_axes(roll_deg=10.0)
    np.testing.assert_allclose(
        _components(body)[:, 0],
        [0.0, np.cos(np.deg2rad(10)), -np.sin(np.deg2rad(10))], atol=1e-15)


def test_a_yaw_of_90_puts_north_to_port():
    body = _cell(1.0, 0.0, 0.0, NED).rotate_axes(yaw_deg=90.0)
    np.testing.assert_allclose(_components(body)[:, 0], [0.0, -1.0, 0.0],
                               atol=1e-15)


@pytest.mark.parametrize('yaw, pitch, roll', ATTITUDES)
def test_the_new_components_are_the_transposed_matrix_times_the_old(
        yaw, pitch, roll):
    vector = np.array([0.3, -1.2, 0.8])
    body = _cell(*vector, NED).rotate_axes(
        yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    np.testing.assert_allclose(_components(body)[:, 0],
                               _matrix(yaw, pitch, roll).T @ vector,
                               atol=1e-14)


def test_two_tilts_are_the_product_of_their_matrices():
    vector = np.array([0.3, -1.2, 0.8])
    first, second = (45.0, -5.0, 2.0), (-100.0, 20.0, 30.0)
    body = _cell(*vector, NED).rotate_axes(
        yaw_deg=first[0], pitch_deg=first[1], roll_deg=first[2]).rotate_axes(
        yaw_deg=second[0], pitch_deg=second[1], roll_deg=second[2])
    np.testing.assert_allclose(
        _components(body)[:, 0],
        (_matrix(*first) @ _matrix(*second)).T @ vector, atol=1e-14)


# ── attitude: the record ───────────────────────────────────────────────────

def test_the_usage_of_the_brief_records_its_attitudes():
    ned = _on_transect(_vf()).to_north_east_down()
    body = ned.rotate_axes(yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)
    assert body.orientation == (NED, 45.0, -5.0, 2.0)
    xyz = _on_transect(_vf()).to_sensor_axes(bearing_deg=30.0)
    body = xyz.rotate_axes(pitch_deg=10.0, roll_deg=-3.0)
    assert body.orientation == (PROP, 330.0, 10.0, -3.0)
    assert all(type(a) is float for a in body.orientation[1:])
    assert type(body.orientation) is tuple


def test_a_yaw_then_a_yaw_is_the_yaw_of_the_sum():
    ned = _cell(1.0, 2.0, 3.0, NED)
    twice = ned.rotate_axes(yaw_deg=100.0).rotate_axes(yaw_deg=100.0)
    assert twice.orientation == (NED, 200.0, 0.0, 0.0)
    once = ned.rotate_axes(yaw_deg=200.0)
    assert once.orientation == (NED, 200.0, 0.0, 0.0)
    _assert_same_components(twice, once)


def test_a_yaw_is_stored_in_a_full_turn_given_or_composed():
    """Every stored yaw is in [0, 360), as a bearing is, so one attitude
    has one record whether its yaw is given or composed, at a pitch of
    ±90° too, where the roll goes into the yaw."""
    ned = _cell(1.0, 2.0, 3.0, NED)
    given = _cell(1.0, 2.0, 3.0, (NED, 270.0, 5.0, 0.0)).orientation
    assert given == (NED, 270.0, 5.0, 0.0)
    for yaw in (270.0, -90.0):
        assert ned.rotate_axes(yaw_deg=yaw, pitch_deg=5.0).orientation == given
        assert _cell(1.0, 2.0, 3.0, (NED, yaw, 5.0, 0.0)).orientation == given
    assert (_cell(1.0, 2.0, 3.0, (NED, 360.0, 5.0, 0.0)).orientation
            == (NED, 0.0, 5.0, 0.0))
    assert (ned.rotate_axes(yaw_deg=-30.0, pitch_deg=90.0,
                            roll_deg=50.0).orientation
            == (NED, 280.0, 90.0, 0.0))


def test_a_given_attitude_is_stored_as_rotate_axes_records_it():
    """A hand-given attitude takes the record a composed one takes, by
    exact arithmetic: a pitch beyond ±90° as the same rotation
    ``(yaw + 180, ±180 - pitch, roll + 180)``, a roll in (-180, 180], and
    at a pitch of ±90° the roll put into the yaw; angles already in range
    are kept as given."""
    vector = np.array([0.3, -1.2, 0.8])
    beyond = _cell(*vector, (NED, 10.0, 100.0, 0.0))
    assert (beyond.orientation
            == _cell(*vector, (NED, 190.0, 80.0, 180.0)).orientation
            == (NED, 190.0, 80.0, 180.0))
    np.testing.assert_allclose(
        _components(beyond.to_north_east_down())[:, 0],
        _matrix(10.0, 100.0, 0.0) @ vector, atol=1e-14)
    assert (_cell(*vector, (NED, 10.0, 5.0, 270.0)).orientation
            == (NED, 10.0, 5.0, -90.0))
    ned = _cell(*vector, NED)
    for pitch in (90.0, -90.0):
        given = _cell(*vector, (NED, 10.0, pitch, 25.0)).orientation
        assert given == ned.rotate_axes(yaw_deg=10.0, pitch_deg=pitch,
                                        roll_deg=25.0).orientation
        assert given[3] == 0.0
    assert (_cell(*vector, (NED, 30.0, 20.0, 10.0)).orientation
            == (NED, 30.0, 20.0, 10.0))


@pytest.mark.parametrize('first', ATTITUDES)
@pytest.mark.parametrize('second', ATTITUDES)
def test_two_tilts_record_the_attitude_of_their_product(first, second):
    ned = _cell(0.3, -1.2, 0.8, NED)
    one = ned.rotate_axes(yaw_deg=first[0], pitch_deg=first[1],
                          roll_deg=first[2])
    two = one.rotate_axes(yaw_deg=second[0], pitch_deg=second[1],
                          roll_deg=second[2])
    reference, *angles = two.orientation
    assert reference == NED
    np.testing.assert_allclose(
        _matrix(*angles), _matrix(*first) @ _matrix(*second), atol=1e-13)
    assert 0.0 <= angles[0] < 360.0 and abs(angles[1]) <= 90.0
    assert -180.0 < angles[2] <= 180.0


def test_the_shorthands_are_attitudes_with_a_reference():
    ned = _cell(1.0, 2.0, 3.0, NED).rotate_axes(pitch_deg=7.0)
    spelled = _cell(1.0, 2.0, 3.0, (NED, 0, 0, 0)).rotate_axes(pitch_deg=7.0)
    assert ned.orientation == spelled.orientation
    np.testing.assert_array_equal(_components(ned), _components(spelled))
    bearing = _cell(1.0, 2.0, 3.0, 30.0).rotate_axes(roll_deg=7.0)
    assert bearing.orientation == (PROP, 330.0, 0.0, 7.0)
    assert (_cell(1.0, 2.0, 3.0, 0.0).rotate_axes(roll_deg=7.0).orientation
            == (PROP, 0.0, 0.0, 7.0))


def test_a_zero_tilt_is_the_vector_with_its_orientation():
    for orientation in (NED, 30.0, (PROP, 10.0, 2.0, 3.0)):
        cell = _cell(1.0, 2.0, 3.0, orientation)
        same = cell.rotate_axes()
        assert same.orientation == orientation
        assert type(same.orientation) is type(orientation)
        np.testing.assert_array_equal(_components(same), _components(cell))


def test_a_cylindrical_vector_is_on_the_propagation_axes():
    cyl = _vf()
    got = cyl.rotate_axes(yaw_deg=20.0, pitch_deg=10.0, roll_deg=-5.0)
    assert got.frame == 'sensor'
    assert got.orientation == (PROP, 20.0, 10.0, -5.0)
    assert [got.x.kind, got.y.kind, got.z.kind] == [
        'velocity_x', 'velocity_y', 'velocity_z']
    _assert_same_components(
        got, cyl.to_sensor_axes(0.0).rotate_axes(
            yaw_deg=20.0, pitch_deg=10.0, roll_deg=-5.0))
    flat = cyl.rotate_axes()
    assert flat.orientation == 0.0
    np.testing.assert_array_equal(flat.x.data, cyl.radial.data)
    np.testing.assert_array_equal(flat.z.data, cyl.vertical.data)
    assert not np.any(flat.y.data)


# ── attitude: the rotations read the attitude back ─────────────────────────

@_ON_RUN
@pytest.mark.parametrize('yaw, pitch, roll', ATTITUDES)
def test_any_attitude_then_north_east_down_returns_the_start(
        build, yaw, pitch, roll):
    ned = build().to_north_east_down()
    body = ned.rotate_axes(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    back = body.to_north_east_down()
    assert back.orientation == NED
    _assert_same_components(back, ned)
    assert [p.kind for p in back.parts.values()] == [
        p.kind for p in ned.parts.values()]


@_ON_RUN
def test_a_tilt_on_the_propagation_axes_returns_through_both_references(
        build):
    vf = build()
    xyz = vf.to_sensor_axes(30.0)
    body = xyz.rotate_axes(yaw_deg=15.0, pitch_deg=-8.0, roll_deg=25.0)
    _assert_same_components(body.to_sensor_axes(30.0), xyz)
    _assert_same_components(body.to_north_east_down(),
                            vf.to_north_east_down())
    ned = vf.to_north_east_down()
    _assert_same_components(
        ned.rotate_axes(pitch_deg=12.0).to_sensor_axes(30.0),
        vf.to_sensor_axes(30.0))


def test_the_attitude_with_the_propagation_reference_is_the_float_bearing():
    vf = _on_transect(_vf())
    bearing = VectorField(vf.to_sensor_axes(0.0).parts, frame='sensor',
                          orientation=30.0)
    spelled = VectorField(bearing.parts, frame='sensor',
                          orientation=(PROP, -30.0, 0, 0))
    for rotate in (lambda v: v.to_north_east_down(),
                   lambda v: v.to_sensor_axes(75.0)):
        got, want = rotate(spelled), rotate(bearing)
        assert got.orientation == want.orientation
        np.testing.assert_array_equal(_components(got), _components(want))


def test_measured_data_with_an_imu_attitude_turns_to_north_east_down():
    vector = np.array([0.3, -1.2, 0.8])
    heading, pitch, roll = 45.0, -5.0, 2.0
    meas = _cell(*vector, (NED, heading, pitch, roll))
    ned = meas.to_north_east_down()
    assert ned.orientation == NED
    np.testing.assert_allclose(_components(ned)[:, 0],
                               _matrix(heading, pitch, roll) @ vector,
                               atol=1e-14)


def test_a_measured_attitude_on_the_propagation_needs_the_transect_for_north():
    meas = _cell(1.0, 2.0, 3.0, (PROP, 10.0, 5.0, 0.0))
    assert meas.to_sensor_axes(20.0).orientation == 20.0
    with pytest.raises(ConfigurationError) as excinfo:
        meas.to_north_east_down()
    assert excinfo.value.code == 'vector.no_transect'
    assert excinfo.value.parameter == 'transect'


@pytest.mark.parametrize('pitch', [90.0, -90.0])
@_ON_RUN
def test_a_pitch_of_a_quarter_turn_returns_to_north_east_down(build, pitch):
    ned = build().to_north_east_down()
    body = ned.rotate_axes(yaw_deg=33.0, pitch_deg=pitch, roll_deg=20.0)
    assert body.orientation[2] == pitch
    assert body.orientation[3] == 0.0
    _assert_same_components(body.to_north_east_down(), ned)
    again = body.rotate_axes(yaw_deg=10.0, pitch_deg=5.0, roll_deg=-4.0)
    _assert_same_components(
        again.rotate_axes(yaw_deg=0.0).to_north_east_down(), ned)


@pytest.mark.parametrize('side', [1.0, -1.0])
@pytest.mark.parametrize('distance', [1e-10, 1e-6, 1e-3])
def test_a_composed_pitch_near_a_quarter_turn_returns_to_north_east_down(
        side, distance):
    ned = _cell(0.3, -1.2, 0.8, NED)
    body = ned.rotate_axes(yaw_deg=30.0, pitch_deg=20.0, roll_deg=40.0)
    body = body.rotate_axes(pitch_deg=side * (90.0 - distance) - 20.0)
    back = body.to_north_east_down()
    np.testing.assert_allclose(_components(back), _components(ned),
                               rtol=0, atol=1e-12)
    _, yaw, pitch, roll = body.orientation
    assert 0.0 <= yaw < 360.0 and -180.0 < roll <= 180.0
    assert abs(pitch) <= 90.0


def test_the_recorded_yaw_and_roll_are_never_minus_180():
    body = _cell(0.3, -1.2, 0.8, (NED, -90.0, 0.0, -90.0)).rotate_axes(
        yaw_deg=-90.0)
    _, yaw, pitch, roll = body.orientation
    assert 0.0 <= yaw < 360.0 and -180.0 < roll <= 180.0
    _assert_same_components(body.to_north_east_down(),
                            _cell(0.3, -1.2, 0.8, (NED, -90.0, 0.0, -90.0)
                                  ).to_north_east_down())


def test_a_composed_pitch_of_a_quarter_turn_is_recorded_as_equivalent_angles():
    ned = _cell(0.3, -1.2, 0.8, NED)
    body = ned.rotate_axes(pitch_deg=40.0).rotate_axes(pitch_deg=50.0)
    assert body.orientation[2] == 90.0 and body.orientation[3] == 0.0
    _assert_same_components(body.to_north_east_down(), ned)


@_ON_RUN
def test_the_length_of_a_tilted_vector_is_unchanged(
        build):
    ned = build().to_north_east_down()
    body = ned.rotate_axes(yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)
    np.testing.assert_allclose(body.norm().data, ned.norm().data,
                               rtol=1e-12)


def test_the_intensity_of_a_tilted_vector_is_the_intensity_tilted():
    ned = _on_transect(_vf()).to_north_east_down()
    angles = dict(yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)
    got = ned.rotate_axes(**angles).intensity()
    want = ned.intensity().rotate_axes(**angles)
    assert got.orientation == want.orientation
    _assert_same_components(got, want)


def test_two_sensors_taken_out_of_an_array_are_tilted_on_their_own():
    ned = _on_transect(_vf()).to_north_east_down()
    first = ned.at(depth=50.0, range=900.0)
    second = ned.at(depth=70.0, range=1100.0)
    a = first.rotate_axes(yaw_deg=10.0, pitch_deg=5.0)
    b = second.rotate_axes(yaw_deg=-40.0, roll_deg=15.0)
    assert a.orientation == (NED, 10.0, 5.0, 0.0)
    assert b.orientation == (NED, 320.0, 0.0, 15.0)
    _assert_same_components(a.to_north_east_down(), first)
    _assert_same_components(b.to_north_east_down(), second)


# ── attitude: what it refuses ──────────────────────────────────────────────

def test_a_vector_of_unknown_axes_cannot_be_tilted():
    with pytest.raises(ConfigurationError) as excinfo:
        _on_sensor_axes(None).rotate_axes(pitch_deg=5.0)
    assert excinfo.value.code == 'vector.orientation_not_known'
    assert excinfo.value.parameter == 'orientation'
    assert str(excinfo.value).startswith('VectorField.rotate_axes')
    with pytest.raises(ConfigurationError) as excinfo:
        _on_sensor_axes(None).rotate_axes()
    assert excinfo.value.code == 'vector.orientation_not_known'
    assert excinfo.value.parameter == 'orientation'


def _cylindrical_levels():
    vf = _vf()
    return VectorField({name: part.to_dB() for name, part in vf.parts.items()
                        if name != 'pressure'}, frame='cylindrical')


@pytest.mark.parametrize('vector', [_sensor_levels, _cylindrical_levels],
                         ids=['sensor', 'cylindrical'])
def test_levels_in_dB_are_not_tilted(vector):
    with pytest.raises(ConfigurationError) as excinfo:
        vector().rotate_axes(pitch_deg=5.0)
    assert excinfo.value.code == 'vector.level_not_rotated'
    assert excinfo.value.parameter == 'parts'
    assert str(excinfo.value).startswith('VectorField.rotate_axes')


@pytest.mark.parametrize('name', ['yaw_deg', 'pitch_deg', 'roll_deg'])
@pytest.mark.parametrize('value, code', [
    (np.nan, 'value.not_finite'), (np.inf, 'value.not_finite'),
    (-np.inf, 'value.not_finite'), ('10', 'value.not_a_number'),
    (True, 'value.not_a_number'), (1j, 'value.not_a_number'),
    ([1.0], 'value.not_a_number'), (None, 'value.not_a_number')])
def test_an_angle_that_is_not_one_finite_real_number_is_refused(
        name, value, code):
    with pytest.raises(ConfigurationError) as excinfo:
        _cell(1.0, 2.0, 3.0, NED).rotate_axes(**{name: value})
    assert excinfo.value.code == code
    assert excinfo.value.parameter == name
    assert str(excinfo.value).startswith('VectorField.rotate_axes')


def test_the_angles_are_keyword_only():
    with pytest.raises(TypeError, match='positional'):
        _cell(1.0, 2.0, 3.0, NED).rotate_axes(10.0)


@pytest.mark.parametrize('orientation', [
    ('up', 0.0, 0.0, 0.0), (NED, 0.0, 0.0), (NED, 0.0, 0.0, 0.0, 0.0),
    (NED, np.nan, 0.0, 0.0), (NED, 0.0, np.inf, 0.0), (NED, 0.0, 0.0, True),
    (NED, '1', 0.0, 0.0), (NED, 1j, 0.0, 0.0), (1, 0.0, 0.0, 0.0),
    (None, 0.0, 0.0, 0.0), np.array([0.0, 0.0, 0.0, 0.0])])
def test_an_attitude_that_is_not_a_reference_and_three_angles_is_refused(
        orientation):
    with pytest.raises(ConfigurationError) as excinfo:
        _cell(1.0, 2.0, 3.0, orientation)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'
    assert 'reference' in str(excinfo.value)


def test_a_list_or_integer_attitude_is_stored_as_a_tuple_of_floats():
    cell = _cell(1.0, 2.0, 3.0, [PROP, 1, np.float32(2.5), np.int64(3)])
    assert cell.orientation == (PROP, 1.0, 2.5, 3.0)
    assert type(cell.orientation) is tuple
    assert all(type(a) is float for a in cell.orientation[1:])
    assert _cell(1.0, 2.0, 3.0, (NED, -0.0, 0, 5)).orientation == (
        NED, 0.0, 0.0, 5.0)


def test_an_attitude_on_a_cylindrical_vector_is_refused():
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(_vf().parts, frame='cylindrical',
                    orientation=(NED, 0.0, 0.0, 0.0))
    assert excinfo.value.code == 'vector.orientation_not_sensor'
    assert excinfo.value.parameter == 'orientation'


# ── attitude: repr ─────────────────────────────────────────────────────────

def test_the_repr_names_the_attitude_and_its_reference():
    ned = _on_transect(_vf()).to_north_east_down()
    body = ned.rotate_axes(yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)
    assert ('velocity x/y/z m/s (yaw 45°, pitch -5°, roll 2° from north, '
            'east, down),' in repr(body))
    xyz = _vf().to_sensor_axes(30.0).rotate_axes(pitch_deg=10.5)
    assert ('(yaw 330°, pitch 10.5°, roll 0° from the propagation)'
            in repr(xyz))


# ── attitude: save and load ────────────────────────────────────────────────

@pytest.mark.parametrize('orientation', [
    (NED, 45.0, -5.0, 2.0), (PROP, 330.0, 10.0, -3.0),
    (NED, 0.1, 1 / 3, -1e-9)], ids=['north', 'propagation', 'fractions'])
def test_the_attitude_round_trips_as_the_same_tuple(orientation, tmp_path):
    base = _vf().to_sensor_axes(0.0)
    vf = VectorField(base.parts, frame='sensor', orientation=orientation)
    for back in _copies(vf, tmp_path):
        assert back.orientation == orientation
        assert type(back.orientation) is tuple
        assert all(type(a) is float for a in back.orientation[1:])
        assert repr(back) == repr(vf)


def test_the_attitude_is_saved_under_keys_of_its_own_beside_no_orientation():
    vf = _vf().to_sensor_axes(30.0).rotate_axes(pitch_deg=10.0)
    saved = vf.to_dict()
    assert 'orientation' not in saved
    assert saved['attitude_reference'] == PROP
    np.testing.assert_array_equal(saved['attitude_yaw_pitch_roll_deg'],
                                  [330.0, 10.0, 0.0])
    assert 'starboard' in saved['attitude_convention']
    pytest.importorskip('xarray')
    attrs = vf.to_xarray().attrs
    assert 'orientation' not in attrs
    assert attrs['attitude_reference'] == PROP
    np.testing.assert_array_equal(attrs['attitude_yaw_pitch_roll_deg'],
                                  [330.0, 10.0, 0.0])
    assert attrs['attitude_convention'] == saved['attitude_convention']
    shorthand = _vf().to_sensor_axes(30.0).to_dict()
    assert shorthand['orientation'] == 30.0
    for key in ('attitude_reference', 'attitude_yaw_pitch_roll_deg',
                'attitude_convention'):
        assert key not in shorthand
        assert key not in _vf().to_dict()


def _refused_on_load(record):
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_dict(record)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'


@pytest.mark.parametrize('angles', [
    [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [np.nan, 0.0, 0.0], ['a', 'b', 'c'],
    [True, False, False], [[1.0, 2.0, 3.0]], [[1.0], [2.0], [3.0]]],
    ids=['two', 'four', 'nan', 'text', 'bool', 'row', 'column'])
def test_a_saved_attitude_that_is_malformed_is_refused_on_load(angles):
    record = _vf().to_sensor_axes(0.0).rotate_axes(pitch_deg=5.0).to_dict()
    record['attitude_yaw_pitch_roll_deg'] = np.array(angles)
    _refused_on_load(record)


def test_a_saved_attitude_with_a_bad_part_is_refused_on_load():
    tilted = _vf().to_sensor_axes(0.0).rotate_axes(pitch_deg=5.0)
    record = tilted.to_dict()
    record['attitude_reference'] = 'up'
    _refused_on_load(record)
    record = tilted.to_dict()
    del record['attitude_reference']
    _refused_on_load(record)
    record = tilted.to_dict()
    del record['attitude_yaw_pitch_roll_deg']
    _refused_on_load(record)


@pytest.mark.parametrize('shorthand', [NED, 30.0])
def test_an_orientation_beside_an_attitude_is_refused_on_load(shorthand):
    record = _vf().to_sensor_axes(0.0).rotate_axes(pitch_deg=5.0).to_dict()
    record['orientation'] = shorthand
    _refused_on_load(record)
    pytest.importorskip('xarray')
    dataset = _vf().to_sensor_axes(0.0).rotate_axes(
        pitch_deg=5.0).to_xarray()
    dataset.attrs['orientation'] = shorthand
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_xarray(dataset)
    assert excinfo.value.code == 'vector.orientation_malformed'
    assert excinfo.value.parameter == 'orientation'


# ── attitude: what a file says to a reader that is not uacpy ───────────────

def _forms():
    """One vector of each form of orientation, on the same field."""
    base = _on_transect(_vf())
    cyl = _vf()
    return {
        'cylindrical': cyl,
        'north_east_down': base.to_north_east_down(),
        'bearing': base.to_sensor_axes(30.5),
        'tilted_north': base.to_north_east_down().rotate_axes(
            yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0),
        'tilted_propagation': base.to_sensor_axes(30.0).rotate_axes(
            pitch_deg=10.0),
        'unknown': VectorField(base.to_sensor_axes(0.0).parts,
                               frame='sensor'),
    }


@pytest.mark.parametrize('form', list(_forms()))
def test_every_form_of_orientation_round_trips_through_every_route(
        form, tmp_path):
    vf = _forms()[form]
    for back in _copies(vf, tmp_path):
        assert back.orientation == vf.orientation
        assert type(back.orientation) is type(vf.orientation)
        assert [p.kind for p in back.parts.values()] == [
            p.kind for p in vf.parts.values()]
        assert repr(back) == repr(vf)


def _plain_attrs(vf, tmp_path):
    """The root attributes and the variables' ``long_name`` of the file
    ``vf`` is saved to, read by xarray alone."""
    xarray = pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    path = vf.save(tmp_path / 'vf.nc')
    with xarray.open_dataset(path, engine='h5netcdf') as ds:
        names = {name: ds[name].attrs.get('long_name')
                 for name in ds.data_vars}
        return dict(ds.attrs), names


def test_a_file_of_a_north_east_down_vector_names_its_components_by_direction(
        tmp_path):
    attrs, names = _plain_attrs(_forms()['north_east_down'], tmp_path)
    assert attrs['orientation'] == NED
    assert 'axes' not in attrs
    assert not any(key.startswith('attitude') for key in attrs)
    assert (names['x'], names['y'], names['z']) == (
        'north particle velocity', 'east particle velocity',
        'down particle velocity')
    assert names['pressure'] == 'acoustic pressure'
    for derive, word in ((lambda v: v.intensity(), 'intensity'),
                         (lambda v: v.reactive_intensity(),
                          'reactive intensity')):
        _, names = _plain_attrs(derive(_forms()['north_east_down']), tmp_path)
        assert [names[n] for n in 'xyz'] == [
            f'north {word}', f'east {word}', f'down {word}']


def test_a_file_of_a_tilted_vector_does_not_read_as_north_east_down(
        tmp_path):
    attrs, names = _plain_attrs(_forms()['tilted_north'], tmp_path)
    assert 'orientation' not in attrs
    assert attrs['attitude_reference'] == NED
    np.testing.assert_array_equal(attrs['attitude_yaw_pitch_roll_deg'],
                                  [45.0, -5.0, 2.0])
    assert "intrinsic z-y'-x''" in attrs['attitude_convention']
    assert 'x forward, y starboard, z down' in attrs['attitude_convention']
    assert 'x forward, y starboard, z down' in attrs['axes']
    assert (names['x'], names['y'], names['z']) == (
        'x particle velocity', 'y particle velocity',
        'z (down) particle velocity')


def test_a_file_of_a_bearing_or_unknown_vector_says_what_its_axes_are(
        tmp_path):
    attrs, names = _plain_attrs(_forms()['bearing'], tmp_path)
    assert attrs['orientation'] == 30.5
    assert '30.5° from x toward y' in attrs['axes']
    assert names['x'] == 'x particle velocity'
    attrs, _ = _plain_attrs(_forms()['unknown'], tmp_path)
    assert 'orientation' not in attrs
    assert attrs['axes'] == 'x, y, z down of the sensor; orientation unknown'
    attrs, names = _plain_attrs(_forms()['cylindrical'], tmp_path)
    assert 'axes' not in attrs
    assert names['radial'] == 'radial particle velocity'


def test_the_long_name_of_a_north_east_down_file_does_not_enter_the_metadata(
        tmp_path):
    vf = _forms()['north_east_down']
    for back in _copies(vf, tmp_path):
        for part in back.parts.values():
            assert 'long_name' not in (part.metadata or {})


# ── attitude: carried forward ──────────────────────────────────────────────

def test_every_vector_derived_from_a_tilted_one_keeps_the_attitude():
    vf = _on_transect(_vf()).to_north_east_down().rotate_axes(
        yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)
    want = (NED, 45.0, -5.0, 2.0)
    for got in (vf.at(depth=50.0), vf.window(depth=(30.0, 60.0)),
                vf.intensity(), vf.reactive_intensity(), vf.isel(depth=0),
                vf.eval(depth=45.0)):
        assert got.orientation == want
        assert type(got.orientation) is tuple
    band = _band()
    tilted = _on_transect(band).to_north_east_down().rotate_axes(
        pitch_deg=3.0)
    assert tilted.intensity(average='band').orientation == (
        NED, 0.0, 3.0, 0.0)
    assert _trace(tilted).intensity(average='time').orientation == (
        NED, 0.0, 3.0, 0.0)


# ═══════════════════════════════════════════════════════════════════════════
# The medium at the sensors
# ═══════════════════════════════════════════════════════════════════════════

# ``Field.particle_velocity(env)`` records the density and sound speed of
# every cell it derives; the constructor takes them as ``density=`` and
# ``sound_speed=`` for a measured sensor. The record follows the data through
# every selection (one hook, ``VectorField._with_parts``), and is carried
# unchanged by every operation along time or frequency, every rotation and
# every intensity. It gives ``characteristic_impedance()`` (ρc of the
# medium), ``specific_impedance()`` (the field's own ``p / v`` per component),
# ``in_pressure_units()`` (``ρc·v``) and the environment-free
# ``energy_density()``, and it is saved with the vector.


#: Water sound speed (m/s) of the free fields, and its density in g/cm³.
C = 1500.0
WATER = uacpy.Environment(bathymetry=5000.0, ssp=C).water_density
#: The band of the traces: Δf = 5 Hz, a 0.2 s record at 2 kHz.
FS, DF = 2000.0, 5.0
BAND = np.arange(80.0, 120.0 + DF / 2, DF)
#: The transect of the north, east, down pins.
TRANSECT = ((45.0, -5.0), (45.0, -3.73))


def _env():
    """100 m of water whose speed rises from 1500 to 1520 m/s with range,
    over a half-space of 1700 m/s and 1.5 g/cm³: the water and the seabed
    cells, and a sound speed that varies along range."""
    ssp = SoundSpeedProfile(
        depths=[0.0, 100.0],
        sound_speed=[[1500.0, 1520.0], [1500.0, 1520.0]],
        ranges=[0.0, 10000.0])
    return uacpy.Environment(
        bathymetry=100.0, ssp=ssp, transect=TRANSECT,
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1700.0, density=1.5))


def _derived(frequencies=(100.0,), depths=np.arange(10.0, 141.0, 10.0),
             ranges=np.arange(1000.0, 5001.0, 500.0)):
    """The velocity ``Field.particle_velocity`` derives of the free field
    of a source over ``depths`` (water and seabed) and ``ranges``, on the
    range-dependent environment. The grid is coarse: the derivation says
    so, and the record is what these tests read."""
    source = uacpy.Source(depths=[20.0], frequencies=list(frequencies))
    field = free_field(source, uacpy.Receiver(depths=depths, ranges=ranges),
                       sound_speed=C).replace(transect=TRANSECT)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumericsWarning)
        return field.particle_velocity(_env())


def _traces(vf):
    """The traces of a burst through ``vf``, every cell on one record."""
    burst = np.hanning(64) * np.cos(2 * np.pi * 100.0 * np.arange(64) / FS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return vf.synthesize_time_series(source_waveform=burst,
                                         sample_rate=FS, t_start=0.0)


#: The seafloor depth (m) of :func:`_env` and of the rigid-bottom
#: environment of the tests below; a cell on it is water.
SEAFLOOR = 100.0
#: The seabed of :func:`_env`: density (g/cm³) and sound speed (m/s).
SEABED = (1.5, 1700.0)


def _media_at(vf, env=None, seabed=SEABED):
    """``(density, sound speed)`` of the cells ``vf`` holds, shaped over its
    position axes, worked out here from the numbers of the environment
    (:func:`_env` by default): down to the seafloor at :data:`SEAFLOOR`, a
    cell on it included, the water's density and its profile's speed at the
    cell (``ssp.sound_speed_at``); below it ``seabed``, ``(density,
    speed)``, NaN for a seabed with no geoacoustics."""
    env = env or _env()
    first = vf._first
    axes = [name for name in first.coords if name in ('depth', 'range')]

    def along(name):
        if name not in first.coords:
            return np.asarray(first.pinned[name], dtype=float)
        shape = [1] * len(axes)
        shape[axes.index(name)] = -1
        return np.reshape(first.coords[name], shape)

    depth, at_range = np.broadcast_arrays(along('depth'), along('range'))
    density = np.full(depth.shape, seabed[0])
    speed = np.full(depth.shape, seabed[1])
    for cell in np.ndindex(depth.shape):
        if depth[cell] <= SEAFLOOR:
            density[cell] = env.water_density
            speed[cell] = env.ssp.sound_speed_at(
                [depth[cell]], range=float(at_range[cell]))[0]
    return density, speed


def _assert_the_media_of_its_cells(vf, env=None, seabed=SEABED):
    """``vf`` records the medium of the cells it holds
    (:func:`_media_at`), exactly, on the shape of its position axes (NaN
    where a cell is in no medium)."""
    density, speed = _media_at(vf, env, seabed)
    np.testing.assert_array_equal(vf.density, density, strict=True)
    np.testing.assert_array_equal(vf.sound_speed, speed, strict=True)


def _plane_wave(declination=20.0, density=WATER, with_medium=True):
    """A plane wave going down at ``declination`` degrees, ``p =
    A·exp(−ik(r·cosθ + z·sinθ))`` at 100 Hz over depths [10, 20] and ranges
    [100, 110, 120], and ``v = p/(ρc)`` along its direction: the radial and
    vertical components are its projections. On the transect, so it turns to
    north, east and down."""
    depths, ranges = np.array([10.0, 20.0]), np.array([100.0, 110.0, 120.0])
    theta = np.radians(declination)
    k = 2 * np.pi * 100.0 / C
    z, r = np.meshgrid(depths, ranges, indexing='ij')
    p = 2.0 * np.exp(-1j * k * (r * np.cos(theta) + z * np.sin(theta)))
    rho_c = 1000.0 * density * C

    def part(values, kind):
        return Field(data=values, coords={'depth': depths, 'range': ranges},
                     pinned={'frequency': 100.0}, kind=kind,
                     transect=TRANSECT)

    medium = ({'density': density, 'sound_speed': C} if with_medium else {})
    return VectorField(
        {'pressure': part(p, 'pressure'),
         'radial': part(p * np.cos(theta) / rho_c, 'velocity_radial'),
         'vertical': part(p * np.sin(theta) / rho_c, 'velocity_vertical')},
        frame='cylindrical', **medium)


# ── medium: the record of a derived velocity ───────────────────────────────

def test_the_derived_velocity_records_the_media_of_its_cells():
    vf = _derived()
    _assert_the_media_of_its_cells(vf)
    assert vf.density.shape == (14, 9)
    # Water over the seabed: 1.027 g/cm³ down to the seafloor, 1.5 below,
    # and a sound speed that rises along range in the water.
    assert set(vf.density[:10].ravel()) == {WATER}
    assert set(vf.density[10:].ravel()) == {1.5}
    assert set(vf.sound_speed[10:].ravel()) == {1700.0}
    assert vf.sound_speed[0, 0] < vf.sound_speed[0, -1]


def test_a_range_first_field_records_the_media_of_its_cells():
    # A square grid, so a record laid over the axes in the wrong order keeps
    # its shape and only its values tell: the medium changes with depth (the
    # seafloor) and the sound speed with range.
    depths = np.arange(60.0, 141.0, 10.0)
    ranges = np.arange(1000.0, 5001.0, 500.0)
    source = uacpy.Source(depths=[20.0], frequencies=[100.0])
    field = free_field(source, uacpy.Receiver(depths=depths, ranges=ranges),
                       sound_speed=C)
    flipped = field.replace(data=field.data.T,
                            coords={'range': ranges, 'depth': depths})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumericsWarning)
        depth_first = field.particle_velocity(_env())
        range_first = flipped.particle_velocity(_env())
    assert range_first.axes == ['range', 'depth']
    np.testing.assert_array_equal(
        range_first.characteristic_impedance().data,
        depth_first.characteristic_impedance().data.T)
    _assert_the_media_of_its_cells(range_first)


def test_a_receiver_derivation_records_the_media_of_the_cells_it_derives():
    source = uacpy.Source(depths=[20.0], frequencies=[100.0])
    sensors = uacpy.Receiver(depths=[40.0, 120.0], ranges=[3000.0])
    h = C / 100.0 / 50.0
    grid = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)
    vf = free_field(source, grid, sound_speed=C).particle_velocity(
        _env(), receiver=sensors)
    _assert_the_media_of_its_cells(vf)
    np.testing.assert_array_equal(vf.density, [[WATER], [1.5]])
    np.testing.assert_array_equal(vf.sound_speed, [[1506.0], [1700.0]])


def test_a_cell_in_no_medium_records_none():
    rigid = uacpy.Environment(
        bathymetry=100.0, ssp=C,
        bottom=BoundaryProperties(acoustic_type='rigid'))
    source = uacpy.Source(depths=[20.0], frequencies=[100.0])
    field = free_field(source, uacpy.Receiver(
        depths=[50.0, 90.0, 120.0], ranges=[1000.0, 1100.0, 1200.0]),
        sound_speed=C)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        vf = field.particle_velocity(rigid)
    assert np.all(np.isnan(vf.density[2])) and np.all(
        np.isnan(vf.sound_speed[2]))
    assert np.all(np.isfinite(vf.density[:2]))
    _assert_the_media_of_its_cells(vf, rigid, seabed=(np.nan, np.nan))


def test_the_record_is_over_the_position_axes_not_frequency_or_time():
    band = _derived(frequencies=BAND[:3])
    assert band.axes == ['depth', 'range', 'frequency']
    assert band.density.shape == (14, 9)
    assert _traces(band).density.shape == (14, 9)


# ── medium: the constructor ────────────────────────────────────────────────

def _parts(order=('depth', 'range')):
    axes = {'depth': np.array([10.0, 30.0, 50.0]),
            'range': np.array([100.0, 200.0])}
    coords = {name: axes[name] for name in order}
    shape = tuple(len(v) for v in coords.values())

    def part(kind):
        return Field(data=np.ones(shape, dtype=complex), coords=coords,
                     pinned={'frequency': 100.0}, kind=kind)

    return {'pressure': part('pressure'), 'radial': part('velocity_radial'),
            'vertical': part('velocity_vertical')}


def test_a_sensor_states_its_medium_with_one_number_each():
    vf = VectorField(_parts(), frame='cylindrical', density=1.025,
                     sound_speed=1500.0)
    np.testing.assert_array_equal(vf.density, np.full((3, 2), 1.025))
    np.testing.assert_array_equal(vf.sound_speed, np.full((3, 2), 1500.0))
    np.testing.assert_allclose(vf.characteristic_impedance().data,
                               1000 * 1.025 * 1500.0, rtol=1e-15)


def test_a_medium_is_given_per_cell_in_the_order_of_the_position_axes():
    rho = np.array([[1.0, 1.1], [1.2, 1.3], [1.4, 1.5]])
    by_depth = VectorField(_parts(), frame='cylindrical', density=rho,
                           sound_speed=1500.0)
    np.testing.assert_array_equal(by_depth.density, rho)
    flipped = VectorField(_parts(('range', 'depth')), frame='cylindrical',
                          density=rho.T, sound_speed=1500.0)
    np.testing.assert_array_equal(flipped.density, rho.T)
    column = VectorField(_parts(), frame='cylindrical',
                         density=np.array([[1.0], [1.2], [1.4]]),
                         sound_speed=1500.0)
    np.testing.assert_array_equal(column.density[:, 1], [1.0, 1.2, 1.4])


def test_a_pinned_position_is_no_axis_of_the_record():
    vf = VectorField(_parts(), frame='cylindrical', density=1.0,
                     sound_speed=1500.0).at(depth=30.0)
    assert vf.density.shape == (2,)
    one = vf.at(range=200.0)
    assert one.density.shape == ()
    assert one.characteristic_impedance().data.shape == ()


def test_a_medium_is_a_number_the_vector_cannot_misread():
    vf = VectorField(_parts(), frame='cylindrical',
                     density=np.nan, sound_speed=np.nan)
    assert np.all(np.isnan(vf.density))
    assert vf.density.dtype == float


_BAD_MEDIA = {
    'density alone': (dict(density=1.0), 'vector.medium_incomplete',
                      'sound_speed'),
    'sound speed alone': (dict(sound_speed=1500.0),
                          'vector.medium_incomplete', 'density'),
    'zero density': (dict(density=0.0, sound_speed=1500.0),
                     'value.not_positive', 'density'),
    'negative speed': (dict(density=1.0, sound_speed=-1500.0),
                       'value.not_positive', 'sound_speed'),
    'infinite speed': (dict(density=1.0, sound_speed=np.inf),
                       'value.not_finite', 'sound_speed'),
    'a bool': (dict(density=True, sound_speed=1500.0),
               'value.not_a_number', 'density'),
    'text': (dict(density=1.0, sound_speed='fast'),
             'value.not_a_number', 'sound_speed'),
    'complex': (dict(density=1.0 + 1j, sound_speed=1500.0),
                'value.not_a_number', 'density'),
    'a density in kg/m3': (dict(density=1025.0, sound_speed=1500.0),
                           'velocity.density_units', 'density'),
    'a medium of another shape': (
        dict(density=np.ones(4), sound_speed=1500.0),
        'velocity.shape_mismatch', 'density'),
    'a sound speed of another shape': (
        dict(density=1.0, sound_speed=np.ones((3, 3))),
        'velocity.shape_mismatch', 'sound_speed'),
}


@pytest.mark.parametrize('medium, code, parameter',
                         list(_BAD_MEDIA.values()), ids=list(_BAD_MEDIA))
def test_a_medium_that_is_not_one_is_refused(medium, code, parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(_parts(), frame='cylindrical', **medium)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter
    assert str(excinfo.value).startswith('VectorField')


def test_a_bad_medium_value_is_located_in_the_array_given():
    """A NaN cell before it does not move the index the refusal names."""
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(_parts(), frame='cylindrical',
                    density=[[np.nan, 1.0], [1.0, 1.0], [1.0, -1.0]],
                    sound_speed=1500.0)
    assert excinfo.value.code == 'value.not_positive'
    assert excinfo.value.parameter == 'density'
    assert 'flat index 5 of 6' in str(excinfo.value)


# ── medium: the record follows the data through one hook ───────────────────

def test_isel_selects_the_medium_it_selects_of_the_data():
    vf = _derived()
    for call in (dict(depth=3), dict(range=2), dict(depth=-2, range=4),
                 dict(depth=12)):
        cut = vf.isel(**call)
        _assert_the_media_of_its_cells(cut)
        assert cut.density.shape == tuple(
            cut._first.coords[n].size for n in cut._first.coords
            if n in ('depth', 'range'))


def test_at_takes_the_medium_of_the_nearest_sample():
    vf = _derived()
    for call in (dict(depth=40.0, range=3000.0), dict(depth=120.0),
                 dict(range=4500.0), dict(depth=104.0, range=3100.0),
                 dict(depth=96.0, range=3900.0)):
        _assert_the_media_of_its_cells(vf.at(**call))


def test_an_off_grid_at_keeps_the_medium_of_the_sample_it_returned():
    vf = _derived()
    with pytest.warns(FallbackWarning, match='outside'):
        edge = vf.at(depth=400.0, range=3000.0)
    assert edge._first.pinned['depth'] == 140.0
    _assert_the_media_of_its_cells(edge)
    assert float(edge.density) == 1.5
    with pytest.warns(FallbackWarning) as record:
        vf.at(depth=400.0)
    assert len(record) == 1


def test_window_keeps_the_medium_of_the_cells_it_keeps():
    vf = _derived()
    cut = vf.window(depth=(50.0, 110.0), range=(2000.0, 3000.0))
    assert cut.coords['depth'].size == 7
    _assert_the_media_of_its_cells(cut)
    _assert_the_media_of_its_cells(vf.window(depth=(95.0, None)))


def test_reindex_holds_no_medium_at_the_labels_it_adds():
    vf = _derived()
    depths = np.concatenate([vf.coords['depth'], [150.0]])
    wider = vf.reindex(depth=depths)
    np.testing.assert_array_equal(wider.density[:-1], vf.density)
    np.testing.assert_array_equal(wider.sound_speed[:-1], vf.sound_speed)
    assert np.all(np.isnan(wider.density[-1]))
    assert np.all(np.isnan(wider.sound_speed[-1]))
    both = vf.reindex(depth=depths, range=np.append(vf.coords['range'], 0.0))
    np.testing.assert_array_equal(both.density[:-1, :-1], vf.density)
    assert np.all(np.isnan(both.density[:, -1]))
    # An added cell is in no medium: its data are NaN, its ρc is NaN.
    assert np.all(np.isnan(wider.characteristic_impedance().data[-1]))


def test_eval_takes_the_medium_of_the_nearest_cell_never_a_blend():
    vf = _derived()
    for depth in (103.0, 107.0, 98.0, 62.0):
        got = vf.eval(depth=depth, range=3130.0)
        nearest = vf.at(depth=depth, range=3130.0)
        assert float(got.density) == float(nearest.density)
        assert float(got.sound_speed) == float(nearest.sound_speed)
        assert float(got.density) in (WATER, 1.5)
    # Across the seafloor the two cells differ, and the data are blended.
    assert float(vf.eval(depth=103.0, range=3000.0).density) == WATER
    assert float(vf.eval(depth=107.0, range=3000.0).density) == 1.5
    between = float(vf.eval(depth=105.0, range=3000.0).density)
    assert between in (WATER, 1.5)
    _assert_the_media_of_its_cells(vf.eval(depth=45.0))
    with pytest.warns(FallbackWarning) as record:
        vf.eval(depth=45.0, range=9000.0)
    assert sum(w.category is FallbackWarning for w in record) == 1


def test_masking_below_the_seafloor_keeps_every_cell_with_its_medium():
    vf = _derived()
    masked = vf.mask_below_seafloor(_env())
    assert np.all(np.isnan(masked.radial.data[10:]))
    np.testing.assert_array_equal(masked.density, vf.density)
    np.testing.assert_array_equal(masked.sound_speed, vf.sound_speed)
    _assert_the_media_of_its_cells(masked)


def test_a_selection_that_names_no_position_leaves_the_record_alone():
    vf = _derived(frequencies=BAND[:3])
    for cut in (vf.at(frequency=85.0), vf.isel(frequency=1),
                vf.window(frequency=(80.0, 85.0))):
        np.testing.assert_array_equal(cut.density, vf.density)
        np.testing.assert_array_equal(cut.sound_speed, vf.sound_speed)


def test_an_extraction_the_hook_does_not_know_is_refused_not_misread():
    # A derived vector whose position axes changed without a named
    # selection has a record of the wrong shape.
    vf = _derived()
    cut = {name: part.isel(depth=0) for name, part in vf.parts.items()}
    with pytest.raises(ConfigurationError) as excinfo:
        vf._with_parts(cut)
    assert excinfo.value.code == 'velocity.shape_mismatch'
    assert excinfo.value.parameter == 'density'


def test_the_record_is_carried_along_frequency_and_time():
    vf = _derived(frequencies=BAND)
    traces = _traces(vf)
    for derived in (
            vf.window(frequency=(85.0, 110.0)),
            vf.remove_delay(sound_speed=C), vf.intensity(average='band'),
            vf.reactive_intensity(), traces, traces.window(time=(0.0, 0.1)),
            traces.shift(time=0.05), traces.intensity(average='time'),
            traces.intensity(), vf.at(frequency=100.0).intensity()):
        np.testing.assert_array_equal(derived.density, vf.density)
        np.testing.assert_array_equal(derived.sound_speed, vf.sound_speed)


def test_a_trace_of_one_sensor_takes_the_medium_of_its_cell():
    vf = _derived(frequencies=BAND)
    burst = np.hanning(64) * np.cos(2 * np.pi * 100.0 * np.arange(64) / FS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for depth, rho in ((40.0, WATER), (120.0, 1.5)):
            one = vf.to_time_trace(depth=depth, range=3000.0,
                                   source_waveform=burst, sample_rate=FS)
            _assert_the_media_of_its_cells(one)
            assert float(one.density) == rho
        near = vf.to_time_trace(depth=101.0, range=3120.0,
                                source_waveform=burst, sample_rate=FS)
    _assert_the_media_of_its_cells(near)


def test_the_rotations_carry_the_record():
    vf = _derived()
    for turned in (vf.to_sensor_axes(30.0), vf.to_north_east_down(),
                   vf.rotate_axes(yaw_deg=20.0, pitch_deg=5.0, roll_deg=-3.0),
                   vf.to_north_east_down().to_sensor_axes(10.0),
                   vf.to_sensor_axes(30.0).rotate_axes(pitch_deg=10.0)):
        np.testing.assert_array_equal(turned.density, vf.density)
        np.testing.assert_array_equal(turned.sound_speed, vf.sound_speed)
        _assert_the_media_of_its_cells(turned)


def test_superpose_carries_the_record():
    source = uacpy.Source(depths=[20.0, 30.0], frequencies=[100.0])
    field = free_field(source, uacpy.Receiver(
        depths=np.arange(10.0, 141.0, 10.0),
        ranges=np.arange(1000.0, 5001.0, 500.0)), sound_speed=C)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumericsWarning)
        vf = field.particle_velocity(_env())
    both = vf.superpose()
    np.testing.assert_array_equal(both.density, vf.density)
    _assert_the_media_of_its_cells(both)
    _assert_the_media_of_its_cells(vf.isel(source_depth=1))


def test_the_derived_vectors_of_a_cut_carry_the_cut_record():
    vf = _derived()
    cut = vf.window(depth=(80.0, 130.0)).at(range=3000.0)
    for derived in (cut.intensity(), cut.to_sensor_axes(10.0),
                    cut.in_pressure_units(),
                    cut.intensity().at(depth=100.0)):
        _assert_the_media_of_its_cells(derived)


def test_copy_deepcopy_and_pickle_carry_the_record():
    vf = _derived().at(range=3000.0)
    for kept in (copy.copy(vf), copy.deepcopy(vf),
                 pickle.loads(pickle.dumps(vf))):
        np.testing.assert_array_equal(kept.density, vf.density)
        np.testing.assert_array_equal(kept.sound_speed, vf.sound_speed)
    assert copy.deepcopy(vf)._density is not vf._density


def test_a_single_sensor_keeps_its_own_local_medium():
    vf = _derived()
    water, seabed = vf.at(depth=40.0, range=3000.0), vf.at(depth=120.0,
                                                           range=3000.0)
    assert float(water.density) == WATER
    assert float(water.sound_speed) == 1506.0
    assert float(seabed.density) == 1.5
    assert float(seabed.sound_speed) == 1700.0
    np.testing.assert_allclose(water.characteristic_impedance().data,
                               1000 * WATER * 1506.0, rtol=1e-15)
    np.testing.assert_allclose(seabed.characteristic_impedance().data,
                               1000 * 1.5 * 1700.0, rtol=1e-15)


# ── medium: characteristic_impedance ───────────────────────────────────────

def test_the_characteristic_impedance_is_the_rho_c_of_every_cell():
    vf = _derived()
    z = vf.characteristic_impedance()
    assert isinstance(z, Field)
    assert (z.kind, z.unit) == ('characteristic_impedance', 'Pa·s/m')
    assert z.axes == ['depth', 'range']
    np.testing.assert_array_equal(z.coords['depth'], vf.coords['depth'])
    np.testing.assert_allclose(z.data, 1000.0 * vf.density * vf.sound_speed,
                               rtol=1e-15)
    assert not z.is_complex
    assert z.pinned == {'frequency': 100.0} or 'frequency' not in z.pinned
    # A property of the medium: it is no function of the data.
    np.testing.assert_array_equal(vf.window(depth=(10.0, 60.0))
                                  .characteristic_impedance().data,
                                  z.data[:6])


def test_the_characteristic_impedance_of_a_band_has_the_position_axes_only():
    z = _derived(frequencies=BAND[:3]).characteristic_impedance()
    assert z.axes == ['depth', 'range']
    assert 'frequency' not in z.pinned


def test_the_characteristic_impedance_jumps_across_the_seafloor():
    z = _derived().characteristic_impedance()
    assert z.data[9, 0] == pytest.approx(1000 * WATER * 1502.0, rel=2e-3)
    assert z.data[10, 0] == 1000 * 1.5 * 1700.0


# ── medium: in_pressure_units ──────────────────────────────────────────────

def test_in_pressure_units_is_rho_c_times_the_velocity_cell_by_cell():
    vf = _derived()
    q = vf.in_pressure_units()
    assert q.quantity == 'rho_c_velocity' and q.frame == 'cylindrical'
    factor = 1000.0 * vf.density * vf.sound_speed
    for name in ('radial', 'vertical'):
        part = q.parts[name]
        assert (part.kind, part.unit) == (f'rho_c_velocity_{name}', 'Pa')
        np.testing.assert_allclose(part.data, factor * vf.parts[name].data,
                                   rtol=1e-15)
        assert part.coords.keys() == vf.parts[name].coords.keys()
    assert q.pressure is vf.pressure
    np.testing.assert_array_equal(q.density, vf.density)


@pytest.mark.parametrize('turn', [
    lambda vf: vf.to_sensor_axes(30.0),
    lambda vf: vf.to_north_east_down(),
    lambda vf: vf.rotate_axes(yaw_deg=25.0, pitch_deg=8.0, roll_deg=-4.0),
], ids=['bearing', 'north_east_down', 'attitude'])
def test_scaling_before_or_after_a_rotation_gives_the_same_numbers(turn):
    vf = _derived()
    scaled_after = turn(vf).in_pressure_units()
    scaled_before = turn(vf.in_pressure_units())
    assert scaled_before.orientation == scaled_after.orientation
    assert scaled_before.quantity == 'rho_c_velocity'
    for name in ('x', 'y', 'z'):
        np.testing.assert_allclose(scaled_before.parts[name].data,
                                   scaled_after.parts[name].data,
                                   rtol=1e-14, atol=0)
        assert scaled_before.parts[name].kind == f'rho_c_velocity_{name}'
        assert scaled_before.parts[name].unit == 'Pa'


def test_in_pressure_units_works_on_real_traces():
    vf = _derived(frequencies=BAND)
    traces = _traces(vf)
    q = traces.in_pressure_units()
    np.testing.assert_allclose(
        q.radial.data, (1000.0 * vf.density * vf.sound_speed)[
            ..., None] * traces.radial.data, rtol=1e-15)
    assert not q.radial.is_complex


def test_the_length_of_a_velocity_in_pressure_units_is_a_pressure_scale():
    q = _derived().in_pressure_units()
    length = q.norm()
    assert (length.kind, length.unit) == ('rho_c_velocity_magnitude', 'Pa')
    np.testing.assert_allclose(
        length.data, 1000.0 * q.density * q.sound_speed
        * _derived().norm().data, rtol=1e-14)


_NOT_A_VELOCITY = {
    'an intensity': lambda vf: vf.intensity(),
    'a velocity already in pressure units': lambda vf: (
        vf.in_pressure_units()),
}


@pytest.mark.parametrize('make', list(_NOT_A_VELOCITY.values()),
                         ids=list(_NOT_A_VELOCITY))
def test_only_a_velocity_is_taken_to_pressure_units(make):
    vf = _derived()
    with pytest.raises(ConfigurationError) as excinfo:
        make(vf).in_pressure_units()
    assert excinfo.value.code == 'vector.not_a_velocity'
    assert excinfo.value.parameter == 'quantity'
    assert str(excinfo.value).startswith('VectorField.in_pressure_units')
    assert excinfo.value.remediation


def test_the_refusal_says_which_vector_it_was_given():
    vf = _derived()
    with pytest.raises(ConfigurationError) as excinfo:
        vf.intensity().in_pressure_units()
    assert excinfo.value.code == 'vector.not_a_velocity'
    assert 'an intensity' in str(excinfo.value)
    with pytest.raises(ConfigurationError) as excinfo:
        vf.in_pressure_units().in_pressure_units()
    assert 'pressure units' in str(excinfo.value)
    assert 'already in it' in str(excinfo.value)
    assert excinfo.value.code == 'vector.not_a_velocity'
    assert excinfo.value.parameter == 'quantity'


def test_a_vector_of_levels_has_no_pressure_units():
    vf = _derived()
    levels = VectorField({name: part.to_dB()
                          for name, part in vf.parts.items()},
                         frame='cylindrical', density=vf.density,
                         sound_speed=vf.sound_speed)
    with pytest.raises(ConfigurationError) as excinfo:
        levels.in_pressure_units()
    assert excinfo.value.code == 'vector.level_not_scaled'
    assert excinfo.value.parameter == 'parts'


def test_the_vector_operations_that_need_a_velocity_refuse_pressure_units():
    q = _derived().in_pressure_units()
    for call in (q.intensity, q.reactive_intensity, q.energy_density,
                 q.specific_impedance):
        with pytest.raises(ConfigurationError) as excinfo:
            call()
        assert excinfo.value.code == 'vector.not_a_velocity'
        assert excinfo.value.parameter == 'quantity'
        assert str(excinfo.value).startswith('VectorField.')
    # What is linear in the velocity still works: a sum of sources.
    for derived in (q.at(depth=40.0), q.window(depth=(10.0, 50.0)),
                    q.to_sensor_axes(10.0).norm()):
        assert derived is not None


# ── medium: no medium on record ────────────────────────────────────────────

_NO_MEDIUM = {
    'characteristic_impedance': lambda vf: vf.characteristic_impedance(),
    'in_pressure_units': lambda vf: vf.in_pressure_units(),
    'energy_density': lambda vf: vf.energy_density(),
}


@pytest.mark.parametrize('call', list(_NO_MEDIUM.values()),
                         ids=list(_NO_MEDIUM))
def test_a_vector_with_no_medium_is_refused_where_it_is_needed(call):
    vf = _plane_wave(with_medium=False)
    with pytest.raises(ConfigurationError) as excinfo:
        call(vf)
    assert excinfo.value.code == 'vector.no_medium'
    assert excinfo.value.parameter == 'density'
    assert 'density=' in excinfo.value.remediation
    assert 'particle_velocity' in excinfo.value.remediation
    assert str(excinfo.value).startswith('VectorField.')


def test_a_vector_with_no_medium_takes_every_operation_that_needs_none():
    vf = _plane_wave(with_medium=False)
    assert vf.density is None and vf.sound_speed is None
    vf.at(depth=10.0).intensity()
    vf.to_sensor_axes(10.0).norm()
    vf.specific_impedance()


# ── medium: specific_impedance ─────────────────────────────────────────────

def test_a_plane_wave_has_the_characteristic_impedance_along_its_direction():
    # p/v_r = ρc/cos θ for a plane wave at θ to the radial axis, the
    # documented case where the ratio is not ρc.
    for declination in (0.0, 20.0, 60.0):
        vf = _plane_wave(declination)
        z = vf.specific_impedance()
        rho_c = vf.characteristic_impedance().data
        np.testing.assert_allclose(
            z['radial'].data, rho_c / np.cos(np.radians(declination)),
            rtol=1e-12)
        if declination:
            np.testing.assert_allclose(
                z['vertical'].data, rho_c / np.sin(np.radians(declination)),
                rtol=1e-12)
    flat = _plane_wave(0.0).specific_impedance()
    np.testing.assert_allclose(flat['radial'].data,
                               1000.0 * WATER * C, rtol=1e-12)


def test_the_plane_wave_check_is_one_on_every_axes():
    # abs(p) / norm(ρc·v) = √(e_p/e_k) = 1 for one plane wave, whatever
    # the axes: cylindrical, rotated or north, east, down (Fahy, Sound
    # Intensity, §4.4, p.55).
    for declination in (0.0, 20.0, 75.0):
        vf = _plane_wave(declination)
        for axes in (vf, vf.to_sensor_axes(30.0),
                     vf.rotate_axes(yaw_deg=40.0, pitch_deg=15.0,
                                    roll_deg=-25.0),
                     vf.to_north_east_down()):
            check = (np.abs(axes.pressure.data)
                     / axes.in_pressure_units().norm().data)
            np.testing.assert_allclose(check, 1.0, rtol=1e-12)


def _spherical(frequency, depths, ranges, source_depth=40.0):
    """The free field of a source and the velocity derived on a λ/100
    stencil about sensors at ``depths`` × ``ranges``."""
    sensors = uacpy.Receiver(depths=depths, ranges=ranges)
    h = C / frequency / 100.0
    grid = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)
    source = uacpy.Source(depths=[source_depth], frequencies=[frequency])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumericsWarning)
        return free_field(source, grid, sound_speed=C).particle_velocity(
            uacpy.Environment(bathymetry=5000.0, ssp=C), receiver=sensors)


def test_a_spherical_wave_gives_rho_c_j_k_r_over_one_plus_j_k_r():
    # Garrett, Understanding Acoustics, §12.2.1, Eq. 12.13, p.581: the
    # specific impedance of the outgoing spherical wave, along R. At the
    # source's depth the radial axis is R. The stencil reads (kh)²/6 low.
    frequency = 25.0
    k = 2 * np.pi * frequency / C
    ranges = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
    vf = _spherical(frequency, [40.0], ranges)
    z = vf.specific_impedance()['radial'].data[0]
    kr = k * ranges
    want = 1000.0 * WATER * C * 1j * kr / (1 + 1j * kr)
    np.testing.assert_allclose(z, want, rtol=5e-3)
    # In the near field it is nowhere near ρc: the phase leads by 90°.
    assert abs(z[0] / (1000.0 * WATER * C)) < 0.8
    assert np.angle(z[0]) > np.radians(40.0)


def test_the_spherical_ratio_tends_to_rho_c_at_large_kr():
    frequency = 25.0
    k = 2 * np.pi * frequency / C
    ranges = np.array([1000.0, 3000.0])
    z = _spherical(frequency, [40.0], ranges).specific_impedance()[
        'radial'].data
    np.testing.assert_allclose(np.abs(z[0]) / (1000.0 * WATER * C), 1.0,
                               atol=8e-4)
    assert (k * ranges).min() > 100.0


def test_the_pressure_check_is_the_near_field_factor_of_a_spherical_wave():
    # |p| / |ρc v| = kR/√(1 + (kR)²): below 1 in the near field, 1 far out.
    frequency = 25.0
    k = 2 * np.pi * frequency / C
    ranges = np.array([10.0, 30.0, 100.0, 1000.0])
    vf = _spherical(frequency, [40.0, 90.0], ranges)
    check = np.abs(vf.pressure.data) / vf.in_pressure_units().norm().data
    z = (np.array([40.0, 90.0])[:, None] - 40.0)
    big_r = np.hypot(z, ranges[None, :])
    np.testing.assert_allclose(
        check, k * big_r / np.sqrt(1 + (k * big_r) ** 2), rtol=3e-3)
    assert check[0, 0] < 0.8 and check[0, -1] > 0.999


def test_a_velocity_of_zero_gives_inf_or_nan_with_no_numpy_warning():
    vf = _plane_wave(0.0)
    parts = {name: part.replace(data=np.where(
                 np.arange(part.data.size).reshape(part.data.shape) % 2,
                 part.data, 0.0))
             for name, part in vf.parts.items() if name != 'pressure'}
    zero = VectorField({'pressure': vf.pressure, **parts},
                       frame='cylindrical', density=WATER, sound_speed=C)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        z = zero.specific_impedance()
    assert not record, [str(w.message) for w in record]
    held = zero.radial.data == 0
    assert held.any() and not held.all()
    assert not np.any(np.isfinite(z['radial'].data[held]))
    assert np.all(np.isfinite(z['radial'].data[~held]))
    both = VectorField(
        {'pressure': vf.pressure,
         'radial': vf.radial.replace(data=np.zeros((2, 3), complex)),
         'vertical': vf.vertical.replace(data=np.zeros((2, 3), complex))},
        frame='cylindrical')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        z = both.specific_impedance()
    assert not record
    assert not np.any(np.isfinite(z['vertical'].data))


def test_the_specific_impedance_is_one_field_per_component():
    """A ratio per component is no vector: one Field each, on the
    velocity's axes, which selects as any Field does."""
    vf = _derived()
    z = vf.specific_impedance()
    assert list(z) == ['radial', 'vertical']
    for name, part in z.items():
        assert isinstance(part, Field)
        assert (part.kind, part.unit) == (f'specific_impedance_{name}',
                                          'Pa·s/m')
        assert part.is_complex
        assert part.coords.keys() == vf.parts[name].coords.keys()
        with np.errstate(all='ignore'):
            np.testing.assert_allclose(part.data,
                                       vf.pressure.data / vf.parts[name].data,
                                       rtol=1e-15)
    assert z['radial'].at(depth=40.0, range=3000.0).data.shape == ()


def test_only_a_cylindrical_vector_has_a_specific_impedance():
    vf = _derived()
    for turned in (vf.to_sensor_axes(10.0), vf.to_north_east_down(),
                   vf.rotate_axes(pitch_deg=5.0)):
        with pytest.raises(ConfigurationError) as excinfo:
            turned.specific_impedance()
        assert excinfo.value.code == 'vector.not_cylindrical'
        assert excinfo.value.parameter == 'frame'
        assert 'ρc/cos θ' in str(excinfo.value)
        assert 'not ρc' in str(excinfo.value)
        assert 'in_pressure_units' in excinfo.value.remediation
    measured = VectorField(
        {'pressure': vf.pressure,
         **{name: part.replace(kind=f'velocity_{name}')
            for name, part in zip('xyz', (vf.radial, vf.radial,
                                          vf.vertical))}},
        frame='sensor', density=vf.density, sound_speed=vf.sound_speed)
    with pytest.raises(ConfigurationError) as excinfo:
        measured.specific_impedance()
    assert excinfo.value.code == 'vector.not_cylindrical'
    assert excinfo.value.parameter == 'frame'


def test_a_specific_impedance_needs_a_velocity_beside_its_pressure_spectrum():
    vf = _derived(frequencies=BAND)
    with pytest.raises(ConfigurationError) as excinfo:
        vf.intensity().specific_impedance()
    assert excinfo.value.code == 'vector.not_a_velocity'
    assert excinfo.value.parameter == 'quantity'
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField({'radial': vf.radial, 'vertical': vf.vertical},
                    frame='cylindrical').specific_impedance()
    assert excinfo.value.code == 'vector.no_pressure'
    assert excinfo.value.parameter == 'parts'
    with pytest.raises(ConfigurationError) as excinfo:
        _traces(vf).at(time=0.05).specific_impedance()
    assert excinfo.value.code == 'vector.not_a_spectrum'
    assert excinfo.value.parameter == 'parts'
    assert 'one instant' in str(excinfo.value)
    levels = VectorField({name: part.to_dB()
                          for name, part in vf.parts.items()},
                         frame='cylindrical')
    with pytest.raises(ConfigurationError) as excinfo:
        levels.specific_impedance()
    assert excinfo.value.code == 'vector.not_a_spectrum'
    assert excinfo.value.parameter == 'parts'
    assert 'levels' in str(excinfo.value)
    real = VectorField({name: part.replace(data=np.abs(part.data))
                        for name, part in vf.parts.items()},
                       frame='cylindrical')
    with pytest.raises(ConfigurationError) as excinfo:
        real.specific_impedance()
    assert excinfo.value.code == 'vector.not_a_spectrum'
    assert excinfo.value.parameter == 'parts'


def test_the_phase_of_a_spherical_wave_is_pi_over_two_minus_atan_kr():
    # p/v_R = ρc·jkr/(1 + jkr): arg = π/2 − atan(kr), π/4 at kr = 1.
    frequency = 25.0
    k = 2 * np.pi * frequency / C
    ranges = np.array([1 / k, 3 / k, 30 / k])
    z = _spherical(frequency, [40.0], ranges).specific_impedance()
    phase = np.angle(z['radial'].data[0])
    np.testing.assert_allclose(phase, np.pi / 2 - np.arctan(k * ranges),
                               atol=2e-3)
    assert abs(phase[0] - np.pi / 4) < 2e-3


# ── medium: the specific impedance of traces ───────────────────────────────

#: Δf = 2 Hz and a sample rate that is a whole multiple of it: the record
#: resolves the grid's lines.
TRACE_FS, TRACE_DF = 1000.0, 2.0
TRACE_BAND = np.arange(40.0, 200.0 + TRACE_DF / 2, TRACE_DF)


def _spherical_traces(ranges=(100.0, 200.0), range_at=100.0):
    """The velocity of a point source at the sensors' depth over a broadband
    grid, and its traces at one cell for a 60-180 Hz chirp."""
    from uacpy.acoustic_signal import lfm_chirp
    vf = _spherical_band(TRACE_BAND, [40.0], list(ranges))
    chirp = lfm_chirp(60.0, 180.0, 0.05, sample_rate=TRACE_FS)[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        traces = vf.to_time_trace(sample_rate=TRACE_FS,
                                  source_waveform=chirp, depth=40.0,
                                  range=range_at)
    return vf, traces


def _spherical_band(frequencies, depths, ranges, source_depth=40.0):
    """:func:`_spherical` of a band, the stencil sized for 100 Hz."""
    sensors = uacpy.Receiver(depths=depths, ranges=ranges)
    h = C / 100.0 / 100.0
    grid = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)
    source = uacpy.Source(depths=[source_depth],
                          frequencies=list(frequencies))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumericsWarning)
        return free_field(source, grid, sound_speed=C).particle_velocity(
            uacpy.Environment(bathymetry=5000.0, ssp=C), receiver=sensors)


def _recording(t, pressure, radial, vertical):
    """Cylindrical traces of plain arrays on the time axis ``t``, at one
    sensor."""
    def part(values, kind):
        return Field(data=values, coords={'time': t},
                     pinned={'depth': 40.0, 'range': 100.0}, kind=kind)
    return VectorField({'pressure': part(pressure, 'pressure'),
                        'radial': part(radial, 'velocity_radial'),
                        'vertical': part(vertical, 'velocity_vertical')},
                       frame='cylindrical')


def test_the_impedance_of_traces_is_a_spherical_waves_in_the_chirps_band():
    # Garrett, Understanding Acoustics, §12.2.1, Eq. 12.13, p.581; the
    # source waveform cancels in p/v. The 1/100 wavelength stencil reads
    # (kh)²/6 low, at 100 Hz of the order 1e-5; the pin allows 1e-2.
    _, traces = _spherical_traces()
    z = traces.specific_impedance()['radial']
    f = z.coords['frequency']
    k = 2 * np.pi * f / C
    expected = 1000.0 * WATER * C * 1j * k * 100.0 / (1 + 1j * k * 100.0)
    band = (f >= 60.0) & (f <= 180.0)
    np.testing.assert_allclose(z.data.ravel()[band], expected[band],
                               rtol=1e-2)
    assert np.all(np.angle(z.data.ravel()[band]) > 0.0)


def test_the_impedance_of_traces_agrees_with_that_of_the_spectrum():
    vf, traces = _spherical_traces()
    ztraces = traces.specific_impedance()['radial']
    zspectrum = vf.at(range=100.0).specific_impedance()['radial']
    kept = np.isin(np.round(ztraces.coords['frequency'], 6),
                   np.round(zspectrum.coords['frequency'], 6))
    assert kept.sum() == zspectrum.coords['frequency'].size
    np.testing.assert_allclose(ztraces.data.ravel()[kept],
                               zspectrum.data.ravel(), rtol=1e-9)


def test_the_impedance_of_traces_is_on_the_record_bins_without_dc():
    _, traces = _spherical_traces()
    z = traces.specific_impedance()
    count = traces.pressure.coords['time'].size
    bins = np.fft.rfftfreq(count, 1.0 / TRACE_FS)[1:]
    for name, part in z.items():
        np.testing.assert_allclose(part.coords['frequency'], bins)
        assert (part.kind, part.unit) == (f'specific_impedance_{name}',
                                          'Pa·s/m')


@pytest.mark.parametrize('reduction_speed', [None, 1500.0],
                         ids=['absolute_time', 'reduced_time'])
def test_the_impedance_of_traces_is_the_ratio_of_their_spectra(
        reduction_speed):
    # The ratios are those of the bare rfft, in which the record's start
    # and the reduced time cancel.
    t = 0.25 + np.arange(200) / TRACE_FS
    pressure, radial, vertical = np.random.default_rng(3).standard_normal(
        (3, t.size))
    traces = _recording(t, pressure, radial, vertical)
    if reduction_speed is not None:
        traces = VectorField(
            {name: part.replace(reduction_speed=reduction_speed)
             for name, part in traces._parts.items()}, frame='cylindrical')
    z = traces.specific_impedance()
    np.testing.assert_allclose(
        z['radial'].data.ravel(),
        np.fft.rfft(pressure)[1:] / np.fft.rfft(radial)[1:], rtol=1e-9)
    np.testing.assert_allclose(
        z['vertical'].data.ravel(),
        np.fft.rfft(pressure)[1:] / np.fft.rfft(vertical)[1:], rtol=1e-9)


def test_the_impedance_of_traces_keeps_every_other_axis():
    vf = _spherical_band(TRACE_BAND, [40.0, 60.0], [100.0, 200.0])
    from uacpy.acoustic_signal import lfm_chirp
    chirp = lfm_chirp(60.0, 180.0, 0.05, sample_rate=TRACE_FS)[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        traces = vf.synthesize_time_series(source_waveform=chirp,
                                           sample_rate=TRACE_FS)
    z = traces.specific_impedance()['radial']
    assert list(z.coords) == ['depth', 'range', 'frequency']
    assert z.data.shape == (2, 2, traces.pressure.coords['time'].size // 2)
    np.testing.assert_array_equal(z.coords['depth'], [40.0, 60.0])
    one = traces.at(depth=60.0, range=200.0).specific_impedance()['radial']
    np.testing.assert_allclose(one.data.ravel(), z.at(
        depth=60.0, range=200.0).data.ravel(), rtol=1e-12)


def test_the_impedance_of_a_gated_arrival_is_that_of_its_own_wave():
    # Two plane waves, 20° and 60° above the horizontal, 0.1 s apart, one
    # pulse: the radial ratio of one wave is ρc/cos θ (Fahy, Sound
    # Intensity, §3.7.3, p.39); a record holding both is a mixture.
    rho_c = 1000.0 * WATER * C
    t = np.arange(0.0, 0.4, 1.0 / TRACE_FS)

    def pulse(delay):
        x = (t - delay) / 0.01
        return np.exp(-x ** 2) * np.cos(2 * np.pi * 100.0 * (t - delay))

    angles = np.radians([20.0, 60.0])
    p = pulse(0.1) + pulse(0.2)
    radial = (np.cos(angles[0]) * pulse(0.1)
              + np.cos(angles[1]) * pulse(0.2)) / rho_c
    vertical = (np.sin(angles[0]) * pulse(0.1)
                + np.sin(angles[1]) * pulse(0.2)) / rho_c

    traces = _recording(t, p, radial, vertical)
    gated = traces.window(time=(0.05, 0.15)).specific_impedance()
    f = gated['radial'].coords['frequency']
    band = (f >= 70.0) & (f <= 130.0)
    np.testing.assert_allclose(
        gated['radial'].data[band], rho_c / np.cos(angles[0]), rtol=1e-6)
    np.testing.assert_allclose(
        gated['vertical'].data[band], rho_c / np.sin(angles[0]), rtol=1e-6)
    whole = traces.specific_impedance()['radial']
    mixed = whole.data[(whole.coords['frequency'] >= 70.0)
                       & (whole.coords['frequency'] <= 130.0)]
    assert np.abs(mixed / (rho_c / np.cos(angles[0])) - 1).max() > 0.1


def test_a_zero_velocity_bin_gives_no_runtime_warning():
    t = np.arange(64) / TRACE_FS
    pressure = np.cos(2 * np.pi * 125.0 * t)

    traces = _recording(t, pressure, pressure / 1.5e6, np.zeros(64))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        z = traces.specific_impedance()
    assert not np.isfinite(z['vertical'].data).all()
    np.testing.assert_allclose(z['radial'].data[z['radial'].coords[
        'frequency'] == 125.0], 1.5e6)


def test_traces_without_a_uniform_time_axis_of_two_samples_are_refused():
    _, traces = _spherical_traces()
    t = np.array([0.0, 0.001, 0.002, 0.004, 0.005])
    ones = np.ones(5)
    for gated in (traces.window(time=(0.0166, 0.0168)),
                  _recording(t, ones, ones, ones)):
        with pytest.raises(ConfigurationError) as excinfo:
            gated.specific_impedance()
        assert excinfo.value.code == 'vector.not_a_spectrum'
        assert excinfo.value.parameter == 'parts'


def test_traces_held_as_levels_in_dB_have_no_specific_impedance():
    _, traces = _spherical_traces()
    levels = VectorField({name: part.replace(unit='dB')
                          for name, part in traces.parts.items()},
                         frame='cylindrical')
    with pytest.raises(ConfigurationError) as excinfo:
        levels.specific_impedance()
    assert excinfo.value.code == 'vector.not_a_spectrum'
    assert excinfo.value.parameter == 'parts'
    assert 'levels in dB' in str(excinfo.value)


def test_sensor_frame_traces_have_no_specific_impedance():
    _, traces = _spherical_traces()
    sensor = traces.to_sensor_axes(0.0)
    with pytest.raises(ConfigurationError) as excinfo:
        sensor.specific_impedance()
    assert excinfo.value.code == 'vector.not_cylindrical'
    assert excinfo.value.parameter == 'frame'


def test_the_specific_impedance_needs_no_medium_record():
    z = _plane_wave(with_medium=False).specific_impedance()
    np.testing.assert_allclose(z['radial'].data, 1000.0 * WATER * C / np.cos(
        np.radians(20.0)), rtol=1e-12)


# ── medium: energy_density without an environment ──────────────────────────

def test_the_energy_density_equals_the_formula_on_the_recorded_media():
    vf = _derived()
    density, speed = _media_at(vf)
    rho = 1000.0 * density
    # Fahy, Sound Intensity, §4.6.2, Eq. 4.48, p.67.
    wants = {'potential': (np.abs(vf.pressure.data) ** 2
                           / (4 * rho * speed ** 2)),
             'kinetic': rho * (np.abs(vf.radial.data) ** 2
                               + np.abs(vf.vertical.data) ** 2) / 4}
    for part, want in wants.items():
        got = vf.energy_density(part=part)
        np.testing.assert_allclose(got.data, want, rtol=1e-15)
    total = vf.energy_density()
    np.testing.assert_allclose(
        total.data, vf.energy_density(part='potential').data
        + vf.energy_density(part='kinetic').data, rtol=1e-15)
    assert (total.kind, total.unit) == ('energy_density', 'J/m³')


def test_the_energy_of_a_cut_is_the_cut_of_the_energy():
    vf = _derived()
    full = vf.energy_density()
    for cut in (dict(depth=40.0, range=3000.0), dict(depth=120.0),
                dict(range=4000.0)):
        np.testing.assert_allclose(vf.at(**cut).energy_density().data,
                                   full.at(**cut).data, rtol=1e-14)
    window = vf.window(depth=(80.0, 130.0))
    np.testing.assert_allclose(window.energy_density().data,
                               full.window(depth=(80.0, 130.0)).data,
                               rtol=1e-14)


def test_the_energy_of_a_measured_sensor_reads_the_medium_it_was_given():
    vf = _plane_wave()
    total = vf.energy_density()
    np.testing.assert_allclose(
        total.data, 2.0 ** 2 / (2 * 1000.0 * WATER * C ** 2), rtol=1e-12)
    heavier = VectorField(dict(vf.parts), frame='cylindrical', density=1.5,
                          sound_speed=C)
    assert (heavier.energy_density(part='potential').data
            < total.data / 2).all()


# ── medium: saving and reading ─────────────────────────────────────────────

def _round_trips(vf, tmp_path):
    """``vf`` through every way a vector is saved and read."""
    pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    np.savez(tmp_path / 'plain.npz', **vf.to_dict())
    with np.load(tmp_path / 'plain.npz', allow_pickle=True) as saved:
        plain = VectorField.from_dict(dict(saved))
    return {'dict': VectorField.from_dict(vf.to_dict()), 'npz': plain,
            'save': uacpy.load(vf.save(tmp_path / 'vf.npz')),
            'xarray': VectorField.from_xarray(vf.to_xarray()),
            'netcdf': uacpy.load(vf.save(tmp_path / 'vf.nc'))}


@pytest.mark.parametrize('make', [
    lambda: _derived(),
    lambda: _derived().at(depth=40.0, range=3000.0),
    lambda: _derived().at(range=3000.0),
    lambda: _derived().to_north_east_down(),
    lambda: _derived().in_pressure_units(),
    lambda: _derived().to_north_east_down().in_pressure_units(),
    lambda: _derived().intensity(),
    lambda: _derived().window(depth=(90.0, 130.0)).reindex(
        depth=np.array([90.0, 100.0, 110.0, 120.0, 130.0, 135.0])),
], ids=['grid', 'one_sensor', 'depth_line', 'north_east_down', 'pressure',
        'north_east_down_pressure', 'intensity', 'with_a_cell_in_no_medium'])
def test_the_medium_survives_every_round_trip_exactly(make, tmp_path):
    vf = make()
    for how, back in _round_trips(vf, tmp_path).items():
        np.testing.assert_array_equal(back.density, vf.density, how)
        np.testing.assert_array_equal(back.sound_speed, vf.sound_speed,
                                      how)
        assert back.density.dtype == vf.density.dtype
        assert (back.quantity, back.frame, back.orientation) == (
            vf.quantity, vf.frame, vf.orientation)
        assert [p.kind for p in back.parts.values()] == [
            p.kind for p in vf.parts.values()]
        for part in back.parts.values():
            assert not {'density', 'sound_speed'} & set(part.aux_coords), how
        np.testing.assert_array_equal(back.window(
            **{n: (c.min(), c.max()) for n, c in back.coords.items()
               if n in ('depth', 'range')}).density, vf.density, how)
        np.testing.assert_allclose(
            back.characteristic_impedance().data,
            vf.characteristic_impedance().data, rtol=1e-15)


def test_a_vector_with_no_medium_saves_none(tmp_path):
    vf = _plane_wave(with_medium=False)
    assert 'density' not in vf.to_dict() and 'sound_speed' not in vf.to_dict()
    ds = vf.to_xarray()
    assert 'density' not in ds.coords and 'sound_speed' not in ds.coords
    for how, back in _round_trips(vf, tmp_path).items():
        assert back.density is None and back.sound_speed is None, how


def test_writing_into_the_dict_leaves_the_medium_of_the_vector():
    vf = _derived()
    rho_c = vf.characteristic_impedance().data
    saved = vf.to_dict()
    saved['density'][...] = 1000.0
    saved['sound_speed'][...] = 1.0
    np.testing.assert_array_equal(vf.characteristic_impedance().data, rho_c)


def test_a_file_names_the_medium_for_a_reader_without_uacpy(tmp_path):
    xarray = pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    path = _derived().to_north_east_down().in_pressure_units().save(
        tmp_path / 'sensor.nc')
    with xarray.open_dataset(path, engine='h5netcdf') as ds:
        assert ds['density'].dims == ('depth', 'range')
        assert ds['density'].attrs == {
            'units': 'g/cm3',
            'long_name': 'density of the medium at the sensor'}
        assert ds['sound_speed'].attrs == {
            'units': 'm/s',
            'long_name': 'sound speed of the medium at the sensor'}
        assert 'density' in ds.coords and 'sound_speed' in ds.coords
        assert 'density' not in ds.data_vars
        assert ds['x'].attrs['units'] == 'Pa'
        assert ds['x'].attrs['long_name'] == 'north ρc·v'
        assert ds['y'].attrs['long_name'] == 'east ρc·v'
        assert ds['z'].attrs['long_name'] == 'down ρc·v'
        assert ds['x'].attrs['kind'] == 'rho_c_velocity_x'


def test_the_ratio_and_the_cylindrical_pressure_units_name_what_they_hold(
        tmp_path):
    xarray = pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    vf = _derived()
    path = vf.in_pressure_units().save(tmp_path / 'q.nc')
    with xarray.open_dataset(path, engine='h5netcdf') as ds:
        assert ds['radial'].attrs['units'] == 'Pa'
        assert ds['radial'].attrs['long_name'] == 'radial ρc·v'
        assert ds['vertical'].attrs['long_name'] == 'vertical (down) ρc·v'
    path = vf.specific_impedance()['radial'].save(tmp_path / 'z.nc')
    with xarray.open_dataset(path, engine='h5netcdf') as ds:
        z, = ds.data_vars.values()
        assert z.attrs['units'] == 'Pa·s/m'
        assert z.attrs['kind'] == 'specific_impedance_radial'
        assert 'specific impedance' in z.attrs['long_name']


def test_a_scalar_record_is_a_scalar_coordinate_of_the_file(tmp_path):
    xarray = pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')
    one = _derived().at(depth=40.0, range=3000.0)
    path = one.save(tmp_path / 'one.nc')
    with xarray.open_dataset(path, engine='h5netcdf') as ds:
        assert ds['density'].dims == ()
        assert float(ds['density']) == WATER
        assert float(ds['sound_speed']) == 1506.0


def _saved_medium(**change):
    saved = _derived().at(range=3000.0).to_dict()
    saved.update(change)
    return saved


_BAD_SAVED = {
    'a density with no sound speed': (
        lambda s: {k: v for k, v in s.items() if k != 'sound_speed'},
        'vector.medium_incomplete', 'sound_speed'),
    'a sound speed with no density': (
        lambda s: {k: v for k, v in s.items() if k != 'density'},
        'vector.medium_incomplete', 'density'),
    'a negative density': (lambda s: {**s, 'density': -s['density']},
                           'value.not_positive', 'density'),
    'a density of another shape': (
        lambda s: {**s, 'density': np.ones(3)},
        'velocity.shape_mismatch', 'density'),
    'a text sound speed': (lambda s: {**s, 'sound_speed': 'fast'},
                           'value.not_a_number', 'sound_speed'),
    'a bool density': (lambda s: {**s, 'density': True},
                       'value.not_a_number', 'density'),
}


@pytest.mark.parametrize('damage, code, parameter',
                         list(_BAD_SAVED.values()), ids=list(_BAD_SAVED))
def test_a_saved_medium_that_is_malformed_is_refused_as_the_constructor_does(
        damage, code, parameter):
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_dict(damage(_saved_medium()))
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter


def test_a_file_missing_one_half_of_the_medium_is_refused():
    pytest.importorskip('xarray')
    ds = _derived().to_xarray().drop_vars('sound_speed')
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField.from_xarray(ds)
    assert excinfo.value.code == 'vector.medium_incomplete'
    assert excinfo.value.parameter == 'sound_speed'


def test_a_saved_value_reaches_the_constructor_as_it_was_saved():
    saved = _saved_medium()
    saved['density'] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2])
    back = VectorField.from_dict(saved)
    assert back.density.dtype == float
    assert back.density[-1] == 2.0


# ── medium: repr ───────────────────────────────────────────────────────────

def test_the_repr_adds_one_short_bit_for_the_medium():
    vf = _derived()
    assert repr(vf).endswith(', ρc 1.54e+06–2.55e+06 Pa·s/m)')
    assert repr(vf.at(depth=40.0, range=3000.0)).endswith(
        ', ρc 1.55e+06 Pa·s/m)')
    wave = _plane_wave()
    noisy = VectorField(
        wave.parts, frame='cylindrical',
        density=WATER * (1.0 + 1e-14 * np.arange(6.0).reshape(2, 3)),
        sound_speed=C)
    assert noisy._impedance_data().min() != noisy._impedance_data().max()
    assert repr(noisy).endswith(', ρc 1.54e+06 Pa·s/m)')
    assert repr(_plane_wave(with_medium=False)).count('ρc') == 0
    assert repr(vf).count('ρc') == 1
    assert 'ρc·v radial/vertical Pa' in repr(vf.in_pressure_units())


def test_the_repr_of_a_vector_with_every_cell_in_no_medium_says_nan():
    vf = VectorField(_parts(), frame='cylindrical', density=np.nan,
                     sound_speed=np.nan)
    assert repr(vf).endswith(', ρc nan Pa·s/m)')


# ── medium: shift relabels an axis and keeps its samples ───────────────────

def _square(n=4):
    """A vector on a square (n x n) position grid whose medium differs
    along depth only, so a profile laid along range would show."""
    depths = np.arange(n) * 10.0
    ranges = np.arange(n) * 100.0 + 100.0
    parts = {}
    for kind in ('pressure', 'velocity_radial', 'velocity_vertical'):
        parts[kind.replace('velocity_', '')] = Field(
            data=np.ones((n, n), dtype=complex),
            coords={'depth': depths, 'range': ranges},
            pinned={'frequency': 100.0}, kind=kind)
    density = np.linspace(1.0, 1.9, n)[:, None]
    return VectorField(parts, frame='cylindrical', density=density,
                       sound_speed=1500.0)


@pytest.mark.parametrize('make', [_square, lambda: _derived()],
                         ids=['square', 'rectangular'])
@pytest.mark.parametrize('axis, offset', [('depth', 5.0), ('range', 100.0)])
def test_shifting_an_axis_relabels_it_and_keeps_the_medium(make, axis,
                                                           offset):
    vf = make()
    moved = vf.shift(**{axis: offset})
    np.testing.assert_array_equal(moved.coords[axis],
                                  vf.coords[axis] + offset)
    np.testing.assert_array_equal(moved.density, vf.density)
    np.testing.assert_array_equal(moved.sound_speed, vf.sound_speed)
    np.testing.assert_array_equal(
        moved.characteristic_impedance().data,
        vf.characteristic_impedance().data)
    np.testing.assert_array_equal(moved.energy_density().data,
                                  vf.energy_density().data)


# ── medium: a record the constructor is given ──────────────────────────────

def test_a_half_nan_medium_is_refused():
    rho = np.full((3, 2), 1.0)
    rho[0, 0] = np.nan
    for medium in (dict(density=rho, sound_speed=1500.0),
                   dict(density=1.0, sound_speed=np.where(rho > 0, np.nan,
                                                          1500.0))):
        with pytest.raises(ConfigurationError) as excinfo:
            VectorField(_parts(), frame='cylindrical', **medium)
        assert excinfo.value.code == 'vector.medium_nan_mismatch'
        assert excinfo.value.parameter == 'sound_speed'
    both = np.where(np.arange(6).reshape(3, 2) == 0, np.nan, 1500.0)
    vf = VectorField(_parts(), frame='cylindrical', density=rho,
                     sound_speed=both)
    assert np.isnan(vf.density[0, 0]) and np.isnan(vf.sound_speed[0, 0])


def test_a_one_dimensional_medium_runs_along_range():
    vf = VectorField(_parts(), frame='cylindrical',
                     density=np.array([1.0, 1.2]), sound_speed=1500.0)
    np.testing.assert_array_equal(vf.density[:, 0], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(vf.density[0], [1.0, 1.2])
    with pytest.raises(ConfigurationError) as excinfo:
        VectorField(_parts(), frame='cylindrical',
                    density=np.array([1.0, 1.2, 1.4]), sound_speed=1500.0)
    assert excinfo.value.code == 'velocity.shape_mismatch'
    assert excinfo.value.parameter == 'density'
    profile = VectorField(_parts(), frame='cylindrical',
                          density=np.array([1.0, 1.2, 1.4])[:, None],
                          sound_speed=1500.0)
    np.testing.assert_array_equal(profile.density[:, 1], [1.0, 1.2, 1.4])


def test_the_hook_refuses_a_record_that_only_broadcasts():
    vf = _derived()
    parts = {name: part.window(range=(1000.0, 1000.0))
             for name, part in vf.parts.items()}
    with pytest.raises(ConfigurationError) as excinfo:
        vf._with_parts(parts)
    assert excinfo.value.code == 'velocity.shape_mismatch'
    assert excinfo.value.parameter == 'density'


def test_a_level_vector_is_told_to_scale_the_linear_velocity():
    vf = _derived()
    levels = VectorField({name: part.to_dB()
                          for name, part in vf.parts.items()},
                         frame='cylindrical', density=vf.density,
                         sound_speed=vf.sound_speed)
    with pytest.raises(ConfigurationError) as excinfo:
        levels.in_pressure_units()
    assert excinfo.value.code == 'vector.level_not_scaled'
    assert 'vf.in_pressure_units()' in excinfo.value.remediation
    assert vf.in_pressure_units().quantity == 'rho_c_velocity'


def test_the_direction_of_a_pressure_unit_velocity_is_the_velocitys():
    """ρc is a positive scalar, so ρc·v points where v does: its angles are
    the velocity's, of the same kinds."""
    velocity = _tone_traces(_broadband_velocity()).to_sensor_axes(30.0)
    scaled = velocity.in_pressure_units()
    for call in ('declination', 'azimuth'):
        got, want = getattr(scaled, call)(), getattr(velocity, call)()
        assert (got.kind, got.unit) == (want.kind, 'deg') == (call, 'deg')
        np.testing.assert_allclose(got.data, want.data, atol=1e-9)


# ═══════════════════════════════════════════════════════════════════════════
# Length, direction and energy density
# ═══════════════════════════════════════════════════════════════════════════

# ``norm``, ``declination``, ``azimuth`` and ``energy_density`` on closed
# forms (a plane wave, two orthogonal waves, a standing wave) and on the cells
# they must read: a pinned position, a cell in no medium, a seabed cell.


#: The wavenumber (rad/m) of 100 Hz in 1500 m/s water.
K = 2 * np.pi * 100.0 / C


def _from_arrays(parts, *, coords, pinned=None, frame='cylindrical',
                 **medium):
    """A VectorField of arrays by part name: ``'pressure'`` is kind
    ``pressure``, any other name ``n`` kind ``velocity_n``; ``medium``
    (``density=``, ``sound_speed=``) is the record it holds."""
    return VectorField(
        {name: Field(data=np.asarray(values, dtype=complex), coords=coords,
                     pinned=pinned,
                     kind=('pressure' if name == 'pressure'
                           else f'velocity_{name}'))
         for name, values in parts.items()}, frame=frame, **medium)


def _oblique_plane_wave(amplitude=2.0, declination=20.0):
    """A plane wave ``p = A·exp(−iK(r·cosθ + z·sinθ))`` going down at
    ``declination`` degrees, at 100 Hz on depths [10, 20] × ranges
    [100, 110, 120]: ``v = p/(ρc)`` along its direction."""
    depths, ranges = np.array([10.0, 20.0]), np.array([100.0, 110.0, 120.0])
    theta = np.radians(declination)
    z, r = np.meshgrid(depths, ranges, indexing='ij')
    p = amplitude * np.exp(-1j * K * (r * np.cos(theta) + z * np.sin(theta)))
    return _from_arrays(
        {'pressure': p, 'radial': p * np.cos(theta) / (RHO * C),
         'vertical': p * np.sin(theta) / (RHO * C)},
        coords={'depth': depths, 'range': ranges},
        pinned={'frequency': 100.0}, density=RHO / 1000.0, sound_speed=C)


def _range_dependent():
    """100 m of water whose speed rises from 1500 to 1520 m/s with range,
    over a half-space of 1700 m/s and 1.5 g/cm³."""
    ssp = SoundSpeedProfile(
        depths=[0.0, 100.0],
        sound_speed=[[1500.0, 1520.0], [1500.0, 1520.0]],
        ranges=[0.0, 10000.0])
    return uacpy.Environment(
        bathymetry=100.0, ssp=ssp,
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1700.0, density=1.5))


#: Each refusal: the call on the broadband velocity ``vf``, its code and
#: parameter.
_DIRECTION_REFUSALS = {
    'declination of a complex velocity': (
        lambda vf: vf.declination(), 'vector.complex_direction',
        'parts'),
    'azimuth of a complex velocity': (
        lambda vf: vf.to_sensor_axes(30.0).azimuth(),
        'vector.complex_direction', 'parts'),
    'azimuth of a cylindrical intensity': (
        lambda vf: vf.intensity().azimuth(), 'vector.not_sensor_frame',
        'frame'),
    'azimuth of a cylindrical velocity': (
        lambda vf: vf.azimuth(), 'vector.not_sensor_frame', 'frame'),
    'length of levels': (
        lambda vf: _in_dB(vf.intensity()).norm(),
        'vector.level_no_magnitude', 'parts'),
    'declination of levels': (
        lambda vf: _in_dB(vf.intensity()).declination(),
        'vector.level_no_direction', 'parts'),
    'azimuth of levels': (
        lambda vf: _in_dB(vf.to_sensor_axes(30.0).intensity()).azimuth(),
        'vector.level_no_direction', 'parts'),
}


class TestLengthAndDirection:

    def test_plane_wave_intensity_magnitude_is_its_power_flux(self):
        vf = _oblique_plane_wave()
        flux = vf.intensity()
        length = flux.norm()
        np.testing.assert_allclose(length.data, 2.0 ** 2 / (2 * RHO * C),
                                   rtol=1e-12)
        assert (length.kind, length.unit) == ('intensity_magnitude', 'W/m²')
        angle = flux.declination()
        np.testing.assert_allclose(angle.data, 20.0, atol=1e-9)
        assert (angle.kind, angle.unit) == ('declination', 'deg')
        sensor = vf.to_sensor_axes(30.0).intensity()
        np.testing.assert_allclose(sensor.norm().data, length.data,
                                   rtol=1e-12)
        np.testing.assert_allclose(sensor.azimuth().data, 30.0, atol=1e-9)
        np.testing.assert_allclose(sensor.declination().data, 20.0,
                                   atol=1e-9)
        reactive = vf.reactive_intensity().norm().data
        assert np.all(np.abs(reactive) <= 1e-12 * length.data)

    @pytest.mark.parametrize('ratio', [1.0, 1 / np.sqrt(2)])
    def test_orthogonal_plane_waves_turn_active_and_reactive_apart(
            self, ratio):
        # Fahy, Sound Intensity, §4.6.1, p.64.
        xi = np.array([0.3, 1.0, 2.5, 3.6, 5.0])
        coords = {'range': np.arange(5.0)}
        pinned = {'depth': 10.0, 'frequency': 100.0}
        p1, p2 = np.exp(-1j * xi), ratio * np.ones(5)
        sensor = _from_arrays(
            {'pressure': p1 + p2, 'x': p1 / (RHO * C), 'y': p2 / (RHO * C),
             'z': np.zeros(5)}, coords=coords, pinned=pinned,
            frame='sensor')
        if ratio == 1.0:
            np.testing.assert_allclose(sensor.intensity().azimuth().data,
                                       45.0, atol=1e-9)
        np.testing.assert_allclose(
            sensor.reactive_intensity().azimuth().data,
            [-45, -45, -45, 135, 135], atol=1e-9)
        if ratio == 1.0:
            cylinder = _from_arrays(
                {'pressure': p1 + p2, 'radial': p1 / (RHO * C),
                 'vertical': p2 / (RHO * C)}, coords=coords, pinned=pinned)
            np.testing.assert_allclose(
                cylinder.intensity().declination().data, 45.0, atol=1e-9)
            np.testing.assert_allclose(
                cylinder.reactive_intensity().declination().data,
                [-45, -45, -45, 45, 45], atol=1e-9)

    def test_norm_of_band_mean_is_not_mean_of_norms(self):
        vf = _from_arrays(
            {'pressure': [[1, 1]], 'radial': [[2, 0]], 'vertical': [[0, 2]]},
            coords={'range': np.array([1000.0]),
                    'frequency': np.array([100.0, 200.0])},
            pinned={'depth': 30.0})
        band = vf.intensity(average='band').norm()
        np.testing.assert_allclose(band.data, [1 / np.sqrt(2)], rtol=1e-12)
        assert np.mean(vf.intensity().norm().data) == pytest.approx(1.0)
        assert band.pinned['frequency'] == 150.0
        assert band.band == (100.0, 200.0)

    def test_velocity_norm_is_root_two_rms_speed(self):
        vf = _broadband_velocity()
        speed = _tone_traces(vf).norm()
        assert (speed.kind, speed.unit) == ('velocity_magnitude', 'm/s')
        assert speed.axes[-1] == 'time'
        rms = np.sqrt(2 * np.mean(speed.data ** 2, axis=-1))
        np.testing.assert_allclose(
            rms, vf.at(frequency=100.0).norm().data, rtol=1e-12)
        assert np.all(speed.data.max(axis=-1) <= (
            vf.at(frequency=100.0).norm().data * (1 + 1e-12)))

    @pytest.mark.parametrize('bearing, expected',
                             [(30.0, 30.0), (-120.0, -120.0),
                              (200.0, -160.0)])
    def test_azimuth_recovers_the_sensor_bearing(self, bearing, expected):
        traces = _tone_traces(_broadband_velocity())
        azimuth = traces.to_sensor_axes(bearing_deg=bearing).intensity(
            average='time').azimuth()
        np.testing.assert_allclose(azimuth.data, expected, atol=1e-9)
        assert azimuth.kind == 'azimuth'

    def test_the_length_and_declination_are_the_same_in_either_frame(self):
        vf = _broadband_velocity()
        np.testing.assert_allclose(vf.to_sensor_axes(30.0).norm().data,
                                   vf.norm().data, rtol=1e-14)
        flux = vf.intensity(average='band')
        np.testing.assert_allclose(
            flux.to_sensor_axes(30.0).declination().data,
            flux.declination().data, atol=1e-9)

    def test_a_zero_vector_has_no_direction(self):
        vf = _from_arrays(
            {'x': [1, 0, -1], 'y': [1, 0, -0.0], 'z': [0, 0, -1]},
            coords={'range': np.array([0.0, 1.0, 2.0])},
            pinned={'depth': 10.0}, frame='sensor')
        real = VectorField({name: part.replace(data=part.data.real)
                            for name, part in vf.parts.items()},
                           frame='sensor')
        np.testing.assert_allclose(real.azimuth().data, [45, np.nan, 180],
                                   atol=1e-9)
        np.testing.assert_allclose(real.declination().data,
                                   [0, np.nan, -45], atol=1e-9)

    def test_a_nan_component_has_no_length_and_no_direction(self):
        """A cell in no medium holds NaN (Field.particle_velocity)."""
        vf = _from_arrays(
            {'x': [np.nan, 3.0], 'y': [1.0, 4.0], 'z': [0.0, 0.0]},
            coords={'range': np.array([0.0, 1.0])},
            pinned={'depth': 10.0}, frame='sensor')
        real = VectorField({name: part.replace(data=part.data.real)
                            for name, part in vf.parts.items()},
                           frame='sensor')
        np.testing.assert_array_equal(real.norm().data, [np.nan, 5.0])
        assert np.isnan(real.azimuth().data[0])
        assert np.isnan(real.declination().data[0])

    def test_a_cut_of_the_length_is_the_length_of_the_cut(self):
        vf = _broadband_velocity(source_depths=(20.0, 40.0))
        length = vf.norm()
        assert length.axes == vf.axes
        cut = length.at(depth=30.0)
        np.testing.assert_allclose(cut.data, vf.at(depth=30.0).norm().data,
                                   rtol=1e-14)
        assert cut.pinned == vf.at(depth=30.0).norm().pinned

    def test_the_result_drops_the_phase(self):
        length = _broadband_velocity().norm()
        assert length.phase_reference is None
        assert length.removed_delay is None
        assert not np.iscomplexobj(length.data)

    @pytest.mark.parametrize('call, code, parameter',
                             list(_DIRECTION_REFUSALS.values()),
                             ids=list(_DIRECTION_REFUSALS))
    def test_direction_refuses_complex_velocity(self, call, code, parameter):
        with pytest.raises(ConfigurationError) as excinfo:
            call(_broadband_velocity())
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter
        assert str(excinfo.value).startswith('VectorField.')
        assert excinfo.value.remediation


#: Each refusal: the call on the broadband velocity ``vf`` and its tone
#: traces, its code and parameter.
_ENERGY_REFUSALS = {
    'velocity without its pressure': (
        lambda vf, tr: _no_pressure(vf).energy_density(),
        'vector.no_pressure', 'parts'),
    'energy of an intensity': (
        lambda vf, tr: vf.intensity().energy_density(),
        'vector.no_pressure', 'parts'),
    'levels': (lambda vf, tr: _in_dB(vf).energy_density(),
               'energy.no_phase', 'parts'),
    'magnitudes off a time axis': (
        lambda vf, tr: _magnitudes(vf).energy_density(),
        'energy.no_phase', 'parts'),
    'complex traces': (
        lambda vf, tr: _complex_traces(tr).energy_density(),
        'energy.complex_trace', 'parts'),
    'time average of a spectrum': (
        lambda vf, tr: vf.energy_density(average='time'),
        'energy.average_mismatch', 'average'),
    'band average of one frequency': (
        lambda vf, tr: vf.at(frequency=100.0).energy_density(
            average='band'),
        'energy.average_mismatch', 'average'),
    'band average of traces': (
        lambda vf, tr: tr.energy_density(average='band'),
        'energy.average_mismatch', 'average'),
    'time average of a snapshot': (
        lambda vf, tr: tr.isel(time=100).energy_density(average='time'),
        'energy.average_mismatch', 'average'),
    'an unknown part': (
        lambda vf, tr: vf.energy_density(part='thermal'),
        'choice.unknown', 'part'),
    'an unknown average': (
        lambda vf, tr: vf.energy_density(average='weekly'),
        'choice.unknown', 'average'),
    'no medium on record': (
        lambda vf, tr: VectorField(dict(vf.parts),
                                   frame=vf.frame).energy_density(),
        'vector.no_medium', 'density'),
}


class TestEnergyDensity:

    def test_plane_wave_energy_splits_equally(self):
        # Rossing (ed.), Springer Handbook of Acoustics, Eq. 3.277, p.78.
        vf = _oblique_plane_wave()
        potential = vf.energy_density(part='potential')
        kinetic = vf.energy_density(part='kinetic')
        np.testing.assert_allclose(potential.data, kinetic.data, rtol=1e-12)
        total = vf.energy_density()
        np.testing.assert_allclose(total.data,
                                   2.0 ** 2 / (2 * RHO * C ** 2), rtol=1e-12)
        assert (total.kind, total.unit) == ('energy_density', 'J/m³')
        np.testing.assert_allclose(vf.intensity().norm().data,
                                   C * total.data, rtol=1e-12)

    def test_interference_energy_and_flux_follow_reflection(self):
        # Fahy, Sound Intensity, §4.6.2, p.69.
        a, r = 2.0, 0.5
        ranges = np.array([100.0, 101.3, 102.9, 104.4])
        p = a * (np.exp(-1j * K * ranges) + r * np.exp(1j * K * ranges))
        v = a * (np.exp(-1j * K * ranges)
                 - r * np.exp(1j * K * ranges)) / (RHO * C)
        vf = _from_arrays({'pressure': p, 'radial': v,
                           'vertical': np.zeros(4)},
                          coords={'range': ranges},
                          pinned={'depth': 10.0, 'frequency': 100.0},
                          density=RHO / 1000.0, sound_speed=C)
        flux = vf.intensity()
        np.testing.assert_allclose(
            flux.radial.data, a ** 2 / (2 * RHO * C) * (1 - r ** 2),
            rtol=1e-12)
        energy = vf.energy_density()
        np.testing.assert_allclose(
            energy.data, a ** 2 / (2 * RHO * C ** 2) * (1 + r ** 2),
            rtol=1e-12)
        np.testing.assert_allclose(
            flux.norm().data / energy.data,
            C * (1 - r ** 2) / (1 + r ** 2), rtol=1e-12)

    def test_active_and_reactive_squares_equal_energy_product(self):
        # Fahy, Sound Intensity, p.179.
        vf = _broadband_velocity()
        rho = 1027.0
        for name in ('radial', 'vertical'):
            c = complex_intensity(vf.pressure.data, vf.parts[name].data)
            # The potential energy and the kinetic share of this component
            # (Fahy, Sound Intensity, §4.6.2, Eq. 4.48, p.67).
            e_p = np.abs(vf.pressure.data) ** 2 / (4 * rho * C ** 2)
            e_k = rho * np.abs(vf.parts[name].data) ** 2 / 4
            np.testing.assert_allclose(c.real ** 2 + c.imag ** 2,
                                       4 * C ** 2 * e_p * e_k, rtol=1e-12)
            np.testing.assert_allclose(
                e_p, vf.energy_density(part='potential').data, rtol=1e-14)

    def test_reactive_divergence_is_twice_omega_energy_difference(self):
        # Fahy, Sound Intensity, §4.6.2, Eq. 4.48, p.67-68.
        env, f = _deep_water(), 100.0
        sensors = Receiver(depths=[10.0, 25.0, 40.0], ranges=[3.0, 6.0, 12.0])
        h = C / f / 100
        grid = sensors.with_gradient_stencil(depth_spacing=h,
                                             range_spacing=h)
        p = lloyd_mirror(Source(depths=[25.0], frequencies=[f]), grid,
                         sound_speed=C)
        vf = p.particle_velocity(env)
        reactive = vf.reactive_intensity()
        e_p = vf.energy_density(part='potential').data
        e_k = vf.energy_density(part='kinetic').data
        z, r = vf.coords['depth'], vf.coords['range']
        j_r, j_z = reactive.radial.data, reactive.vertical.data
        omega = 2 * np.pi * f
        worst, bite = 0.0, 0.0
        for depth in sensors.depths:
            for rng in sensors.ranges:
                i, j = np.argmin(np.abs(z - depth)), np.argmin(np.abs(r - rng))
                div = ((r[j + 1] * j_r[i, j + 1] - r[j - 1] * j_r[i, j - 1])
                       / (r[j + 1] - r[j - 1]) / r[j]
                       + (j_z[i + 1, j] - j_z[i - 1, j])
                       / (z[i + 1] - z[i - 1]))
                rhs = 2 * omega * (e_p[i, j] - e_k[i, j])
                scale = 2 * omega * (e_p[i, j] + e_k[i, j])
                worst = max(worst, abs(div - rhs) / scale)
                bite = max(bite, abs(rhs) / scale)
        assert worst <= 0.01
        assert bite >= 0.2

    def test_time_mean_of_instantaneous_energy_is_cycle_mean(self):
        vf = _broadband_velocity()
        traces = _tone_traces(vf)
        for part in ('potential', 'kinetic', 'total'):
            np.testing.assert_allclose(
                traces.energy_density(part=part, average='time').data,
                vf.at(frequency=100.0).energy_density(part=part).data,
                rtol=1e-12)
        assert traces.energy_density().axes == traces.axes

    @pytest.mark.parametrize('cut', [
        {}, {'depth': 50.0}, {'range': 10000.0},
        {'depth': 150.0, 'range': 0.0}, {'frequency': 200.0}])
    def test_each_cell_reads_its_own_medium(self, cut):
        env = _range_dependent()
        coords = {'source_depth': np.array([10.0, 20.0]),
                  'depth': np.array([-1.0, 50.0, 150.0]),
                  'range': np.array([0.0, 10000.0]),
                  'frequency': np.array([100.0, 200.0])}
        shape = tuple(len(v) for v in coords.values())
        rho = np.array([[np.nan] * 2, [1027.0] * 2, [1500.0] * 2])
        speed = np.array([[np.nan] * 2, [1500.0, 1520.0], [1700.0] * 2])
        vf = _from_arrays({'pressure': np.full(shape, 2.0),
                           'radial': np.full(shape, 1e-3),
                           'vertical': np.zeros(shape)}, coords=coords,
                          density=rho / 1000.0, sound_speed=speed)
        expected = {'potential': 4 / (4 * rho * speed ** 2),
                    'kinetic': rho * 1e-6 / 4}
        for part, table in expected.items():
            table = np.broadcast_to(table[None, :, :, None], shape)
            full = vf.energy_density(part=part)
            np.testing.assert_allclose(full.data, table, rtol=1e-12)
            cell = vf.at(**cut).energy_density(part=part)
            held = full.at(**cut)
            np.testing.assert_allclose(cell.data, held.data, rtol=1e-14)
            assert cell.axes == held.axes and cell.pinned == held.pinned

    def test_the_energy_is_the_same_in_either_frame(self):
        vf = _broadband_velocity()
        np.testing.assert_allclose(
            vf.to_sensor_axes(30.0).energy_density().data,
            vf.energy_density().data, rtol=1e-14)

    def test_a_band_average_takes_a_no_mode_bin_as_zero(self):
        vf = _broadband_velocity()
        gapped = {}
        for name, part in vf.parts.items():
            data = part.data.copy()
            data[..., 0] = np.nan
            gapped[name] = part.replace(data=data, no_mode_bins=(0,))
        gapped = VectorField(gapped, frame='cylindrical',
                             density=vf.density, sound_speed=vf.sound_speed)
        with pytest.warns(ValidityWarning) as record:
            averaged = gapped.energy_density(average='band')
        said = [str(w.message) for w in record
                if 'hold no mode' in str(w.message)]
        assert len(said) == 1
        assert said[0].startswith('VectorField.energy_density: 1 bin(s) '
                                  '(80 Hz)')
        whole = vf.energy_density().data
        np.testing.assert_allclose(averaged.data,
                                   whole[..., 1:].sum(axis=-1) / BAND.size,
                                   rtol=1e-14, atol=0)
        assert averaged.pinned['frequency'] == 100.0
        assert averaged.band == (80.0, 120.0)

    @pytest.mark.parametrize('call, code, parameter',
                             list(_ENERGY_REFUSALS.values()),
                             ids=list(_ENERGY_REFUSALS))
    def test_the_energy_refusals(self, call, code, parameter):
        vf = _broadband_velocity()
        with pytest.raises(ConfigurationError) as excinfo:
            call(vf, _tone_traces(vf))
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter
        assert str(excinfo.value).startswith('VectorField.energy_density')
        assert excinfo.value.remediation
