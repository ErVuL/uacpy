"""The export protocol (``uacpy.core._export``): every result type declares its
arrays once and gets ``values``, ``to_dict``/``from_dict``,
``to_xarray``/``from_xarray``, ``to_netcdf`` and, for a table,
``to_dataframe`` from them."""

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import ConfigurationError
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.core.results import (Arrivals, Covariance, Field, GreensFunction,
                                Modes, Rays, ReflectionCoefficient, Replicas,
                                VectorField)

#: The source identity every fixture carries beside its arrays, complex
#: weights included, so a round trip that loses a scalar fails.
_SOURCE = {'source_level_dB': 170.0, 'source_weights': np.array([1.0 + 0.5j])}

#: The environment identity every fixture carries: a transect (whose
#: midpoint is the location), a date and one data record, so a round trip
#: that loses where, when or from which data fails.
_ENVIRONMENT = {
    'transect': ((43.0, 7.0), (43.2, 7.3)), 'date': '2024-05-01',
    'data_sources': (DataProvenance(source=SOURCES['woa23'],
                                    data_date='2024-05',
                                    data_point=(43.125, 7.125),
                                    requested_point=(43.1, 7.15)),)}


def _arrivals():
    cell = {'amplitudes': np.array([1.0, 0.5]), 'phases': np.array([0.1, 0.2]),
            'delays': np.array([0.10, 0.12]),
            'delays_imag': np.array([0.0, -1e-6]),
            'source_angles_deg': np.array([5.0, -7.0]),
            'receiver_angles_deg': np.array([-5.0, 7.0]),
            'n_top_bounces': np.array([0, 1], dtype='int32'),
            'n_bot_bounces': np.array([1, 1], dtype='int32'), 'n_arrivals': 2}
    empty = {k: (v[:0] if isinstance(v, np.ndarray) else 0)
             for k, v in cell.items()}
    return Arrivals(by_receiver=[[[cell, empty], [empty, cell]]],
                    receiver_depths=[10.0, 20.0],
                    receiver_ranges=[100.0, 200.0], frequencies=1000.0,
                    source_depths=[5.0], model='Bellhop', run_mode='arrivals',
                    **_SOURCE, **_ENVIRONMENT)


def _rays():
    return Rays(rays=[{'r': np.array([0.0, 3.0, 6.0]),
                       'z': np.array([5.0, 9.0, 5.0]), 'launch_angle_deg': -10.0,
                       'n_top_bounces': 0, 'n_bot_bounces': 1},
                      {'r': np.array([0.0, 4.0]), 'z': np.array([5.0, 2.0]),
                       'launch_angle_deg': 12.0, 'n_top_bounces': 1, 'n_bot_bounces': 0}],
                receiver_depths=[5.0], receiver_ranges=[6.0],
                frequencies=1000.0, run_mode='rays', **_SOURCE, **_ENVIRONMENT)


def _field():
    return Field(data=np.arange(6.0).reshape(2, 3) * (1 + 1j),
                 coords={'depth': np.array([10.0, 20.0]),
                         'range': np.array([100.0, 200.0, 300.0])},
                 frequencies=100.0, model='Kraken', metadata={'note': 'x'},
                 run_mode='coherent_tl', **_SOURCE, **_ENVIRONMENT)


def _received_spectrum():
    """The received spectrum of a 1 kHz pressure trace: a kind that states
    the sample rate of its record."""
    return Field(data=np.hanning(8), coords={'time': np.arange(8) / 1000.0},
                 kind='pressure', unit='Pa', model='Kraken',
                 **_SOURCE, **_ENVIRONMENT).to_transfer_function()


def _vector_field():
    """A particle velocity beside its pressure: the fixture Field and two
    scaled copies of it tagged as the radial and vertical components."""
    p = _field()
    return VectorField(
        {'pressure': p,
         'radial': p.replace(data=p.data * 1e-3, kind='velocity_radial',
                             unit='m/s'),
         'vertical': p.replace(data=p.data * -2e-4, kind='velocity_vertical',
                               unit='m/s')},
        frame='cylindrical')


def _greens_function(snapshot):
    if snapshot:
        return GreensFunction(
            data=np.ones((3, 1, 2, 4), np.complex64) * (1 + 2j),
            phase_speeds=np.linspace(1700.0, 1400.0, 4),
            receiver_depths=np.array([10.0, 20.0], np.float32),
            source_depths=[5.0], frequencies=50.0, times=[0.0, 0.1, 0.2],
            title='SPARC- test', model='SPARC', run_mode='time_series',
            **_SOURCE, **_ENVIRONMENT)
    return GreensFunction(
        data=np.ones((2, 1, 2, 4), np.complex64) * (1 + 2j),
        phase_speeds=np.linspace(1700.0, 1400.0, 4),
        receiver_depths=np.array([10.0, 20.0], np.float32),
        source_depths=[5.0], frequencies=[50.0, 60.0],
        stabilizing_attenuation=0.25, title='SCOOTER- test', model='Scooter',
        run_mode='coherent_tl', **_SOURCE, **_ENVIRONMENT)


MAKERS = {
    'Field': _field,
    'Field received spectrum': _received_spectrum,
    'Arrivals': _arrivals,
    'Rays': _rays,
    'Modes': lambda: Modes(k=np.array([0.40 + 1e-5j, 0.39 + 2e-5j]),
                           phi=np.arange(6.0).reshape(3, 2),
                           depths=np.array([1.0, 2.0, 3.0]),
                           group_speeds=np.array([1490.0, 1480.0]),
                           frequencies=100.0, model='Kraken',
                           run_mode='modes', **_SOURCE, **_ENVIRONMENT),
    'ReflectionCoefficient': lambda: ReflectionCoefficient(
        angles_deg=[10.0, 20.0, 30.0], magnitude=[[0.9, 0.8], [0.7, 0.6], [0.5, 0.4]],
        phase=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], frequencies=[50.0, 60.0],
        model='Bounce', run_mode='reflection', **_SOURCE, **_ENVIRONMENT),
    'Covariance': lambda: Covariance(
        covariance=np.eye(2, dtype=complex)[None] * 2.0,
        receiver_positions=[[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]],
        frequencies=[50.0], model='OASN', unit='Pa^2/Hz',
        run_mode='covariance', **_SOURCE, **_ENVIRONMENT),
    'Replicas': lambda: Replicas(
        replicas=np.ones((1, 2, 3, 2), complex),
        candidates={'depth': np.array([10.0, 20.0]),
                    'range': np.array([1.0, 2.0, 3.0])},
        receiver_positions=[[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]],
        frequencies=[50.0], model='OASN', run_mode='replica', **_SOURCE,
        **_ENVIRONMENT),
    'GreensFunction': lambda: _greens_function(False),
    'GreensFunction snapshot': lambda: _greens_function(True),
    'VectorField': _vector_field,
}


def _same(a, b):
    """Two results hold the same arrays and identity: their ``to_dict``s
    agree entry for entry, arrays by value, shape and dtype, a mapping
    entry for entry by :func:`_same_values` (a VectorField's parts are one
    such mapping) and every other entry (``None`` included) by value; and
    the same ``run_mode`` member."""
    da, db = a.to_dict(), b.to_dict()
    assert da.keys() == db.keys()
    for key in da:
        x, y = da[key], db[key]
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=key, strict=True)
        elif isinstance(x, dict):
            _same_values(x, y, key)
        else:
            assert x == y, (key, x, y)
    # The mode is the RunMode member a run stamps, which to_dict writes as
    # its value string.
    assert getattr(a, 'run_mode', None) is getattr(b, 'run_mode', None)


@pytest.mark.parametrize('name', MAKERS)
class TestEveryResultRoundTrips:

    def test_from_dict_of_to_dict_is_the_result(self, name):
        x = MAKERS[name]()
        _same(x, type(x).from_dict(x.to_dict()))

    def test_the_npz_round_trip_is_the_result(self, name, tmp_path):
        x = MAKERS[name]()
        np.savez(tmp_path / 'x.npz', **x.to_dict())
        with np.load(tmp_path / 'x.npz', allow_pickle=True) as f:
            _same(x, type(x).from_dict(dict(f)))

    def test_from_xarray_of_to_xarray_is_the_result(self, name):
        pytest.importorskip('xarray')
        x = MAKERS[name]()
        _same(x, type(x).from_xarray(x.to_xarray()))

    def test_the_netcdf_round_trip_is_the_result(self, name, tmp_path):
        xr = pytest.importorskip('xarray')
        pytest.importorskip('h5netcdf')
        pytest.importorskip('h5py')
        x = MAKERS[name]()
        x.to_netcdf(tmp_path / 'x.nc')
        opener = (xr.open_dataarray if isinstance(x, Field)
                  else xr.open_dataset)
        with opener(tmp_path / 'x.nc', engine='h5netcdf') as obj:
            _same(x, type(x).from_xarray(obj.load()))

    def test_values_is_a_read_only_view_of_the_payload(self, name):
        x = MAKERS[name]()
        view = x.values()
        assert not view.flags.writeable
        with pytest.raises(ValueError, match='read-only'):
            view.flat[0] = 0


def _same_values(x, y, where='result', ordered=False):
    """``x`` and ``y`` are the same plain data: arrays by value, shape and
    dtype, containers of the same type entry for entry (a dict's keys in
    the same order too when ``ordered``: a result rebuilt from its columns
    lists them in another order than one built from cells), a carrier by
    its ``to_dict``, every other value equal and of the same type."""
    from uacpy.core._export import CarrierExport
    assert type(x) is type(y), (where, type(x), type(y))
    if isinstance(x, np.ndarray):
        np.testing.assert_array_equal(x, y, err_msg=where, strict=True)
    elif isinstance(x, dict):
        assert x.keys() == y.keys(), where
        assert not ordered or list(x) == list(y), where
        for key in x:
            _same_values(x[key], y[key], f'{where}[{key!r}]', ordered)
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y), where
        for i, (a, b) in enumerate(zip(x, y)):
            _same_values(a, b, f'{where}[{i}]', ordered)
    elif isinstance(x, CarrierExport):
        _same_values(x.to_dict(), y.to_dict(), where)
    elif isinstance(x, (float, complex, np.generic)):
        # By their text, which tells -0.0 from 0.0 and NaN from NaN.
        assert repr(x) == repr(y), (where, x, y)
    else:
        assert x == y, (where, x, y)


def _field_with_everything():
    """A Field carrying what a run's result carries beside its array:
    components, a run-settings record, and metadata of every plain kind."""
    from uacpy.core.run_settings import EngineSettings, RunMode, RunSettings
    f = _field()
    settings = RunSettings(
        model='Kraken', run_mode=RunMode.COHERENT_TL,
        frequencies=np.array([100.0]), source_depths=np.array([5.0]),
        engine=EngineSettings(knobs={'n_modes': 12, 'c_low': None}))
    metadata = {
        'note': 'x', 'count': 3, 'ratio': 0.1, 'flag': True, 'unset': None,
        'gain': 1.0 + 2.0j, 'not_a_number': float('inf'),
        'pair': (1, 2.5), 'names': ['a', 'b'],
        'nested': {'window': (0.0, 1.5), 'steps': [1, (2, 3)]},
        'weights': np.arange(3, dtype='float32'),
        'spectrum': np.array([[1 + 1j, 2 - 1j]], dtype='complex64'),
        'labels': np.array(['up', 'down']), 'mask': np.array([True, False]),
        'empty': np.zeros((0, 3)),
    }
    return Field(data=f.data, coords=f.coords, frequencies=100.0,
                 source_depths=[5.0], model='Kraken', run_mode='coherent_tl',
                 phase_reference='travelling_wave', metadata=metadata,
                 run_settings=settings,
                 components={'arrivals': MAKERS['Arrivals'](),
                             'bounce': MAKERS['ReflectionCoefficient']()},
                 **_SOURCE, **_ENVIRONMENT)


def _stack():
    from uacpy.core.results import ResultStack
    return ResultStack([MAKERS['Rays'](), MAKERS['Rays']()],
                       [1.0, 2.0], coordinate_name='case')


class _FieldOfAnotherPackage(Field):
    """A user's own Field subclass: this module is no home of uacpy's
    saved classes, as a user's module is not."""


class _RaysOfAnotherPackage(Rays):
    """A user's own Rays subclass."""


class _CarrierOfAnotherPackage(uacpy.BoundaryProperties):
    """A user's own carrier subclass."""


class TestAResultSavesToAFileAndLoadsBack:
    """``result.save(path)`` writes any result to one file and
    ``uacpy.load(path)`` returns it, of its own class. The file's suffix
    names the format: ``.npz`` holds what ``to_dict`` returns, arrays as
    the archive's members and the rest as one JSON record, so it needs no
    optional package and loading it unpickles nothing; ``.nc`` is
    ``to_netcdf`` / ``from_netcdf``."""

    @pytest.mark.parametrize('name', MAKERS)
    def test_load_of_save_is_the_result(self, name, tmp_path):
        x = MAKERS[name]()
        path = x.save(tmp_path / 'x.npz')
        assert path == tmp_path / 'x.npz' and path.is_file()
        back = uacpy.load(path)
        assert type(back) is type(x)
        _same(x, back)
        _same_values(x.to_dict(), back.to_dict())

    def test_a_path_given_as_text_is_the_file_written(self, tmp_path):
        path = _field().save(str(tmp_path / 'x.npz'))
        assert path == tmp_path / 'x.npz'
        assert sorted(q.name for q in tmp_path.iterdir()) == ['x.npz']

    def test_components_settings_and_metadata_come_back_as_saved(
            self, tmp_path):
        x = _field_with_everything()
        back = uacpy.load(x.save(tmp_path / 'x.npz'))
        assert type(back) is Field
        _same_values(x.to_dict(), back.to_dict())
        assert back.run_settings == x.run_settings
        assert type(back.components['arrivals']) is Arrivals
        assert type(back.components['bounce']) is ReflectionCoefficient
        assert back.data_sources[0].source is SOURCES['woa23']

    def test_a_stack_comes_back_slab_by_slab(self, tmp_path):
        from uacpy.core.results import ResultStack
        x = _stack()
        back = uacpy.load(x.save(tmp_path / 'stack.npz'))
        assert type(back) is ResultStack
        _same_values(x.to_dict(), back.to_dict())

    def test_the_engine_record_travels_as_its_id(self, tmp_path):
        """As through ``to_netcdf``: the catalogue record of the engine is
        not data, its id is."""
        from uacpy.models.provenance import MODEL_PROVENANCE
        f = _field()
        x = Field(data=f.data, coords=f.coords, frequencies=100.0,
                  model_source=MODEL_PROVENANCE['acoustics_toolbox'])
        back = uacpy.load(x.save(tmp_path / 'x.npz'))
        assert back.model_source is None
        assert back.model_source_id == x.model_source_id == 'acoustics_toolbox'
        # The result saved keeps its record.
        assert x.model_source is MODEL_PROVENANCE['acoustics_toolbox']
        assert x.to_dict()['model_source'] is x.model_source

    def test_the_archive_holds_no_pickle(self, tmp_path):
        """Every member loads with ``allow_pickle=False``."""
        path = _field_with_everything().save(tmp_path / 'x.npz')
        with np.load(path, allow_pickle=False) as archive:
            assert all(not archive[name].dtype.hasobject
                       for name in archive.files)

    def test_the_nc_suffix_is_the_netcdf_route(self, tmp_path):
        pytest.importorskip('xarray')
        x = _field()
        back = uacpy.load(x.save(tmp_path / 'x.nc'))
        assert type(back) is Field
        _same(x, Field.from_netcdf(tmp_path / 'x.nc'))
        _same(x, back)

    def test_the_npz_route_needs_no_optional_package(self, tmp_path,
                                                     monkeypatch):
        import sys
        for extra in ('xarray', 'pandas'):
            monkeypatch.setitem(sys.modules, extra, None)
        x = _field_with_everything()
        _same_values(x.to_dict(),
                     uacpy.load(x.save(tmp_path / 'x.npz')).to_dict())
        with pytest.raises(ConfigurationError, match=r'uacpy\[xarray\]'):
            x.save(tmp_path / 'x.nc')
        (tmp_path / 'y.nc').write_bytes(b'')
        with pytest.raises(ConfigurationError, match=r'uacpy\[xarray\]'):
            uacpy.load(tmp_path / 'y.nc')

    @pytest.mark.parametrize('name', ['x.h5', 'x', 'x.npy', 'x.json'])
    def test_another_suffix_is_refused_naming_the_two(self, tmp_path, name):
        with pytest.raises(ConfigurationError, match=r"'\.npz'.*'\.nc'"):
            _field().save(tmp_path / name)
        assert list(tmp_path.iterdir()) == []
        (tmp_path / name).write_bytes(b'')
        with pytest.raises(ConfigurationError, match=r"'\.npz'.*'\.nc'"):
            uacpy.load(tmp_path / name)

    @staticmethod
    def _holding(value):
        """A Field whose metadata holds ``value`` under ``'v'``."""
        f = _field()
        return Field(data=f.data, coords=f.coords, frequencies=100.0,
                     metadata={'v': value})

    #: Values an archive holds: each reads back as the same type, with the
    #: same dtype and the same value.
    KEPT = {
        'float32 scalar': np.float32(0.1),
        'int8 scalar': np.int8(-3),
        'uint64 scalar': np.uint64(2**64 - 1),
        'numpy bool': np.bool_(True),
        'complex64 scalar': np.complex64(1 + 2j),
        'numpy text': np.str_('x'),
        'datetime64 in seconds': np.datetime64('2024-01-02T03:04:05'),
        'datetime64 in nanoseconds':
            np.datetime64('2024-01-02T03:04:05.123456789'),
        'timedelta64': np.timedelta64(5, 's'),
        'an integer past 64 bits': 2**100,
        'not a number': float('nan'),
        'negative zero': -0.0,
        'a complex with an infinite part': complex(float('nan'),
                                                   float('inf')),
        'nested tuples': (1, (2, [3, (4,)]), None),
        'empty containers': {'d': {}, 'l': [], 't': ()},
        'big-endian array': np.arange(4, dtype='>f8'),
        'zero-dimensional array': np.array(3.5),
        'structured array': np.array([(1, 2.0)],
                                     dtype=[('a', 'i4'), ('b', 'f8')]),
        'datetime array': np.array(['2024-01-02', '2024-01-03'],
                                   dtype='datetime64[D]'),
        'text array': np.array(['é', '日本']),
        'text with a lone surrogate': 'bad \udc80',
        # A dict spelled as the file's own notation stays that dict.
        'spelled as a tuple': {'__tuple__': [1, 2]},
        'spelled as a complex': {'__complex__': [1, 2]},
        'spelled as a member': {'__member__': 'array_0'},
        'spelled as a scalar': {'__scalar__': 'array_0'},
        'spelled as a date': {'__date__': '2024-01-02'},
        'spelled as a record': {'__provenance__': 'woa23'},
        'spelled as a carrier': {'__carrier__': {'__class__': 'x'}},
        'spelled as a mapping': {'__mapping__': {'a': 1}},
        'spelled as a class': {'__class__': 'uacpy.core.results.Field'},
    }

    @pytest.mark.parametrize('name', KEPT)
    def test_what_is_saved_reads_back_as_the_same_type_and_value(
            self, name, tmp_path):
        import datetime
        kept = {**self.KEPT,
                'date': datetime.date(2024, 1, 2),
                'datetime': datetime.datetime(2024, 1, 2, 3, 4, 5, 123456),
                'datetime in a zone': datetime.datetime(
                    2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)}
        x = self._holding({name: kept[name], 'dates': [
            kept['date'], kept['datetime'], kept['datetime in a zone']]})
        back = uacpy.load(x.save(tmp_path / 'x.npz'))
        _same_values(x.metadata, back.metadata, 'metadata', ordered=True)

    def test_a_carrier_held_in_metadata_comes_back_as_its_class(
            self, tmp_path):
        env = _environment()
        held = {'env': env, 'source': uacpy.Source(depths=50.0,
                                                   frequencies=100.0),
                'bottom': uacpy.BoundaryProperties(sound_speed=1600.0,
                                                   density=1.5),
                'listed': [env.ssp, (env.bathymetry,)]}
        back = uacpy.load(self._holding(held).save(tmp_path / 'x.npz'))
        assert type(back.metadata['v']['env']) is uacpy.Environment
        assert type(back.metadata['v']['listed'][1][0]) is uacpy.Bathymetry
        _same_values(held, back.metadata['v'])

    #: Values an archive cannot hold exactly: ``save`` refuses each, naming
    #: where it sits, and writes nothing.
    REFUSED = {
        'an integer key': {1: 'a', 2: 'b'},
        'a tuple key': {(1, 2): 'a'},
        'keys that would collide as text': {1: 'a', '1': 'b'},
        'a bool key': {True: 1},
        'a numpy key': {np.int64(3): 1.0},
        'a masked array': np.ma.masked_array([1.0, 2.0],
                                             mask=[False, True]),
        'an array of objects': np.array([1, 'a'], dtype=object),
        'a set': {1, 2},
        'bytes': b'abc',
        'a function': len,
        'a nested one': {'deep': [1, {2, 3}]},
    }

    @pytest.mark.parametrize('name', [*REFUSED, 'a path', 'an enum member',
                                      'a timedelta', 'a result',
                                      'a carrier of another package'])
    def test_what_cannot_be_kept_exactly_is_refused_naming_where_it_is(
            self, name, tmp_path):
        import datetime
        import pathlib
        from uacpy.core.run_settings import RunMode
        refused = {**self.REFUSED,
                   'a path': pathlib.Path('/tmp/x'),
                   'an enum member': RunMode.RAYS,
                   'a timedelta': datetime.timedelta(seconds=5),
                   'a result': _field(),
                   'a carrier of another package': _CarrierOfAnotherPackage(
                       sound_speed=1500.0)}
        path = self._holding('kept').save(tmp_path / 'x.npz')
        before = path.read_bytes()
        with pytest.raises(ConfigurationError, match=r"metadata\['v'\]"):
            self._holding(refused[name]).save(path)
        # Nothing is written: the file there before is as it was.
        assert path.read_bytes() == before
        assert [q.name for q in tmp_path.iterdir()] == ['x.npz']

    @pytest.mark.parametrize('suffix', ['.npz', '.nc'])
    @pytest.mark.parametrize('held_as', ['itself', 'a slab', 'a component'])
    def test_a_result_class_of_another_package_is_refused_at_save(
            self, tmp_path, suffix, held_as):
        """``uacpy.load`` rebuilds the classes of uacpy alone, so a file of
        a subclass defined elsewhere could not be read back: ``save`` says
        so, naming the class and the uacpy class to save instead."""
        from uacpy.core.results import ResultStack
        mine = {'itself': lambda: _FieldOfAnotherPackage(
                    data=_field().data, coords=_field().coords,
                    frequencies=100.0),
                'a slab': lambda: ResultStack(
                    [_RaysOfAnotherPackage(rays=_rays().rays)] * 2,
                    [1.0, 2.0], coordinate_name='case'),
                'a component': lambda: Field(
                    data=_field().data, coords=_field().coords,
                    frequencies=100.0, components={
                        'arrivals': _RaysOfAnotherPackage(
                            rays=_rays().rays)})}[held_as]()
        with pytest.raises(ConfigurationError,
                           match='OfAnotherPackage') as refusal:
            mine.save(tmp_path / f'x{suffix}')
        base = 'Field' if held_as == 'itself' else 'Rays'
        assert f'{base}.from_dict' in refusal.value.remediation
        assert list(tmp_path.iterdir()) == []

    def test_a_write_that_fails_leaves_the_file_that_was_there(
            self, tmp_path, monkeypatch):
        """The archive is written beside its path and moved over it once
        whole, so a disk that fills mid-write costs the new file, not the
        one already saved."""
        first = _field()
        path = first.save(tmp_path / 'x.npz')

        def disk_full(file, **members):
            file.write(b'half an archive')
            raise OSError(28, 'No space left on device')

        monkeypatch.setattr(np, 'savez', disk_full)
        with pytest.raises(OSError, match='No space left'):
            _field_with_everything().save(path)
        monkeypatch.undo()
        _same(first, uacpy.load(path))
        assert [q.name for q in tmp_path.iterdir()] == ['x.npz']

    def test_a_path_that_names_no_file_is_a_missing_file(self, tmp_path):
        with pytest.raises(uacpy.MissingFileError, match='x.npz'):
            uacpy.load(tmp_path / 'x.npz')

    def test_a_pickled_member_is_refused_unread(self, tmp_path):
        """A member holding a pickle is never unpickled: the file is
        refused, and what the pickle would run does not run."""
        import json
        marker = tmp_path / 'ran'

        class Runs:
            def __reduce__(self):
                return (Path(marker).write_text, ('ran',))

        from pathlib import Path
        path = _field().save(tmp_path / 'x.npz')
        with np.load(path) as archive:
            members = {name: archive[name] for name in archive.files}
        record = json.loads(str(members['uacpy_record']))
        payload = next(name for name in members if name != 'uacpy_record')
        members[payload] = np.array([Runs()], dtype=object)
        np.savez(path, **members)
        assert record['__class__'] == 'uacpy.core.results.Field'
        with pytest.raises(uacpy.FileFormatError, match='x.npz'):
            uacpy.load(path)
        assert not marker.exists()

    def test_saving_over_a_file_keeps_its_permissions(self, tmp_path):
        """The archive is moved over the file there, which keeps the mode
        it had: a result saved privately stays private."""
        import os
        import stat
        path = _field().save(tmp_path / 'x.npz')
        os.chmod(path, 0o600)
        _field_with_everything().save(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert type(uacpy.load(path)) is Field

    def test_a_write_protected_file_is_not_replaced(self, tmp_path):
        """Moving a new file over one needs only the directory's
        permission, so a file its owner made read-only would be replaced
        all the same: ``save`` refuses, as writing into the file would."""
        import os
        import stat
        if os.geteuid() == 0:
            pytest.skip('root writes any file')
        path = _field().save(tmp_path / 'kept.npz')
        os.chmod(path, 0o444)
        before = path.read_bytes()
        with pytest.raises(ConfigurationError, match='kept.npz'):
            _field_with_everything().save(path)
        assert path.read_bytes() == before
        assert stat.S_IMODE(path.stat().st_mode) == 0o444
        assert [q.name for q in tmp_path.iterdir()] == ['kept.npz']

    def test_a_directory_that_does_not_exist_is_refused_naming_the_path(
            self, tmp_path):
        """The refusal names the path given and the directory that is
        missing, not the temporary file the archive is first written to."""
        with pytest.raises(ConfigurationError, match='x.npz') as refusal:
            _field().save(tmp_path / 'absent' / 'x.npz')
        assert 'absent' in str(refusal.value)
        assert '.part' not in str(refusal.value)

    def test_a_new_file_in_a_read_only_directory_is_refused_naming_the_path(
            self, tmp_path):
        import os
        if os.geteuid() == 0:
            pytest.skip('root writes any directory')
        folder = tmp_path / 'kept'
        folder.mkdir()
        os.chmod(folder, 0o555)
        try:
            with pytest.raises(ConfigurationError, match='x.npz') as refusal:
                _field().save(folder / 'x.npz')
            assert '.part' not in str(refusal.value)
            assert list(folder.iterdir()) == []
        finally:
            os.chmod(folder, 0o755)

    def test_a_writable_file_in_a_read_only_directory_is_written_in_place(
            self, tmp_path):
        """No file can be created beside it to move over it, and the file
        itself may be written, as opening it for writing shows: the
        archive goes into the file."""
        import os
        if os.geteuid() == 0:
            pytest.skip('root writes any directory')
        folder = tmp_path / 'kept'
        folder.mkdir()
        path = _field().save(folder / 'x.npz')
        os.chmod(folder, 0o555)
        try:
            saved = _field_with_everything()
            assert saved.save(path) == path
            _same_values(saved.to_dict(), uacpy.load(path).to_dict())
            assert [q.name for q in folder.iterdir()] == ['x.npz']
        finally:
            os.chmod(folder, 0o755)

    def test_saving_through_a_symlink_writes_its_target(self, tmp_path):
        target = _field().save(tmp_path / 'target.npz')
        link = tmp_path / 'link.npz'
        link.symlink_to(target)
        saved = _field_with_everything()
        assert saved.save(link) == link
        assert link.is_symlink()
        _same_values(saved.to_dict(), uacpy.load(target).to_dict())
        assert sorted(q.name for q in tmp_path.iterdir()) == [
            'link.npz', 'target.npz']

    def test_a_record_nested_past_the_recursion_limit_is_a_format_error(
            self, tmp_path):
        import json
        path = _field().save(tmp_path / 'x.npz')
        with np.load(path) as archive:
            members = {name: archive[name] for name in archive.files}
        record = json.loads(str(members['uacpy_record']))
        record['metadata'] = 'three thousand dicts deep'
        members['uacpy_record'] = np.array(json.dumps(record).replace(
            '"three thousand dicts deep"',
            '{"a":' * 3000 + '1' + '}' * 3000))
        np.savez(path, **members)
        with pytest.raises(uacpy.FileFormatError, match='x.npz'):
            uacpy.load(path)

    @pytest.mark.parametrize('damage', [
        {'metadata': {'x': {'__mapping__': 5}}},
        {'metadata': {'x': {'__carrier__': 5}}},
        {'metadata': {'x': {'__complex__': 5}}},
        {'metadata': {'x': {'__datetime__': 5}}},
        {'metadata': {'x': {'__tuple__': 5}}},
        {'metadata': {'x': {'__member__': 'no_such_member'}}},
        {'metadata': {'x': {'__scalar__': ['a']}}},
        {'frequencies': 'abc'},
        {'coords': 7},
    ], ids=lambda damage: str(damage)[:38])
    def test_a_damaged_record_is_a_file_format_error(self, tmp_path, damage):
        """Whatever the damage raises while the record is read or its
        class rebuilt, the refusal is the typed one and names the file."""
        import json
        path = _field().save(tmp_path / 'x.npz')
        with np.load(path) as archive:
            members = {name: archive[name] for name in archive.files}
        record = json.loads(str(members['uacpy_record']))
        record.update(damage)
        members['uacpy_record'] = np.array(json.dumps(record))
        np.savez(path, **members)
        with pytest.raises(uacpy.FileFormatError, match='x.npz'):
            uacpy.load(path)

    @pytest.mark.parametrize('content', ['to_dict', 'garbage', 'empty',
                                         'no_class'])
    def test_an_archive_uacpy_did_not_save_is_refused(self, tmp_path,
                                                      content):
        """The ``np.savez(path, **x.to_dict())`` file of the plain-type
        route among them: it holds pickles, and its own ``from_dict``
        reads it."""
        import json
        path = tmp_path / 'x.npz'
        if content == 'to_dict':
            np.savez(path, **_field().to_dict())
        elif content == 'garbage':
            path.write_bytes(b'not a zip archive')
        elif content == 'empty':
            path.write_bytes(b'')
        else:
            np.savez(path, uacpy_record=np.array(json.dumps({'data': 1})))
        with pytest.raises(uacpy.FileFormatError, match='x.npz'):
            uacpy.load(path)


class TestUnitsAreWrittenAsCfAttributes:

    def test_every_payload_and_coordinate_states_its_unit(self):
        pytest.importorskip('xarray')
        ds = MAKERS['Arrivals']().to_xarray()
        assert ds['delays'].attrs['units'] == 's'
        assert ds['phases'].attrs['units'] == 'rad'
        assert ds['source_angles_deg'].attrs['units'] == 'deg'
        assert ds['depth'].attrs['units'] == 'm'

    def test_a_unitless_column_carries_no_units_attribute(self):
        pytest.importorskip('xarray')
        ds = MAKERS['Arrivals']().to_xarray()
        assert 'units' not in ds['n_top_bounces'].attrs
        # An amplitude is the pressure a path delivers from the unit source.
        assert ds['amplitudes'].attrs['units'] == 'Pa'

    def test_a_field_is_exported_under_the_name_of_what_its_numbers_are(self):
        """A field's variable is named for what its numbers are —
        ``pressure`` in Pa, ``transmission_loss`` in dB, a received
        spectrum ``received_spectrum`` and its dB view
        ``received_spectrum_level`` — and its CF ``long_name`` says the same
        in words (a level at a source level, a received level);
        ``attrs['kind']`` keeps the kind, so reading the array back gives
        the field's kind again, with ``long_name`` out of the metadata."""
        pytest.importorskip('xarray')
        field = Field(data=np.full((2, 3), 0.5 + 0.1j),
                      coords={'depth': np.array([10.0, 20.0]),
                              'range': np.array([1e3, 2e3, 3e3])},
                      frequencies=100.0)
        da = field.to_xarray()
        assert (da.name, da.attrs['long_name']) == (
            'pressure', 'acoustic pressure')
        tl = field.to_dB()
        da = tl.to_xarray()
        assert (da.name, da.attrs['kind'], da.attrs['units'],
                da.attrs['long_name']) == (
            'transmission_loss', 'pressure', 'dB', 'transmission loss')
        back = Field.from_xarray(da)
        assert (back.kind, back.unit) == ('pressure', 'dB')
        assert 'long_name' not in (back.metadata or {})
        level = tl.at_source_level(170.0).to_xarray()
        assert (level.name, level.attrs['long_name']) == (
            'level', 'received level')
        spectrum = Field(data=np.hanning(8),
                         coords={'time': np.arange(8) / 1000.0},
                         kind='pressure', unit='Pa').to_transfer_function()
        da = spectrum.to_xarray()
        assert (da.name, da.attrs['long_name']) == (
            'received_spectrum', 'received spectrum')
        assert Field.from_xarray(da).kind == 'received_spectrum'
        da = spectrum.to_dB().to_xarray()
        assert (da.name, da.attrs['long_name']) == (
            'received_spectrum_level', 'received spectrum level')

    def test_a_sample_rate_of_another_kind_is_metadata(self):
        """Only a received spectrum states its record's sample rate; the
        ``sample_rate`` attr of any other array (a recording's, say) reads
        back as metadata, beside the rate its time axis gives."""
        xr = pytest.importorskip('xarray')
        da = xr.DataArray(np.zeros(8), dims=['time'],
                          coords={'time': np.arange(8) / 48000.0},
                          attrs={'kind': 'pressure', 'units': 'Pa',
                                 'sample_rate': 48000})
        trace = Field.from_xarray(da)
        assert trace.metadata == {'sample_rate': 48000}
        assert trace.sample_rate == pytest.approx(48000.0)
        # Its transform states the rate the time axis gives, once.
        spectrum = trace.to_transfer_function()
        assert spectrum.sample_rate == trace.sample_rate
        assert 'sample_rate' not in (spectrum.metadata or {})
        assert Field.from_xarray(spectrum.to_xarray()).sample_rate \
            == spectrum.sample_rate

    def test_a_users_long_name_is_kept_both_ways(self, tmp_path):
        """A ``long_name`` the field's metadata holds is the user's: it is
        written in place of uacpy's and reads back as metadata, from the
        array and from a file; uacpy's own for the kind and unit reads back
        as nothing."""
        pytest.importorskip('xarray')
        tl = Field(data=np.full((2, 3), 0.5 + 0.1j),
                   coords={'depth': np.array([10.0, 20.0]),
                           'range': np.array([1e3, 2e3, 3e3])},
                   frequencies=100.0,
                   metadata={'long_name': 'TL along the shelf'}).to_dB()
        da = tl.to_xarray()
        assert da.attrs['long_name'] == 'TL along the shelf'
        assert Field.from_xarray(da).metadata['long_name'] == \
            'TL along the shelf'
        tl.to_netcdf(tmp_path / 'tl.nc')
        assert Field.from_netcdf(tmp_path / 'tl.nc').metadata[
            'long_name'] == 'TL along the shelf'
        da.attrs['long_name'] = 'transmission loss'
        assert 'long_name' not in (Field.from_xarray(da).metadata or {})

    def test_modes_state_the_wavenumber_and_group_speed_units(self):
        pytest.importorskip('xarray')
        ds = MAKERS['Modes']().to_xarray()
        assert (ds['k'].attrs['units'], ds['group_speeds'].attrs['units']) \
            == ('rad/m', 'm/s')


class TestTablesAreDataFrames:

    @pytest.mark.parametrize('name, rows', [('Arrivals', 4), ('Rays', 2),
                                            ('Modes', 2),
                                            ('ReflectionCoefficient', 6)])
    def test_one_row_per_record(self, name, rows):
        pytest.importorskip('pandas')
        assert len(MAKERS[name]().to_dataframe()) == rows

    def test_a_result_table_carries_its_environment_identity(self):
        """``df.attrs`` holds the result's ``location``, ``transect``,
        ``date`` and ``data_sources`` beside ``units``, and only ``units``
        for a result that holds none of them."""
        pytest.importorskip('pandas')
        arrivals = MAKERS['Arrivals']()
        attrs = arrivals.to_dataframe().attrs
        for name in ('location', 'transect', 'date', 'data_sources'):
            assert attrs[name] == getattr(arrivals, name), name
        assert attrs['transect'] == _ENVIRONMENT['transect']
        bare = Arrivals(by_receiver=arrivals.by_receiver,
                        receiver_depths=[10.0, 20.0],
                        receiver_ranges=[100.0, 200.0])
        assert set(bare.to_dataframe().attrs) == {'units'}

    @pytest.mark.parametrize('kind, column', [('Bathymetry', 'depth'),
                                              ('Altimetry', 'height')])
    def test_a_range_profile_is_a_range_value_table(self, kind, column):
        """A Bathymetry / Altimetry is one (range, value) row per node, as
        ``to_pairs`` gives it, with the units ``to_xarray`` writes."""
        pytest.importorskip('pandas')
        profile = getattr(uacpy, kind)(ranges=[0.0, 500.0, 1000.0],
                                       **{column + 's': [100.0, 90.0, 80.0]})
        frame = profile.to_dataframe()
        np.testing.assert_array_equal(frame[['range', column]].to_numpy(),
                                      profile.to_pairs())
        assert frame.attrs['units'] == {'range': 'm', column: 'm'}

    def test_a_range_independent_profile_writes_no_range_dimension(self):
        """A 1-D SoundSpeedProfile has no range coordinate, so its xarray
        form is on depth alone, and it reads back as the same profile."""
        pytest.importorskip('xarray')
        ssp = uacpy.SoundSpeedProfile.from_pairs([(0.0, 1500.0),
                                                  (100.0, 1490.0)])
        ds = ssp.to_xarray()
        assert ds['sound_speed'].dims == ('depth',)
        assert 'range' not in ds.dims
        back = uacpy.SoundSpeedProfile.from_xarray(ds)
        np.testing.assert_array_equal(back.sound_speed, ssp.sound_speed)
        assert back.ranges is None

    @pytest.mark.parametrize('name', ['Field', 'Covariance', 'Replicas',
                                      'GreensFunction'])
    def test_a_gridded_type_names_its_labelled_form(self, name):
        with pytest.raises(ConfigurationError, match='gridded'):
            MAKERS[name]().to_dataframe()

    @pytest.mark.parametrize('name', ['Environment', 'Source', 'Receiver'])
    def test_a_type_with_no_array_says_so_rather_than_gridded(self, name):
        """An Environment, a Source or a Receiver holds no data values: the
        refusal points to ``to_dict`` (and a Receiver's ``grid()``) and a
        held carrier's table, not to a flattened ``to_xarray`` that holds no
        data variable."""
        from uacpy.core.receiver import Receiver
        from uacpy.core.source import Source
        carrier = {'Environment': _environment,
                   'Source': lambda: Source(depths=10.0, frequencies=100.0),
                   'Receiver': lambda: Receiver(depths=[10.0],
                                                ranges=[100.0])}[name]()
        with pytest.raises(ConfigurationError,
                           match=rf"an? {name} holds no data values") as err:
            carrier.to_dataframe()
        assert 'gridded' not in str(err.value)
        assert 'to_dict()' in str(err.value)

    def test_the_arrival_table_places_each_arrival_at_its_receiver(self):
        pytest.importorskip('pandas')
        df = MAKERS['Arrivals']().to_dataframe()
        assert list(df['receiver_depth']) == [10.0, 10.0, 20.0, 20.0]
        assert list(df['receiver_range']) == [100.0, 100.0, 200.0, 200.0]
        assert list(df['kind']) == ['bottom', 'both', 'bottom', 'both']

    def test_the_mode_table_turns_im_k_into_a_decay_rate(self):
        pytest.importorskip('pandas')
        df = MAKERS['Modes']().to_dataframe()
        # 20 log10(e) dB per neper, 1000 m per km.
        np.testing.assert_allclose(df['attenuation_dB_per_km'],
                                   [8.685889638e-2, 1.737177928e-1])
        np.testing.assert_allclose(df['phase_speed'],
                                   2 * np.pi * 100.0 / np.array([0.40, 0.39]))

    def test_the_ray_table_measures_each_path(self):
        pytest.importorskip('pandas')
        df = MAKERS['Rays']().to_dataframe()
        np.testing.assert_allclose(df['length'], [10.0, 5.0])
        assert list(df['n_vertices']) == [3, 2]
        assert np.isnan(df['miss_distance']).all()

    @pytest.mark.parametrize('name, units', [
        ('Arrivals', {'delay': 's', 'delay_imag': 's', 'phase': 'rad',
                      'source_angle_deg': 'deg', 'receiver_angle_deg': 'deg',
                      'receiver_depth': 'm', 'receiver_range': 'm',
                      'amplitude': 'Pa', 'kind': ''}),
        ('Rays', {'launch_angle_deg': 'deg', 'length': 'm',
                  'miss_distance': 'm', 'n_vertices': ''}),
        ('Modes', {'k_real': 'rad/m', 'k_imag': 'rad/m',
                   'phase_speed': 'm/s', 'group_speed': 'm/s',
                   'attenuation_dB_per_km': 'dB/km', 'mode': ''}),
        ('ReflectionCoefficient', {'angle_deg': 'deg', 'magnitude': '',
                                   'phase': 'rad'}),
    ])
    def test_every_column_carries_its_unit(self, name, units):
        """``df.attrs['units']`` names every column's unit — the units
        ``to_xarray`` writes as CF attributes, under the table's names."""
        pytest.importorskip('pandas')
        df = MAKERS[name]().to_dataframe()
        assert set(df.attrs['units']) == set(df.columns)
        for column, unit in units.items():
            assert df.attrs['units'][column] == unit, column

    def test_the_seabed_table_carries_the_carriers_units(self):
        pytest.importorskip('pandas')
        df = _environment().bottom.to_dataframe()
        units = df.attrs['units']
        assert set(units) == set(df.columns)
        assert (units['sound_speed'], units['density'], units['attenuation'],
                units['top'], units['roughness']) == (
                    'm/s', 'g/cm³', 'dB/λ', 'm', 'm')


class TestArrivalsKeepOneTable:

    def test_by_receiver_is_regrouped_from_the_table_cell_for_cell(self):
        a = MAKERS['Arrivals']()
        cell = a.by_receiver[0][1][1]
        assert cell['n_arrivals'] == 2
        np.testing.assert_array_equal(cell['delays'], [0.10, 0.12])
        assert cell['n_top_bounces'].dtype == np.int32
        empty = a.by_receiver[0][0][1]
        assert empty['n_arrivals'] == 0 and empty['delays'].size == 0

    def test_a_filter_shrinks_the_records_and_the_cells_together(self):
        a = MAKERS['Arrivals']().filter_by_bounces('both')
        assert len(a) == 2
        assert sum(c['n_arrivals'] for row in a.by_receiver[0]
                   for c in row) == 2

    @pytest.mark.parametrize('edit', [
        lambda a: a.arrivals.__setitem__(0, {}),
        lambda a: a.arrivals.append({}),
        lambda a: a.arrivals[0].__setitem__('delay', 99.0),
        lambda a: a.by_receiver.__setitem__(0, []),
        lambda a: a.by_receiver[0][1].append({}),
        lambda a: a.by_receiver[0][1][1].__setitem__('n_arrivals', 0),
    ])
    def test_an_edit_of_a_derived_view_is_refused(self, edit):
        a = MAKERS['Arrivals']()
        with pytest.raises(TypeError, match='read-only view'):
            edit(a)
        assert a.delays[0] == 0.10 and len(a) == 4

    def test_a_cell_array_is_read_only(self):
        cell = MAKERS['Arrivals']().by_receiver[0][1][1]
        with pytest.raises(ValueError, match='read-only'):
            cell['delays'][0] = 0.0

    def test_a_copy_of_a_view_is_editable(self):
        import copy
        records = copy.copy(MAKERS['Arrivals']().arrivals)
        records.append({})
        assert type(records) is list

    def test_the_bulk_columns_are_read_only(self):
        a = MAKERS['Arrivals']()
        for name in ('delays', 'amplitudes', 'n_top_bounces', 'delays_imag',
                     'receiver_depth', 'receiver_range'):
            assert not getattr(a, name).flags.writeable, name

    def test_trimming_ranges_renumbers_the_kept_cells(self):
        # Bellhop trims the range columns it padded: what is kept must be
        # the cells lo..hi-1 of the grid, under indices that start at 0.
        a = MAKERS['Arrivals']()
        before = a.by_receiver
        a._trim_ranges(1, 2)
        assert list(a.receiver_ranges) == [200.0]
        after = a.by_receiver
        assert len(after[0][0]) == 1
        for d in range(2):
            np.testing.assert_array_equal(after[0][d][0]['delays'],
                                          before[0][d][1]['delays'])
        assert set(np.asarray(a.to_dict()['range_idx'])) == {0}

    def test_an_irregular_grid_pairs_the_depth_with_the_range(self):
        cell = MAKERS['Arrivals']().by_receiver[0][1][1]
        a = Arrivals(by_receiver=[[[cell, cell]]],
                     receiver_depths=[10.0, 20.0],
                     receiver_ranges=[100.0, 200.0])
        assert list(a.receiver_depth) == [10.0, 10.0, 20.0, 20.0]


class TestFieldAxesAndViews:

    @pytest.mark.parametrize('accessor, axis, first', [
        ('depths', 'depth', 10.0), ('ranges', 'range', 100.0)])
    def test_an_axis_accessor_cannot_change_the_field(self, accessor, axis,
                                                      first):
        f = _field()
        with pytest.raises(ValueError, match='read-only'):
            getattr(f, accessor)[0] = -1.0
        assert f.coords[axis][0] == first

    def test_the_level_view_is_minus_the_db_view(self):
        f = _field()
        np.testing.assert_array_equal(f.view('level'), -f.view('dB'))

    @pytest.mark.parametrize('value, expected', [
        ('magnitude', np.abs), ('phase', np.angle),
        ('real', np.real), ('imag', np.imag)])
    def test_each_view_is_its_function_of_the_data(self, value, expected):
        f = _field()
        np.testing.assert_array_equal(f.view(value), expected(f.data))

    def test_an_unknown_view_is_refused(self):
        with pytest.raises(ConfigurationError) as excinfo:
            _field().view('mag_dB')
        assert excinfo.value.code == 'choice.unknown'
        assert excinfo.value.parameter == 'value'

    @pytest.mark.parametrize('value', ['magnitude', 'phase', 'imag'])
    def test_a_complex_view_of_real_data_is_refused(self, value):
        f = Field(data=np.ones((2, 2)), coords={'depth': [1.0, 2.0],
                                               'range': [1.0, 2.0]},
                  unit='dB')
        with pytest.raises(ConfigurationError) as excinfo:
            f.view(value)
        assert excinfo.value.code == 'field.not_complex'
        assert excinfo.value.parameter == 'value'


def test_a_greens_function_dict_without_its_payload_is_refused():
    """Only the current layout is read: the payload is ``data``."""
    d = _greens_function(False).to_dict()
    d['values'] = d.pop('data')
    with pytest.raises(ConfigurationError, match='data'):
        GreensFunction.from_dict(d)


# ── carriers ───────────────────────────────────────────────────────────────


def _environment():
    import uacpy
    from uacpy.data.sources import SOURCES, DataProvenance
    gebco = DataProvenance(source=SOURCES['gebco'], data_date='2024',
                           data_point=(43.01, 7.02),
                           requested_point=(43.0, 7.0))
    return uacpy.Environment(
        name='saved', date='2024-05-01', location=(43.0, 7.0),
        bathymetry=uacpy.Bathymetry(ranges=[0.0, 1000.0, 2000.0],
                                    depths=[100.0, 120.0, 90.0],
                                    data_sources=[gebco]),
        ssp=uacpy.SoundSpeedProfile(
            depths=[0.0, 50.0, 120.0],
            sound_speed=[[1500.0, 1501.0], [1490.0, 1491.0],
                         [1480.0, 1481.0]], ranges=[0.0, 2000.0]),
        altimetry=uacpy.Altimetry(ranges=[0.0, 2000.0], heights=[0.0, 1.0]),
        bottom=uacpy.Bottom(columns=[uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                        density=1.6, attenuation=0.3)],
            halfspace=uacpy.BoundaryProperties(
                sound_speed=1800.0, density=2.0, attenuation=0.2,
                shear_speed=400.0))]),
        absorption=uacpy.FrancoisGarrison(temperature=10.0,
                                          salinity=35.0, pH=8.0))


def _plain(d):
    """A to_dict as comparable plain values: arrays as (dtype, list)."""
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_plain(v) for v in d]
    if isinstance(d, np.ndarray):
        return (d.dtype.str, d.tolist())
    return d


class TestAnEnvironmentSavesAndLoads:

    def test_the_npz_round_trip_is_the_carrier(self, tmp_path):
        """``np.savez(path, **c.to_dict())`` and ``from_dict`` of what
        ``np.load`` returns rebuild the environment, each carrier it is
        built from and the carriers saved on their own, every value of the
        type ``to_dict`` gave."""
        env = _environment()
        column = env.bottom.columns[0]
        carriers = [env, env.altimetry, env.absorption, column,
                    column.layers[0], column.halfspace,
                    *TestEveryCarrierReadsBackItsNetcdfFile._carriers()]
        for i, carrier in enumerate(carriers):
            np.savez(tmp_path / f'c{i}.npz', **carrier.to_dict())
            with np.load(tmp_path / f'c{i}.npz', allow_pickle=True) as f:
                back = type(carrier).from_dict(dict(f))
            _same_values(back.to_dict(), carrier.to_dict(),
                         type(carrier).__name__)

    def test_the_netcdf_holds_one_group_per_carrier(self, tmp_path):
        xr = pytest.importorskip('xarray')
        pytest.importorskip('h5netcdf')
        pytest.importorskip('h5py')
        import uacpy
        env = _environment()
        env.to_netcdf(tmp_path / 'env.nc', engine='h5netcdf')
        with xr.open_dataset(tmp_path / 'env.nc', group='ssp',
                             engine='h5netcdf') as ssp:
            assert ssp['sound_speed'].dims == ('depth', 'range')
            assert ssp['sound_speed'].attrs['units'] == 'm/s'
        back = uacpy.Environment.from_netcdf(tmp_path / 'env.nc',
                                             engine='h5netcdf')
        assert _plain(back.to_dict()) == _plain(env.to_dict())

    @pytest.mark.parametrize('engine', ['netcdf4', 'h5netcdf'])
    def test_the_netcdf_states_its_site_and_date_as_acdd_attributes(
            self, tmp_path, engine):
        """The root's global attributes give the location as an ACDD 1.3
        bounding box and the date as ``time_coverage_start``; an
        environment with neither writes none of them, and the file reads
        back from its own record either way."""
        xr = pytest.importorskip('xarray')
        pytest.importorskip({'netcdf4': 'netCDF4'}.get(engine, engine))
        import uacpy
        from uacpy.core._export import ACDD_ATTRS
        env = _environment()
        env.to_netcdf(tmp_path / 'env.nc', engine=engine)
        with xr.open_dataset(tmp_path / 'env.nc', engine=engine) as root:
            attrs = dict(root.attrs)
        assert {k: attrs[k] for k in ACDD_ATTRS} == {
            'geospatial_lat_min': 43.0, 'geospatial_lat_max': 43.0,
            'geospatial_lon_min': 7.0, 'geospatial_lon_max': 7.0,
            'geospatial_lat_units': 'degrees_north',
            'geospatial_lon_units': 'degrees_east',
            'time_coverage_start': '2024-05-01', 'Conventions': 'ACDD-1.3'}
        back = uacpy.Environment.from_netcdf(tmp_path / 'env.nc',
                                             engine=engine)
        assert _plain(back.to_dict()) == _plain(env.to_dict())
        plain = uacpy.Environment(bathymetry=100.0)
        plain.to_netcdf(tmp_path / 'plain.nc', engine=engine)
        with xr.open_dataset(tmp_path / 'plain.nc', engine=engine) as root:
            assert not set(root.attrs) & set(ACDD_ATTRS)

    def test_the_acdd_box_spans_a_transect_and_crosses_the_antimeridian(
            self):
        """The box holds the location and the transect's ends; its
        longitudes run west to east along the narrowest arc, so a track
        across 180° has ``geospatial_lon_min`` > ``geospatial_lon_max``."""
        from uacpy.core._export import acdd_attrs
        box = acdd_attrs((46.25, -4.45), ((46.2, -4.5), (46.3, -4.4)))
        assert (box['geospatial_lat_min'], box['geospatial_lat_max'],
                box['geospatial_lon_min'], box['geospatial_lon_max']) \
            == (46.2, 46.3, -4.5, -4.4)
        across = acdd_attrs((0.0, 180.0), ((-1.0, 179.0), (1.0, -179.0)))
        assert (across['geospatial_lon_min'], across['geospatial_lon_max']) \
            == (179.0, -179.0)
        # A longitude past 180 is read in [-180, 180).
        assert acdd_attrs((10.0, 350.0))['geospatial_lon_min'] == -10.0
        assert 'time_coverage_start' not in box
        # A file writing ACDD attributes names the convention; one with
        # none of them writes nothing.
        assert box['Conventions'] == 'ACDD-1.3'
        assert acdd_attrs() == {}

    def test_the_provenance_is_saved_by_source_id_and_restored(self):
        import uacpy
        env = _environment()
        saved = env.to_dict()['bathymetry']['data_sources'][0]
        assert saved['__provenance__'] == 'gebco'
        back = uacpy.Environment.from_dict(env.to_dict())
        record = back.bathymetry.data_sources[0]
        assert record.source.id == 'gebco'
        assert record.data_point == (43.01, 7.02)
        # The catalogue record itself, the object a fetch attaches.
        from uacpy.data.sources import SOURCES
        assert record.source is SOURCES['gebco']

    def test_a_class_path_outside_the_package_is_refused(self):
        import uacpy
        d = _environment().to_dict()
        d['ssp'] = dict(d['ssp'], __class__='os.system')
        with pytest.raises(ConfigurationError, match='not a uacpy class'):
            uacpy.Environment.from_dict(d)

    def test_a_vacuum_surface_round_trips(self):
        import uacpy
        env = _environment()
        assert env.surface.acoustic_type == 'vacuum'
        back = uacpy.Environment.from_dict(env.to_dict())
        assert back.surface.acoustic_type == 'vacuum'


def _saved_classes():
    """Every class of the package a saved file names by its path, with the
    base its loader holds it to: the carriers and records, the results and
    the engines' settings."""
    import importlib
    import pkgutil
    from uacpy.core._export import CarrierExport
    from uacpy.core.results import Result
    from uacpy.core.run_settings import EngineSettings
    for info in pkgutil.walk_packages(uacpy.__path__, 'uacpy.'):
        if not {'tests', 'third_party', '__main__'} & set(info.name.split('.')):
            importlib.import_module(info.name)
    found = {}
    for base in (CarrierExport, Result, EngineSettings):
        todo = [base]
        while todo:
            cls = todo.pop()
            todo.extend(cls.__subclasses__())
            # The settings class of an engine a test defines, in a test
            # module or in a package it writes, is not the package's.
            if (cls.__module__.startswith('uacpy.')
                    and not cls.__module__.startswith('uacpy.tests.')):
                found.setdefault(cls, base)
    return found


class TestAFileNamesOnlyTheClassesThePackageSaves:
    """A saved file names the class to rebuild by a dotted path, and the
    loader looks the class up in the module the path names. The modules it
    imports on a file's word are the homes of the classes the package saves
    (``_SAVED_CLASS_HOMES``), which only define; a path naming any other
    module of the package is refused before the module is imported, so
    loading a file runs none of it. An example script is such a module."""

    @pytest.fixture
    def decoy(self, tmp_path):
        """``(module, marker)``: a module importable as ``uacpy.<name>``
        that writes the file ``marker`` when it runs and offers the classes
        a loader would accept."""
        import sys
        name = 'decoy_a_file_names'
        marker = tmp_path / 'ran'
        (tmp_path / f'{name}.py').write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('ran')\n"
            "from uacpy.core import SoundSpeedProfile\n"
            "from uacpy.core.results import Field\n"
            "from uacpy.core.run_settings import EngineSettings\n")
        uacpy.__path__.append(str(tmp_path))
        try:
            yield f'uacpy.{name}', marker
        finally:
            uacpy.__path__.remove(str(tmp_path))
            sys.modules.pop(f'uacpy.{name}', None)
            vars(uacpy).pop(name, None)

    @staticmethod
    def _load_netcdf_result(module, tmp_path):
        pytest.importorskip('xarray')
        from uacpy.core._export import write_netcdf
        from uacpy.core.results import Result
        saved = _field().to_xarray()
        saved.attrs['uacpy_class'] = f'{module}.Field'
        write_netcdf(saved, tmp_path / 'named.nc')
        return Result.from_netcdf(tmp_path / 'named.nc')

    @staticmethod
    def _load_carrier(module, tmp_path):
        d = _environment().to_dict()
        d['ssp'] = dict(d['ssp'], __class__=f'{module}.SoundSpeedProfile')
        return uacpy.Environment.from_dict(d)

    @staticmethod
    def _load_engine_settings(module, tmp_path):
        from uacpy.core.run_settings import (EngineSettings, RunMode,
                                             RunSettings)
        d = RunSettings(model='X', run_mode=RunMode.COHERENT_TL,
                        frequencies=np.array([100.0]),
                        source_depths=np.array([10.0]),
                        engine=EngineSettings()).to_dict()
        d['engine']['__class__'] = f'{module}.EngineSettings'
        return RunSettings.from_dict(d)

    @staticmethod
    def _load_saved_result(module, tmp_path):
        import json
        path = _field().save(tmp_path / 'named.npz')
        with np.load(path) as archive:
            members = {name: archive[name] for name in archive.files}
        record = json.loads(str(members['uacpy_record']))
        record['__class__'] = f'{module}.Field'
        members['uacpy_record'] = np.array(json.dumps(record))
        np.savez(path, **members)
        return uacpy.load(path)

    @pytest.mark.parametrize('load', ['_load_netcdf_result', '_load_carrier',
                                      '_load_engine_settings',
                                      '_load_saved_result'])
    def test_a_module_the_file_names_is_not_run(self, decoy, tmp_path, load):
        import sys
        module, marker = decoy
        with pytest.raises(ConfigurationError, match='not a uacpy class'):
            getattr(self, load)(module, tmp_path)
        assert not marker.exists(), "the load ran the module the file named"
        assert module not in sys.modules

    @pytest.mark.parametrize('path', [
        'uacpy.examples.example_01_basic_shallow_water.Field',
        'uacpy.tests._save_engine_specs.Field',
        'uacpy.__main__.Field',
        'uacpy.core.results.field.Field',
        'uacpy.visualization.plots.fields.Field',
    ])
    def test_a_path_that_is_no_saved_class_is_refused_unimported(
            self, monkeypatch, path):
        """Nothing is imported for a path whose module is not a home, an
        example script least of all: the import is watched, not run."""
        import importlib
        from uacpy.core._export import _resolve_class
        from uacpy.core.results import Result
        asked = []
        real_import = importlib.import_module

        def watched(name, *args, **kwargs):
            asked.append(name)
            if name.startswith(('uacpy.examples', 'uacpy.__main__')):
                raise ImportError(f'{name} is not to be run by a test')
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, 'import_module', watched)
        with pytest.raises(ConfigurationError, match='not a uacpy class'):
            _resolve_class(path, Result)
        assert asked == []

    def test_a_module_the_program_imported_is_only_looked_in(self, decoy):
        """``already_imported=True`` (the engine settings of a user's own
        engine) finds a class in a module the program itself imported, and
        imports nothing for one it did not."""
        import importlib
        import sys
        from uacpy.core._export import _resolve_class
        from uacpy.core.run_settings import EngineSettings
        module, marker = decoy
        with pytest.raises(ConfigurationError, match='not a uacpy class'):
            _resolve_class(f'{module}.EngineSettings', EngineSettings,
                           already_imported=True)
        assert not marker.exists() and module not in sys.modules
        importlib.import_module(module)        # the program's own import
        assert _resolve_class(f'{module}.EngineSettings', EngineSettings,
                              already_imported=True) is EngineSettings
        # A carrier or a result is one of the package's own: its loader
        # does not look outside the homes, imported or not.
        with pytest.raises(ConfigurationError, match='not a uacpy class'):
            _resolve_class(f'{module}.EngineSettings', EngineSettings)

    def test_every_saved_class_is_found_through_its_home(self):
        from uacpy.core._export import (_SAVED_CLASS_HOMES, _resolve_class,
                                        saved_class_path)
        classes = _saved_classes()
        assert len(classes) > 80
        homes = {saved_class_path(cls).rpartition('.')[0] for cls in classes}
        assert homes == set(_SAVED_CLASS_HOMES), (
            f"core/_export.py: add to _SAVED_CLASS_HOMES "
            f"{sorted(homes - set(_SAVED_CLASS_HOMES))} (the module "
            f"saved_class_path names a new saved class by) and remove "
            f"{sorted(set(_SAVED_CLASS_HOMES) - homes)} (no saved class "
            f"lives there)")
        for cls, base in classes.items():
            assert _resolve_class(saved_class_path(cls), base) is cls

    def test_a_home_not_yet_imported_is_imported_for_its_class(self):
        """A result loaded in a program that ran no engine names its
        engine's settings: the home is imported then."""
        import subprocess
        import sys
        code = (
            "import sys\n"
            "from uacpy.core._export import _resolve_class\n"
            "from uacpy.core.run_settings import EngineSettings\n"
            "assert 'uacpy.models.scooter' not in sys.modules\n"
            "found = _resolve_class('uacpy.models.scooter.ScooterSettings',\n"
            "                       EngineSettings)\n"
            "from uacpy.models.scooter import ScooterSettings\n"
            "assert found is ScooterSettings\n")
        subprocess.run([sys.executable, '-c', code], check=True)


class TestEveryCarrierReadsBackItsNetcdfFile:
    """``to_netcdf`` on a carrier has its ``from_netcdf``: the file reads
    back as the carrier it holds, and a file holding something else is
    refused naming the call that reads it."""

    @staticmethod
    def _carriers():
        import uacpy
        env = _environment()
        return [env.ssp, env.bathymetry, env.bottom, env.surface,
                uacpy.Source(depths=[10.0, 30.0], frequencies=[100.0],
                             weights=[1.0, -1.0]),
                uacpy.Receiver(depths=[10.0], ranges=[100.0, 200.0]),
                uacpy.Thorp(), uacpy.Thorp().table([1000.0, 2000.0])]

    def test_each_carrier_round_trips_through_its_file(self, tmp_path):
        pytest.importorskip('xarray')
        for i, carrier in enumerate(self._carriers()):
            path = tmp_path / f'c{i}.nc'
            carrier.to_netcdf(path)
            back = type(carrier).from_netcdf(path)
            assert type(back) is type(carrier)
            assert _plain(back.to_dict()) == _plain(carrier.to_dict()), \
                type(carrier).__name__

    def test_a_file_of_another_class_is_refused_naming_its_reader(
            self, tmp_path):
        pytest.importorskip('xarray')
        import uacpy
        path = tmp_path / 'r.nc'
        uacpy.Receiver(depths=[10.0], ranges=[100.0]).to_netcdf(path)
        with pytest.raises(ConfigurationError,
                           match='holds a Receiver, not a Source') as err:
            uacpy.Source.from_netcdf(path)
        assert 'Receiver.from_netcdf(path)' in str(err.value)


class TestGriddedCarriersHaveLabelledForms:

    @pytest.mark.parametrize('name, dims, unit', [
        ('ssp', {'sound_speed': ('depth', 'range')}, 'm/s'),
        ('bathymetry', {'depth': ('range',)}, 'm'),
        ('altimetry', {'height': ('range',)}, 'm'),
    ])
    def test_the_values_sit_on_their_axes(self, name, dims, unit):
        pytest.importorskip('xarray')
        carrier = getattr(_environment(), name)
        ds = carrier.to_xarray()
        ((var, want),) = dims.items()
        assert ds[var].dims == want
        assert ds[var].attrs['units'] == unit
        back = type(carrier).from_xarray(ds)
        assert _plain(back.to_dict()) == _plain(carrier.to_dict())

    def test_an_absorption_coefficient_round_trips(self):
        pytest.importorskip('xarray')
        import uacpy
        a = uacpy.Thorp().table([1000.0, 2000.0])
        ds = a.to_xarray()
        assert (ds['alpha'].attrs['units'], ds['frequency'].attrs['units']) \
            == ('dB/km', 'Hz')
        back = type(a).from_xarray(ds)
        np.testing.assert_array_equal(back.data, a.data)
        assert not a.values().flags.writeable

    def test_an_absorption_keeps_its_water_records_through_export(self):
        """A fetched law's ``data_sources`` reach its table and survive
        ``to_dict`` / ``from_dict`` on both."""
        import uacpy
        from uacpy.data.sources import SOURCES, DataProvenance
        woa = (DataProvenance(source=SOURCES['woa23']),)
        law = uacpy.FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0, data_sources=woa)
        table = law.table([1000.0, 2000.0])
        assert table.data_sources == woa
        for carrier in (law, table):
            back = type(carrier).from_dict(carrier.to_dict())
            assert [p.source.id for p in back.data_sources] == ['woa23']

    @pytest.mark.parametrize('name, kwargs, coords', [
        ('Source', dict(depths=[10.0, 30.0], frequencies=[100.0, 200.0, 400.0],
                        weights=[1.0, -1.0]),
         {'depth': ('m', [10.0, 30.0]), 'frequency': ('Hz', [100.0, 200.0, 400.0])}),
        ('Receiver', dict(depths=[10.0, 20.0], ranges=[100.0, 500.0, 900.0]),
         {'depth': ('m', [10.0, 20.0]), 'range': ('m', [100.0, 500.0, 900.0])}),
    ])
    def test_a_source_and_a_receiver_export_their_axes(self, name, kwargs,
                                                       coords):
        """The axes are labelled coordinates with their units, and the
        carrier reads back from them."""
        pytest.importorskip('xarray')
        import uacpy
        carrier = getattr(uacpy, name)(**kwargs)
        ds = carrier.to_xarray()
        for coord, (unit, values) in coords.items():
            np.testing.assert_array_equal(ds[coord].values, values)
            assert ds[coord].attrs['units'] == unit
        back = type(carrier).from_xarray(ds)
        assert _plain(back.to_dict()) == _plain(carrier.to_dict())

    @pytest.mark.parametrize('name, kwargs', [
        ('Source', dict(depths=[10.0], frequencies=[100.0])),
        ('Receiver', dict(depths=[10.0], ranges=[100.0])),
        ('BoundaryProperties', {}),
        ('Thorp', {}),
    ])
    def test_values_of_a_carrier_without_a_payload_is_a_typed_refusal(
            self, name, kwargs):
        # Every attribute of these carriers is a field, not a payload
        # array: values() names that instead of a bare StopIteration.
        import uacpy
        with pytest.raises(ConfigurationError, match='holds no array payload'):
            getattr(uacpy, name)(**kwargs).values()

    def test_a_carrier_nested_in_a_mapping_field_round_trips(self):
        """A carrier inside a mapping field — the WaterProfile record a
        profile law keeps its pairs in, in
        ``AbsorptionCoefficient.parameters`` — is written as its own
        ``to_dict`` and read back as itself, through ``to_dict`` and
        through ``to_xarray``'s JSON."""
        pytest.importorskip('xarray')
        import uacpy
        from uacpy.core._water import WaterProfile
        t = WaterProfile([0.0, 60.0, 200.0], [22.0, 12.0, 10.0])
        a = uacpy.FrancoisGarrison(
            temperature=[(0.0, 22.0), (60.0, 12.0), (200.0, 10.0)], salinity=35.0,
            pH=8.0).table([1000.0, 2000.0])
        saved = a.to_dict()['parameters']['temperature']
        assert saved['__class__'].endswith('WaterProfile')
        for back in (type(a).from_dict(a.to_dict()),
                     type(a).from_xarray(a.to_xarray())):
            assert back.parameters['temperature'] == t
            assert uacpy.FrancoisGarrison(**back.parameters) == \
                uacpy.FrancoisGarrison(**a.parameters)


class TestSeabedAndSurfaceTables:

    def test_a_layered_column_lists_its_layers_then_the_halfspace(self):
        pytest.importorskip('pandas')
        df = _environment().bottom.to_dataframe()
        assert list(df['acoustic_type']) == ['layer', 'half-space']
        assert list(df['top']) == [0.0, 10.0]
        assert list(df['bottom']) == [10.0, np.inf]
        assert list(df['sound_speed']) == [1600.0, 1800.0]

    def test_a_vacuum_surface_carries_no_acoustic_parameter(self):
        pytest.importorskip('pandas')
        df = _environment().surface.to_dataframe()
        assert df['acoustic_type'][0] == 'vacuum'
        assert np.isnan(df['sound_speed'][0])
        assert df['roughness'][0] == 0.0


def test_a_receiver_grid_is_depth_first():
    import uacpy
    Z, R = uacpy.Receiver(depths=[1.0, 2.0], ranges=[10.0, 20.0, 30.0]).grid()
    assert Z.shape == R.shape == (2, 3)
    assert Z[1, 0] == 2.0 and R[0, 2] == 30.0


def test_a_parallel_result_tabulates_its_jobs():
    pytest.importorskip('pandas')
    from uacpy.parallel import ParallelResult
    pr = ParallelResult(results=[object(), None], errors={1: ValueError('x')},
                        labels=['a', 'b'], warnings={0: [(UserWarning, 'w')]})
    df = pr.to_dataframe()
    assert list(df['ok']) == [True, False]
    assert list(df['error_type']) == ['', 'ValueError']
    assert list(df['n_warnings']) == [1, 0]
    # summary() is a one-line string on every other record; the table has
    # the export protocol's name.
    assert not hasattr(ParallelResult, 'summary')


# ── signal results ─────────────────────────────────────────────────────────


class TestSignalResultsExport:

    @staticmethod
    def _x():
        return np.random.default_rng(0).standard_normal(4096)

    def test_a_spectral_estimate_round_trips_with_its_scaling(self):
        pytest.importorskip('xarray')
        from uacpy.acoustic_signal import welch
        w = welch(self._x(), 1000.0, nperseg=256)
        ds = w.to_xarray()
        assert ds['power'].dims == ('frequencies',)
        assert ds['frequencies'].attrs['units'] == 'Hz'
        back = type(w).from_xarray(ds)
        np.testing.assert_array_equal(back.power, w.power)
        assert back.scaling == w.scaling

    def test_a_spectrogram_panel_is_labelled_by_its_two_axes(self):
        pytest.importorskip('xarray')
        from uacpy.acoustic_signal import spectrogram
        sg = spectrogram(self._x(), 1000.0, nperseg=256)
        assert sg.to_xarray()['power'].dims == ('frequencies', 'times')

    @pytest.mark.parametrize('estimator', ['welch', 'spectrogram',
                                           'probabilistic_welch'])
    def test_an_axis_field_is_the_coordinate_of_its_dimension(self,
                                                              estimator):
        pytest.importorskip('xarray')
        from uacpy import acoustic_signal
        x = np.tile(self._x(), 4)
        kw = ({'segment_duration': 0.5}
              if estimator == 'probabilistic_welch' else {})
        r = getattr(acoustic_signal, estimator)(x, 1000.0, nperseg=256, **kw)
        ds = r.to_xarray()
        assert ds['frequencies'].dims == ('frequencies',)
        assert 'frequencies_dim0' not in ds.dims
        value = 'pdf' if estimator == 'probabilistic_welch' else 'power'
        near = ds[value].sel(frequencies=251.0, method='nearest')
        assert float(near['frequencies']) == pytest.approx(250.0)

    def test_a_one_dimensional_field_labelling_no_axis_stays_a_variable(self):
        pytest.importorskip('xarray')
        from uacpy.acoustic_signal import probabilistic_welch
        pw = probabilistic_welch(np.tile(self._x(), 4), 1000.0, nperseg=256,
                                 segment_duration=0.5)
        ds = pw.to_xarray()
        assert 'level_edges_dB' in ds.data_vars
        assert ds['level_edges_dB'].dims == ('level_edges_dB_dim0',)

    def test_the_dict_round_trip_keeps_the_attributes(self, tmp_path):
        # An attribute other than its default, so a round trip that dropped
        # it would not come back equal by accident.
        from uacpy.acoustic_signal import spectrogram
        sg = spectrogram(self._x(), 1000.0, nperseg=256, scaling='spectrum')
        np.savez(tmp_path / 's.npz', **sg.to_dict())
        with np.load(tmp_path / 's.npz', allow_pickle=True) as f:
            back = type(sg).from_dict(dict(f))
        np.testing.assert_array_equal(back.power, sg.power)
        assert back.scaling == sg.scaling == 'spectrum'

    def test_equal_length_fields_are_a_table(self):
        pytest.importorskip('pandas')
        from uacpy.acoustic_signal import welch
        w = welch(self._x(), 1000.0, nperseg=256)
        assert list(w.to_dataframe().columns) == ['frequencies', 'power']


def test_a_source_with_complex_weights_round_trips_through_xarray():
    pytest.importorskip('xarray')
    import uacpy
    s = uacpy.Source(depths=[10.0, 20.0], frequencies=[100.0, 200.0],
                     weights=[1.0, 0.5j])
    back = uacpy.Source.from_xarray(s.to_xarray())
    np.testing.assert_array_equal(back.weights, s.weights)
    assert back.weights.dtype == s.weights.dtype


# ── components and the provenance catalogue ────────────────────────────────


class TestComponentsTravelWithTheirResult:

    @staticmethod
    def _with_components():
        rc = MAKERS['ReflectionCoefficient']()
        arrivals = MAKERS['Arrivals']()
        f = _field()
        return Field(data=f.data, coords=f.coords, frequencies=100.0,
                     components={'arrivals': arrivals, 'bounce': rc})

    def test_to_dict_nests_each_component_and_from_dict_rebuilds_it(
            self, tmp_path):
        f = self._with_components()
        np.savez(tmp_path / 'f.npz', **f.to_dict())
        with np.load(tmp_path / 'f.npz', allow_pickle=True) as saved:
            back = Field.from_dict(dict(saved))
        assert set(back.components) == {'arrivals', 'bounce'}
        assert type(back.components['bounce']) is ReflectionCoefficient
        # Equal, not the same object: a file holds values, not identity.
        _same(back.components['bounce'], f.components['bounce'])
        _same(back.components['arrivals'], f.components['arrivals'])

    def test_a_result_without_components_writes_no_key(self):
        assert 'components' not in _field().to_dict()

    def test_xarray_says_it_leaves_the_components_out_once(self, monkeypatch):
        """A routine export note: once per process for a class and set of
        components, naming result.components as the route to them."""
        pytest.importorskip('xarray')
        import warnings
        from uacpy.core.exceptions import FallbackWarning
        from uacpy.core.results import _base
        monkeypatch.setattr(_base, '_SAID_COMPONENTS_LEFT_OUT', set())
        with pytest.warns(FallbackWarning,
                          match=r"\['arrivals', 'bounce'\].*result\."
                                r"components\['arrivals'\]"):
            self._with_components().to_xarray()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._with_components().to_xarray()


def test_the_data_layer_hands_out_the_core_catalogue():
    from uacpy.core import provenance
    from uacpy.data import sources
    assert sources.SOURCES is provenance.SOURCES
    assert sources.DataProvenance is provenance.DataProvenance
    assert sources.DataSource is provenance.DataSource


class TestTheShadeFileRecordExports:
    """``ShdFile`` (what ``read_shd_bin`` / ``read_shd_asc`` return) carries
    the export protocol of the records: read-only arrays, a dict and an
    xarray form that rebuild it."""

    @staticmethod
    def _record():
        from uacpy.io import ShdFile
        pressure = np.array([[[[1 + 2j, np.nan], [3 - 1j, 0.5j]]]])
        return ShdFile(
            title='run', plot_type='rectilin  ',
            frequencies=np.array([100.0, 200.0]), source_frequency=100.0,
            stabilizing_attenuation=0.25, bearings_deg=np.array([0.0]),
            source_x=np.array([0.0]), source_y=np.array([0.0]),
            source_depths=np.array([50.0]),
            receiver_depths=np.array([10.0, 20.0]),
            receiver_ranges=np.array([100.0, 200.0]), pressure=pressure,
            pressure_frequency=200.0)

    @staticmethod
    def _assert_same(a, b):
        import dataclasses
        for field in dataclasses.fields(a):
            x, y = getattr(a, field.name), getattr(b, field.name)
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y)
            else:
                assert x == y, field.name

    def test_the_arrays_refuse_edits(self):
        shd = self._record()
        with pytest.raises(ValueError, match='read-only'):
            shd.pressure[0, 0, 0, 0] = 0.0
        with pytest.raises(ValueError, match='read-only'):
            shd.frequencies[0] = 0.0

    def test_a_pickled_record_keeps_its_arrays_read_only(self):
        import pickle
        back = pickle.loads(pickle.dumps(self._record()))
        assert not back.pressure.flags.writeable
        self._assert_same(back, self._record())

    def test_the_dict_round_trips_through_npz(self, tmp_path):
        from uacpy.io import ShdFile
        path = tmp_path / 'shd.npz'
        np.savez(path, **self._record().to_dict())
        back = ShdFile.from_dict(dict(np.load(path, allow_pickle=True)))
        self._assert_same(back, self._record())

    def test_the_xarray_form_labels_the_pressure_and_round_trips(self):
        pytest.importorskip('xarray')
        from uacpy.io import ShdFile
        ds = self._record().to_xarray()
        assert ds['pressure'].dims == ('bearing_deg', 'source_depth', 'row',
                                       'range')
        assert ds['range'].attrs['units'] == 'm'
        assert ds['bearing_deg'].attrs['units'] == 'deg'
        self._assert_same(ShdFile.from_xarray(ds), self._record())

    def test_the_receiver_depths_label_the_rows_or_pair_with_the_ranges(
            self):
        """A rectilinear file's receiver depths are the ``row`` axis's
        coordinate; an irregular file's (one row) pair with the ranges. Both
        round-trip."""
        import dataclasses
        pytest.importorskip('xarray')
        from uacpy.io import ShdFile
        ds = self._record().to_xarray()
        assert ds['receiver_depth'].dims == ('row',)
        assert ds['receiver_depth'].values.tolist() == [10.0, 20.0]
        assert ds['receiver_depth'].attrs['units'] == 'm'
        irregular = dataclasses.replace(
            self._record(), plot_type='irregular ',
            pressure=np.array([[[[1 + 2j, 3 - 1j]]]]))
        ds = irregular.to_xarray()
        assert ds['receiver_depth'].dims == ('range',)
        self._assert_same(ShdFile.from_xarray(ds), irregular)
        unmatched = dataclasses.replace(
            self._record(), receiver_depths=np.array([10.0, 20.0, 30.0]))
        ds = unmatched.to_xarray()
        assert ds['receiver_depth'].dims == ('receiver_depth',)
        self._assert_same(ShdFile.from_xarray(ds), unmatched)

    def test_a_shade_file_is_not_a_table(self):
        with pytest.raises(ConfigurationError, match='gridded'):
            self._record().to_dataframe()



class TestTheTimeSeriesFileRecordExports:
    """``RtsFile`` (what ``read_rts_file`` returns): the
    pressure on its time and position axes, read-only, with a dict and an
    xarray form that rebuild it."""

    @staticmethod
    def _record():
        from uacpy.io import RtsFile
        return RtsFile(title='run', positions=np.array([1000.0, 2000.0]),
                       times=np.array([0.0, 0.01, 0.02]),
                       pressure=np.arange(6.0).reshape(3, 2))

    def test_the_arrays_refuse_edits(self):
        with pytest.raises(ValueError, match='read-only'):
            self._record().pressure[0, 0] = 1.0

    def test_the_dict_round_trips_through_npz(self, tmp_path):
        from uacpy.io import RtsFile
        path = tmp_path / 'rts.npz'
        np.savez(path, **self._record().to_dict())
        back = RtsFile.from_dict(dict(np.load(path, allow_pickle=True)))
        assert back.title == 'run'
        np.testing.assert_array_equal(back.pressure, self._record().pressure)
        np.testing.assert_array_equal(back.times, self._record().times)

    def test_the_xarray_form_puts_the_pressure_on_time_and_position(self):
        pytest.importorskip('xarray')
        from uacpy.io import RtsFile
        ds = self._record().to_xarray()
        assert ds['pressure'].dims == ('time', 'position')
        assert ds['time'].attrs['units'] == 's'
        assert ds['position'].attrs['units'] == 'm'
        back = RtsFile.from_xarray(ds)
        np.testing.assert_array_equal(back.pressure, self._record().pressure)
        np.testing.assert_array_equal(back.positions,
                                      self._record().positions)
        assert back.title == 'run'


def _record_classes():
    import uacpy.comms  # noqa: F401  (registers the comms records)
    import uacpy.data  # noqa: F401  (registers the data records)
    import uacpy.io  # noqa: F401  (registers the io records)
    import uacpy.sonar  # noqa: F401  (registers the sonar records)
    from uacpy.core._export import ExportRecord
    found, todo = [], list(ExportRecord.__subclasses__())
    while todo:
        cls = todo.pop()
        found.append(cls)
        todo.extend(cls.__subclasses__())
    return sorted(found, key=lambda c: c.__name__)


class TestEveryRecordFreezesEveryArrayField:
    """A record's array fields are read-only because it names them in
    ``_ARRAY_FIELDS``; a field typed as an array and left off that list
    would hand out a writeable array."""

    def test_the_sweep_finds_the_records(self):
        names = {cls.__name__ for cls in _record_classes()}
        assert {'ArgoProfile', 'RtsFile', 'ShdFile', 'Ssp3dFile'} <= names

    #: Fields that keep a protocol name by design. A WaterProfile, the record
    #: a carrier keeps (depth, value) pairs in, has no payload, so the
    #: protocol's values() has nothing to return and the field is the
    #: profile's values.
    _PROTOCOL_NAMES_BY_DESIGN = {'WaterProfile': {'values'}}

    @pytest.mark.parametrize('cls', _record_classes(),
                             ids=lambda c: c.__name__)
    def test_no_field_shadows_a_protocol_name(self, cls):
        """A field named after an inherited method (``values``) takes the
        method as its dataclass default and hides it on every instance. A
        field kept by design is declared with no default, so the method is
        never its value."""
        import dataclasses
        from uacpy.core._export import CarrierExport
        protocol = {name for name in dir(CarrierExport)
                    if not name.startswith('__')}
        kept = self._PROTOCOL_NAMES_BY_DESIGN.get(cls.__name__, set())
        fields = {f.name: f for f in dataclasses.fields(cls)}
        assert not (set(fields) & protocol) - kept
        for name in kept:
            assert fields[name].default is dataclasses.MISSING, name

    @pytest.mark.parametrize('cls', _record_classes(),
                             ids=lambda c: c.__name__)
    def test_the_module_holds_the_class_itself(self, cls):
        """A decorator left above a reader whose record class was
        inserted between the two would wrap the class instead."""
        import sys
        assert getattr(sys.modules[cls.__module__], cls.__name__) is cls

    @pytest.mark.parametrize('cls', _record_classes(),
                             ids=lambda c: c.__name__)
    def test_every_array_typed_field_is_declared(self, cls):
        import dataclasses
        import typing
        hints = typing.get_type_hints(cls)
        typed = {f.name for f in dataclasses.fields(cls)
                 if np.ndarray in (hints[f.name],
                                   *typing.get_args(hints[f.name]))}
        assert typed == set(cls._ARRAY_FIELDS)


@pytest.mark.requires_binary
class TestPerLaunchSettingsAreTables:
    """``run_settings(...).engine.to_dataframe()`` gives one row per binary
    launch, one column per field of the launch record; an engine with no
    per-launch records refuses."""

    @staticmethod
    def _rig():
        import uacpy
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        src = uacpy.Source(depths=30.0, frequencies=[100.0, 200.0])
        rcv = uacpy.Receiver(depths=[20.0, 50.0],
                             ranges=np.linspace(500.0, 3000.0, 6))
        return env, src, rcv

    def test_ram_grids_are_one_row_per_launch(self):
        pytest.importorskip('pandas')
        import dataclasses
        import uacpy
        engine = uacpy.RAM().run_settings(
            *self._rig(), run_mode=uacpy.RunMode.BROADBAND).engine
        frame = engine.to_dataframe()
        assert list(frame.columns) == [f.name for f in
                                       dataclasses.fields(engine.grids[0])]
        assert len(frame) == len(engine.grids)
        assert frame['frequency'].tolist() == [g.frequency
                                               for g in engine.grids]
        assert frame['dz'].tolist() == [g.dz for g in engine.grids]

    def test_kraken_launches_keep_a_tuple_in_one_cell(self):
        pytest.importorskip('pandas')
        import uacpy
        engine = uacpy.Kraken().run_settings(
            *self._rig(), run_mode=uacpy.RunMode.BROADBAND).engine
        frame = engine.to_dataframe()
        assert len(frame) == len(engine.launches)
        assert frame['c_high'].tolist() == [l.c_high
                                            for l in engine.launches]
        assert frame['deck_frequency'].tolist() == [
            l.deck_frequency for l in engine.launches]

    def test_an_engine_without_launch_records_refuses(self):
        import uacpy
        env, _, rcv = self._rig()
        engine = uacpy.Bellhop().run_settings(
            env, uacpy.Source(depths=30.0, frequencies=100.0), rcv).engine
        with pytest.raises(ConfigurationError, match='no per-launch'):
            engine.to_dataframe()



class TestSignalResultsExportTheirAxesByName:
    """A result whose data field comes before its axes, or whose axes a
    length coincidence could swap, states its dimensions."""

    @pytest.mark.parametrize('level_max_dB', [128, 129, 150])
    def test_a_histograms_level_axis_is_never_named_frequencies(
            self, level_max_dB):
        """129 frequencies: 128 levels makes level_edges_dB as long as the
        frequency axis, 129 makes the pdf's level axis as long."""
        pytest.importorskip('xarray')
        import warnings
        from uacpy.acoustic_signal import probabilistic_welch
        x = np.random.default_rng(0).standard_normal(8000 * 8)
        pw = probabilistic_welch(x, 8000, nperseg=256,
                                 level_max_dB=level_max_dB)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')        # segment_levels_dB is 2-D
            ds = pw.to_xarray()
        assert ds['pdf'].dims == ('level', 'frequencies')
        assert ds['level_edges_dB'].dims == ('level_edges_dB_dim0',)
        assert ds['frequencies'].dims == ('frequencies',)

    def test_a_beamformed_field_exports_on_its_angles_grid_and_band(self):
        pytest.importorskip('xarray')
        from uacpy.acoustic_signal import beamform_field
        bf = beamform_field(np.ones((8, 4, 5), dtype=complex),
                            np.linspace(-60, 60, 7),
                            positions=np.arange(8) * 0.75,
                            frequency=np.linspace(900, 1100, 5),
                            grid_coords={'range': np.arange(4.0)})
        ds = bf.to_xarray()
        assert ds['response'].dims == ('angles_deg', 'range', 'frequencies')
        assert ds['element_power'].dims == ('range', 'frequencies')
        np.testing.assert_array_equal(ds['range'].values, np.arange(4.0))
        back = type(bf).from_xarray(ds)
        np.testing.assert_array_equal(back.grid_coords['range'],
                                      np.arange(4.0))
        np.testing.assert_allclose(back.response, bf.response)
        assert back.source_level_dB is None
        levelled = type(bf)(*bf, grid_coords=bf.grid_coords,
                            source_level_dB=150.0)
        assert type(bf).from_xarray(
            levelled.to_xarray()).source_level_dB == 150.0



@pytest.mark.parametrize('build, key', [
    (lambda: _greens_function(False), 'times'),
    (lambda: _greens_function(False), 'stabilizing_attenuation'),
])
def test_a_greens_function_dict_missing_a_written_key_is_refused(build, key):
    d = build().to_dict()
    del d[key]
    with pytest.raises(ConfigurationError, match=key):
        GreensFunction.from_dict(d)


@pytest.mark.parametrize('build, key', [
    (_field, 'coords'),
    (_arrivals, 'receiver_depths'),
    (_rays, 'ray_lengths'),
])
def test_a_result_dict_missing_a_written_key_is_refused(build, key):
    """A mapping that lacks a key ``to_dict`` always writes is refused,
    naming the class and the key, not a raw KeyError."""
    result = build()
    d = result.to_dict()
    del d[key]
    with pytest.raises(ConfigurationError,
                       match=f"{type(result).__name__}.from_dict.*{key}"):
        type(result).from_dict(d)


def test_arrival_columns_without_their_delays_are_refused():
    d = _arrivals().to_dict()
    del d['delays']
    with pytest.raises(ConfigurationError, match="no .*'delays'"):
        Arrivals.from_dict(d)


def test_an_empty_arrival_set_round_trips():
    """A set no arrival reached writes no columns, and reads back empty."""
    cell = {k: np.array([]) for k in ('amplitudes', 'phases', 'delays')}
    cell['n_arrivals'] = 0
    empty = Arrivals(by_receiver=[[[cell]]], receiver_depths=[10.0],
                     receiver_ranges=[100.0], frequencies=1000.0)
    back = Arrivals.from_dict(empty.to_dict())
    assert len(back.delays) == 0


#: Keys a result's ``to_dict`` writes that its ``from_dict`` does not need:
#: derived on reading (Arrivals' kinds), or arrival columns a hand-built set
#: may lack (a set needs its delays and amplitudes only).
_OPTIONAL_KEYS = {'kinds', 'phases', 'delays_imag', 'source_angles_deg',
                  'receiver_angles_deg', 'n_top_bounces', 'n_bot_bounces',
                  'src_idx', 'depth_idx', 'range_idx'}


@pytest.mark.parametrize('name', MAKERS)
def test_from_dict_reads_exactly_what_to_dict_writes(name):
    """Every key ``to_dict`` writes is required: a mapping that lacks one is
    refused naming it, never read with a default in its place."""
    x = MAKERS[name]()
    d = x.to_dict()
    optional = _OPTIONAL_KEYS if isinstance(x, Arrivals) else {'kinds'}
    for key in sorted(set(d) - optional):
        partial = {k: v for k, v in d.items() if k != key}
        with pytest.raises(ConfigurationError, match=key):
            type(x).from_dict(partial)


def test_the_identity_keys_are_what_every_result_writes():
    from uacpy.core.results import Result
    x = _field()
    assert set(Result._IDENTITY_KEYS) == set(x._identity_dict())


def test_the_covariance_names_both_receiver_axes():
    """xarray forbids a repeated dimension: rows run along ``receiver``,
    which carries the positions, columns along ``receiver_column``."""
    pytest.importorskip('xarray')
    cov = MAKERS['Covariance']()
    da = cov.to_xarray()['covariance']
    assert da.dims == ('frequency', 'receiver', 'receiver_column')
    assert da['receiver_z'].dims == ('receiver',)
    back = Covariance.from_xarray(cov.to_xarray())
    np.testing.assert_array_equal(back.covariance, cov.covariance)
