"""Every result writes and reads under each netCDF backend installed:
netCDF4 and h5netcdf, each way and across. A real Field, a complex one, a
Field with boolean attributes, and results with components (a Bellhop
broadband field carrying its arrivals and a BOUNCE table, an OASS covariance
carrying its mean field) come back as they were written."""
import importlib.util
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import FallbackWarning
from uacpy.core.results import Covariance, Field
from uacpy.tests._synthetic_fields import _arrivals, _bounce, _broadband

xr = pytest.importorskip('xarray')

#: The netCDF backends installed here.
ENGINES = [e for e, module in (('netcdf4', 'netCDF4'), ('h5netcdf', 'h5netcdf'))
           if importlib.util.find_spec(module) is not None]
if not ENGINES:
    pytest.skip('no netCDF backend installed', allow_module_level=True)

#: Every (writing, reading) pair of backends.
PAIRS = [(w, r) for w in ENGINES for r in ENGINES]


def _field(kind):
    """A Field of each kind the writer has to carry: real, complex, and
    with boolean attributes (``coherent`` and a ``True`` metadata entry)."""
    data = np.arange(6.0).reshape(2, 3)
    if kind == 'complex':
        data = data * (1 - 0.5j)
    extra = {}
    if kind == 'bool attrs':
        extra = dict(coherent=True, metadata={'flag': True, 'n': 3})
    return Field(data=data,
                 coords={'depth': np.array([10.0, 20.0]),
                         'range': np.array([100.0, 200.0, 300.0])},
                 kind='pressure', unit='Pa', model='Kraken',
                 frequencies=[50.0], source_depths=[5.0], **extra)


def _same(a, b):
    """The same type, arrays, identity and metadata (with its value types),
    components included."""
    assert type(a) is type(b)
    da, db = a.to_dict(), b.to_dict()
    da.pop('components', None)
    db.pop('components', None)
    assert da.keys() == db.keys()
    for key in da:
        if isinstance(da[key], np.ndarray):
            np.testing.assert_array_equal(da[key], db[key], err_msg=key)
            assert np.asarray(da[key]).dtype == np.asarray(db[key]).dtype, key
    for key, value in (a.metadata or {}).items():
        # a boolean comes back a boolean; numbers by value (an attribute
        # reads back as its numpy scalar)
        if isinstance(value, bool):
            assert b.metadata[key] is value, key
        elif isinstance(value, (str, int, float, np.ndarray, list, tuple)):
            np.testing.assert_array_equal(b.metadata[key], value, err_msg=key)
    assert sorted(a.components) == sorted(b.components)
    for name in a.components:
        _same(a.components[name], b.components[name])


@pytest.mark.parametrize('write,read', PAIRS)
@pytest.mark.parametrize('kind', ['real', 'complex', 'bool attrs'])
def test_every_field_kind_round_trips_under_each_backend(tmp_path, kind,
                                                         write, read):
    field = _field(kind)
    field.to_netcdf(tmp_path / 'f.nc', engine=write)
    back = Field.from_netcdf(tmp_path / 'f.nc', engine=read)
    _same(field, back)
    assert back.coherent is field.coherent


@pytest.mark.parametrize('write,read', PAIRS)
def test_a_field_over_source_depths_with_boolean_attrs_round_trips(
        tmp_path, write, read):
    """A multi-depth field stores its booleans as every Field does."""
    from uacpy.core.results import stack_fields
    slabs = [_field('bool attrs'), _field('bool attrs')]
    for slab, depth in zip(slabs, (5.0, 15.0)):
        slab.source_depths = np.array([depth])
    pair = stack_fields(slabs, [5.0, 15.0])
    pair.to_netcdf(tmp_path / 's.nc', engine=write)
    with xr.open_dataarray(tmp_path / 's.nc', engine=read) as da:
        back = Field.from_xarray(da.load())
    assert back.coherent is True
    np.testing.assert_array_equal(back.data[1], pair.data[1])


@pytest.mark.parametrize('engine', ENGINES)
def test_a_boolean_attribute_is_stored_as_int8_and_named(tmp_path, engine):
    _field('bool attrs').to_netcdf(tmp_path / 'f.nc', engine=engine)
    with xr.open_dataset(tmp_path / 'f.nc', engine=engine) as ds:
        (variable,) = ds.data_vars.values()
        names = variable.attrs['uacpy_bool_attrs'].split(',')
        assert {'coherent', 'flag'} <= set(names)
        assert variable.attrs['coherent'].dtype == np.int8


@pytest.mark.parametrize('engine', ENGINES)
def test_a_plain_open_and_from_xarray_restores_the_booleans(tmp_path, engine):
    _field('bool attrs').to_netcdf(tmp_path / 'f.nc', engine=engine)
    with xr.open_dataarray(tmp_path / 'f.nc', engine=engine) as da:
        back = Field.from_xarray(da.load())
    assert back.coherent is True
    assert back.metadata['flag'] is True
    assert 'uacpy_bool_attrs' not in back.metadata


# ── components, under each backend ────────────────────────────────────────

@pytest.mark.parametrize('write,read', PAIRS)
def test_components_round_trip_under_each_backend_without_a_warning(
        tmp_path, write, read):
    field = _broadband(components={
        'arrivals': _arrivals(components={'bounce': _bounce()}),
        'bounce': _bounce()})
    with warnings.catch_warnings():
        warnings.simplefilter('error', FallbackWarning)
        field.to_netcdf(tmp_path / 'f.nc', engine=write)
        back = Field.from_netcdf(tmp_path / 'f.nc', engine=read)
    _same(field, back)


# ── where and when, under each backend ────────────────────────────────────

def _located(make):
    """A result of each root a file has — a Field (one array), Arrivals
    (a Dataset), a stack (its own part above its slabs) — on a transect, at
    a date, with one data record."""
    from uacpy.core.results import ResultStack
    from uacpy.data.sources import SOURCES, DataProvenance
    site = dict(transect=((46.2, -4.5), (46.3, -4.4)), date='2026-06-14',
                data_sources=(DataProvenance(source=SOURCES['woa23'],
                                             data_date='2026-06',
                                             data_point=(46.125, -4.375)),))
    if make == 'field':
        return _broadband(**site)
    if make == 'arrivals':
        return _arrivals(**site)
    return ResultStack([_arrivals(**site), _arrivals(**site)], [0.0, 1.0],
                       coordinate_name='sweep')


@pytest.mark.parametrize('write,read', PAIRS)
@pytest.mark.parametrize('make', ['field', 'arrivals', 'stack'])
def test_where_and_when_round_trip_and_are_stated_as_acdd_attributes(
        tmp_path, make, write, read):
    """``location``, ``transect``, ``date`` and ``data_sources`` read back
    from the result's own attributes under each backend; the file's global
    attributes state the site and date as ACDD 1.3 discovery attributes,
    which never come back as metadata."""
    from uacpy.core._export import ACDD_ATTRS
    from uacpy.core.results import Result
    result = _located(make)
    result.to_netcdf(tmp_path / 'r.nc', engine=write)
    back = Result.from_netcdf(tmp_path / 'r.nc', engine=read)
    assert type(back) is type(result)
    for name in ('location', 'transect', 'date', 'data_sources'):
        assert getattr(back, name) == getattr(result, name), name
    with xr.open_dataset(tmp_path / 'r.nc', engine=read) as root:
        attrs = dict(root.attrs)
    assert {k: attrs[k] for k in ACDD_ATTRS} == {
        'geospatial_lat_min': 46.2, 'geospatial_lat_max': 46.3,
        'geospatial_lon_min': -4.5, 'geospatial_lon_max': -4.4,
        'geospatial_lat_units': 'degrees_north',
        'geospatial_lon_units': 'degrees_east',
        'time_coverage_start': '2026-06-14', 'Conventions': 'ACDD-1.3'}
    for part in (back, *getattr(back, 'slabs', ())):
        assert not set(part.metadata) & set(ACDD_ATTRS)


@pytest.mark.parametrize('held, written, read', [
    ('CF-1.8,COARDS', 'CF-1.8,COARDS, ACDD-1.3', 'CF-1.8,COARDS'),
    ('CF-1.8 COARDS', 'CF-1.8 COARDS ACDD-1.3', 'CF-1.8 COARDS'),
    ('CF-1.8 ACDD-1.3', 'CF-1.8 ACDD-1.3', 'CF-1.8'),
    ('CF-1.8', 'CF-1.8, ACDD-1.3', 'CF-1.8')])
@pytest.mark.parametrize('make', ['field', 'arrivals'])
def test_a_foreign_conventions_attr_is_kept_beside_acdd(tmp_path, make, held,
                                                        written, read):
    """A ``Conventions`` uacpy did not write (a CF file's) is metadata like
    any attr, kept as written. A value with a comma is a comma list, any
    other a blank list (CF 1.11 §2.6.1): a file that states ACDD appends
    ``'ACDD-1.3'`` to a Dataset root's list by the list's own separator
    (a comma after a single name, which CF and ACDD both read as a list),
    never twice, and a read takes out only that name, so a second round
    trip reads the same; a file with no ACDD attribute keeps the value as
    it is; uacpy's own ``'ACDD-1.3'`` alone reads back as nothing."""
    from uacpy.core.results import Result
    result = _located(make)
    obj = result.to_xarray()
    obj.attrs['Conventions'] = held
    foreign = type(result).from_xarray(obj)
    assert foreign.metadata['Conventions'] == read
    # The value as the user holds it, an 'ACDD-1.3' of theirs included.
    foreign.metadata['Conventions'] = held
    foreign.to_netcdf(tmp_path / 'r.nc', engine=ENGINES[0])
    with xr.open_dataset(tmp_path / 'r.nc', engine=ENGINES[0]) as root:
        assert root.attrs['Conventions'] == ('ACDD-1.3' if make == 'field'
                                             else written)
    back = Result.from_netcdf(tmp_path / 'r.nc', engine=ENGINES[0])
    assert back.metadata['Conventions'] == read
    back.to_netcdf(tmp_path / 'again.nc', engine=ENGINES[0])
    assert Result.from_netcdf(tmp_path / 'again.nc', engine=ENGINES[0]
                              ).metadata['Conventions'] == read
    result.to_netcdf(tmp_path / 'own.nc', engine=ENGINES[0])
    own = Result.from_netcdf(tmp_path / 'own.nc', engine=ENGINES[0])
    assert 'Conventions' not in own.metadata
    # A file with no site or date writes no ACDD attribute: as written.
    bare = (_field('real') if make == 'field' else _arrivals()).to_xarray()
    bare.attrs['Conventions'] = 'CF-1.8,COARDS'
    type(result).from_xarray(bare).to_netcdf(tmp_path / 'bare.nc',
                                             engine=ENGINES[0])
    assert Result.from_netcdf(tmp_path / 'bare.nc', engine=ENGINES[0]
                              ).metadata['Conventions'] == 'CF-1.8,COARDS'


@pytest.mark.parametrize('make', ['field', 'arrivals', 'stack'])
def test_the_users_global_attributes_round_trip_at_the_file_root(tmp_path,
                                                                 make):
    """``to_netcdf(global_attrs=)`` writes the user's attributes at the
    file's root beside the ACDD ones (a ``Conventions`` with 'ACDD-1.3'
    appended), not on the variable; ``from_netcdf`` gives them back in
    ``metadata['global_attrs']`` (the Conventions without the ACDD name),
    out of the result's own metadata, and a second save writes them again.
    On a Field's file, whose root holds nothing of its record, an attribute
    a catalogue adds to the root afterwards reads back too."""
    from uacpy.core.results import Result
    result = _located(make)
    given = {'title': 'Site A TL, 200 Hz', 'institution': 'My lab',
             'Conventions': 'CF-1.8', 'version': 3}
    result.to_netcdf(tmp_path / 'r.nc', engine=ENGINES[0],
                     global_attrs=given)
    with xr.open_dataset(tmp_path / 'r.nc', engine=ENGINES[0]) as root:
        assert {k: root.attrs[k] for k in given} == {
            **given, 'Conventions': 'CF-1.8, ACDD-1.3'}
        assert root.attrs['geospatial_lat_min'] == 46.2
        if make == 'field':
            (name,) = root.data_vars
            assert 'title' not in root[name].attrs
    back = Result.from_netcdf(tmp_path / 'r.nc', engine=ENGINES[0])
    assert back.metadata['global_attrs'] == given
    assert 'title' not in back.metadata
    assert 'Conventions' not in back.metadata
    back.to_netcdf(tmp_path / 'again.nc', engine=ENGINES[0])
    again = Result.from_netcdf(tmp_path / 'again.nc', engine=ENGINES[0])
    assert again.metadata['global_attrs'] == given
    if make == 'field' and 'netcdf4' in ENGINES:
        import netCDF4
        with netCDF4.Dataset(tmp_path / 'again.nc', 'a') as nc:
            nc.summary = 'added by a catalogue'
        assert Result.from_netcdf(tmp_path / 'again.nc', engine=ENGINES[0]
                                  ).metadata['global_attrs'] == {
            **given, 'summary': 'added by a catalogue'}


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('make', ['field', 'arrivals'])
def test_a_list_of_text_global_attribute_round_trips(tmp_path, engine, make):
    """A list of text (a string-array attribute, the form netCDF4's
    ``setncattr_string`` writes) is written, read back as a list and
    written again; a catalogue's own string-array attribute on a Field's
    file survives a save the same way."""
    from uacpy.core.results import Result
    instruments = ['hydrophone A', 'hydrophone B']
    _located(make).to_netcdf(tmp_path / 'r.nc', engine=engine,
                             global_attrs={'instrument': instruments})
    back = Result.from_netcdf(tmp_path / 'r.nc', engine=engine)
    assert list(back.metadata['global_attrs']['instrument']) == instruments
    back.to_netcdf(tmp_path / 'again.nc', engine=engine)
    again = Result.from_netcdf(tmp_path / 'again.nc', engine=engine)
    assert list(again.metadata['global_attrs']['instrument']) == instruments
    if make == 'field' and engine == 'netcdf4':
        import netCDF4
        with netCDF4.Dataset(tmp_path / 'again.nc', 'a') as nc:
            nc.setncattr_string('platform', ['mooring A', 'mooring B'])
        added = Result.from_netcdf(tmp_path / 'again.nc', engine=engine)
        added.to_netcdf(tmp_path / 'third.nc', engine=engine)
        third = Result.from_netcdf(tmp_path / 'third.nc', engine=engine)
        assert list(third.metadata['global_attrs']['platform']) == [
            'mooring A', 'mooring B']


def test_global_attributes_uacpy_cannot_write_are_refused(tmp_path):
    """Refused by name: an ACDD attribute uacpy writes from the site and
    date, a ``uacpy_`` record name, a value no NetCDF attribute holds (a
    boolean, a dict), a non-mapping, and a name a Dataset root already holds
    from the result's metadata (two values for one attribute)."""
    from uacpy.core.exceptions import ConfigurationError
    field = _located('field')
    for bad, match in (({'geospatial_lat_min': 1.0}, 'ACDD attribute'),
                       ({'time_coverage_start': '2026'}, 'ACDD attribute'),
                       ({'uacpy_note': 'x'}, 'uacpy_ prefix'),
                       ({'flag': True}, 'not what a NetCDF attribute holds'),
                       ({'nested': {'a': 1}}, 'not what a NetCDF attribute'),
                       (['title'], 'must be a dict')):
        with pytest.raises(ConfigurationError, match=match):
            field.to_netcdf(tmp_path / 'bad.nc', engine=ENGINES[0],
                            global_attrs=bad)
    with pytest.raises(ConfigurationError,
                       match=r"Arrivals\.to_netcdf: global_attrs names "
                             r"\['title'\], which the file's root already"):
        _arrivals(metadata={'title': 'mine'}).to_netcdf(
            tmp_path / 'bad.nc', engine=ENGINES[0],
            global_attrs={'title': 'theirs'})


@pytest.mark.parametrize('engine', ENGINES)
def test_an_environment_reads_its_global_attributes_back_and_a_carrier_writes_them(
        tmp_path, engine):
    """``Environment.to_netcdf(global_attrs=)`` writes the user's attributes
    at the file's root, not in the record; ``from_netcdf`` gives them back in
    ``metadata['global_attrs']`` (the Conventions without the ACDD name)
    beside the user's other entries, a second save writes them again from
    there (at the root only), and one a catalogue adds to the root
    afterwards reads back too. A ``global_attrs=`` given to ``to_netcdf``
    takes the place of the same name held in metadata, which keeps its own.
    A carrier's ``to_netcdf`` takes ``global_attrs=`` and its reader passes
    them over."""
    given = {'title': 'Site A', 'institution': 'My lab',
             'Conventions': 'CF-1.8', 'version': 3}
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0,
                            location=(48.3, -4.6),
                            metadata={'cruise': 'PEL-26'})
    env.to_netcdf(tmp_path / 'env.nc', engine=engine, global_attrs=given)
    env.ssp.to_netcdf(tmp_path / 'ssp.nc', engine=engine,
                      global_attrs={'title': 'CTD cast 12'})
    with xr.open_dataset(tmp_path / 'env.nc', engine=engine) as root:
        assert {k: root.attrs[k] for k in given} == {
            **given, 'Conventions': 'CF-1.8, ACDD-1.3'}
        assert 'Site A' not in root.attrs['uacpy_fields']
    with xr.open_dataset(tmp_path / 'ssp.nc', engine=engine) as root:
        assert root.attrs['title'] == 'CTD cast 12'
    back = uacpy.Environment.from_netcdf(tmp_path / 'env.nc', engine=engine)
    assert back.metadata == {'cruise': 'PEL-26', 'global_attrs': given}
    back.to_netcdf(tmp_path / 'again.nc', engine=engine)
    with xr.open_dataset(tmp_path / 'again.nc', engine=engine) as root:
        assert root.attrs['title'] == 'Site A'
        assert 'Site A' not in root.attrs['uacpy_fields']
    again = uacpy.Environment.from_netcdf(tmp_path / 'again.nc',
                                          engine=engine)
    assert again.metadata == back.metadata
    back.metadata = {'cruise': 'PEL-26'}
    assert repr(back.to_dict()) == repr(env.to_dict())
    if engine == 'netcdf4':
        import netCDF4
        with netCDF4.Dataset(tmp_path / 'again.nc', 'a') as nc:
            nc.summary = 'added by a catalogue'
        assert uacpy.Environment.from_netcdf(
            tmp_path / 'again.nc', engine=engine
        ).metadata['global_attrs'] == {**given,
                                       'summary': 'added by a catalogue'}
    assert repr(uacpy.SoundSpeedProfile.from_netcdf(
        tmp_path / 'ssp.nc', engine=engine).to_dict()) == \
        repr(env.ssp.to_dict())
    held = {'title': 'held', 'project': 'P-1'}
    env.metadata = {'global_attrs': dict(held)}
    env.to_netcdf(tmp_path / 'both.nc', engine=engine,
                  global_attrs={'title': 'given'})
    with xr.open_dataset(tmp_path / 'both.nc', engine=engine) as root:
        assert (root.attrs['title'], root.attrs['project']) == \
            ('given', 'P-1')
    assert env.metadata == {'global_attrs': held}


def test_an_environments_metadata_the_file_cannot_hold_is_named(tmp_path):
    """A global attribute held in ``metadata['global_attrs']`` is checked as
    one given to ``to_netcdf``, the refusal naming where it came from and no
    other warning before it; an entry JSON cannot hold as it is (an object of
    the user's own, a numpy date or duration scalar it would carry as a bare
    number, alone or inside a list or a dict) is left out of the file and of
    ``to_xarray`` with a FallbackWarning naming it, while a datetime and a
    numpy date array round-trip. A setting added to metadata in place is
    refused before anything is saved."""
    import datetime
    from uacpy.core.exceptions import ConfigurationError
    for bad in (True, object()):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(ConfigurationError,
                               match=r"metadata\['global_attrs'\]\): "
                                     r"global_attrs\['flag'\] = "):
                uacpy.Environment(
                    bathymetry=100.0, metadata={'global_attrs': {'flag': bad}}
                ).to_netcdf(tmp_path / 'bad.nc', engine=ENGINES[0])
    launched = datetime.datetime(2026, 1, 1, 12, 30,
                                 tzinfo=datetime.timezone.utc)
    times = np.array(['2026-01-01T00:00:00.000000001'], dtype='M8[ns]')
    env = uacpy.Environment(bathymetry=100.0, metadata={
        'launched': launched, 'times': times, 'probe': object(),
        't0': np.datetime64('2026-01-01T00:00:00.000000000'),
        'lags': [np.timedelta64(5, 'ns')],
        'cast': {'t': np.datetime64('2026-01-01T00:00:00.000000000')}})
    left_out = (r"metadata \['cast', 'lags', 'probe', 't0'\] "
                r"cannot be held")
    with pytest.warns(FallbackWarning, match=left_out):
        env.to_netcdf(tmp_path / 'env.nc', engine=ENGINES[0])
    with pytest.warns(FallbackWarning, match=left_out):
        dataset = env.to_xarray()
    for kept in (uacpy.Environment.from_netcdf(tmp_path / 'env.nc',
                                               engine=ENGINES[0]).metadata,
                 uacpy.Environment.from_xarray(dataset).metadata):
        assert sorted(kept) == ['launched', 'times']
        assert kept['launched'] == launched
        assert kept['times'].dtype == times.dtype
        assert (kept['times'] == times).all()
    env = uacpy.Environment(bathymetry=100.0, metadata={'note': 'kept'})
    env.metadata['date'] = 'cast day'
    for save in (lambda: env.to_netcdf(tmp_path / 'date.nc',
                                       engine=ENGINES[0]),
                 env.to_dict, env.to_xarray):
        with pytest.raises(ConfigurationError) as excinfo:
            save()
        assert excinfo.value.code == 'metadata.restates_field'
        assert excinfo.value.parameter == 'metadata'
    assert not (tmp_path / 'date.nc').exists()


@pytest.mark.parametrize('engine', ENGINES)
def test_a_stack_over_several_sites_states_the_box_of_every_slab(tmp_path,
                                                                 engine):
    """A sweep over sites has no joint location; its file's ACDD box holds
    every slab's site (a location, a transect's end points)."""
    from uacpy.core.results import ResultStack
    stack = ResultStack(
        [_arrivals(location=(46.2, -4.5)),
         _arrivals(transect=((40.0, 3.0), (41.0, 2.0)))],
        [0.0, 1.0], coordinate_name='sweep')
    assert stack.location is None
    stack.to_netcdf(tmp_path / 's.nc', engine=engine)
    with xr.open_dataset(tmp_path / 's.nc', engine=engine) as root:
        attrs = dict(root.attrs)
    assert {k: attrs[k] for k in ('geospatial_lat_min', 'geospatial_lat_max',
                                  'geospatial_lon_min',
                                  'geospatial_lon_max')} == {
        'geospatial_lat_min': 40.0, 'geospatial_lat_max': 46.2,
        'geospatial_lon_min': -4.5, 'geospatial_lon_max': 3.0}


@pytest.mark.parametrize('engine', ENGINES)
def test_a_result_with_no_site_or_date_writes_no_acdd_attribute(tmp_path,
                                                                engine):
    from uacpy.core._export import ACDD_ATTRS
    _field('real').to_netcdf(tmp_path / 'f.nc', engine=engine)
    with xr.open_dataset(tmp_path / 'f.nc', engine=engine) as root:
        assert not set(root.attrs) & set(ACDD_ATTRS)


def _seabed_and_surface_environment(surface):
    """A layered, range-dependent, elastic seabed (an unnamed layer, a
    named one, half-spaces with and without shear) under ``surface``."""
    layer = uacpy.SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                density=1.6, attenuation=0.3)
    named = uacpy.SedimentLayer(thickness=5.0, sound_speed=1550.0,
                                density=1.5, attenuation=0.2, shear_speed=80.0,
                                name='silt')
    return uacpy.Environment(
        bathymetry=[(0.0, 100.0), (4000.0, 120.0)], ssp=1500.0,
        surface=surface,
        bottom=uacpy.Bottom(ranges=[0.0, 3000.0], columns=[
            uacpy.SeabedColumn(layers=[layer], halfspace=uacpy.
                               BoundaryProperties(sound_speed=1800.0,
                                                  density=2.0,
                                                  attenuation=0.2,
                                                  shear_speed=400.0)),
            uacpy.SeabedColumn(layers=[named, layer], halfspace=uacpy.
                               BoundaryProperties(sound_speed=1700.0,
                                                  density=1.9,
                                                  attenuation=0.5))]))


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('surface', ['vacuum', 'range-dependent'])
def test_the_seabed_and_surface_groups_hold_their_tables(tmp_path, engine,
                                                         surface):
    """``env.to_netcdf`` writes the ``bottom`` and ``surface`` groups as the
    tables ``to_dataframe`` gives — one variable per column on a ``row``
    dimension, in column order, CF ``units`` beside the numbers, strings as
    strings, inf (a half-space's floor) and NaN (a vacuum's properties) as
    the table holds them — beside the JSON the environment is rebuilt
    from, so the round trip is unchanged."""
    from uacpy.core.surface import Surface
    top = (None if surface == 'vacuum' else Surface(
        ranges=[0.0, 2000.0],
        nodes=[uacpy.BoundaryProperties(acoustic_type='vacuum',
                                        roughness=0.5),
               uacpy.BoundaryProperties(acoustic_type='half-space',
                                        sound_speed=343.0, density=0.0012,
                                        attenuation=0.0)]))
    pd = pytest.importorskip('pandas')
    env = _seabed_and_surface_environment(top)
    floors = env.bottom.to_dataframe()['bottom']
    assert floors.size == 5 and int(np.isinf(floors).sum()) == 2
    env.to_netcdf(tmp_path / 'env.nc', engine=engine)
    for name in ('bottom', 'surface'):
        want = getattr(env, name).to_dataframe()
        with xr.open_dataset(tmp_path / 'env.nc', group=name,
                             engine=engine) as group:
            got = group.to_dataframe().reset_index(drop=True)
            units = {column: group[column].attrs.get('units', '')
                     for column in group.data_vars}
        pd.testing.assert_frame_equal(got, want)
        assert units == want.attrs['units']
    back = uacpy.Environment.from_netcdf(tmp_path / 'env.nc', engine=engine)
    for name in ('bottom', 'surface'):
        assert repr(getattr(back, name).to_dict()) == \
            repr(getattr(env, name).to_dict())
    # A carrier's own file holds the same table: a column of the seabed.
    column = env.bottom.columns[1]
    column.to_netcdf(tmp_path / 'column.nc', engine=engine)
    with xr.open_dataset(tmp_path / 'column.nc', engine=engine) as saved:
        pd.testing.assert_frame_equal(
            saved.to_dataframe().reset_index(drop=True), column.to_dataframe())
    assert repr(type(column).from_netcdf(tmp_path / 'column.nc',
                                         engine=engine).to_dict()) == \
        repr(column.to_dict())


def _without_fill(attrs):
    return {k: v for k, v in attrs.items() if k != '_FillValue'}


@pytest.mark.parametrize('engine', ENGINES)
def test_the_files_state_their_axes_in_cf_attributes(tmp_path, engine):
    """A reader other than uacpy learns from the file which way a depth axis
    grows (CF 1.11 §4.3 ``positive='down'``, §4 ``axis='Z'``) and what a
    gridded variable is (``long_name``; a sound speed's CF
    ``standard_name``), and no coordinate variable carries a ``_FillValue``
    (CF 1.11 §2.5.1: no missing data in a coordinate variable; xarray writes
    a NaN one on a float variable unless told not to). The readers pass the
    attributes over: both files read back as written."""
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (2000.0, 120.0)],
                            ssp=[(0.0, 1500.0), (50.0, 1490.0),
                                 (120.0, 1495.0)],
                            bottom=1650.0)
    env.to_netcdf(tmp_path / 'env.nc', engine=engine)
    field = _field('real')
    field.to_netcdf(tmp_path / 'field.nc', engine=engine)
    depth_axis = {'units': 'm', 'long_name': 'depth', 'positive': 'down',
                  'axis': 'Z'}
    opened = dict(engine=engine, mask_and_scale=False)
    with xr.open_dataset(tmp_path / 'env.nc', group='ssp', **opened) as ssp:
        assert ssp['depth'].attrs == depth_axis
        # A data variable may hold missing data: its _FillValue stays.
        assert _without_fill(ssp['sound_speed'].attrs) == {
            'units': 'm/s', 'long_name': 'sound speed',
            'standard_name': 'speed_of_sound_in_sea_water'}
    with xr.open_dataset(tmp_path / 'env.nc', group='bathymetry',
                         **opened) as bathymetry:
        # The seafloor depth is a variable on range, not a vertical axis.
        assert _without_fill(bathymetry['depth'].attrs) == {
            'units': 'm', 'long_name': 'seafloor depth'}
        assert bathymetry['range'].attrs == {'units': 'm',
                                             'long_name': 'horizontal range'}
    with xr.open_dataset(tmp_path / 'field.nc', **opened) as saved:
        assert saved['depth'].attrs == depth_axis
        assert saved['range'].attrs == {'units': 'm',
                                        'long_name': 'horizontal range'}
    assert repr(uacpy.Environment.from_netcdf(
        tmp_path / 'env.nc', engine=engine).to_dict()) == repr(env.to_dict())
    _same(field, Field.from_netcdf(tmp_path / 'field.nc', engine=engine))


# ── real runs ─────────────────────────────────────────────────────────────

@pytest.mark.requires_binary
@pytest.mark.parametrize('write,read', PAIRS)
def test_a_bellhop_broadband_run_over_a_layered_bottom_round_trips(
        tmp_path, write, read):
    """Bellhop's BROADBAND field over a layered bottom carries the Arrivals
    it was synthesised from and the BOUNCE table the route used."""
    from uacpy.core.bottom import Bottom
    from uacpy.core.run_settings import RunMode
    env = uacpy.Environment(
        name='layered', bathymetry=100.0, ssp=1500.0,
        bottom=Bottom.from_presets([('silt', 5.0)], halfspace='sand'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        field = uacpy.Bellhop(verbose=False).run(
            env, uacpy.Source(depths=25.0,
                              frequencies=np.array([180.0, 200.0, 220.0])),
            uacpy.Receiver(depths=[50.0], ranges=[1000.0]),
            run_mode=RunMode.BROADBAND)
    assert {'arrivals', 'bounce'} <= set(field.components)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FallbackWarning)
        field.to_netcdf(tmp_path / 'f.nc', engine=write)
    _same(field, Field.from_netcdf(tmp_path / 'f.nc', engine=read))


@pytest.mark.requires_oases
@pytest.mark.parametrize('write,read', PAIRS)
def test_an_oass_covariance_round_trips_with_its_mean_field(tmp_path, write,
                                                            read):
    from uacpy.core.run_settings import RunMode
    from uacpy.tests.conftest import make_pekeris
    env = make_pekeris(
        ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                    sound_speed=[1500.0, 1500.0]),
        roughness=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cov = uacpy.OASS(correlation_length=10.0, rms_roughness=0.5).run(
            env, uacpy.Source(depths=50.0, frequencies=100.0),
            uacpy.Receiver(depths=[30.0, 70.0],
                           ranges=np.linspace(200.0, 2000.0, 8)),
            run_mode=RunMode.COVARIANCE)
    assert isinstance(cov.components['mean_field'], Field)
    cov.to_netcdf(tmp_path / 'c.nc', engine=write)
    _same(cov, Covariance.from_netcdf(tmp_path / 'c.nc', engine=read))


# ── without h5netcdf ──────────────────────────────────────────────────────

def _backends(monkeypatch, *, h5netcdf, netcdf4_version):
    """The NetCDF backends as if installed or not: h5netcdf's lookup and
    import fail when ``h5netcdf`` is False, and netCDF4 reports
    ``netcdf4_version`` (or is not found, for ``None``)."""
    import builtins
    import importlib.metadata
    import importlib.util
    real_find_spec = importlib.util.find_spec
    real_version = importlib.metadata.version
    real_import = builtins.__import__

    def hidden(name):
        top = name.split('.')[0]
        return (top == 'h5netcdf' and not h5netcdf) or \
            (top == 'netCDF4' and netcdf4_version is None)

    def find_spec(name, *args, **kwargs):
        return None if hidden(name) else real_find_spec(name, *args, **kwargs)

    def version(name):
        if name == 'netCDF4' and netcdf4_version is not None:
            return netcdf4_version
        return real_version(name)

    def blocked_import(name, *args, **kwargs):
        if hidden(name):
            raise ImportError(f'{name} is blocked for this test')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(importlib.util, 'find_spec', find_spec)
    monkeypatch.setattr(importlib.metadata, 'version', version)
    monkeypatch.setattr(builtins, '__import__', blocked_import)


@pytest.mark.skipif('netcdf4' not in ENGINES, reason='netCDF4 not installed')
@pytest.mark.parametrize('make', ['field', 'over source depths'])
def test_a_complex_write_needs_no_backend_that_stores_complex_values(
        tmp_path, monkeypatch, make):
    """Neither h5netcdf nor netCDF4 1.7.1+: a complex result still writes
    (as real and imaginary parts) and reads back as written."""
    from uacpy.core.results import stack_fields
    field = _field('complex')
    obj = field if make == 'field' else stack_fields(
        [field], [5.0])
    _backends(monkeypatch, h5netcdf=False, netcdf4_version='1.6.5')
    obj.to_netcdf(tmp_path / 'f.nc')
    with xr.open_dataarray(tmp_path / 'f.nc') as da:
        back = Field.from_xarray(da.load())
    np.testing.assert_array_equal(back.data, obj.data)


@pytest.mark.skipif('netcdf4' not in ENGINES, reason='netCDF4 not installed')
def test_without_h5netcdf_netcdf4_writes_and_reads_complex_values(
        tmp_path, monkeypatch):
    """netCDF4 1.7.1 or later is the second backend for complex values:
    with h5netcdf absent and no engine named, it writes them and from_netcdf
    reads them back."""
    import importlib.metadata
    if tuple(int(p) for p in importlib.metadata.version('netCDF4')
             .split('.')[:3] if p.isdigit()) < (1, 7, 1):
        pytest.skip('this netCDF4 predates its complex type')
    field = _field('complex')
    _backends(monkeypatch, h5netcdf=False,
              netcdf4_version=importlib.metadata.version('netCDF4'))
    field.to_netcdf(tmp_path / 'f.nc')
    _same(field, Field.from_netcdf(tmp_path / 'f.nc'))


@pytest.mark.skipif('netcdf4' not in ENGINES or 'h5netcdf' not in ENGINES,
                    reason='needs both backends to write the file first')
def test_reading_complex_values_with_no_backend_for_them_is_refused(
        tmp_path, monkeypatch):
    """A natively complex file read where only an older netCDF4 is
    installed would
    come back as (r, i) records; it is refused, naming the variable and both
    ways to get a backend."""
    from uacpy.core.exceptions import ConfigurationError
    # A file holding the complex values natively, as h5netcdf writes them.
    _field('complex').to_xarray().to_netcdf(
        tmp_path / 'f.nc', engine='h5netcdf', invalid_netcdf=True)
    _backends(monkeypatch, h5netcdf=False, netcdf4_version='1.6.5')
    with pytest.raises(ConfigurationError,
                       match=r"Field\.from_netcdf: .* holds complex values"
                       ) as e:
        Field.from_netcdf(tmp_path / 'f.nc')
    assert 'pip install h5netcdf' in str(e.value)


@pytest.mark.skipif('netcdf4' not in ENGINES, reason='netCDF4 not installed')
def test_without_h5netcdf_a_real_field_needs_nothing_more(tmp_path,
                                                         monkeypatch):
    """A real Field with boolean attributes writes and reads with neither
    h5netcdf nor a complex-capable netCDF4: the booleans are stored as
    int8."""
    field = _field('bool attrs')
    _backends(monkeypatch, h5netcdf=False, netcdf4_version='1.6.5')
    field.to_netcdf(tmp_path / 'f.nc')
    _same(field, Field.from_netcdf(tmp_path / 'f.nc'))
