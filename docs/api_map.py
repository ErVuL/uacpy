"""Which reference page documents each public name of uacpy.

The API reference is generated: a page under ``docs/reference/`` holds a
short hand-written part and an ``{api-page}`` directive, and the directive
renders the entries this map assigns to the page. A name is public when a
public namespace exports it (its ``__all__``, or for a namespace without one
its public callables); it is documented once, under its canonical path, the
first namespace of ``NAMESPACES`` that exports the object.

``PAGES`` maps a page (its path under ``docs/`` without ``.md``) to its title
and its rules. A rule is ``(namespace, names)`` with explicit names, or
``(namespace, 'module:' + prefixes)``, which takes every exported callable of
the namespace whose defining module starts with one of the space-separated
prefixes (``uacpy.`` dropped). ``assignment()`` reports a name no page takes
or two pages take; the docs gate requires it to report nothing.

``SHARED`` lists the members public classes inherit from a private base they
share (the export protocol, the deep copy): the page ``SHARED_PAGE`` documents
each once, and ``shared_problems()`` reports one no group takes.
"""

from __future__ import annotations

import importlib
import inspect

NAMESPACES = (
    'uacpy', 'uacpy.models', 'uacpy.parallel', 'uacpy.exposure',
    'uacpy.materials', 'uacpy.units',
    'uacpy.core.results', 'uacpy.metrics', 'uacpy.analytic', 'uacpy.acoustics',
    'uacpy.acoustic_signal', 'uacpy.comms', 'uacpy.noise', 'uacpy.sonar',
    'uacpy.io', 'uacpy.data', 'uacpy.plot', 'uacpy.visualization',
    'uacpy.visualization.style',
)

# Exported but not documented as an entry.
SKIP = {'uacpy.__version__'}

PAGES = {
    # -- the model inputs ------------------------------------------------------
    'reference/environment': ('Environment', [
        ('uacpy', ['Environment', 'SoundSpeedProfile', 'Bathymetry',
                   'Altimetry', 'Surface', 'generate_sea_surface'])]),
    'reference/seabed': ('Seabed', [
        ('uacpy', ['Bottom', 'SeabedColumn', 'BoundaryProperties',
                   'SedimentLayer', 'BoundaryType'])]),
    'reference/absorption': ('Volume absorption', [
        ('uacpy', 'module:core.absorption')]),
    'reference/source_receiver': ('Source and receiver', [
        ('uacpy', ['Source', 'Receiver'])]),
    'reference/materials_units': ('Materials, constants and units', [
        ('uacpy', ['MATERIALS', 'list_materials', 'get_material',
                   'materials_table', 'DEFAULT_SOUND_SPEED',
                   'DEFAULT_WATER_DENSITY', 'REFERENCE_TEMPERATURE',
                   'REFERENCE_SALINITY', 'REFERENCE_DEPTH', 'REFERENCE_PH']),
        ('uacpy.units', 'module:core.units'),
        ('uacpy.units', ['KNOTS_PER_M_PER_S', 'BEAUFORT_SCALE'])]),
    'reference/exceptions': ('Errors and warnings', [
        ('uacpy', 'module:core.exceptions')]),
    # -- the engines -----------------------------------------------------------
    'reference/models/index': ('Propagation models', [
        ('uacpy', ['PropagationModel', 'RunMode']),
        ('uacpy.models', ['RunSettings', 'ModelSpec', 'engine_status',
                          'EngineStatus'])]),
    'reference/models/bellhop': ('Bellhop', [('uacpy', ['Bellhop'])]),
    'reference/models/kraken': ('Kraken', [('uacpy', ['Kraken'])]),
    'reference/models/scooter': ('Scooter', [('uacpy', ['Scooter'])]),
    'reference/models/sparc': ('SPARC', [('uacpy', ['SPARC'])]),
    'reference/models/bounce': ('Bounce', [('uacpy', ['Bounce'])]),
    'reference/models/ram': ('RAM', [('uacpy', ['RAM'])]),
    'reference/models/ram_grid': ('RAM grid selection', [
        ('uacpy.models', 'module:models.pe_grid')]),
    'reference/models/multimodal_pe': ('MultimodalPE', [
        ('uacpy', ['MultimodalPE'])]),
    'reference/models/star': ('STAR', [('uacpy', ['STAR'])]),
    'reference/models/oases': ('OASES', [
        ('uacpy', ['OASES', 'OAST', 'OASN', 'OASR', 'OASP', 'OASS', 'OASSP'])]),
    'reference/parallel': ('Parallel runs', [
        ('uacpy', ['run_parallel', 'Job', 'ParallelResult'])]),
    'reference/exposure': ('Exposure of a moving source', [
        ('uacpy', ['exposure_fans'])]),
    # -- the results -----------------------------------------------------------
    'reference/results/index': ('Results', [
        ('uacpy', ['Result', 'PhaseReference', 'load', 'ResultStack',
                   'stack_fields', 'GreensFunction', 'ReflectionCoefficient',
                   'SoundSpeeds', 'Covariance', 'Replicas'])]),
    'reference/results/field': ('Field', [('uacpy', ['Field'])]),
    'reference/results/vector_field': ('VectorField', [
        ('uacpy', ['VectorField'])]),
    'reference/results/rays': ('Arrivals and Rays', [
        ('uacpy', ['Arrivals', 'Rays'])]),
    'reference/results/modes': ('Modes', [
        ('uacpy', ['Modes', 'MediaTable']),
        ('uacpy.core.results', ['ModeDispersion', 'ExcitationPattern'])]),
    # No public name: its entries are the members of SHARED.
    'reference/saving': ('Saving, exporting and copying', []),
    'reference/metrics': ('Field comparison metrics', [
        ('uacpy.metrics', 'module:core.results.metrics')]),
    'reference/analytic': ('Analytic solutions', [
        ('uacpy.analytic', 'module:analytic')]),
    # -- acoustics -------------------------------------------------------------
    'reference/acoustics/seawater': ('Seawater', [
        ('uacpy.acoustics', 'module:core.acoustics.seawater')]),
    'reference/acoustics/attenuation': ('Attenuation and bubbles', [
        ('uacpy.acoustics', 'module:core.acoustics.attenuation '
                            'core.acoustics.bubbles')]),
    'reference/acoustics/levels': ('Levels and weighting', [
        ('uacpy.acoustics', 'module:core.acoustics.levels '
                            'core.acoustics.weighting')]),
    'reference/acoustics/boundaries': ('Boundaries and ducts', [
        ('uacpy.acoustics', 'module:core.acoustics.boundaries '
                            'core.acoustics.ducts core.results.reflection')]),
    'reference/acoustics/modal': ('Modes and wavenumbers', [
        ('uacpy.acoustics', 'module:core.acoustics.modal '
                            'core.acoustics.wavenumber')]),
    'reference/acoustics/fields': ('Velocity, arrays and grids', [
        ('uacpy.acoustics', 'module:core.acoustics.velocity '
                            'core.acoustics.arrays core.acoustics.ray_geometry '
                            'core._grid core.bathymetry')]),
    # -- signal processing -----------------------------------------------------
    'reference/signal/generate': ('Signal generation', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.generate')]),
    'reference/signal/spectral': ('Spectra and bands', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.spectral '
                                  'acoustic_signal.bands acoustic_signal.cqt'),
        ('uacpy.acoustic_signal', ['BAND_TYPES'])]),
    'reference/signal/timefreq': ('Time-frequency analysis', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.timefreq')]),
    'reference/signal/channel': ('Channel responses', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.channel '
                                  'acoustic_signal.delay_profile '
                                  'acoustic_signal.spectrum_at '
                                  'acoustic_signal.dispersion'),
        ('uacpy.acoustic_signal', ['COHERENCE_BANDWIDTH_FACTORS'])]),
    'reference/signal/detect': ('Detection and matched filtering', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.detect')]),
    'reference/signal/beamforming': ('Beamforming', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.beamforming '
                                  'core.acoustics.arrays')]),
    'reference/signal/frf': ('Frequency-response estimation', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.frf')]),
    'reference/signal/gathers': ('Array gathers', [
        ('uacpy.acoustic_signal', 'module:acoustic_signal.gathers')]),
    # -- communications --------------------------------------------------------
    'reference/comms/modulation': ('Modulation and pulse shaping', [
        ('uacpy.comms', 'module:comms.constellations comms.phy'),
        ('uacpy.comms', ['SCHEMES'])]),
    'reference/comms/coding': ('Coding and framing', [
        ('uacpy.comms', 'module:comms.coding')]),
    'reference/comms/channel': ('Channel simulation', [
        ('uacpy.comms', 'module:comms.channel')]),
    'reference/comms/receiver': ('Synchronisation and equalisation', [
        ('uacpy.comms', 'module:comms.sync comms.equalize')]),
    'reference/comms/ofdm': ('OFDM', [('uacpy.comms', 'module:comms.ofdm')]),
    'reference/comms/janus': ('JANUS', [('uacpy.comms', 'module:comms.janus')]),
    'reference/comms/link': ('Links, transceivers and error rates', [
        ('uacpy.comms', 'module:comms.link comms.metrics comms.transceiver')]),
    # -- noise and sonar -------------------------------------------------------
    'reference/noise': ('Ambient and radiated noise', [
        ('uacpy.noise', 'module:noise'),
        ('uacpy.noise', ['WIND_MODELS', 'SHIPPING_MODELS', 'RAIN_MODELS',
                         'THERMAL_MODELS', 'TURBULENCE_MODELS',
                         'RNL_UNCERTAINTY_DB', 'WEIGHTING_PARAMS',
                         'HEARING_GROUPS', 'EXPOSURE_THRESHOLDS'])]),
    'reference/sonar/equation': ('Sonar equation', [
        ('uacpy.sonar', 'module:sonar.sonar_equation')]),
    'reference/sonar/detection': ('Detection theory', [
        ('uacpy.sonar', 'module:sonar.detection')]),
    'reference/sonar/scattering': ('Scattering, reverberation and targets', [
        ('uacpy.sonar', 'module:sonar.scattering sonar.bottom_scattering '
                        'sonar.reverberation sonar.target_strength'),
        ('uacpy.sonar', ['LAMBERT_MU_DB', 'APL_UW_SEDIMENTS',
                         'TABLE_WATER_SOUND_SPEED'])]),
    'reference/sonar/matched_field': ('Matched-field processing', [
        ('uacpy.core.results', ['ambiguity_field']),
        ('uacpy.sonar', 'module:sonar.matched_field')]),
    # -- files -----------------------------------------------------------------
    'reference/io/acoustics_toolbox': ('Acoustics Toolbox files', [
        ('uacpy.io', 'module:io.oalib_reader io.oalib_writer '
                     'io.bellhop_writer io.env_reader io.grn_reader '
                     'io.modes_reader')]),
    'reference/io/oases': ('OASES files', [
        ('uacpy.io', 'module:io.oases_reader io.oases_writer')]),
    'reference/io/ram': ('RAM files', [
        ('uacpy.io', 'module:io.ramsurf_reader io.ramsurf_writer '
                     'io.mpirams_reader io.mpirams_writer')]),
    'reference/io/multimodal_pe': ('MultimodalPE files', [
        ('uacpy.io', 'module:io.multimodal_pe_reader '
                     'io.multimodal_pe_writer')]),
    'reference/io/star': ('STAR files', [
        ('uacpy.io', 'module:io.star_reader io.star_writer')]),
    'reference/io/tables': ('Boundary, reflection and audio files', [
        ('uacpy.io', 'module:io.bathy_io io.refl_io io.audio_io')]),
    # -- ocean data ------------------------------------------------------------
    'reference/data/index': ('Ocean data', [
        ('uacpy.data', 'module:data.environment data.sources data._cache '
                       'core.provenance data._geo'),
        ('uacpy.data', ['SOURCES'])]),
    'reference/data/water': ('Water column', [
        ('uacpy.data', 'module:data.sound_speed data.argo data.copernicus '
                       'data.glodap_local')]),
    'reference/data/bathymetry': ('Bathymetry', [
        ('uacpy.data', 'module:data.bathymetry data.emodnet_local')]),
    'reference/data/tracks': ('Tracks and transects', [
        ('uacpy.data', 'module:data.tracks')]),
    'reference/data/seabed': ('Seabed', [
        ('uacpy.data', 'module:data.sediment data.sediment_db '
                       'data.crust1_local data.globsed_local data.graw_local '
                       'data.mars data.diesing_local data.seabed data.pelagic '
                       'core.sediment')]),
    'reference/data/surface': ('Sea surface, wind and ice', [
        ('uacpy.data', 'module:data.waves data.wind_live data.wind_local '
                       'data.sea_surface data.seaice_local'),
        ('uacpy.data', ['SEA_ICE_TYPICAL_ROUGHNESS'])]),
    # -- plotting --------------------------------------------------------------
    'reference/plotting': ('Plotting', [
        ('uacpy.plot', 'module:visualization'),
        ('uacpy.visualization', 'module:visualization'),
        ('uacpy.visualization.style', 'module:visualization.style')]),
}

# The reference index: one captioned toctree per group, in this order. A
# prefix ending in ``/`` takes every page under it; otherwise the one page.
GROUPS = (
    ('Model inputs', 'reference/environment'),
    ('Model inputs', 'reference/seabed'),
    ('Model inputs', 'reference/absorption'),
    ('Model inputs', 'reference/source_receiver'),
    ('Model inputs', 'reference/materials_units'),
    ('Propagation models', 'reference/models/'),
    ('Propagation models', 'reference/parallel'),
    ('Results', 'reference/results/'),
    ('Results', 'reference/saving'),
    ('Results', 'reference/metrics'),
    ('Results', 'reference/analytic'),
    ('Acoustics', 'reference/acoustics/'),
    ('Acoustics', 'reference/exposure'),
    ('Signal processing', 'reference/signal/'),
    ('Communications', 'reference/comms/'),
    ('Noise and sonar', 'reference/noise'),
    ('Noise and sonar', 'reference/sonar/'),
    ('Files', 'reference/io/'),
    ('Ocean data', 'reference/data/'),
    ('Plotting and errors', 'reference/plotting'),
    ('Plotting and errors', 'reference/exceptions'),
)

# The guide a reference page links at the top of its summary. A key is a page
# or, ending in ``/``, every page under it; the longest key that matches wins.
GUIDES = {
    'reference/environment': 'guide/environment',
    'reference/seabed': 'guide/environment',
    'reference/absorption': 'guide/environment',
    'reference/source_receiver': 'guide/source-receiver',
    'reference/materials_units': 'guide/utilities',
    'reference/parallel': 'guide/utilities',
    'reference/exposure': 'guide/results',
    'reference/results/': 'guide/results',
    'reference/saving': 'guide/results',
    'reference/metrics': 'guide/utilities',
    'reference/acoustics/': 'guide/utilities',
    'reference/signal/': 'guide/signal',
    'reference/signal/beamforming': 'guide/arrays',
    'reference/comms/': 'guide/comms',
    'reference/noise': 'guide/noise',
    'reference/sonar/': 'guide/sonar',
    'reference/io/': 'guide/io',
    'reference/data/': 'guide/data',
    'reference/plotting': 'guide/plotting',
}

# The members public classes inherit from a private base many of them share,
# by group: SHARED_PAGE documents each once, under a heading per group, in
# this order, and the summary of a class that inherits one links it. A member
# a class inherits from another private base (``_RangeProfile``: Bathymetry
# and Altimetry) is documented with the class.
SHARED_PAGE = 'reference/saving'
_EXPORT = 'uacpy.core._export.'
_TUPLE = 'uacpy.acoustic_signal._results.'
SHARED = (
    ('Dictionaries and npz files', [
        _EXPORT + 'CarrierExport.to_dict', _EXPORT + 'CarrierExport.from_dict',
        _TUPLE + 'ResultTuple.to_dict', _TUPLE + 'ResultTuple.from_dict',
        'uacpy.core._records.FrozenRecord.to_dict']),
    ('NetCDF files', [
        _EXPORT + 'Exportable.to_netcdf', _EXPORT + 'Exportable.from_netcdf',
        _EXPORT + 'CarrierExport.from_netcdf']),
    ('xarray', [
        _EXPORT + 'Exportable.to_xarray', _EXPORT + 'Exportable.from_xarray',
        _EXPORT + 'CarrierExport.to_xarray',
        _EXPORT + 'CarrierExport.from_xarray',
        _TUPLE + 'ResultTuple.to_xarray', _TUPLE + 'ResultTuple.from_xarray']),
    ('Tables, values and units', [
        _EXPORT + 'Exportable.to_dataframe', _EXPORT + 'Exportable.values',
        _TUPLE + 'ResultTuple.units']),
    ('Copying', ['uacpy.core._carrier.DeepCopyMixin.copy']),
    ('Plotting', [_TUPLE + 'PlottedResult.plot']),
)


def _exported(namespace):
    """``(name, object)`` for each public name ``namespace`` exports."""
    mod = importlib.import_module(namespace)
    names = getattr(mod, '__all__', None)
    if names is None:
        names = [n for n, o in vars(mod).items()
                 if not n.startswith('_') and callable(o)
                 and getattr(o, '__module__', None) == namespace]
    for name in names:
        obj = getattr(mod, name)
        if not inspect.ismodule(obj):
            yield name, obj


def _key(namespace, name, obj):
    """Identity of an exported object: the object itself, except a scalar
    constant, which is its name (two constants may share one interned value)."""
    if isinstance(obj, (int, float, complex, str, bytes, type(None))):
        return ('name', namespace, name)
    return ('obj', id(obj))


def public_names() -> dict:
    """Canonical dotted name -> object, for every public name."""
    seen, out = set(), {}
    for namespace in NAMESPACES:
        for name, obj in _exported(namespace):
            key = _key(namespace, name, obj)
            if key in seen:
                continue
            seen.add(key)
            dotted = f'{namespace}.{name}'
            if dotted not in SKIP:
                out[dotted] = obj
    return out


def _defining_module(obj):
    mod = getattr(obj, '__module__', None) or ''
    return mod[len('uacpy.'):] if mod.startswith('uacpy.') else mod


def _selects(rule, dotted, obj):
    namespace, names = rule
    ns, _, name = dotted.rpartition('.')
    if ns != namespace:
        return False
    if isinstance(names, str):
        if not (inspect.isclass(obj) or callable(obj)):
            return False
        mod = _defining_module(obj)
        return any(mod == p or mod.startswith(p + '.')
                   for p in names[len('module:'):].split())
    return name in names


def assignment():
    """``(page_of, problems)``: the page of each canonical name, and a line
    for each name no page or several pages take."""
    page_of, problems = {}, []
    for dotted, obj in public_names().items():
        pages = [page for page, (_, rules) in PAGES.items()
                 if any(_selects(rule, dotted, obj) for rule in rules)]
        if len(pages) == 1:
            page_of[dotted] = pages[0]
        elif not pages:
            problems.append(f'{dotted}: on no page')
        else:
            problems.append(f'{dotted}: on {len(pages)} pages: {pages}')
    return page_of, problems


def entries(page: str) -> list:
    """Canonical names on ``page``, in alphabetical order of the name, case
    ignored: the order of the page and of its side bar, where a reader looks
    a name up."""
    page_of, _ = assignment()
    names = public_names()
    out = {dotted for rule in PAGES[page][1] for dotted, obj in names.items()
           if page_of.get(dotted) == page and _selects(rule, dotted, obj)}
    return sorted(out, key=lambda d: (d.rpartition('.')[2].casefold(), d))


def shared_member(dotted: str):
    """``(base, attribute)`` of a ``SHARED`` entry."""
    module, base, attr = dotted.rsplit('.', 2)
    return getattr(importlib.import_module(module), base), attr


def _owner(cls, attr):
    """The class of ``cls``'s MRO that defines ``attr``, or None."""
    return next((c for c in cls.__mro__ if attr in vars(c)), None)


def shared_of(cls) -> list:
    """The ``SHARED`` entries ``cls`` inherits, in their order."""
    out = []
    for _, members in SHARED:
        for dotted in members:
            base, attr = shared_member(dotted)
            if base is not cls and _owner(cls, attr) is base:
                out.append(dotted)
    return out


def shared_problems() -> list:
    """A line for each ``SHARED`` entry that names no member, and for each
    public method or property a documented class inherits from a base of
    ``SHARED`` that no group takes."""
    listed = [dotted for _, members in SHARED for dotted in members]
    problems = [f'{dotted}: no such member' for dotted in listed
                if shared_member(dotted)[1]
                not in vars(shared_member(dotted)[0])]
    bases = {shared_member(dotted)[0] for dotted in listed}
    names = public_names()
    missing = set()
    for dotted in assignment()[0]:
        cls = names[dotted]
        if not inspect.isclass(cls):
            continue
        for attr in dir(cls):
            owner = _owner(cls, attr)
            if attr.startswith('_') or owner not in bases or owner is cls:
                continue
            value = vars(owner)[attr]
            member = f'{owner.__module__}.{owner.__qualname__}.{attr}'
            if (inspect.isroutine(value) or isinstance(value, property)) \
                    and member not in listed:
                missing.add(member)
    return problems + [f'{member}: in no group of SHARED'
                       for member in sorted(missing)]


def kind(obj) -> str:
    """The autodoc directive that documents ``obj``."""
    if inspect.isclass(obj):
        return 'autoexception' if issubclass(obj, BaseException) \
            else 'autoclass'
    if callable(obj):
        return 'autofunction'
    return 'autodata'


if __name__ == '__main__':
    page_of, problems = assignment()
    print(f'{len(page_of)} names on {len(set(page_of.values()))} pages')
    for line in problems + shared_problems():
        print('  ', line)
    print(f'{sum(len(members) for _, members in SHARED)} shared members '
          f'on {SHARED_PAGE}')
    empty = sorted(set(PAGES) - set(page_of.values()) - {SHARED_PAGE})
    if empty:
        print('pages with no entry:', empty)
