"""The package-internal API modules: the ``_``-prefixed modules another
top-level package of uacpy may import, each with the reason it is shared.

A leading underscore on a module says "not public API". It does not say which
of uacpy's own packages may import it, so without this table a private module
reached from another package is invisible to the private-name gates, which
read only ``_``-prefixed *names* (``from uacpy.data._http import http_get``
imports a public name from a private module). The table is that answer, one
entry per module, and it only shrinks: a new entry is a new cross-package
dependency on a private module, and one no longer imported is deleted.
``test_architecture`` holds every cross-package import of a private module to it;
the names such a module is imported for are covered by its entry, so the
name-level table (``PRIVATE_NAMES_ACROSS_BOUNDARIES``) does not repeat them.

Not collected by pytest (no ``test_`` prefix).
"""

import ast
from pathlib import Path

#: ``module: reason``. The module is the first ``_``-prefixed component of
#: the import path (``uacpy.core._validate``), whatever is imported from it.
PACKAGE_INTERNAL_MODULES = {
    'uacpy._log':
        "the package's one logger (log_message and the verbose= threshold), "
        "so one setting governs the output of every package",
    'uacpy._version':
        "the generated version file the package root reads __version__ from",
    'uacpy.acoustic_signal._results':
        "the result record types (ResultTuple, PlottedResult, POWER_UNITS) "
        "every named result tuple shares: the noise components "
        "(NoiseComponents), the comms results (ChannelTaps, JanusReception, "
        "BerCurve …), the sonar ROC curve (RocCurve), the PE-grid records "
        "(GridChoice, GrowthMargin) and the signal plotters' power units",
    'uacpy.acoustic_signal._synthesis':
        "the spectrum-to-record synthesis that Field's time series and the "
        "models' pulse bands run",
    'uacpy.io._parsers':
        "the raw output-file parsers the engines read; users read the "
        "records the public readers build from the same files",
    'uacpy.core._beamforming':
        "the quadratic-form kernel of Bartlett and MVDR, shared by the array "
        "spectra and matched-field processing",
    'uacpy.core._export':
        "the export protocol engine (Exportable, the attribute encoding, the "
        "optional-extra import) that the signal result tuples, "
        "ParallelResult and the io and data records (ExportRecord) build "
        "on, as the results and carriers do; plot_carrier reads "
        "CarrierExport as what a carrier is",
    'uacpy.core._fourier':
        "the one DTFT-at-a-frequency kernel that the tone fit and the "
        "snapshot frequency component both evaluate",
    'uacpy.core._finite_difference':
        "the float32 resolution rule for differencing stored wavenumbers, "
        "applied by the modal dispersion estimate",
    'uacpy.core._grid':
        "the one (depth, range) regrid, resample_depth_range, and the "
        "one-axis resampler, resample_along_axis, defined in the grid "
        "library Field.resample_to and Field.eval wrap: uacpy.acoustics "
        "exposes both, and RAM sizes its depth decimation with the "
        "quarter-wavelength rule beside them",
    'uacpy.core._host_memory':
        "the host's available memory the engines size their allocations "
        "against",
    'uacpy.core._plotting':
        "the one import that reaches up into uacpy.visualization: every "
        "carrier and result .plot() draws through the plotter it names "
        "(docs/DEV.md section 7)",
    'uacpy.core._provenance':
        "the one de-duplication rule for DataProvenance records, shared by "
        "the carriers and the fetchers' assembled profiles",
    'uacpy.core._records':
        "the frozen-record base every settings and result record builds on",
    'uacpy.core._repr':
        "the one-line repr formatting (axis, quantity, record and tool "
        "helpers) every public class prints with, one form across packages",
    'uacpy.core.results._base':
        "the environment identity of a result (environment_identity: its "
        "location, transect, date and data_sources) that the matched-field "
        "records uacpy.sonar builds from a result carry, one rule for every "
        "derived record",
    'uacpy.core.results._superposition':
        "the fields of several sources as one Field over source_depth: the "
        "joining and splitting the depth loop, the readers, the engines' "
        "per-depth steps, ParallelResult.stack and the panel plotters run, "
        "and the weight rules a run and Field.superpose share",
    'uacpy.core._validate':
        "the argument validators every package refuses bad input with, one "
        "wording per rule",
    'uacpy.core._warn_frames':
        "the frame-skip prefix that attributes every warning to the user's "
        "own line",
    'uacpy.data._cache':
        "the offline dataset cache: the basemap renderer reads and writes "
        "its coastline there, with the same atomic write",
    'uacpy.data._http':
        "map-tile download reuses the data layer's HTTP transport (curl, "
        "then urllib, with the same timeout rule)",
    'uacpy.models._launch':
        "the launch-thread policy a run_parallel worker sets for the engines "
        "it runs",
    'uacpy.models._registry':
        "the engine registry the package root builds its lazy model names "
        "from",
    'uacpy.models._workspace':
        "the work-directory manager the parallel runner allocates each job's "
        "directory with",
}


#: ``(importer, module, name)`` for every module-private name (``_x``, not
#: ``__x__``) imported across a layer boundary (``test_architecture``'s
#: ``_LAYER_ORDER``), with the reason it is not a public one. A leading
#: underscore in uacpy means "not public API", not "module-private", so what
#: the convention cannot say is *which* privates other layers and packages
#: depend on; this table says it, and renaming any of these names is a
#: cross-package change. ``test_layering`` holds every layer crossing to it,
#: and ``test_architecture`` holds every import across a top-level package
#: boundary to its entries whose packages differ
#: (:func:`crosses_a_package`). A name imported from (or as) a declared
#: package-internal module is covered by that module's entry above and is
#: not repeated here. The table may only shrink, with two exceptions: the
#: labelled twin of a public user-level function (the first group below)
#: may be added, its entry naming that public function in a comment; and a
#: helper a layer above already used may be made private when it is not for
#: users (the last group), its entry saying what it is shared for.
PRIVATE_NAMES_ACROSS_BOUNDARIES = frozenset({
    # The labelled form of a user-level function: the public one carries no
    # ``who``, and a method (or engine) that delegates passes its own name so
    # a refusal names the call the user made.
    ('uacpy.core.results.field', 'uacpy.acoustic_signal.channel',
     '_broadband_loss'),
    ('uacpy.core.results.field', 'uacpy.acoustic_signal.channel',
     '_truncate_response'),
    ('uacpy.core.results.field', 'uacpy.acoustic_signal.channel',
     '_transfer_function_from_impulse_response'),
    # labelled twin of sound_speed_at_depth
    ('uacpy.core.ssp', 'uacpy.core.acoustics.seawater',
     '_sound_speed_at_depth'),
    # labelled twin of impulse_response_from_transfer_function
    ('uacpy.core.results._field_synthesis', 'uacpy.acoustic_signal.channel',
     '_impulse_response_from_transfer_function'),
    ('uacpy.core.results.field', 'uacpy.acoustic_signal.spectrum_at',
     '_tone_phasor'),
    ('uacpy.core.results.modes', 'uacpy.core.acoustics.modal',
     '_modal_attenuation'),
    ('uacpy.core.results.modes', 'uacpy.core.acoustics.modal',
     '_modal_grazing_angles_deg'),
    # labelled twin of particle_velocity: returns its stencil record
    # instead of warning
    ('uacpy.core.results._velocity_derivation',
     'uacpy.core.acoustics.velocity', '_particle_velocity'),
    # the formula codes of that stencil record, one definition for the
    # record and the checks that read it
    ('uacpy.core.results._velocity_derivation',
     'uacpy.core.acoustics.velocity', '_NO_FORMULA'),
    ('uacpy.core.results._velocity_derivation',
     'uacpy.core.acoustics.velocity', '_TWO_POINT'),
    ('uacpy.core.results._velocity_derivation',
     'uacpy.core.acoustics.velocity', '_CENTRAL'),
    ('uacpy.core.results._velocity_derivation',
     'uacpy.core.acoustics.velocity', '_ONE_SIDED'),
    # labelled twin of grain_size_to_geoacoustics: returns its report
    # instead of warning
    ('uacpy.data.sediment_db', 'uacpy.core.sediment',
     '_grain_size_to_geoacoustics'),
    # arrival_grid_impulse_response's, for Arrivals.impulse_response
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.channel',
     '_arrival_cells_impulse_response'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.channel',
     '_arrival_grid_transfer_function'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.channel',
     '_arrival_transfer_function'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.channel',
     '_simulate_arrival_grid'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.delay_profile',
     '_channel_regime'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.delay_profile',
     '_coherence_bandwidth'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.delay_profile',
     '_energy_support'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.delay_profile',
     '_rms_delay_spread'),
    ('uacpy.core.results.rays', 'uacpy.acoustic_signal.delay_profile',
     '_synthesis_band'),
    ('uacpy.core.results.rays', 'uacpy.comms.channel',
     '_pulse_shaped_taps'),
    ('uacpy.models.bellhop._synthesis', 'uacpy.acoustic_signal.delay_profile',
     '_fold_notice'),
    ('uacpy.models.sparc._extract', 'uacpy.acoustic_signal.spectrum_at',
     '_tone_phasor'),
    ('uacpy.visualization.plots.rays_modes', 'uacpy.acoustic_signal.delay_profile',
     '_energy_support'),
    # a vector's quantity in words, one wording for its refusals and the
    # vector plotters'
    ('uacpy.visualization.plots.vectors', 'uacpy.core.results.vector',
     '_quantity_words'),
    ('uacpy.visualization.plots.vector_traces', 'uacpy.core.results.vector',
     '_quantity_words'),
    ('uacpy.core.results.modes', 'uacpy.core.acoustics.modal',
     '_mode_shapes_at'),
    ('uacpy.core.results.greens_function', 'uacpy.core.acoustics.wavenumber',
     '_warn_zero_ranges'),
    ('uacpy.core.results.greens_function', 'uacpy.core.acoustics.wavenumber',
     '_hankel_sum'),
    # The record an engine's run settings return from _derivative_limits:
    # built on demand for the particle-velocity derivation, never saved and
    # not a user type.
    ('uacpy.models.bellhop._settings', 'uacpy.core.run_settings',
     '_DerivativeLimits'),
    ('uacpy.models.kraken._settings', 'uacpy.core.run_settings',
     '_DerivativeLimits'),
    ('uacpy.models.ram._settings', 'uacpy.core.run_settings',
     '_DerivativeLimits'),
    ('uacpy.models.scooter._settings', 'uacpy.core.run_settings',
     '_DerivativeLimits'),
    # The mesh count meeting the derivation's target at every bin of a
    # band, which the two engines whose mesh scales with frequency name
    # as the n_mesh to pass, each with its own scaling rule.
    ('uacpy.models.kraken._settings', 'uacpy.core.run_settings',
     '_mesh_count_meeting'),
    ('uacpy.models.scooter._settings', 'uacpy.core.run_settings',
     '_mesh_count_meeting'),
    # The one tolerance at which a position is on a resampled axis's
    # lattice: RAM's Collins stride puts its receivers on it, and the
    # derivation reads a position there as the engine's own sample.
    ('uacpy.models.ram._collins', 'uacpy.core.run_settings', '_ON_SAMPLE'),
    ('uacpy.core.results._velocity_derivation', 'uacpy.core.run_settings',
     '_ON_SAMPLE'),
    ('uacpy.models.bounce._model', 'uacpy.io.refl_io', '_scale_irc_impedance'),
    ('uacpy.models.oases._programs', 'uacpy.io.oases_writer',
     '_OASES_MAX_WAVENUMBERS'),
    ('uacpy.models.oases._sampling', 'uacpy.io.oases_writer',
     '_OASES_MAX_WAVENUMBERS'),
    ('uacpy.models.oases._sampling', 'uacpy.io.oases_writer',
     '_OASES_MAX_TIME_SAMPLES'),
    ('uacpy.models.oases.oasn', 'uacpy.io.oases_writer',
     '_check_oasn_discrete_sources'),
    ('uacpy.models.oases.oasn', 'uacpy.io.oases_writer',
     '_check_oasn_noise_level'),
    ('uacpy.models.oases.oasn', 'uacpy.io.oases_writer',
     '_check_oasn_replica_counts'),
    ('uacpy.models.oases.oass', 'uacpy.io.oases_writer',
     '_OASES_MAX_WAVENUMBERS'),
    ('uacpy.models.oases.oass', 'uacpy.io.oases_writer',
     '_OASS_REVERB_OPTIONS'),
    ('uacpy.models.oases.oass', 'uacpy.io.oases_writer',
     '_check_oass_range_count'),
    # Helpers a layer above shares that are not for users: the check every
    # engine that freezes the water absorption law over a band runs, with
    # its threshold and depths; the law an environment's absorption is
    # evaluated with (a measured table stays the user's AbsorptionCoefficient
    # on env.absorption, and this one adapter makes it the tabulated law the
    # deck writers and engines read, so that law has no public name); the
    # grain-size selection every seabed backend applies; the provenance
    # wording the data layer prints; the roughness notice an OASES run gives.
    ('uacpy.io.bellhop_writer', 'uacpy.core.absorption', '_absorption_law'),
    ('uacpy.io.oalib_writer', 'uacpy.core.absorption', '_absorption_law'),
    ('uacpy.io.oases_writer', 'uacpy.core.absorption', '_absorption_law'),
    ('uacpy.models.bellhop._synthesis', 'uacpy.core.absorption',
     '_absorption_law'),
    ('uacpy.models.ram._domain', 'uacpy.core.absorption', '_absorption_law'),
    ('uacpy.models.ram._mpirams', 'uacpy.core.absorption', '_absorption_law'),
    ('uacpy.io.oalib_writer', 'uacpy.core.absorption',
     '_warn_if_band_absorption_frozen'),
    ('uacpy.io.oalib_writer', 'uacpy.core.absorption',
     '_BAND_ABSORPTION_WARN_DB_PER_KM'),
    ('uacpy.io.oalib_writer', 'uacpy.core.absorption',
     '_BAND_ABSORPTION_CHECK_DEPTHS'),
    ('uacpy.io.oases_writer', 'uacpy.core.absorption',
     '_BAND_ABSORPTION_CHECK_DEPTHS'),
    ('uacpy.models.bellhop._synthesis', 'uacpy.core.absorption',
     '_warn_if_band_absorption_frozen'),
    ('uacpy.models.oases._programs', 'uacpy.core.absorption',
     '_warn_if_band_absorption_frozen'),
    ('uacpy.models.oases._programs', 'uacpy.sonar.scattering',
     '_non_perturbative_roughness_notice'),
    ('uacpy.data.diesing_local', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.emodnet_local', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.environment', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.graw_local', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.mars', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.pelagic', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.seabed', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.sediment_db', 'uacpy.core.sediment',
     '_canonical_grain_size_selection'),
    ('uacpy.data.sources', 'uacpy.core.provenance', '_fetch_summary_line'),
    ('uacpy.data._geo', 'uacpy.core.provenance', '_point_in_words'),
})


def private_module(module):
    """The first ``_``-prefixed component of ``module`` with the path above
    it (``uacpy.core._validate.x`` -> ``uacpy.core._validate``), or ``None``.
    A dunder component (``__init__``) is not private."""
    parts = module.split('.')
    for i, part in enumerate(parts):
        if part.startswith('_') and not part.startswith('__'):
            return '.'.join(parts[:i + 1])
    return None


def owner(relative):
    """The top-level package of a file path relative to the package root;
    ``'<top>'`` for a root module."""
    return relative.split('/')[0] if '/' in relative else '<top>'


def module_owner(module):
    """The top-level package a dotted ``uacpy.*`` module belongs to: its
    second component (a root module such as ``uacpy._log`` is its own)."""
    parts = module.split('.')
    return parts[1] if len(parts) > 1 else '<top>'


_PACKAGE = Path(__file__).resolve().parent.parent


def _is_module(module, package):
    path = package.joinpath(*module.split('.')[1:])
    return path.with_suffix('.py').is_file() or (path / '__init__.py').is_file()


def private_module_imports(tree, relative, package=_PACKAGE):
    """``(relative, private module)`` for every import in ``tree`` (the file
    at ``relative`` under the package root) that reaches a ``_``-prefixed
    module of ANOTHER top-level package: ``from <private module> import x``,
    ``from <package> import <_private module>`` and ``import <private
    module>``."""
    found = set()
    for node in ast.walk(tree):
        modules = []
        if (isinstance(node, ast.ImportFrom) and node.module
                and node.level == 0 and node.module.startswith('uacpy')):
            for alias in node.names:
                full = f'{node.module}.{alias.name}'
                named_module = (alias.name.startswith('_')
                                and not alias.name.startswith('__')
                                and _is_module(full, package))
                modules.append(full if named_module else node.module)
        elif isinstance(node, ast.Import):
            modules = [a.name for a in node.names
                       if a.name.startswith('uacpy')]
        for module in modules:
            private = private_module(module)
            if private and module_owner(private) != owner(relative):
                found.add((relative, private))
    return found


def module_of(relative):
    """The dotted module of a file path relative to the package root
    (``'models/base.py'`` → ``'uacpy.models.base'``, a package's
    ``__init__.py`` → the package)."""
    dotted = relative[:-len('.py')].replace('/', '.')
    if dotted == '__init__' or dotted.endswith('.__init__'):
        dotted = dotted[:-len('__init__')].rstrip('.')
    return f'uacpy.{dotted}' if dotted else 'uacpy'


def crosses_a_package(entry, package=_PACKAGE):
    """Whether an ``(importer, module, name)`` entry of
    :data:`PRIVATE_NAMES_ACROSS_BOUNDARIES` crosses a top-level package
    boundary: the importer's package (:func:`owner` of its file) is not the
    imported module's (:func:`module_owner`)."""
    importer = entry[0].split('.')[1:]
    if not importer:
        relative = '__init__.py'
    elif package.joinpath(*importer).is_dir():
        relative = '/'.join(importer) + '/__init__.py'
    else:
        relative = '/'.join(importer) + '.py'
    return owner(relative) != module_owner(entry[1])
