# Developer Guide

This document explains how UACPY is wired internally — the package layout,
the run protocol every engine follows, the data objects and their export
protocol, the I/O layer, the shared support systems, the gates that hold the
structure, and the recipes for extending any of it. It is a complement to:

- `README.md` — user-facing intro + quick start.
- `docs/index.md` and the API reference under `docs/reference/`
  (signatures, keywords, units, refusals, warnings).

If you want to add a model, hook a new I/O format, or change shared
plumbing, start here; the table below says which section to read.

---

## Where to find what

| Looking for | Where |
|---|---|
| An engine's knobs, spec and stage hooks | `uacpy/models/<engine>/_model.py` (OASES: `uacpy/models/oases/<program>.py`) |
| What one run resolved | the engine's `_settings.py` record, inside `RunSettings` (`uacpy/core/run_settings.py`) |
| The run protocol | `PropagationModel.run` in `uacpy/models/base.py` (§2) |
| The list of engines | `ENGINES` in `uacpy/models/_registry.py` |
| Run modes, output declarations | `RunMode`, `OutputSpec` in `uacpy/core/run_settings.py` |
| Capability flags, engine traits | `ModelSpec`, `EngineTraits` in `uacpy/models/_spec.py` |
| Collapse methods and defaults | `uacpy/models/_projection.py` (§2.6) |
| Carriers (`Environment`, `Source`, ...) | `uacpy/core/` (§5) |
| Results (`Field`, `Arrivals`, ...) | `uacpy/core/results/` (§5) |
| Particle velocity, vector sensors, intensity | the derivation `Field.particle_velocity` in `uacpy/core/results/_velocity_derivation.py`, its array form and the intensity products in `uacpy/core/acoustics/velocity.py`, `VectorField` in `uacpy/core/results/vector.py` (a sensor's yaw, pitch and roll in `_attitude.py` beside it), the stencil `Receiver.with_gradient_stencil` in `uacpy/core/receiver.py`, the engine limits `EngineSettings._derivative_limits` (§2.3), the plotters in `uacpy/visualization/plots/vectors.py` (the vector-sensor traces and hodographs in `vector_traces.py`) |
| Save / load / xarray / NetCDF | the export protocol, `uacpy/core/_export.py` (§5.1) |
| A file format | `uacpy/io/` (§4) |
| Plotters | `uacpy/visualization/plots/`; each drawable class names its plotter in `_plotter` (§7) |
| Errors and warning classes | `uacpy/core/exceptions.py` (§6.5) |
| How an object prints (`repr`) | `uacpy/core/_repr.py` (§5.2) |
| What a metadata key means | `_DOCUMENTED_METADATA` in `uacpy/core/results/_base.py` |
| Licences and citations of the engines | `MODEL_PROVENANCE` in `uacpy/models/provenance.py` |
| Licences and citations of the datasets | `SOURCES` in `uacpy/core/provenance.py`, public as `uacpy.data.sources.SOURCES` (§7.1) |
| Binary lookup and launch | `uacpy/models/_launch.py` (§6.4) |
| Who may import whom | §12 |
| Why a convention test failed | §8.1 |
| A docs table that states a default, a run mode or a flag | written by `python docs/generate_tables.py` (§8) |
| How to add an engine / knob / result / reader / warning | §3, §13 |

---

## 1. Repository layout

```
uacpy/
├── docs/                    Entry page, API reference (reference/), guides,
│                            figure_scripts/,
│                            doc checkers (check_links.py, check_structure.py),
│                            generate_tables.py, generate_model_figures.py,
│                            this file
├── conftest.py              The BLAS thread count of the test suite (§8)
├── install.sh               Native-binary build script (Fortran/C/CUDA)
├── pyproject.toml           Package + pytest config (default `-n logical`)
└── uacpy/
    ├── core/                Carriers, run records, physics helpers, invariants
    │   ├── results/         Result classes (Field, Arrivals, Rays, Modes, ...)
    │   └── acoustics/       User-level physics helpers, one module per subject
    ├── models/              The run protocol and one package per engine
    │   ├── base.py          PropagationModel: the staged run (§2)
    │   ├── bellhop/         Bellhop (+ BOUNCE route, synthesis from arrivals)
    │   ├── bounce/          BOUNCE reflection coefficients
    │   ├── kraken/          Kraken / KrakenC normal modes + field.exe
    │   ├── ram/             RAM: mpiramS, rams0.5, ramsurf1.5, ramgeo
    │   ├── scooter/         Scooter wavenumber integration
    │   ├── sparc/           SPARC time-marched wavenumber integration
    │   ├── multimodal_pe/   Multimodal wide-angle PE (solver in native/, §9)
    │   ├── star/            Two-way wave equation on slabs (solver in native/, §9)
    │   └── oases/           OAST / OASN / OASP / OASR / OASS / OASSP
    ├── io/                  File-format readers and writers (§4)
    ├── data/                External-data fetch layer (GPS → Environment, §7.1)
    ├── acoustic_signal/     generate, spectral/cqt/timefreq/bands, beamforming, detect, channel (§7)
    ├── comms/               constellations, coding, ofdm, phy, link, sync, equalize, janus — the modem chain
    ├── sonar/               Sonar equation, reverberation, detection, MFP
    ├── noise/               Wenz curves, wind noise, ship noise
    ├── visualization/       plot_* functions and the .plot() dispatch table
    ├── tests/               pytest suite (§8)
    ├── examples/            numbered example scripts (example_NN_*.py)
    ├── third_party/         Vendored Fortran/C sources (§9)
    ├── native/              uacpy's own solvers' sources (§9)
    ├── bin/                 Gitignored; populated by install.sh
    ├── parallel.py          run_parallel / Job — parallel batch runner
    ├── exposure.py          exposure_fans — a moving source's exposure around a track
    ├── metrics.py           tl_rmse / tl_max_error / tl_bias (core.results.metrics shim)
    ├── _log.py              Single log channel + warning formatter
    ├── __main__.py          `python -m uacpy`: version, engine_status table, verdict
    ├── acoustics.py, plot.py, materials.py, units.py
    │                        the public facades over core / visualization (§7)
    ├── analytic.py          closed-form reference fields (free field, Lloyd
    │                        mirror, ideal and Pekeris waveguides)
    └── _version.py          `__version__`; pyproject reads it via `dynamic`
```

`uacpy/` (the source package) is installed editable via
`pip install -e ".[dev]"`. The native binaries (`bin/oalib/`,
`bin/bellhopcuda/`, `bin/mpirams/`, `bin/ramsurf/`, `bin/ramgeo/`,
`bin/multimodal_pe/`, `bin/star/`, `bin/oases/`) are built separately by `install.sh` — see the README.

**Inside an engine package.** Every engine package follows one layout; an
engine has only the modules it needs:

| Module | Holds |
|---|---|
| `__init__.py` | re-exports the engine class |
| `_model.py` | the engine class: constructor knobs, `spec`, `provenance_id`, `outputs`, stage hooks |
| `_settings.py` | the frozen `<Engine>Settings` record one run resolves (§2.3) |
| `_plan.py` | what one deck resolves to before it is written (grids, windows, memory) |
| `_checks.py` | refusals of knobs and carriers the binary cannot run |
| `_extract.py` / `_output.py` | the binary's output read into the package's conventions, the result assembled |
| `_launch.py` | engine-specific launch handling (the generic launcher is `models/_launch.py`) |

Kraken's `_model.py` holds more than the table says: its band orchestration
(sub-band and per-bin launches, the failed-bin recovery, the stacking by
frequency) and the `field.exe` launch resolution sit in the class beside its
hooks. Kraken also has `_mode_check.py`, the lost-mode check of a krakenc
solve (the zero counts and the mode count of Jensen et al. §5.8): stage 3
adds its depth grid to the modes deck's tabulation
(`KrakenLaunch.check_depths`) — except on a coupled deck, whose coupling
integrals are formed on the tabulation, so it keeps its own (an empty
`check_depths`); stage 4 reads every mode set of the `.mod` after each solve
(`io._parsers.parse_mode_blocks`, over the deck's profile count), and reads
the zero counts of a profile only where its tabulation resolves the shapes;
stage 5 warns of each solve that lost modes, takes the grid out of a
`MODES` result and notes in `run_settings.notes` what the check read in
part or not at all. The check never stops a run: whatever it cannot read
or interpret it leaves out, with a note.

OASES differs: `oases/_base.py` holds the abstract `OASES` base, and each
program is one public module (`oast.py`, `oasn.py`, `oasp.py`, `oasr.py`,
`oass.py`, `oassp.py`) holding its class and its Settings record, with shared
helpers in `_programs.py`, `_sampling.py` and `_mean_field.py`.

**Beside the engine packages** in `uacpy/models/`, one concern per module:
`_spec.py` (`ModelSpec`, `EngineTraits`, the capability-flag vocabulary),
`_registry.py` (`ENGINES`), `_knobs.py` (knob validators, §2.3),
`_replay.py` (`from_run_settings`), `_projection.py` (collapse policy),
`_checks.py` (the checks of stages 1-2: the signature of a model's own
`run`, the run keywords a mode does not read, the carrier and geometry
checks, the TIME_SERIES pulse pair), `_band.py` (the frequency grid and the
time request of a BROADBAND / TIME_SERIES run), `_window.py` (the
Acoustics-Toolbox phase-speed window, and what a window leaves out: the
notices of every engine with a `c_low` / `c_high`, among them the floor
notice `c_low_floor_notice` that Kraken, Scooter, SPARC and the OASES
programs give on a field run whose `c_low` is above the propagation floor of
its source and receivers), `_budget.py` (the memory a run will
hold), `_workspace.py` (`FileManager`, §6.1, and the per-depth scratch
redirect), `_launch.py` (§6.4),
`_stacking.py` (the source-depth loop), `_status.py` (`engine_status`, the
`EngineStatus` table of the binaries an install holds, which `python -m uacpy`
prints), `_extract.py` (stages 5-6, and the synthesis that ends every
IFFT-based broadband route),
`_notices.py` (once-per-run notices), `_conventions.py` (cross-model level
conventions), `_defaults.py` (what an unset knob resolves to),
`_introspect.py` (constructor introspection behind `copy()` and `__repr__`),
`_host.py` (the host options every constructor repeats, §2.3),
and the public `pe_grid.py` (PE grid optimiser) and `provenance.py`.

---

## 2. The run protocol

Every engine is a subclass of `models.base.PropagationModel`. The base class
owns `run()`; an engine supplies declarations and stage hooks.

### 2.1 Run signature

```python
result = Model(...).run(env, source, receiver, run_mode=None, *,
                        source_waveform=None, sample_rate=None,
                        output_duration=None, t_start=None)
```

The signature is **fixed and minimal** — no `**kwargs` anywhere, so an
unknown keyword raises Python's standard `TypeError` at the call site. Every
engine takes exactly these parameters; a keyword a run mode does not read is
refused or warned about by the base, not silently dropped. The one sanctioned
extension is the keyword-only `c_low`/`c_high`/`rmax` of
`Bellhop.run_with_bounce` — a *different method*, which tabulates the BOUNCE
reflection table a single call consumes. It has no preview: `run_settings`,
`validate_inputs` and `projected_environment` take none of the three knobs,
so a call that pins them, or forces BOUNCE on a bottom that is not layered or
on `Bellhop(auto_bounce=False)`, states its BOUNCE settings only in
`result.run_settings.engine.bounce` after it runs (the `Notes` of its
docstring say so).

Model configuration is the **constructor's knobs** — `RAM(dr=2.0, dz=0.5)`,
`Bellhop(beam_type='gaussian', n_beams=500)` — each stored as an attribute of the
same name. A knob may be reassigned on the instance; stage 2 of the next run
re-checks every knob, so the new value is validated there. There is no
`set_params()`; assigning an attribute the engine does not have raises,
naming the closest knob. To
sweep, build one instance per parameter set; `model.copy(**overrides)`
short-circuits the boilerplate. Run a batch of independent runs in parallel
with `uacpy.run_parallel` over self-contained `Job`s (a process pool;
`uacpy/parallel.py`).

`run()` returns one `core.results.Result` subclass (`Field`, `Arrivals`,
`Rays`, `Modes`, `Covariance`, `Replicas`, `ReflectionCoefficient`,
`ResultStack`). A multi-depth source gives one `Field` over a leading
`source_depth` axis in the field modes, and a `ResultStack` of rays or
arrivals (one slab per depth) in Bellhop's sparse modes; the per-depth fields
are joined, split and summed in `core/results/_superposition.py`.

### 2.2 The six stages and the engine hooks

`PropagationModel.run` is a template method. It runs these stages in order:

| Stage | What happens |
|---|---|
| 1 normalise | argument and keyword checks, the `Source`'s band put in ascending order (`_band.source_with_ascending_band`: the one place it is sorted, so every later stage and every engine reads `source.frequencies` ascending), the run mode resolved; the environment projected onto what the engine reads (the collapse policy, §2.6) |
| 2 validate | the TIME_SERIES pulse pair, carrier types, geometry, source type against `spec.source_types`; the knobs re-checked (an attribute may have been reassigned) |
| 3 resolve | one `RunSettings`: run mode, frequency grid, source-depth loop, time grid (an unset TIME_SERIES `output_duration` on an IFFT engine is `_band.ARRIVALS_RECORD_FACTOR` (3, uacpy guidance) times the record that holds the arrivals the inputs bound, `_band.arrivals_record`, Jensen et al. §8.2.1.3; `run_settings.time.output_duration_origin` says so), output declaration; the engine's own record; each `Notice` of that record warned once |
| 4 execute | per source depth, per launch: write the deck, launch the binary, read its output |
| 5 extract | the result built, then checked against `outputs[run_mode]` |
| 6 stamp | `run_mode` and the `RunSettings` recorded on the result, with the notes stage 5 left on it (`models._extract.add_run_note`: what the run found, such as a count the binary chose) appended to `notes` |

An engine supplies what is its own by overriding a hook. The table below is
every member of `PropagationModel` an engine may override (`_ENGINE_HOOKS` in
`models/base.py`), the stage that reads it, what the base does, and the
engines that override it; `test_dev_lists_every_engine_hook` holds it to the
code (a hook added, removed or newly overridden fails it). Two engines also
replace an attribute the base sets with a property, outside the table:
Bellhop's `_features` and SPARC's `_supported_source_types` (§2.5).

| Hook | Stage | Base default | Overridden by |
|---|---|---|---|
| `model_source` | identity | the `MODEL_PROVENANCE` entry of `provenance_id` | Bellhop |
| `_check_knobs` | construction, 2 | nothing to refuse | every engine |
| `_default_backend` | identity | the first `_BINARIES` key (`None` without one) | Bellhop |
| `_repr_backend` | identity | `None`: `__repr__` names no backend for `backend=None` | Bellhop |
| `_per_launch_knob_values` | rebuilt model (§2.3) | `{}`: no knob is derived per launch | Kraken, MultimodalPE, RAM, STAR |
| `_default_run_mode` | 1 | the first of `spec.modes` | — |
| `_default_run_mode_for` | 1 | `BROADBAND` for a `Source` listing more than one frequency on an engine with that mode, else `_default_run_mode()` | — |
| `_refuse_run_mode` | 1 | nothing: the generic `UnsupportedFeatureError` follows | SPARC |
| `_normalise_env` | 1 | the environment as given | Kraken |
| `_project_environment` | 1 | the collapse projection, one `FallbackWarning` per dropped feature (an override calls `super()`) | Bellhop, Kraken, MultimodalPE, RAM, Scooter |
| `_check_time_series_request` | 2 | refuses a missing or unusable pulse pair (`_checks.require_timeseries_signal`) | SPARC |
| `_multi_frequency_refusal` | 2 | a `ConfigurationError` naming a remedy that gives the mode's product: `BROADBAND` / `TIME_SERIES` for a field, one run per frequency for `RAYS` / `EIGENRAYS`, the same plus `BROADBAND` / `TIME_SERIES` for `ARRIVALS`, one run per frequency and `Modes.dispersion` for `MODES` | Bounce, OAST |
| `_validate_geometry` | 2 | beam pattern, multi-depth source, source depths, receiver grid; nothing on a REFLECTION run, which reads no geometry | Bellhop |
| `_check_source_depths` | 2 | refuses a source below `_max_receiver_depth` | MultimodalPE, RAM |
| `_max_receiver_depth` | 2 | the seafloor, or the deepest interface with `spec.traits.receivers_reach_sediment` | — |
| `_source_below_domain_note` | 2 | `None`: no paragraph added to the source-depth refusal | — |
| `_receiver_grid_is_paired` | 2 | `False`: the deck spans the depth-by-range product | Bellhop |
| `_validate_engine` | 2 | nothing to refuse | Bellhop, Bounce, Kraken, MultimodalPE, OASN, OASP, OASR, OASS, OASSP, OAST, RAM, SPARC, STAR, Scooter |
| `_requested_frequencies` | 3 | `_band.resolve_band` | OASP, OASSP, SPARC |
| `_resolve_engine_settings` | 3 | `None`: no settings of its own | every engine |
| `_announce_engine_settings` | 3 | one warning per notice of `settings.engine.notices` | OASS, OASSP |
| `_marched_frequencies` | 3 | `settings.frequencies` | OASP, OASSP, SPARC |
| `_n_launches` | 4 | 1 | Bellhop, Kraken, MultimodalPE, OASS, OASSP, RAM, SPARC, STAR |
| `_prepare_launches` | 4 | `None`: nothing built once for every launch | Bellhop, Kraken, MultimodalPE, OASS, OASSP, RAM, STAR |
| `_resynthesize_at` | 5 | `None`: the engine cannot sum a TIME_SERIES trace again without a launch, so a multi-depth run whose depths' records open at different instants (no `t_start`) is refused; an override sums one depth's trace again at the common start from the output its run holds (Bellhop: its arrivals) | Bellhop |
| **`_write_input`** | 4 | abstract | every engine |
| **`_launch`** | 4 | abstract | every engine |
| **`_read_output`** | 4 | abstract | every engine |
| **`_to_result`** | 5 | abstract | every engine |

The four **bold** hooks are abstract: an engine class that lacks one cannot be
instantiated. Stages 1-3 never launch anything, so three public methods stop
before launching: `run_settings()` returns the `RunSettings` a `run()` with
the same arguments would use (and emits the warnings `run()` emits before
launching; what only writing the deck or running the engine finds — an
absorption law's validity notice given while a deck writer evaluates it, a
refusal a writer raises on its own inputs outside the OASES programs' stage-3
checks, the fold of a TIME_SERIES record — comes from `run()` alone),
`validate_inputs()` runs the same refusals and gives none of the stage-3
notices (the resolved settings', the band's), and `projected_environment()`
stops after stage 2 and returns the environment the engine runs on — the
caller's after `_normalise_env` and `_project_environment`, a copy with the
same content when nothing is collapsed — for a TL map drawn over it or a
quantity derived from the field to read. The warnings of stages 1-2 — an
environment collapsed to what the engine can run, a geometry warning — fire
from all three as in `run()`, except stage 1's lossless-water notice, which
says how the run will go and so comes from `run()` and `run_settings()`
alone. A refusal of stages 1-3 therefore reads the same from `run()`,
`run_settings()` and `validate_inputs()`, and one of stages 1-2 from
`projected_environment()` too. It is a method of the base, not a hook: no
engine overrides it, so the table above leaves it out.

An engine that another engine runs first (BOUNCE for Bellhop's seabed, the
OASES mean field for OASS / OASSP) is reached through the producer's
`_producer_settings`, its own stage hooks `_write_input` and `_launch`, and
`_run_producer_launch`, so the producer runs the same projection and checks
as a direct run.

### 2.3 Knobs and the run record

A **knob** is a keyword-only constructor parameter, stored as the public
attribute of the same name. There is no central knob table: introspection
(`models/_introspect.py`) finds the knobs for `copy()`, `__repr__` and the
record. After construction, assigning an attribute that is not a knob is
refused with the closest knob name (`refuse_unknown_knob` in
`models/_knobs.py`).

Each engine validates its knobs in `_check_knobs`, which runs at construction
and again in stage 2, using the shared validators in `models/_knobs.py`
(`positive_finite`, `non_negative_finite`) and `whole_count` in `core/_validate.py`
(the deck writers hold their counts to it too), which raise
`ConfigurationError` naming the knob and the value (an engine's count knob
through `whole_counts` in `models/_knobs.py`). Every assignment of a count
knob, a constructor parameter annotated `int` (`count_knob_names`), stores
a whole number as its `int`, one per medium as a tuple
(`PropagationModel.__setattr__`, `stored_count`), at construction and on
reassignment alike, so `4.0` and `4` give one attribute and one run record. No
knob states the band or the record of a run: the band is the `Source`'s
frequencies, or on TIME_SERIES the band a `source_waveform` implies beside a
`Source` without frequencies (stage 1 refuses both at once,
`run.band_stated_twice`), and the record is `run(output_duration=)`.

The **host options** — `use_tmpfs`, `verbose`, `work_dir`, `cleanup`,
`timeout` and the `collapse` policy (§2.6) — are declared once, as the
keyword parameters of `PropagationModel.__init__` (`_HOST_OPTIONS` in
`models/base.py`), and validated and stored once, by
`models/_host.py`'s `set_host_options`. Every engine constructor repeats them
as explicit keyword-only parameters with the base's defaults and
annotations, so `help()` and `inspect.signature` list every knob and a
misspelt one is a `TypeError`; a copy that differs, or a `**kwargs` sink, is
a `TypeError` naming the class and the parameter when the class is defined
(`check_host_parameters`, called by `__init_subclass__`;
`test_a_constructor_whose_host_options_differ_is_refused`). The constructor
forwards them with one call as its first statement,
`super().__init__(**_host_options(locals()))`: the host options among the
constructor's own parameters, named nowhere else, so a new host option is
the base's parameter plus one parameter in each engine's signature.

Stage 3 records the knobs. `RunSettings.engine` is the engine's
`<Engine>Settings` record (an `EngineSettings` subclass): its `knobs` field
holds every knob **as given** (`None` where the run derived it), and a knob
the run derived is the field of the **same name** holding the derived value.
Host options that cannot change a result (`work_dir`, `verbose`, `timeout`,
...) and the binary paths (`executable`; an engine with a second binary
declares it in its `_BINARY_PATH_KNOBS`, Kraken's `field_executable`) are not
recorded (`_unrecorded_knobs()` in `models/base.py`).

`result.run_settings` returns that record, and
`PropagationModel.from_run_settings(record)` rebuilds the engine that re-runs
it (`models/_replay.py`): every knob as given, every derived value pinned as
an explicit knob. Two kinds of value are not pinned:

- values the run takes from the call or composes from other knobs, listed in
  the engine's `_UNPINNED_FIELDS`;
- values derived once per launch (per range segment for Kraken, per
  frequency for RAM), declared by `_per_launch_knob_values`. When they differ
  between launches, the rebuilt model keeps the recorded values, and its first
  run warns (`ProvenanceWarning`) for each one it derives differently.

`EngineSettings.to_dataframe()` tabulates the per-launch records of an engine
that has them.

A record also says what limits a derivative of the field its run produced,
for `Field.particle_velocity`, through two private hooks of `EngineSettings`
(`core/run_settings.py`) that an engine's record overrides in its own
`_settings.py`:

- `_derivative_limits(env, depths, ranges, frequencies)` returns a
  `_DerivativeLimits` record, built on demand and never saved, or `None`
  (the base): the field is the engine's own value at every labelled
  position (OASES, SPARC, Bounce). Its fields:
  - `interpolation`, one `(axis, lower, upper, cell_sizes, knob)` per
    interval the engine interpolated the complex field across linearly, one
    cell size per frequency passed (0 where that frequency's deck has no
    such interval, `inf` for a medium the binary meshed on no point) and
    the knob a remedy names;
  - `resampled`, `axis -> (steps, how)`: along that axis the engine
    computed the field at the whole multiples of `steps[i]` at the `i`-th
    frequency and resampled it between them in a way no bound covers, `how`
    saying how; a stencil on those positions (within `_ON_SAMPLE`, a
    millionth of a step, defined beside the record) reads the engine's own
    samples, any other is flagged with no figure, and an axis listed here
    has no `interpolation` interval;
  - `position_error`, `axis -> (δ_max, cause)`: the field computed up to
    `δ_max` short of its labels, never past them;
  - `delay_precision`: the unit roundoff of stored delays the field was
    synthesised from, or `None`;
  - `unreliable`, `axis -> why`: along that axis the engine's field holds a
    structure of its own construction, so the velocity component along it
    is unreliable whatever the stencil; the derivation warns once per call
    (`NumericsWarning`, no cell count) with the sentence `why`, which
    states the reason, the measured figure and what to use instead.
- `_derivative_remedy(limit, axis, knob, need, *, frequency, cell=None,
  unmeshed=None, frequencies=None)` returns the clause, in the engine's own
  knobs, that the derivation appends to its statement of what meets the
  target (`limit` is `'interpolation'`, `'resampled'`, `'position'` or
  `'precision'`); the base returns `''`. For `'interpolation'` it is given
  the field's bins, so a mesh scaled with frequency names the value to pass
  (`_mesh_count_meeting` in `core/run_settings.py`).

Four records override them: `KrakenSettings` and `ScooterSettings` (the
depth mesh per medium and per bin, from the resolved `n_mesh`; Kraken's
first, coarsest mesh, which the eigenvectors come from; the remedy names
`n_mesh`), `RamSettings` (`dz` × `depth_decimation` in depth on every
backend; mpiramS's position error, replayed from the recorded
`receiver_ranges`; a Collins backend's range axis `resampled` on its
written lattice `dr × ndr`, whose remedy leads with `backend='mpirams'` and
offers `RAM(dr=h)` with the receivers on multiples of `h` while that fits
the run's cap on written ranges, the knob `max_output_ranges` read from
`knobs`, and past it the `RAM(dr=h, max_output_ranges=N)` whose `N` holds
every spacing) and `BellhopSettings` (on every run the depth
axis `unreliable`: the beams interpolate the field across the ray fan, so
`v_z` reads an interpolant, and the sentence names Kraken, Scooter or OASP
for it; the delay precision of a `BROADBAND` field built from arrivals,
whose remedy names `COHERENT_TL`).
`env` is the environment the engine ran on; a record that cannot be read
against it raises `velocity.environment_mismatch`, and a frequency its run
did not solve `velocity.frequency_mismatch`. The derivation
(`core/results/_velocity_derivation.py`) calls both on
`field.run_settings.engine` by duck typing, so `core.results` imports
nothing from `models` (§12), and it names no engine, backend or knob itself.
The methods save nothing; what they read is the record's own fields,
`RamSettings.receiver_ranges` (the ranges the run was given) among them.

### 2.4 RunMode enum

`core.run_settings.RunMode` is the single source of truth for run modes (it
sits in `core` beside the `RunSettings` record, so a result checks and
rebuilds its run mode without loading a model):

```
COHERENT_TL / INCOHERENT_TL / SEMICOHERENT_TL
RAYS / EIGENRAYS / ARRIVALS
MODES                                  # Kraken eigenfunctions
COVARIANCE / REPLICA                   # OASN frequency-domain array products
TIME_SERIES                            # p(t) at receivers
BROADBAND                              # H(f) complex transfer function
REFLECTION                             # Plane-wave coefficients (Bounce, OASR)
REVERBERATION                          # Reverberation loss vs range (OASS)
```

An engine declares its supported subset in `spec.modes` (§2.5) and refuses
anything else with `UnsupportedFeatureError`. The first entry is the default
when `run_mode=None`, except that a `Source` listing more than one frequency
runs `BROADBAND` on an engine that has it (`_default_run_mode_for`). The
`Source` is the only place a run's frequencies are given: `run()` takes no
frequencies of its own. A multi-frequency `Source` in a single-frequency mode
(`COHERENT_TL`, `RAYS`, `MODES`, ...) is refused; BROADBAND, TIME_SERIES or an
OASES sweep mode takes it.

What each mode returns is declared per engine in `outputs`, a mapping of
`RunMode` to `OutputSpec(result_type, kind=, unit=, phase_reference=,
coherent=)`. Stage 5 compares the built result with it and raises
`OutputContractError` on a mismatch, so a declaration and its engine cannot
drift.

### 2.5 The engine declaration: `ModelSpec`

`ModelSpec` is a model-author type: `from uacpy.models import ModelSpec`. A
user never builds one (an engine's own is `Bellhop.spec`), so the top-level
`uacpy` namespace does not offer it.

Each engine declares, in class attributes checked when the class is defined
(`PropagationModel.__init_subclass__`, so a malformed declaration fails on
import):

- `spec = ModelSpec(...)` — run modes, capability flags, source geometries
  and engine traits;
- `provenance_id` — the key of its entry in `MODEL_PROVENANCE`
  (`models/provenance.py`), which gives the licence and the citation;
- `outputs` — what each run mode returns (§2.4).

```python
class Scooter(PropagationModel):
    spec = ModelSpec(
        modes=(RunMode.COHERENT_TL, RunMode.BROADBAND, RunMode.TIME_SERIES),
        supports={'layered_bottom', 'elastic_media', 'rough_surface'},
        source_types=frozenset({'point', 'line', 'scaled'}),
        traits=EngineTraits(
            consumes_volume_absorption=True,
            native_multi_depth_modes=frozenset({RunMode.COHERENT_TL}),
        ),
    )
    provenance_id = 'acoustics_toolbox'
```

`supports` names a subset of these capability flags; every flag not named
defaults to False:

```
altimetry                       range_dependent_bathymetry
range_dependent_ssp             range_dependent_bottom
layered_bottom                  elastic_media
source_beam_pattern             rough_surface
rough_bottom
```

`multi_source_depth` and `volume_attenuation` are derived, never declared:
the first from `traits.native_multi_depth_modes`, the second from
`traits.consumes_volume_absorption`. `EngineTraits` holds the remaining
per-engine facts the base reads (which modes stack source depths in one
launch, which synthesise TIME_SERIES without solving the run's frequency
grid, which Fortran
fatal messages are benign, ...); its docstring lists them.

There is no `range_dependent_surface` flag: no engine consumes a
range-dependent surface deck (the AT solvers carry one global top boundary,
RAM one attenuator, OASES one top half-space), so a range-dependent `Surface`
is collapsed **unconditionally** in `_project_environment()` —
`collapse['surface']` picks the reduction method. The `Surface` carrier still
exists to build / fetch / plot a marginal ice zone.

Anything in `env` that a flag left False is **collapsed** in stage 1 and
triggers one `FallbackWarning` per dropped feature.

**The flag list is intentionally bounded.** Add a flag ONLY for a question of
the form "does this env shape work with this model?". Numerical-method
requirements (specific SSP interp scheme, 3-D-vs-2-D, volume-attenuation
formula) belong in `_validate_engine`, not in flags.

**Reading the flags back.** `spec.supports` is the class-level declaration.
Ask an **instance** instead, through the two public accessors that mirror
`supported_modes` / `supports_mode`:

```python
from uacpy.models import Bellhop

model = Bellhop(interp_ssp='linear')
model.supported_features              # sorted list of flag names
model.supports_feature('range_dependent_ssp')   # False for this instance
Bellhop.spec.supports                 # the declaration; says nothing about interp_ssp
```

The two can differ on purpose: an engine may read a flag off a knob at every
use, through a property (Bellhop's `_features` turns `range_dependent_ssp` off
when `interp_ssp` cannot carry a 2-D profile; SPARC's
`_supported_source_types` reads `output_mode`). `engines_supporting` reads the
declarations only. `supports_feature` raises
`ConfigurationError` on a name that is not a flag, so a typo does not answer
"no".

### 2.6 Collapse policy

`DEFAULT_COLLAPSE` in `models/_projection.py` maps each collapsible feature
to a default reduction method:

```
'bathymetry'        : 'max'
'ssp'               : 'mean'
'bottom_range'      : 'median'
'bottom_layers'     : 'halfspace'
'altimetry'         : 'drop'    # engines that cannot read it; Bellhop and RAM's ramsurf read it natively
'surface'           : 'r0'      # r0 / rmax / mean / median (single boundary type)
'elastic'           : 'fluid'
```

`VALID_COLLAPSE_METHODS` enumerates the allowed values per key and is
asserted at module import. Every engine takes these defaults (one that
solves one profile takes the SSP's track mean), and user overrides via
`Model(collapse={'bathymetry': 'min', ...})` win over them.

### 2.7 Building the result

Stages 5-6 live in `models/_extract.py`. An engine's `_to_result` builds the
result with `result_kwargs(self.model_name, self.model_source, source, ...)`,
which fills the cross-model identification block every `Result` carries as
attributes (`model`, `backend`, `source_depths`, `frequencies`,
`phase_reference`), and attaches the files it wrote through
`attach_output_paths(result, work_dir, base_name, cleanup=self.cleanup)`
(`'shd_file'`, `'arr_file'`, ... in `result.metadata`). The engines call
these and the other helpers of `models/_extract.py`, `models/_checks.py` and
`models/_launch.py` as module functions, passing the engine's name, provenance
or `cleanup` themselves; no method of the base wraps them. Engine-specific extras go in `result.metadata`, and every
key is registered in `_DOCUMENTED_METADATA` (§3, step 8). Package code never
reads a metadata key back: metadata is provenance for the user, not an input.

---

## 3. Adding a new model

Adding an engine takes its own package, its io format module and one
registry row; other files only register it (a table row, a shared default
constant, a name in a test list). Every step names the test that fails when
it is skipped.

1. **The package.** Create `uacpy/models/<engine>/` with the modules of §1
   it needs, and add `uacpy.models.<engine>` to `_EXPECTED_PACKAGES` in
   `tests/test_packaging.py`, in its sorted position: the list is compared
   whole (`test_discovery_yields_exactly_the_shipped_packages`). Add it to
   `_SAVED_CLASS_HOMES` in `core/_export.py` too (`test_export_protocol.py`).
2. **The class.** Subclass `PropagationModel` in `_model.py` and declare
   `spec`, `provenance_id` and `outputs` (§2.5). A missing `spec` or
   `provenance_id` is a `TypeError` at import; an unknown `provenance_id`
   needs its `MODEL_PROVENANCE` entry first. Implement the four abstract
   stage hooks, `_check_knobs` (required:
   `test_every_engine_re_checks_its_knobs_in_stage_2`), and as needed
   `_validate_engine` and `_resolve_engine_settings`, which returns the
   engine's `<Engine>Settings` from `_settings.py`; §2.2 lists every other
   hook with its default. `_to_result` calls the helpers of
   `models/_extract.py` itself, as it needs them:
   - `result_kwargs`, or `stamp_result` on a reader-built result (§2.7);
   - `attach_output_paths`: the files the run wrote;
   - `mask_source_axis` (SPARC: `mask_zero_range_columns`): the `r = 0` mask;
   - `mask_unresolvable_depths`: NaN below the deepest meshed interface;
   - `finish_broadband`: the TIME_SERIES synthesis of a transfer function.

   A complex pressure `Field` follows [the conventions](guide/conventions.md)
   §3: an outgoing wave is `exp(-ikr)` (`phase_reference='travelling_wave'`),
   the level is re a unit point source at 1 m, and the `r = 0` column of a
   point source is NaN. The engine scales its binary's output itself (RAM's
   `psi_to_travelling_wave`, SPARC's `scale_to_unit_source_level`).
3. **The knobs.** Keyword-only, stored as `self.<name>`, each documented in the
   engine's one Parameters section (§13.1). The constructor also takes the
   host options (§2.3) and forwards them first:
   `super().__init__(**_host_options(locals()))`
   (`test_every_constructor_repeats_the_host_options_as_declared`).
4. **The registry row.** Add an `EngineEntry` to `ENGINES` in
   `uacpy/models/_registry.py`: the module and class name, the constructor
   keywords a small example run needs (`example_kwargs`), the seabed it runs
   on if it refuses the default one (`example_bottom`), and the installs it
   needs (`requires`). That row is what exports the engine:
   `uacpy.models.NewModel` and `uacpy.NewModel` (`_LAZY_ATTRS`) derive from
   it, as do the `alternatives` a `compute_*` refusal suggests, and the
   conformance suite (`tests/test_engine_conformance.py`) and every test
   parametrised with `conftest.engine_params()` read it. Restate the class in
   the `TYPE_CHECKING` blocks of `uacpy/__init__.py` and
   `uacpy/models/__init__.py`, which type checkers read instead of the lazy
   tables (`tests/test_lazy_imports.py`).
5. **The saved records.** Two records, written by a command, fail naming
   this step until they hold the engine:
   `python -m uacpy.tests._save_engine_specs <key>` writes what the engine
   declares (`spec`) and what a default instance resolves from it (run
   modes, capability flags, source geometries, collapse policy, default run
   mode, what a multi-depth source meets) into `tests/data/engine_specs.json`,
   which `tests/test_capability_flags.py` compares field by field with the
   live engine; `python -m uacpy.tests._save_run_settings <key>` writes the
   run-settings record a result saved to disk carries into
   `tests/data/run_settings_by_engine.json`, and
   `test_the_run_settings_record_keeps_its_saved_form` compares the fields of
   what the engine writes with it. A deliberate change to either is recorded
   by running the command again. The engine also needs a case in
   `_drift_cases()` in `tests/test_metadata_file_paths.py`.
6. **The deck writer and reader.** Through `uacpy/io/` (§4, §13.4), never a
   format rolled inline. A new writer's parameters spell each knob as the
   engine does, and the writer gets a row in `_WRITER_ENGINES` in
   `tests/test_architecture.py` (one engine per writer: an engine that reuses
   another's writer adds none). The
   binary launches through `models/_launch.py` (§6.4) and weighs its memory through `models/_budget.py`. A knob
   default the engine and its writer share is a `<ENGINE>_<KNOB>` constant
   in `core/engine_defaults.py`, the module below both: the constructor
   defaults to it, the writer defaults to `None` and reads it. A vocabulary
   (a file suffix, a letter code) is declared once, so a second engine
   reuses the first one's constant.
7. **The docs.** Run `python docs/generate_tables.py` (§8): it adds the
   engine's row to the capability table and its column to the two matrices
   of `docs/reference/models/index.md`, from the `spec` and the saved record
   of step 5. The knobs and their defaults are the class docstring; the
   engine's page `docs/reference/models/<engine>.md` holds what the code
   cannot say, in the order of every reference page: the theory, the
   generated API (`## API` over an `{api-page}` fence), a worked example,
   then at most five pitfalls in 150 words. A caveat about one entry is a
   line of its docstring's `Notes`; a measured number lives only in
   `validation.md`.
8. **The metadata keys.** Declare every key the engine writes into
   `result.metadata` as a `('<ModelName>', '<key>')` row of
   `_DOCUMENTED_METADATA` in `uacpy/core/results/_base.py`
   (`test_metadata_keys_are_all_documented`; a row nothing writes fails
   `test_documented_metadata_has_no_dead_rows`).
9. **Particle velocity.** Nothing: `Field.particle_velocity` derives it from
   any complex pressure field the engine returns, held to the stencil's own
   error. To have the derivation also check what the engine's own grid
   limits, override `_derivative_limits` and `_derivative_remedy` in the
   engine's `<Engine>Settings` (`_settings.py`, §2.3); the core names no
   engine.
10. **The tests.** Add a test file under `uacpy/tests/` with the marker that
   fits (`slow`, `requires_binary`, `requires_oases`, §8). Name it for the
   subject it pins, never for a session, a date or a kind of code. Add the
   engine's phase case to `CASES` in `tests/test_cross_model_phase.py` and
   its field to
   `ALL_ENGINES` in `tests/test_cross_model_conventions.py`.

---

## 4. The I/O layer

`uacpy/io/` is the **only** module that touches file formats. Models
call its readers/writers and never `open()` a `.env` / `.shd` / `.mod`
file directly.

### 4.1 Map of the I/O modules

```
oalib_writer.py / oalib_reader.py   Acoustics-Toolbox (.env / .shd /
                                    .ssp / .flp / .rts / …)
bellhop_writer.py                   Bellhop-specific deck sections (beam
                                    types, run types), split out because
                                    its options diverge from the rest of
                                    the AT family
env_reader.py                       read_env: an AT .env deck back into
                                    carriers (the inverse of the writers)
at_codes.py                         the AT deck letters, one table per
                                    .env option field, shared by the
                                    writers and read_env
oases_writer.py / oases_reader.py   OAST / OASN / OASP / OASR / OASS /
                                    OASSP (.dat inputs, .trf / .xsm /
                                    .rpo / .trc / .rhs outputs)
mpirams_writer.py / mpirams_reader.py   mpiramS env + TL grids
ramsurf_writer.py / ramsurf_reader.py   ramsurf1.5 / rams0.5 env + TL grids
modes_reader.py                     Kraken .mod / .moA binary mode files
grn_reader.py                       Scooter / SPARC .grn Green's-
                                    function files -> GreensFunction
refl_io.py                          .brc / .trc / .irc reflection-
                                    coefficient and .sbp beam-pattern files
bathy_io.py                         .bty / .ati bathymetry / altimetry
audio_io.py                         write_wav / read_wav /
                                    read_wav_info / read_wav_metadata —
                                    WAV export and import of signals
_parsers.py                         the raw output parsers the engines
                                    read (a user reads the public record
                                    built from the same file)
_fortran_records.py                 detect_endian, read_fortran_record,
                                    DirectAccessFile — Fortran unformatted
                                    and direct-access helpers
input_checks.py                     what a reader/writer checks before it
                                    trusts its input
```

A public reader returns an `ExportRecord` (§5.1), a carrier or a result, never
a bare dict of arrays. Unit conversion helpers (`km_to_m`, `m_to_km`,
`deg_to_rad`) live in `core/units.py`, not under `io/`; every reader and
writer imports them from there at its file boundary.

### 4.2 Rules for I/O code

- **Units at boundaries.** Public API is metres everywhere except
  names carrying another unit's suffix (`_km`). OASES /
  Acoustics-Toolbox formats want km on disk — every writer that hits
  a km-using format converts via `m_to_km(...)` from `core/units.py`.
  Same for radians vs degrees.
- **Endian detection.** Fortran unformatted binary files (`.shd`,
  `.mod`, `.grn`) can be either-endian. Use `detect_endian(...)` from
  `_fortran_records.py` to auto-detect; do not hard-code `<i` / `<d`.
- **Reader-side translation.** When a reader returns a dict with keys
  the model wrapper passes into `Result.metadata`, rename to the
  documented schema (`Nsam → n_samples`, `cmin → water_min` in the mpiramS
  reader).
- **Third-party formats are upstream contracts.** Before touching any
  reader/writer for `.shd`, `.mod`, `.trf`, `.dat`, …, consult the
  upstream documentation (`uacpy/third_party/.../doc/*.tex` for OASES,
  the vendored `third_party/Acoustics-Toolbox/doc/*.htm` manuals and the
  programs' manuals listed in the model pages' References for AT, the
  source comments for RAM). The format
  doc is authoritative over the existing code.
- **Counts come from the file, or from the run that wrote it.** A header
  count is held to the file size before anything is sized off it
  (`_bound_counts`). Where the file records no count — a `tl.grid` holds one
  record per output range, a `.ray` one block per ray, and one cut at a
  record boundary reads as a shorter result — the engine hands its parser in
  `_parsers.py` what it marched or traced (`parse_tl_grid(n_ranges=)`,
  `parse_ray_file(fan=)`), and the parser raises `FileFormatError` for a file
  holding fewer. The Collins count (`collins_output_records`) is exact for the
  double-precision builds uacpy ships, so a single-precision `tl.grid` is read
  with the records it holds and the run warns when they stop short of the
  farthest receiver. The public reader of such a file is told no count and
  reads what the file holds.

---

## 5. Core dataclasses (`uacpy/core/`)

These are the physics-agnostic primitives every model consumes:

- `environment.py` — `Environment` (re-exports the carriers below for stable
  import paths). The shape/property carriers live in their own modules:
  `ssp.py` (`SoundSpeedProfile`), `bathymetry.py` (`Bathymetry`),
  `altimetry.py` (`Altimetry`, and the Pierson–Moskowitz generator
  `generate_sea_surface` behind `Altimetry.from_sea_state`), `boundary.py`
  (`BoundaryType`, `BoundaryProperties`, `SedimentLayer`: the boundary nodes
  the seabed and the surface share), `bottom.py` (`SeabedColumn`, `Bottom`),
  `surface.py` (`Surface`). `env.bathymetry` / `ssp` / `altimetry` / `bottom`
  / `surface` are always these carriers — a scalar / pairs / single
  `BoundaryProperties` is coerced at construction.
  - **Grid-library contract** (`core/_grid.py`): the gridded carriers share
    `at(...)` (nearest, never fabricates), `isel(...)` (positional), and
    `eval(..., method=)` (interpolate: `linear`/`nearest`/`cubic`). *Shape*
    carriers (`Bathymetry`, `Altimetry`, `SoundSpeedProfile`) interpolate;
    *property* carriers (`Bottom`, `SeabedColumn`, `Surface`) are select-only
    (`at`/`isel` — boundary/material types cannot be blended, so no `eval`).
    A uniform `Surface` delegates `BoundaryProperties` attribute reads to its
    one node, so it stands in for a single boundary everywhere.
- `source.py` / `receiver.py` — `Source(depths, frequencies)`,
  `Receiver(depths, ranges)` (input param carriers; no grid-library slicing).
- `run_settings.py` — the run records: `RunMode`, `RunSettings`,
  `EngineSettings`, `OutputSpec`, `TimeSettings`, `Notice` (§2). `_records.py`
  holds their `FrozenRecord` base.
- `results/` — `Result` base (`_base.py`) + `Field`, `Arrivals`, `Rays`, `Modes`,
  `GreensFunction`, `Covariance`, `Replicas`, `ReflectionCoefficient`, plus
  `ResultStack` (sparse results over a coordinate), `_superposition.py`
  (the field of several sources), `VectorField` (`vector.py`: the components
  of a particle velocity or an intensity, one `Field` each on one grid, with
  the pressure beside a velocity; extraction passed through to every part,
  sensor axes, intensity, export). `VectorField._with_parts` carries the
  medium record: every method that keeps the cells hands it on unchanged, and
  a method that selects positions must pass `selected=(call, kwargs)`, which
  `_medium_after` turns into the medium of the cells kept. Without it the
  constructor refuses the medium's shape, `velocity.shape_mismatch`.
  `_velocity_derivation.py` holds the derivation behind
  `Field.particle_velocity`: the media and densities of each cell from the
  environment, the stencil of `core/acoustics/velocity.py`'s labelled twin,
  and the checks, the engine ones read from
  `EngineSettings._derivative_limits` (§2.3). `PhaseReference` is an enum
  (`'travelling_wave'` / `'time_domain_native'`). `results/metrics.py` holds
  the cross-model TL agreement helpers over `(field, reference)`, two
  `Field`s on one depth/range grid or two plain dB arrays: `tl_rmse`,
  `tl_max_error`, `tl_bias`, and `tl_rmse_on_shared_ranges` for two grids
  that share only some ranges; it sits with the `Field` it compares, and
  the top-level `metrics.py` shim re-exports it as `uacpy.metrics`.
- `absorption.py` — `Thorp`, `FrancoisGarrison` (one water row, or a T/S
  profile, each property a number or `(depth, value)` pairs on its own depths; no
  depth of its own — every evaluation takes the depth evaluated), `Biological`, `ConstantAbsorption`. **One object
  per absorption model: the law.** It is what a user builds, an
  `Environment` holds, a file saves and loads; `law.table(frequencies,
  depths=, units=)` evaluates it into an `AbsorptionCoefficient` (α with its
  axes, `.model`, `.parameters`) to look at, plot or export, and there is no
  second, function-form spelling of a law. The base class validates the
  frequency once for every model and dispatches to `_alpha_dB_per_m(f, z)`,
  the method a new subclass overrides: it takes 1-D frequency and depth axes
  and returns the `(n_depths, n_frequencies)` grid, so `table` evaluates a
  whole grid in one call; the plain-array formulas
  (`absorption_<model>`, dB/km, `core/acoustics/attenuation.py`) are the computation it
  calls. Formulas compute numbers; objects are what models take, plot, save and cite; the object calls the formula. `Environment(absorption=...)` takes a law, or a measured
  `AbsorptionCoefficient` with no law behind it (`model=None`), which
  `env.absorption` keeps as the user's table; a table a law computed is
  refused (pass the law) — no second public type, and no second path to a
  law. Every reader that evaluates `env.absorption` (deck writers, RAM's
  water block, the band checks, `arrival_absorption_exponent`) takes it
  through the one adapter `core/absorption.py::_absorption_law`, which
  makes a table the private `_TabulatedAbsorption` and passes a law
  through. `_warn_if_band_absorption_frozen` (with its `_BAND_ABSORPTION_*`
  thresholds and `minimax_anchor_frequency`'s `_MINIMAX_ANCHOR_GRID`) is
  engine-facing: the one check every engine that freezes the law at one
  frequency runs, taking that engine's own mechanism and remediation
  sentences. It is private and imported across layers by the Bellhop and
  OASES models and the AT deck writers.
  The engines read a law through generic private methods, never
  its type: `_alpha_dB_per_m_at_frequency`, `_alpha_dB_per_wavelength_at_frequency(f, z, c)` (what an AT
  `alphaI` row and a RAM water block carry), and the private hooks
  `_breakpoint_depths` (where α bends: an engine samples there),
  `_scales_by_frequency_ratio` (Bellhop's one-trace band synthesis scales by
  the surface ratio, and the band check measures that with `by_ratio=True`),
  `_table_depths` (what `table` evaluates at given no depths) and
  `_needs_node_sound_speed`. The AT writers look up the `TopOpt(4)`
  letter of `env.absorption` in `io/at_codes.py`
  (`VOLUME_ATTENUATION_CODES`), where a new law with a deck formula adds its
  row; a law with no letter (Francois-Garrison, whose `'F'` would freeze it
  at one deck `z_bar`; a table) goes into the water SSP rows' `alphaI` at the
  deck frequency — except one Francois-Garrison row on a deck covering
  several frequencies, written as `'F'` at mid-water column
  (`writes_francois_garrison_letter`, `multi_frequency=`)
  (`writes_alpha_per_ssp_row`), so a new law runs on every engine without
  one.
- `acoustics/` — user-helper physics, one module per subject:
  `seawater.py` (four sound-speed equations, density, Doppler),
  `boundaries.py` (`reflection_coeff`, `pekeris_root`), `bubbles.py` (resonance, bubbly-water speed, surface
  loss), `levels.py` (volts → Pa → dB), `wavenumber.py` (Hankel transform,
  alias period), `modal.py` (mode shapes at depths, modal sum),
  `arrays.py` (free-field line-array physics), `attenuation.py` (seawater
  volume attenuation formulas), `ray_geometry.py` (how close a ray polyline
  comes to a point), `velocity.py` (the particle velocity of a complex
  pressure grid by finite differences that never span two media, the
  complex and instantaneous intensity, and the private arithmetic of the
  `VectorField` length, direction and energy density: `_vector_magnitude`,
  `_declination_deg`, `_azimuth_deg`, `_mean_energy_density`,
  `_instantaneous_energy_density`), `ducts.py` (what a
  sound-speed profile traps, `ssp_diagnostics`) and `weighting.py` (frequency
  weighting of a level). Every
  public name is re-exported from the package (and by the root
  `uacpy/acoustics.py` module), so callers write
  `uacpy.acoustics.sound_speed_mackenzie` and never name a sub-module. Two
  model modules import it, both for `reflection_coeff`
  (`models/pe_grid.py`, `models/ram/_domain.py`); it holds no model state, so
  it is safe to use from notebooks.
- `materials.py` — named-material presets for `BoundaryProperties`,
  keyed (case-insensitively) in the `MATERIALS` dict and looked up via
  `get_material(name)` / enumerated via `list_materials()`. Keys are
  seafloor classes: `'clay'`, `'silt'`, `'sand'`, `'gravel'`, `'moraine'`,
  `'chalk'`, `'limestone'`, `'basalt'`, `'granite'`. There are no
  uppercase module-level constants and no `'mud'`/`'ice'` entries (sea-ice
  lives as `SEA_ICE_*` constants in `data/seaice_local.py`, their one
  reader).
- `sediment.py` — grain size (Wentworth ϕ) → bulk geoacoustics. Distinct from
  `data/sediment.py` (§7.1), which fetches ϕ; this converts it. It lives in
  `core/` so `BoundaryProperties.from_grain_size` works without importing
  `uacpy.data`.
- `_beamforming.py` — the single Bartlett/MVDR numerical core behind
  `acoustic_signal.bartlett` / `mvdr`, which every matched-field surface
  (`sonar.mfp_bartlett` / `mfp_mvdr`, `Covariance.bartlett` / `mvdr`) wraps, and the
  snapshot covariance behind `sonar.csdm` and `Snapshots.covariance`. Change the
  algebra here, not in a caller.
- `_fourier.py` — `dtft_at`, the transform of a record at one frequency on any
  sample times (`Σ x w e^{-2πift}`, memory-bounded), behind
  `snapshot_frequency_component` and `tone_phasor`, each with its own gain.
- `_repr.py` — the one-line repr formatting every public class shares
  (§5.2): the axis, quantity and record helpers and the `FieldsRepr` /
  `SettingsRepr` mixins.
- `_validate.py` — the input guards every layer calls (carriers, results, io,
  the signal estimators), so one wrong-shape message reads the same wherever it
  comes from. Beside it, `collapse.py` holds the public collapse vocabularies
  (`RANGE_COLLAPSE_METHODS`, `DEPTH_COLLAPSE_METHODS`,
  `COLUMN_COLLAPSE_METHODS`), `_provenance.py` the `data_sources` checks and
  merge, and `_carrier.py` the `copy()` and revalidate-on-assignment mixins.
- `_warn_frames.py` — `USER_FRAME_SKIP`, the tuple of package path prefixes
  every `warnings.warn` in uacpy passes as `skip_file_prefixes` (§6.2). The
  most widely imported module in `core/`: every subpackage warns through it.
  Its docstring carries the trailing-separator and dropped-`.py` mechanics and
  why `stacklevel` must not be combined with the skip walk.
- `constants.py` — the physics reference every layer reads: the reference
  sea water (`REFERENCE_*`, `DEFAULT_SOUND_SPEED`,
  `DEFAULT_WATER_DENSITY`), the dB reference pressures and `NEPER_TO_DB`. A
  constant lives with its owner: the Acoustics-Toolbox deck limits the carriers enforce in
  `core/deck_limits.py`, `EARTH_RADIUS` beside the great-circle helpers in
  `core/geo.py`, `BoundaryType` in `core/boundary.py`,
  `PM_WAVE_HEIGHT_COEFFICIENT` (the Pierson-Moskowitz `Hs/U²`) in
  `core/altimetry.py`, `DENSITY_UNITS_SUSPECT` (the g/cm³ above which a
  density reads as kg/m³) in `core/_validate.py`, model defaults in
  `models/_defaults.py` (`DEFAULT_C_MIN`, `DEFAULT_BROADBAND_N_FREQUENCIES`,
  `DEFAULT_BROADBAND_BANDWIDTH_FACTOR`), the phase-speed search factors
  (`C_HIGH_FACTOR`, `DEFAULT_C_MAX_UNBOUNDED`) beside their
  one resolver in `models/_window.py`, the `c_low` rule every
  wavenumber integration and its deck writer share (`C_LOW_FACTOR`,
  `default_c_low`, and the Scholte waves it counts among the speeds,
  `scholte_waves`, each solved by the public array formula
  `scholte_wave_speed` of `core/acoustics/boundaries.py`) in
  `core/engine_defaults.py`,
  and the AT deck letters
  (`AttenuationUnits`, `parse_boundary_type`) in `io/at_codes.py`.
- `exceptions.py` — `UACPYError` (the base every other one derives
  from, so `except UACPYError` is the catch-all) plus
  `ConfigurationError`, `ExecutableNotFoundError`, `ModelExecutionError`,
  `UnsupportedFeatureError`, `InvalidDepthError`, `FileFormatError`,
  `DataFetchError`, `OutputContractError` (an engine's result broke its
  declared output contract). Use these instead of bare `ValueError` /
  `TypeError`; the [errors and warnings reference](reference/exceptions.md)
  says which one each situation calls for. The warnings are `UACPYWarning` subclasses by cause
  (`NumericsWarning`, `ValidityWarning`, `FallbackWarning`,
  `ProvenanceWarning`, `IOWarning`); a `warnings.warn` passes the one
  that names its cause, never a bare `UserWarning`.

Public API attribute names: distances in **metres**, sound speeds in
**m/s**, densities in **g/cm³**, attenuations in **dB/wavelength**,
frequencies in **Hz**. **Depth is positive downward**; altimetry
height is positive upward.

### 5.1 Carriers, records and the export protocol

Three kinds of data object cross the package, each with its base by rule:

- A **carrier** is an input the user builds and may change: the environment
  carriers, `Source`, `Receiver`, the absorption models. It is a `@carrier`
  dataclass (`core/_carrier.py`) inheriting `RevalidateOnAssignMixin`,
  `DeepCopyMixin` and `CarrierExport`. Its checks live in `__post_init__`, and
  assigning a field rebuilds the carrier through its constructor, so the
  checks run again: a carrier cannot be put into a state its constructor
  refuses. A carrier whose fields are coupled overrides
  `_fields_for_assignment`; `Environment`, which holds the other carriers,
  checks and completes an assignment in its own `__setattr__` instead of the
  mixin. Both refuse an assignment to a name that is neither a field nor
  declared by the class (`refuse_unknown_attribute`): a mistyped setting
  would otherwise be stored where nothing reads it. `@carrier`'s `__init__`
  counts as a package
  frame, so a warning raised while building one names the user's line (§6.2).
- A **record** is a frozen value nothing changes after it is built:
  `FrozenRecord` (`core/_records.py`) for the run records (`RunSettings`,
  `EngineSettings` and the per-engine Settings, `OutputSpec`, `TimeSettings`)
  and `ExportRecord` (`core/_export.py`) for what a reader or a data fetcher
  returns. Array fields named in `_ARRAY_FIELDS` are stored read-only: a
  `FrozenRecord` copies them; an `ExportRecord` holds read-only views of the
  arrays it is built from (a reader's grid is not duplicated), so it refuses
  writes through itself while the builder's own array stays the builder's.
  A carrier built from a record copies what it keeps (`Source(beam_pattern=)`).
- A **result** is what a run or a computation returns, on one of three bases
  chosen by its shape: `Result` (`core/results/_base.py`) and its subclasses
  for gridded, model-like output — a `Result` carries no carriers; it carries
  its coordinates, its `run_settings` and `metadata`; `ResultTuple`
  (`acoustic_signal/_results.py`; `PlottedResult` when it draws itself) for a
  function's measurement that unpacks as a tuple (`SpectralEstimate`,
  `ChannelTaps`, `BerCurve`); `ExportRecord` (`core/_export.py`) for any other
  computed record (`CumulativeExposure`, `WavenumberSampling`, `LinkResult`,
  `EngineStatus`).
  Each base gives the export protocol below.

All three share one export protocol (`core/_export.py`). A type implements
the hooks:

```
_payload()      {name: (array, dims, unit)}, the primary array first
_coords()       {name: (values, unit[, dim])}
_table()        {column: 1-D array}               optional, tabular types
_export_attrs() scalar attributes to keep
_from_export(arrays, attrs)   classmethod: rebuild from the above
```

and gets, from `Exportable`: `values(name=None)` (a read-only view),
`to_dataframe()` (tabular types only), `to_xarray()` / `from_xarray()` (CF
`units` attributes) and `to_netcdf(path)` / `from_netcdf(path)`.
`to_dict()` / `from_dict()` give the plain-type form, which is also the
`.npz` route:
`np.savez(path, **x.to_dict())`, then
`cls.from_dict(dict(np.load(path, allow_pickle=True)))`. A carrier's
`to_dict` stores every constructor field under its public class path, and
`from_dict` rebuilds it through the constructor, so the checks run on load.
`allow_pickle=True` unpickles, which runs whatever code the file carries: the
npz route is for files the user wrote, and a file from elsewhere goes through
`to_netcdf` / `from_netcdf` (JSON attributes, class paths checked by
`_resolve_class`), or, for a result, through `Result.save` / `uacpy.load`: the
`.npz` they write is `to_dict` under its class path with every array a member
of the archive and the rest one JSON record (`write_archive` /
`read_archive`), read with `allow_pickle=False`. The archive's notation
(`_to_archive` / `_from_archive`) writes only what reads back as the same
type with the same value — a numpy scalar as a zero-dimensional member, a
tuple, a date, a provenance record, a carrier by its own `to_dict` — and
refuses the rest by key path (a non-text key, a masked array, a user's
object), where the NetCDF attributes (`encode_attrs`) leave an entry out
with a warning. A class path is looked up in the module it names, and the
only modules `_resolve_class` imports for a file are the homes of the classes
the package saves, `_SAVED_CLASS_HOMES` (the module `saved_class_path` gives
for every carrier, record, result and engine-settings class); a path naming
any other module of the package is refused unimported, so a file cannot run
an example script. The `_export` module docstring states this once; every
`allow_pickle=True` sentence points at it.
xarray and pandas are an optional extra (`uacpy[xarray]`), imported where they
are used, never at module level.

### 5.2 One-line reprs

Every public class prints as one line, `ClassName(...)`, built with the
helpers in `core/_repr.py` rather than by hand:

- A quantity is its number in `:g` form, a space and its unit: `20 m`,
  `200 Hz`, `cp=1650 m/s`.
- An axis is its values when there are at most four (`depth 20 m`,
  `depths [10, 50] m`), else its count and extent (`12 depths 5–95 m`); a
  data array is its shape (`power 129×63 Pa²/Hz`). Any other list follows
  the same four-value cut.
- A nested object is described in its parent's words, never as a second
  constructor: `Bottom('sand' half-space, cp=1650 m/s, ...)`, not
  `Bottom(SeabedColumn(...))`; an object field shows its class name.
- The physics a user must not miss is in the line: the frequency, the
  seabed, the absorption (or `no absorption`) and the water density of an
  `Environment`, the ocean values of an `AbsorptionCoefficient`.
- A `Field` names what its values are and their unit: its kind, or the
  name an export gives that kind's numbers in that unit where the kind does
  not say it (`Quantity.export_names`) — `pressure Pa`, and
  `transmission loss dB` for a pressure field in dB. A `VectorField` reads
  that and the rest of the line (band, axes, pinned coordinates, ...) off
  its parts through `Field._repr_bits`, so the two say them alike.
- A model or a configured tool shows only the constructor arguments that
  differ from their defaults (`Bellhop(beam_type='gaussian')`); a record leaves
  out a field that is `None` or at its default. A `backend=` left `None`
  shows the build the model resolved at construction
  (`Bellhop(backend='cuda')`); Kraken and RAM choose theirs per
  environment at run, so theirs stays unshown.
- Aim for at most about 120 characters.

`axis`, `qty`, `extent` and `build` format the pieces; a dataclass record
inherits `FieldsRepr` and names its shown fields and their units in
`_REPR_FIELDS` / `_REPR_UNITS` (`FrozenRecord`, `ExportRecord` and every
`ResultTuple` already do); a tool inherits `SettingsRepr`. The run records
and the engine status table are the exception: `RunSettings`, an engine's
`EngineSettings` and `EngineStatus` print an aligned multi-line block. `tests/test_reprs.py`
holds every public class to one line with no nested constructor.

---

## 6. Support systems

### 6.1 `FileManager`

`models/_workspace.py` holds `FileManager`, which allocates per-run scratch
directories. Stage 4 of the base's `run()` takes one per run
(`_setup_file_manager`); an engine's hooks receive it as `inputs.work_dir`. Pass
`use_tmpfs=True` on construction to use `/dev/shm` when available
(faster I/O for grid-heavy runs).

`tests/conftest.py` rewires `tempfile.gettempdir()` to the per-test
`tmp_path` so scratch dirs from one xdist worker don't bleed into
another's `/dev/shm`.

### 6.2 Logging — `uacpy/_log.py`

Single output channel:
`log_message(source, message, *, verbose=False, level='info')` — `verbose` is
the caller's gate setting (below), `level` the severity of this message.
**Do not** use `print()` inside the package: `_log.py` holds the only one.

Verbose gate semantics (string OR bool, accepted by every model
constructor and reader):

```
False | None | 'off' | 'silent'   →  WARN + ERROR only
True  | 'info'                    →  + INFO
'debug'                           →  + DEBUG
```

Warnings go through the standard `warnings.warn(...)` machinery; uacpy
installs a custom formatter at import (see `_uacpy_format_warning`) so
they render compactly.

Every warn site attributes itself to the **user's** call line, never to the
uacpy frame that raised it — a warning that names a line inside the package
tells the caller to change a knob without saying which of their own lines set
it, and a `-W` filter keyed on their module never matches. Two forms do that,
and every site in the package uses one of them:

```python
from uacpy.core._warn_frames import USER_FRAME_SKIP
warnings.warn(msg, NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)   # preferred
warnings.warn(msg, NumericsWarning, stacklevel=2)                         # fixed depth
```

`skip_file_prefixes` walks out to the first frame outside the package, so it
survives a helper being inserted between the public function and the warn; a
hand-counted `stacklevel` does not, and is for the sites whose depth is fixed
by construction. **Never pass both** — the skip walk starts from the frame
`stacklevel` already selected, and the two compose into a frame further out
than either intends. A bare `warnings.warn(msg)` blames this package.
`tests/test_warning_attribution.py` gates all three rules.

A caller that runs one computation several times and must say each notice
once collects the notices instead of catching them: a
`warnings.catch_warnings` window edits the process-global filter list, so
while held it would collect every thread's warnings, and leaving it resets
every module's once-per-location record. The time-series synthesis has that
seam. `Field._synthesized(..., notices=)` takes a list, and every warning of
the synthesis (band edges, unsolved and no-mode bins, record placement, range
span) is appended to it as a `(category, message)` pair instead of warned;
with none, `Field.synthesize_time_series` warns each itself. `VectorField` synthesises each part
with its own list and warns through `_say_once` (`core/results/vector.py`):
a notice every part gave, or the lead part alone (whose placement checks
speak for the shared record), is said once in the vector's name, and one
only some parts gave names them; each keeps its class and `USER_FRAME_SKIP`.
The extraction has the same seam: `Field._at(kwargs, who, notices)` and
`Field._eval(kwargs, who, notices)` take a list for their label and
sampling warnings, and `VectorField.at` / `.eval` call them through
`_each_said_once`, naming `VectorField.<call>`.
`_say_once` is one of the documented warning forwarders that
`test_architecture.py` lets pass a category held in a variable
(`_WARNING_FORWARDERS`).

### 6.3 Stack limit for the binaries — `uacpy/models/_launch.py`

SPARC-class solvers blow the default 8 MiB stack on first large
allocation. `_run_subprocess` prefixes every launch with
`stack_limit_prefix()` — `sh -c 'ulimit -s <hard>; exec "$0" "$@"'` — so
the child alone runs at the hard limit and the importing process is never
changed. A `preexec_fn` would avoid the shell hop but is unsafe once threads
exist, and models run from threads. Because the shell `exec`s the binary,
`_check_executable` re-creates the `OSError` a direct exec would raise (missing
file, no execute bit, unrecognised format) before the launch, so a broken
install still arrives as `ExecutableNotFoundError`. `UACPY_NO_STACK_RAISE=1`
drops the prefix.

The same module (its last section) supplies the outer wrapper, `parent_death_prefix()` —
`setpriv --pdeathsig TERM --` on Linux, checked once per process — so the argv
is setpriv → the stack-limit shell → the binary. Binaries run in their own
session (`start_new_session`, so a timeout can reap the whole tree), which
means a Python process killed outright (SIGTERM with the default handler,
SIGKILL, a notebook kernel restart, a scheduler's walltime) runs no reaper and
the binary kept running under init; the parent-death signal ends it with its
launcher. The signal fires when the forking *thread* exits, and that thread
waits in `communicate` for the binary, so it cannot fire early. Where setpriv
is missing or too old (macOS, busybox, util-linux < 2.33) the prefix is empty
and the binary launches without a parent-death signal. Pinned by
`test_a_binary_dies_with_the_python_process_that_launched_it`.

### 6.4 Launching a binary — `uacpy/models/_launch.py`

Every engine binary runs as a `Launch` record through
`run_launch(self._launch_context(), launch)`. The `LaunchContext` the base
builds carries the engine's name, its `_run_subprocess` (the one seam every
launch passes, where a test or a timeout stops a run), the debug log and the
ERROUT messages its traits call benign. The record names the command line, the work
directory, the child environment, the stale outputs removed before the launch,
the `.prt` the binary writes (removed first, its tail attached to a failure),
an optional `tolerate_exit` for a failure that is read anyway (Kraken's
field.exe teardown), and the checks run in order on the completed process: the
engine's fatal scans and warning passes over its marker tables
(`_STDOUT_FATAL_MARKERS` for OASES, `_RAM_STOP_MARKERS` for RAM's Collins
codes, `_FIELD_COMPLETION_MARKER` / `_FIELD_FATAL_MARKER` for field.exe) and
the outputs the run must leave. `prt_launch` builds the record of a binary
that writes `<base>.prt` (the Acoustics Toolbox, OASES), and
`run_prt_binary(context, cmd, work_dir, base_name, stale_outputs=...)` runs
it. `_run_subprocess` is reached only through the runner.

What a binary printed reaches the user bounded
(`tests/test_engine_output_volume.py`). A `ModelExecutionError` message
quotes the last 30 lines of stdout, and the first 10 and last 20 of stderr (a
Fortran runtime error states its reason first, a backtrace follows), with a
line counting the ones left out; the whole text stays on `exc.stdout` /
`exc.stderr`. An engine's own
warnings — the `.prt` lines of the Acoustics Toolbox (`warn_on_prt_warnings`),
the stdout lines of OASES — are relayed by `warn_by_kind`: one `IOWarning`
per kind of line, lines that differ only in a number (KRAKENC's `mode = N`)
being one kind, stating how many there are and quoting the first three.

Threads follow one rule, `_launch_single_threaded()`: in a `run_parallel`
worker Bellhop's C++ port gets `-1` and an OpenMP binary (RAM's mpiramS)
`OMP_NUM_THREADS=1`, the pool supplying the parallelism; outside a pool both
use the cores. An exported `OMP_NUM_THREADS` is passed through as given
(`openmp_thread_env`).

### 6.5 Exceptions and warning classes

Every class in the tables below lives in `core/exceptions.py` and is
re-exported at `uacpy` and `uacpy.core`. Raise and warn with these, never a
bare `ValueError` / `TypeError` / `UserWarning`. Six subclasses live beside
the code that raises them, each caught by its base everywhere else:
`GridInfeasibleError` (a `ConfigurationError`, `models/pe_grid.py`, public on
`uacpy.models`: no PE grid meets the accuracy budget), and in the data layer
`MissingPrerequisiteError` (a `ConfigurationError`, `data/_chain.py`: a source
asked for without an argument it needs), `MissingCacheError` (a
`ConfigurationError`, `data/_cache.py`: a cached dataset that is not
installed), `UnreadableCacheError` (a `DataFetchError`, `data/_cache.py`: a
cached file that cannot be read), `ServiceUnreachableError` (a
`DataFetchError`, `data/_http.py`: a live service not reached through every
retry) and `_NoWaterLayer` (a `DataFetchError`, `data/crust1_local.py`: a
CRUST1.0 cell with no water layer, which a transect fills from its
neighbour).

| Exception | Raised when |
|---|---|
| `UACPYError` | base of all of them (`except UACPYError` is the catch-all); takes a `remediation=` rendered as a "How to fix:" paragraph, and the `code=` / `parameter=` that identify the refusal (below) |
| `ConfigurationError` | the user's input is wrong: a value, a combination, a malformed environment |
| `MissingFileError` | a reader is handed a path that names no file (a deck the user wrote or an output a run should have left); a `ConfigurationError` and a `FileNotFoundError` |
| `UnavailableViewError` | a result is asked for a view of its values it does not have: the dB form of a field with none (`Field.dB`, `to_dB`, `view`, a plot's `value=`; `Field._require_dB_form`), or `Field.tl` of a field that holds no transmission loss; a `ConfigurationError` and an `AttributeError`, so `hasattr(field, 'dB')` is `False` there |
| `UnsupportedFeatureError` | a legal request this engine cannot satisfy; `alternatives` lists what can |
| `InvalidDepthError` | a source or receiver depth outside what the engine resolves |
| `ExecutableNotFoundError` | a binary is absent or present but not runnable (`reason=`) |
| `ModelExecutionError` | a binary failed, timed out or never launched; keeps `stdout` / `stderr` / `return_code`, its message quoting the end of each stream; a timeout's remedy names `timeout=` and the size of the run |
| `FileFormatError` | a file is truncated or malformed |
| `OutputContractError` | an engine's result is not what its `outputs` declaration states: a defect in the engine wrapper, never in the call |
| `DataFetchError` | the data layer cannot supply a value at a location, whatever the cause |

| Warning (all `UACPYWarning`) | Warned when |
|---|---|
| `NumericsWarning` | the discretisation limits the answer: aliasing, wrap-around, truncation, non-convergence, over budget. The remedy is a finer, longer or smaller computation |
| `ValidityWarning` | outside where a formula or fit holds; the value is still computed |
| `FallbackWarning` | something other than what was asked was used: ignored, clamped, defaulted, collapsed. The message names what was used |
| `ProvenanceWarning` | licence, attribution or calibration status; a replay that derives a value differently |
| `IOWarning` | an irregular file, engine log or service reply that was still read |

`UACPYWarning` itself is never warned: a site passes the class that names its
cause (`test_every_warning_names_its_cause`). A refusal message ends with a
full stop. A refusal a user can reach raises a `UACPYError` subclass
(`tests/test_harmonisation_gates.py`). An engine's stage-3 conditions are not
warned where they are found: the resolver records a `Notice` on its Settings
record, and the base warns each once (§2.2), so `run_settings()` and `run()`
give the same stage-3 notices and `validate_inputs()` stays silent; §2.2 names
what only `run()` finds.

A refusal names the call the user made. Its one mechanism is an explicit
argument: the caller's name travels down as `who`, and a public method that
delegates reaches the function it wraps through that function's labelled
twin, a private `_f(..., who)` (§12); a warning is attributed instead by
`USER_FRAME_SKIP` (§6.2).

A refusal has an identity apart from its wording. Every `UACPYError` carries
`code`, a string literal `'<subject>.<problem>'` in lowercase words
(`'knob.not_positive'`, `'axis.empty'`) written at the raise site, and
`parameter`, the offending argument, knob or field (`'dz'`) or `None`; both
are keyword-only after `remediation`, shown by `repr` and kept through
pickling, and neither appears in `str()`. A code stays when the message is
reworded and belongs to one exception class (`tests/test_refusal_codes.py`).
`ExecutableNotFoundError`, `ModelExecutionError`, `InvalidDepthError`,
`UnsupportedFeatureError`, `MissingFileError` and `OutputContractError` have
a class-level code. The shared validators (`core/_validate.py`,
`models/_knobs.py`, `models/_checks.py`) raise with codes; a new refusal
carries one, and an existing raise site gains one when it is next edited.

---

## 7. Shared processing — `acoustic_signal/`, `noise/`,
   `visualization/`

These are orthogonal to the model layer. They consume `Result`
objects (typically `Field`) or raw arrays.

**Five questions, one or more modules each** (the five in italics below). The
package re-exports every name flat (`uacpy.acoustic_signal.welch`), so these
boundaries are for maintainers, not callers:

- `acoustic_signal/generate.py` — *give me a signal*: parametric waveforms
  (Ricker, Gaussian, N-wave, the 'M' "Miracle wave", chirps — the same alphabet as AT `cans.f90`
  where possible), coded sequences (m-sequences, BPSK probes) and noise built
  to a target spectrum.
- `acoustic_signal/spectral.py` — *measure this signal*: one estimator per
  statistic — `welch` and `constant_q` (→ `SpectralEstimate`,
  `scaling='density'` or `'spectrum'`), `sound_exposure` (the ISO 18405 band
  energy, which takes no window or overlap because a band sum needs every bin
  counted once and whole), and a histogram twin of each (→
  `ProbabilisticSpectralEstimate`). `spectral` imports `bands` and
  `cqt` inside the two estimator cores, since both import it at load
  time.
- `acoustic_signal/cqt.py` — the constant-Q transform and spectrogram,
  and the kernels `constant_q` resolves frequency with.
- `acoustic_signal/bands.py` — the band ladders (`decidecade_bands`,
  `octave_bands`, `standard_bands`, all from one builder) and the one sum of bins into bands that `band_levels` and
  `sound_exposure` are written on.
- `acoustic_signal/timefreq.py` — the time-resolved views (`spectrogram`,
  `cwt`, `wigner_ville`, the analytic signal, cepstra).
- `acoustic_signal/spectrum_at.py` — `tone_phasor` and `waveform_spectrum_at`:
  a transform evaluated at the frequency asked for.
- `acoustic_signal/beamforming.py` — *what does this array see*: steering
  vectors, covariance, conventional and adaptive beamforming.
- `acoustic_signal/gathers.py` — the gather transforms (`fk_transform`,
  `taup_transform`, `radon_transform`; f-k with its exact inverse, tau-p and
  Radon with their adjoints). Every one takes
  the receiver spacing `dx`, which is what separates them from the
  single-channel estimators.
- `acoustic_signal/_windows.py` — the spectral windows the estimators and
  syntheses share.
- `acoustic_signal/detect.py` — *is my transmission in there*: matched filter,
  pulse compression, processing gain, ambiguity function, CFAR
  (`cfar_threshold`, `cfar_loss_dB`, `cfar_normalize`).
- `acoustic_signal/frf.py` — *what did the channel do to it*: `frf_welch`,
  `etfe`, `periodic_etfe`, `lsfir` → `FRFResult`, and `FRF`, the class that
  holds one of them configured.
- `acoustic_signal/channel.py` — channel simulation, the transfer-function
  operations, and the arrival-list receptions (`simulate_arrival_reception`,
  and `simulate_arrival_grid` over a receiver grid on one clock).
- `acoustic_signal/delay_profile.py` — the power-delay-profile statistics and
  the channel regime.
- `acoustic_signal/dispersion.py` — modal group velocity with warping.
- `acoustic_signal/_synthesis.py` and `_results.py` — package-internal: the
  array half of the IFFT synthesis, and the behaviour every result tuple
  shares.

Everything is a pure function returning arrays or a small namedtuple. **All
plotting lives in `uacpy.visualization.plots`**, reached as `uacpy.plot`
(`plot_psd`, `plot_fk`, …) — the
`acoustic_signal`/`comms` modules import no matplotlib.
- `noise/ambient.py` — `wind_noise_level`, `WenzNoise`, and the per-mechanism
  submodels (wind, shipping, rain, turbulence, thermal) the composite selects
  between; `ship_radiated_noise.py` — ISO 17208 RNL and equivalent monopole
  source level from a measured pass-by, a different quantity from the
  shipping *ambient* term above; `marine_mammal.py` — Southall et al. 2019
  auditory weighting.
- `visualization/plots/` — every result/carrier plots via `.plot()`, with
  the plotter its class names in `_plotter` (`_draws_env` says whether that
  view takes `env=`; `Field._plotter_name()` picks among a field's views by
  what it holds: one panel per source depth, the track plan view, the
  exposure map, the sonar
  maps, the difference map, the ambiguity surface): `plot_result(result,
  env=…)` for a result, to the per-type renderers (`plot_rays`,
  `plot_arrivals`, `plot_mode_shapes`, …) through their labelled twins
  (`_plot_rays`, …, a Field's `_plot_field_as` / `_plot_source_depth_panels`),
  which take the public plotter's keywords plus `who`, so a refusal names the
  call made (`Rays.plot`, `plot_result`; the public plotter names itself),
  and `plot_carrier(carrier)` for a carrier, to
  the public `plot_environment`, `plot_ssp`, `plot_range_profile` and
  `plot_absorption`; a signal or comms result's `.plot()` calls its plotter
  directly, as do a Field's sonar maps, difference map, ambiguity surface and
  views from above (track, exposure map) and `GreensFunction.plot()`, so a
  refusal there names that public plotter (the one the `.plot()` docstring
  names). Every latitude-longitude map takes its axes and grid from
  `_grids._geographic_axes`. Public free
  functions remain
  for the grid/flexible renderers (`plot_field`, `plot_transfer_function`,
  `plot_impulse_response`), alternate views
  (`plot_bottom_properties`, `plot_mode_wavenumbers`,
  `plot_modes_heatmap`, `plot_beam_power`),
  composition (`compare`, `compare_models`, `plot_overview`, maps), and the
  raw-array DSP/comms plotters.
- `visualization/style.py` — colour palette: field colormaps, sediment
  fill/hatch styles and source/receiver marker styles. No font or sizing
  presets — importing it leaves `rcParams` untouched. Touch this if you want
  to change the package look-and-feel globally.

**One public path per object: the facades.** `uacpy.plot`, `uacpy.acoustics`
and `uacpy.metrics` are THE documented paths of the plotters, the acoustics
helpers and the TL metrics, and docs, examples and the README name them.
`uacpy.visualization.plots`, `uacpy.core.acoustics` (with the absorption
formulas of `uacpy.core.absorption`) and `uacpy.core.results.metrics` are the
implementation modules those facades expose; package code imports the
implementation modules (layering: `core` must not import a root facade), and a
facade defines nothing: each name it exports is imported from the module that
defines it. A facade may gather a name from outside its implementation
module — `uacpy.acoustics` adds `bottom_loss_curve`
(`core/results/reflection.py`), `resample_depth_range` (`core/_grid.py`) and
`mask_below_seafloor` (`core/bathymetry.py`), whose layers sit above
`core.acoustics` (`tests/test_lazy_imports.py` pins the list).
`uacpy.visualization` re-exports no plotter; it holds `style` and the
coastline backdrop (`land_polygons`, `download_coastline`).

Three objects have two public homes on purpose, each a re-export of one object
(no second computation): `auditory_weighting` on `uacpy.acoustics` and on
`uacpy.noise`, beside the exposure names; `m_sequence` on
`uacpy.acoustic_signal` with the waveform generators and on `uacpy.comms` for
the spreading-code workflow; `ambiguity_field` on `uacpy.core.results`, where
the Field it builds lives, and on `uacpy.sonar` beside `mfp_bartlett` / `mfp_mvdr`.

Result records at the root: `uacpy` and `uacpy.core` export the carriers, the
result classes a model returns and the records a user passes to build one
(`MediaTable` for `Modes(media=)`, `SoundSpeeds` for `Field(speeds=)`); a
record only a result method returns (`ModeDispersion` from `Modes.dispersion`,
`ExcitationPattern` from `Modes.excitation_pattern`) is reached through that
method, its class through `uacpy.core.results`.

Convention: each result-type plotting function takes the `Result`
positionally + an optional `env=` for seafloor / surface overlays +
optional axis-control kwargs.

**`core` reaches up into `visualization`, through one function.**
`visualization/plots/` imports `uacpy.core` at module scope (it needs
`Environment`, `Field` and the rest to render them), and `.plot()` on a
carrier or a result calls back into it. Every such call, from `core`,
`core.results`, `acoustic_signal`, `comms` and `noise` alike, goes through
`uacpy.core._plotting.plotter(name)`, which imports `uacpy.visualization.plots`
and returns its public plotter of that name: `plot_carrier` for a carrier,
`plot_result` for a result, and the plotter a signal result declares.

That import sits **inside the function**, with a comment saying so.
Hoisting it to file scope makes
`import uacpy` raise `ImportError` from a partially initialised module,
because `uacpy/__init__` eagerly loads the core carriers and
`visualization/plots/` imports them back; the failure is immediate and
loud, and `tests/test_lazy_imports.py` catches it as well, since that test
asserts a cold `import uacpy` leaves matplotlib out of `sys.modules`.

Two consequences to keep in mind when touching either side. A plotter is
named by a string in the method that draws through it, so renaming one means
editing that string in the same change (`tests/test_carrier_plot_methods.py`
fails otherwise). And `core` cannot be read, split or vendored without the
plotting stack, even though nothing else in `core` needs matplotlib.
Removing the edge would make `core` a sink but would *not* make the package
graph acyclic: counting function-local imports (the same edge definition as
the edge above), cycles remain among the modules of `core`, `core.results`,
`acoustic_signal` and `data`. None is at module level, which `test_layering`
enforces.

### 7.1 On-demand data layer (`uacpy/data/`)

Builds an `Environment` from GPS coordinates (+ date) by fetching from public
ocean databases. Sits *upstream* of the models — it produces carrier inputs,
never touches model internals. **Data is fetched on demand, never bundled or
redistributed** (same rule as OASES, §9).

Module map. The core modules carry the shared machinery; alongside them sits
one file per dataset, named by suffix — `*_local.py` reads a cached grid
downloaded by `install.sh --data`, `*_live.py` calls a web service:

- `_http.py` — `http_get(url, …)`, the only network call (stdlib `urllib`),
  wraps failures in `DataFetchError`. No third-party HTTP dep.
- `_cache.py`, `_geo.py`, `_netcdf.py` — cache dir resolution,
  great-circle / transect geometry, netCDF read helpers, date normalisation.
- `bathymetry.py` — the bathymetry chain (`fetch_bathy`, `fetch_bathy_transect`,
  `fetch_bathy_grid`): the installed GEBCO grid first, else GEBCO via
  OpenTopoData; GMRT and the EMODnet DTM live. `fetch_radials` cuts a fan of
  transects at the coast of GEBCO.
- `tracks.py` — the points of a transect or a track, with no dataset
  (`destination`, `points_along`, `transect_length`, `transect_waypoints`).
- `sound_speed.py` — WOA23 (`fetch_ssp`, `fetch_ssp_transect`, `fetch_ts_profile`)
  + the private `_assemble_range_dependent(columns, ranges)` helper both transect fetchers share.
- `copernicus.py` — Copernicus Marine operational SSP (`copernicusmarine` is an
  optional extra, `pip install -e ".[copernicus]"`, lazy-imported; needs a free
  Copernicus account + `copernicusmarine login`).
- `sediment.py` — pure ϕ→geoacoustic conversion + `range_dependent_bottom_along`.
- `seabed.py` — EMODnet (CC-BY) seabed substrate, live (the Diesing
  lithology is `diesing_local.py`).
- `sources.py` — the public home of the **data-source catalogue** (`SOURCES`,
  licences, citations) and `citations`; the catalogue itself is defined in
  `core/provenance.py`, because a saved carrier names each record's source by
  id and is rebuilt from it.
- `environment.py` — `fetch_environment(...)`, the orchestrator + dispatch.
- `_provenance_notice.py` — `one_provenance_notice`, the decorator that folds
  every provenance notice one fetch gives into one `ProvenanceWarning`; on
  `fetch_environment` and every transect fetcher that samples a point
  fetcher per waypoint. A fetcher gives such a notice through
  `provenance_notice` / `provenance_fallback`, which append it to the summary
  of the decorated fetch in the caller's context (a `ContextVar`) and warn at
  once outside one; no `warnings.catch_warnings` window, which is
  process-global, is opened.
- Per-dataset modules — bathymetry `gebco_local`, `gmrt_live`,
  `emodnet_bathy_live`; seabed `emodnet_local`, `diesing_local`,
  `globsed_local`, `crust1_local`, `graw_local`, `mars`, `pelagic`,
  `sediment_db`; water column `woa23_local`, `argo`, `glodap_local`;
  surface `sea_surface`, `seaice_local`, `wind_local`, `wind_live`,
  `waves`, `ww3_live`. The site Francois–Garrison absorption is built in
  `environment.py` (`with_absorption=True`).

Conventions: a fetcher takes `base_url` where its endpoint is configurable,
`timeout` / `verbose` where it can reach the network, and none of them when it
is a pure lookup into an installed dataset (e.g. `fetch_seabed_density`); every
fetcher raises `DataFetchError`/`ConfigurationError` only, logs via `log_message`, and
emits user notices via `warnings.warn`.

**Adding a source.** Write a module exposing a fetcher with the standard trio,
then:

- *Sediment* → write the source's point fetcher, a `_<name>_pair(cached)`
  resolver returning `_along_track(point_fetcher, label)` (the transect is the
  point fetcher sampled along the track, `sediment.transect_fetcher`; a layered
  source such as CRUST1.0 returns its own transect), and add one
  `_BottomProvider` row to
  `environment._BOTTOM_PROVIDERS` (its `id` doubles as the source keyword;
  `backends` are its backend tokens, cached twin first — `('local',)` for an
  installed dataset, `('live',)` for a service, both for a source with a local
  twin; `in_auto=True` joins the `'auto'` chain, whose cached backends are the
  `'local'` one). The rows become `environment._BOTTOM_CHAIN`, a
  `SourceChain`; the accepted keywords, fallback order and provenance id all
  derive from that list.
- *Sound speed* / *bathymetry* / *sea state* / *sea ice* → add one
  `SourceProvider` row (id, backends cached twin first, point fetcher,
  transect fetcher or `None`) to the axis's `SourceChain` (`data/_chain.py`):
  `sound_speed._SSP_CHAIN`, `bathymetry._BATHY_CHAIN`, `waves._WAVE_CHAIN`,
  `sea_surface._SEA_SURFACE_CHAIN`, `environment._SURFACE_CHAIN`
  (`seabed._SUBSTRATE_CHAIN` for the EMODnet record), and its id to the
  chain's `auto` order if `'auto'` should try it. The accepted keywords, the
  cache-first attempts, the fallback order and the one unknown-source refusal
  derive from that row.
- *Absorption pH* → `environment._fetch_ph` is pH-source aware: it prefers the
  operational Copernicus BGC `ph` field on the Copernicus SSP branch
  (`copernicus.fetch_ph_operational`), else the cached GLODAP grid
  (`glodap_local.py`), else the model-default constant, then feeds
  `FrancoisGarrison.from_temperature_salinity` under `with_absorption` (GLODAP
  as `(depth, pH)` pairs; cache/best-effort, silent
  fallback).
- *Offline grid* → register it in `_cache.DATASETS` and add an `install.sh`
  `download_<name>` (mirror `download_globsed`/`download_glodap`).
- Add a `DataSource` row to `SOURCES` in `core/provenance.py` (id, licence,
  attribution, citation, `commercial_use`) and map the dispatch keyword to
  that id so provenance is recorded automatically.

**Provenance — two levels, one container type.** `core/provenance.py` defines
two frozen dataclasses, re-exported by `data/sources.py`: `DataSource` (the
static **catalogue entry** — one per dataset, holding identity/licence/citation;
`SOURCES` is the catalogue) and
`DataProvenance` (one **fetch instance** — a reference to a `DataSource` via
`.source`, plus the *actual* `data_date` and `data_point=(lat, lon)` that fetch
returned, with `offset_km` derived from the requested point). Read the dataset's
identity/citation through `prov.source`; there is **no** attribute delegation.

Every carrier carries provenance **uniformly as a tuple of `DataProvenance`** in
`carrier.data_sources` — leaf carriers (`SoundSpeedProfile`/`Bathymetry`/
`Altimetry`/`BoundaryProperties`, the `Absorption` laws (keyword-only) and
`AbsorptionCoefficient`) as a validated field (`core/_provenance.py::coerce_data_sources` rejects a
non-`DataProvenance`), container carriers (`Bottom`/`SeabedColumn`/`Surface`) as
an aggregating property. A fetcher stamps its carrier with a real
`DataProvenance` (e.g. WOA23 → snapped cell centre + climatology period; Argo →
cast time + float position); `Environment` aggregates the union across its
carriers (`dedupe_provenance`, exact repeats removed) into
`env.data_sources`, and `fetch_environment`'s `_record_provenance` wraps any
un-stamped layer's bare catalogue id in `DataProvenance(source=…)` so the tuple
stays uniform. `uacpy.data.citations(env)` (or a carrier, id, `DataSource`, or
`DataProvenance`) renders the licence/attribution/citation plus the fetched
date/coords. Non-commercial / unlicensed sources (CRUST1.0) emit a
runtime `ProvenanceWarning` whenever fetched, so they are never returned silently.

---

## 8. Tests (`uacpy/tests/`)

```bash
pytest                         # full suite, -n logical via xdist (pyproject default)
pytest -n 0                    # single-process for debugging
pytest -m "not slow and not requires_network"           # fast subset
pytest -m "not requires_binary and not slow and not requires_network"   # pure-Python dev tier
pytest uacpy/tests/test_bellhop.py::TestX::test_y -v
```

Markers (registered in `pyproject.toml`):

- `slow` — long broadband or large-grid runs.
- `requires_binary` — needs a compiled native binary under `uacpy/bin/`.
- `requires_oases` — needs the OASES binaries or the OASES sources under
  `uacpy/third_party/oases/` (both from `./install.sh --oases yes`).
- `requires_network` — hits a live external service (`uacpy.data`
  fetchers); deselected by default via `addopts`. A command-line `-m`
  replaces the `addopts` one, so each `-m` expression above ends in
  `and not requires_network`.
- `benchmark` — validates output against a closed-form analytic solution,
  a canonical published reference, or an independent reference solution
  (another engine only when the test says so).
- `convention` — pins repo conventions rather than runtime behaviour
  (docstring prose, source-convention sweeps, repr snapshots); a failure
  signals doc/convention drift, not a runtime defect.

**BLAS threads.** The repository-root `conftest.py` sets
`OPENBLAS_NUM_THREADS=1` (an exported value is kept) before the xdist workers
start, so the workers and the example and figure subprocesses inherit it.
OpenBLAS's default is one thread per CPU in every process; when the cores
are taken, small linear solves ran over a hundred times slower with it. The
value changes only the last bits of a large matrix product
([reproducibility](guide/reproducibility.md)). A `-n 0` run's own process
has loaded NumPy before the conftest, so export the variable there.

**Contract.** The tests are the contract: behaviour, public API, layering,
packaging, docs that agree with the code. They gate a change.

The composed dev tier `-m "not requires_binary and not slow and not requires_network"` is the fast
pure-Python loop. The count moves every round, so it is not quoted here;
the collected-case total comes from

```bash
uacpy_venv/bin/python -m pytest uacpy/tests --collect-only -q -n 0 | tail -1
```

and adding `-m "not requires_binary and not slow and not requires_network"` to that command gives
the tier's share (`requires_oases` tests count as
`requires_binary` because `conftest.pytest_collection_modifyitems`
auto-attaches that marker, which is also what makes the conjunction
exclude OASES tests). It is a development loop, not a gate: the full
suite (default `pytest` invocation) must pass before a change lands.
Gate runs pass `-rs --durations=50` so every skip is identified in the
summary — a missing binary degrades marker-less guarded tests to skips,
and only the `-rs` report makes that visible — and the 50 slowest tests
are recorded for the next audit to measure against.

**A complete install.** `UACPY_REQUIRE_BINARIES=1` (or `true` / `yes`, in
any case; anything else is off) declares that the machine holds every engine
binary: a test skipped for want of one then fails, naming the binary
(`conftest.pytest_runtest_makereport`).
`UACPY_BINARIES_NOT_BUILT=bellhopcuda` lists, comma-separated, what the
install leaves out on purpose; a skip for want of one of those, or for any
other reason, stays a skip, and so does an expected failure. With the
switch on, a name there that no engine launches stops the session at its
start; with it off the list is not read. CI sets both on its
full-suite step and neither on the pure-Python tier. A test says a binary is
absent by skipping inside `except ExecutableNotFoundError:` — with the
construction inside the `try` — or, when it checks another way, with
`conftest.skip_missing_binary('<file name>')`; any other skip is not seen.

**Pinning a refusal.** A `pytest.raises` names the refusal it expects.
Where the refusal carries a
code (§6.5), bind it and assert on its identity, not its wording:

```python
with pytest.raises(ConfigurationError) as excinfo:
    RAM(dz=-1.0)
assert excinfo.value.code == 'knob.not_positive'
assert excinfo.value.parameter == 'dz'
```

The gate counts an `assert` placed after the block that compares `.code` or
`.parameter` with `==` or `in` against string literals (or the test's own
parametrized argument). A code its exception class declares
(`'engine.failed'`) names the type only and does not count, nor does
`is None`, `!=` or a bare truth test.

Otherwise, and for `pytest.warns`, `match=` covers the load-bearing fragment
only — the clause that carries the contract (the offending name, the limit,
the unit), never the full sentence. `match=` is an unanchored `re.search`,
so a fragment survives rewording around it; escape regex metacharacters
(`re.escape`). One test per refusal may still pin its wording where the
wording is the point.

Future maintenance: the mechanical sibling clusters — 139–185 test
functions (2.7–3.5% of the suite, same-file siblings identical once
constants are masked, concentrated in the `test_io_*.py` files and
`test_oass.py`) — are `@pytest.mark.parametrize` candidates, to be
folded file-by-file with per-file collected-case parity as the gate.
The `convention` marker selects the seven modules that pin repo conventions
rather than runtime behaviour: `test_packaging.py`, `test_citations.py`,
`test_install_script.py`, `test_dependencies.py`, `test_documentation.py`,
`test_architecture.py` and `test_lazy_imports.py` each set it as
`pytestmark`. The doc-prose, source-sweep and repr-snapshot pins scattered
through the mixed test modules do not carry it, so deselecting `convention`
removes those seven modules and not the whole category. Marking the rest
class-by-class is the other standing maintenance item.

`test_documentation.py` is the docs gate. It imports `docs/check_links.py` and
`docs/check_structure.py` and runs them over `docs/` — dead link, dead section
anchor, unbalanced fence, unparseable sample — and then holds the prose to the
code: worked-example ↔ figure-script containment, every `uacpy.…` name and
keyword argument used by a documented sample or an example script, and the
generated regions below. Pure-Python, a few seconds, no marker.

**Generated reference.** The `{api-page}` fence of a page under
`docs/reference/` becomes, at build time, one entry per name `docs/api_map.py`
assigns to the page (`docs/_ext/uacpy_docs.py`); a summary goes above the
page's first `##` heading, or where an `{api-summary}` fence stands: the
page's guide (`api_map.GUIDES`), then its names as links, and a class's
methods, properties and the members it inherits. A method or property that
many classes inherit from a private base (`copy`, `to_dict`, `to_netcdf`, ...)
is listed once in `api_map.SHARED`, documented on
`docs/reference/saving.md`, and linked from each class's summary; the build
warns about one that no group of `SHARED` takes. The members of any other
private base are documented with each class that inherits them. The
entries of a page, and so its side bar, are in alphabetical order of the
name (`api_map.entries`).

**Example figures.** An `Examples` section that imports matplotlib is run
by the build (`numpydoc_use_plots` and `matplotlib.sphinxext.plot_directive`
in `docs/conf.py`), and the figure it leaves open is shown under its code:
a plotting example ends with `plt.show()` and does not close its figure.

**Generated tables.** The cells that state a fact of the code are written by
`docs/generate_tables.py`, never by hand: the capability table and the two
matrices of `docs/reference/models/index.md`, and the examples index of
`docs/examples.md`. A region sits between a `<!-- generated: KIND -->` line and
`<!-- /generated -->`; the script's docstring lists the kinds.

```bash
python docs/generate_tables.py           # after changing a mode, a flag, an example
python docs/generate_tables.py --check   # what the docs gate runs; writes nothing
```

It rewrites only the value a cell opens with and keeps the note after it and
every prose cell, adds a row or a column the code has and the table lacks,
and reports — never deletes — a row whose engine or script is gone. A cell that opens with no value (`—`) is hand-written and left alone.
Capability flags come from the saved engine records (§3, step 5), so the
script needs no binary. `tests/test_docs_generated_tables.py` tests the
script on synthetic pages.
Figure regeneration (`python docs/generate_model_figures.py`) stays manual —
it needs the native binaries and runs for minutes. Regenerating into a scratch
directory and pixel-diffing against the committed PNGs is how figure staleness
gets measured; mtime says nothing.

`tests/conftest.py` pins `matplotlib.use("Agg")` at import — before any test
can import matplotlib — and adds three **autouse** fixtures: reseed
`numpy.random` to `0xACED` before each test (worksteal means files do not run
in order), close all figures after each test, and rewrite
`tempfile.gettempdir()` to the per-test `tmp_path`.

It also holds the one engine list and the run seams tests share:

- `engine_params(value=)` gives one `pytest.param` per registered engine,
  with its markers; `build_engine(name, **kw)` builds one with its registry
  `example_kwargs`; `engine_names()` and `engine_entry(name)` answer the
  rest. A table of expected values per engine asserts it covers
  `engine_names()`.
- `launch_spy(target, then=None)` replaces the method that starts a binary
  and raises `LaunchReached` (or calls `then`); `stop_at(target, stage)`
  stops a run as it enters a stage (`'project'`, `'settings'`, `'write'`,
  `'launch'`, `'read'`, `'result'`) with `StageReached`; `stage_spy`
  records the calls of a stage hook. They are the only place tests name those
  hooks, so renaming one is one edit there.

Lint (CI parity — real-bug subset only):

```bash
flake8 uacpy/ --exclude=uacpy/third_party,uacpy/uacpy/third_party \
       --count --select=E9,F63,F7,F82,F401,F811,F841,F541 --show-source --statistics
```

CI runs on Ubuntu, once each on Python 3.12, 3.13, 3.14 and 3.15, with
`--bellhop cxx --oases yes`. macOS, WSL, the CUDA build, and the
no-OASES partial install are advertised but not validated by CI — test
locally before submitting
patches that touch those paths. (`requires-python` is `>=3.12`; 3.10 and
3.11 are not supported.)

### 8.1 The convention gates and how to fix each

These tests pin the structure, not the physics. Each one's failure message
names what to change; the table says where to look first.

| Gate | Fails when | Fix |
|---|---|---|
| `test_engine_conformance.py` | a registered engine breaks the run contract: a positional knob, a knob not stored as `self.<name>`, no stage-2 `_check_knobs`, a refusal that differs between `validate_inputs` / `run_settings` / `run`, a result unlike its `outputs` declaration (`OutputContractError`), a knob missing from the record | follow §2 and §3; the test name says which rule |
| `test_capability_flags.py` (saved engine records) | an engine's spec or a default instance's modes, flags, source geometries or collapse policy differ from `tests/data/engine_specs.json` (the message names the engine and the field), or a registered engine has no record | change the `spec`, or rewrite the record when the change is intended (`python -m uacpy.tests._save_engine_specs <key>`, §3, step 5) |
| `test_engine_conformance.py` (saved records) | a saved run-settings record is missing; the record an engine writes changes form (a field added, renamed or removed) | §3, step 5; §13.1, step 3 |
| `test_exceptions.py` | a public reader in neither absent-file list; a warning class missing from `CAUSES` or from the §6.5 table | §13.4, step 3; §13.5 |
| `test_metadata_file_paths.py` | a metadata key nothing documents, or a documented key nothing writes | add or drop the `_DOCUMENTED_METADATA` row |
| `test_lazy_imports.py` | `import uacpy` loads scipy / matplotlib; a lazy table entry fails to resolve; a `TYPE_CHECKING` block differs from its lazy table | restate the name in both tables; keep heavy imports inside functions (§7) |
| `test_architecture.py::test_layering` | an import points up the layer order, a new import cycle | §12 |
| `test_architecture.py::test_every_warning_names_its_cause` | a `warnings.warn` passes `UserWarning`, `UACPYWarning` or no category | pass the cause class (§6.5) |
| `test_warning_attribution.py` | a warn site with neither `skip_file_prefixes=USER_FRAME_SKIP` nor `stacklevel`, or with both | §6.2 |
| `test_architecture.py`, plotter declarations | a drawable class whose `_plotter` (or a name its `_plotter_name()` returns) is not a plotter of `uacpy.visualization.plots`; `_draws_env` disagreeing with the plotter's `env` parameter | declare `_plotter` / `_draws_env` on the class (§13.3) |
| `test_refusal_codes.py` | a `code=` that is not a string literal `'<subject>.<problem>'`, one code raised by two exception classes, a shared validator raising another code or parameter | §6.5 |
| `test_refusal_codes.py::test_every_refusal_code_is_named_in_a_raises_section` | a code the package raises that no Raises section of a reference entry names, or a Raises section naming a code no longer raised | name the code in the Raises section of the public call that raises it, or delete the stale one (§6.5) |
| `test_architecture.py::test_every_deck_writer_names_a_knob_as_its_model_does` | a writer parameter spelled as the deck spells it rather than as the knob | rename the parameter to the knob name |
| `test_harmonisation_gates.py` | API spelling: `max_range` instead of `range_max`, two keywords for one argument, a dB reference not called `ref`, a user error that is not a `UACPYError`, package code reading a metadata key | rename or reword as the message says |
| `test_packaging.py` | an unexpected or missing package (`_EXPECTED_PACKAGES`), the wheel's contents, the type-clean gates (subpackages at zero checker errors, TypedDict readers, `None` defaults) | the message names the list to update |
| `test_citations.py` | a vendored citation that does not resolve or lands on a bare block-ender, an own-doc anchor whose quote is not in its section, a `MODIFICATIONS.md` diff line the vendored source lacks | §9.1, §10 |
| `test_install_script.py`, `test_dependencies.py` | an `install.sh` function that misbehaves run alone, the bellhopcuda pin and its gitlink apart; a dependency floor no wheel serves on an advertised Python, an extra imported at module level | fix the script or the floor |
| `test_documentation.py` | a dead link or anchor, a sample that does not parse or names something the package lacks, sections out of order | fix the page; the code is the reference |
| `test_documentation.py::test_the_generated_regions_say_what_the_code_says` | a capability or run-mode cell or the examples index differs from the code; a row names an engine or a script the code lacks | `python docs/generate_tables.py`, then settle what it reports (§8) |
| `test_documentation.py::test_every_table_of_code_facts_is_a_generated_region` | a capability, matrix or examples region missing from `docs/reference/models/index.md` or `docs/examples.md` | restore its markers (§8) |
| `test_export_protocol.py` | a result that does not round-trip, a record with an array field outside `_ARRAY_FIELDS`, a saved class whose home `_SAVED_CLASS_HOMES` does not list (a new engine package, a record in a new module) | §5.1, §13.3; the message names the entry to add |
| `test_methods_delegate_to_array_level_computation.py` | a method that computes something generic inline instead of wrapping an exported array-level function | move the arithmetic into a function and call it |

The `convention` marker selects the seven modules that pin conventions
wholesale (`test_packaging.py`, `test_citations.py`, `test_install_script.py`,
`test_dependencies.py`, `test_documentation.py`, `test_architecture.py`,
`test_lazy_imports.py`); the other rows above are unmarked and run in every
tier.

---

## 9. Vendored Fortran/C sources (`uacpy/third_party/`)

The two solvers uacpy wrote itself, `multimodal_pe` (Fortran) and `star`
(C++17 on the Eigen headers), are not vendored: the source of each, whose
header gives the file formats, and its Makefile are in `uacpy/native/<name>/`,
and `install.sh` builds them with the others. Where `nvcc` compiles, `star`
also gets `star_cuda.cu`, which takes the large meshes to a CUDA device; the
program falls back on the processor by itself, so there is one binary and no
`backend=`. Built with `-DSTAR_CUDA` or not, `star.cpp` sees the same interface,
`star_cuda.h`.

UACPY vendors:

- `Acoustics-Toolbox/` — Bellhop, Kraken, KrakenC, Scooter, SPARC,
  Bounce (Porter, NRL/HLS).
- `oases/` — Schmidt's OASES family. Academic license, **not**
  redistributable; `install.sh --oases yes` downloads it on demand.
- `mpiramS/` — Dushaw's MPI-parallel broadband RAM (CC-BY-4.0).
- `ramsurf/` — Collins's RAM family: `rams0.5.f` (elastic) and
  `ramsurf1.5.f` (variable sea surface).
- `ramgeo/` — Collins's RAMGEO range-dependent layered-fluid PE.
- `bellhopcuda/` — git submodule pinned to a commit on uacpy's fork
  (`ErVuL/bellhopcuda`): upstream `v1.5` plus the Francois-Garrison fix,
  offered upstream as a pull request. `install.sh` pins the SHA
  (`BELLHOPCUDA_COMMIT_SHA`); bump it and the submodule pointer together.
  The SHA in `install.sh` is the pin and the gitlink follows it:
  `test_install_script.py` compares the two (`git ls-tree HEAD` against the
  parsed SHA) and fails until they agree. To move the gitlink onto a new
  pin: `git -C uacpy/third_party/bellhopcuda fetch origin && git -C
  uacpy/third_party/bellhopcuda checkout <sha> && git add
  uacpy/third_party/bellhopcuda`.

### 9.1 Rules

Every modification to a vendored source must:

1. Be documented with an exact diff in
   `uacpy/third_party/MODIFICATIONS.md`.
2. Be re-validated against upstream behaviour for the regime affected
   (Pekeris / Munk / canonical case agreement within tolerance): silent
   numerical drift in vendored sources is the single biggest correctness
   risk in the project.
3. Be followed by a re-resolution of every citation into the patched file.
   An inserted or deleted line shifts every `file.f90:NNN` address below it,
   and the citation gates cannot see that: they check that a target carries
   code, not that it carries the *right* code, so a drifted address that
   lands on any other line of code passes silently. The only drift they can
   read without understanding the claim is a target that is blank, past the
   file's last line, or nothing but the end of a block (`end if`,
   `continue`) — measured on one such patch, they saw 2 of its 26 shifted
   addresses. Re-resolve each one from what the citing comment **claims** —
   read the sentence, find the Fortran that supports it, cite that — rather
   than by adding the offset or by quoting whatever now sits at the old
   address; on an already-drifted pin both of those launder the drift into a
   form nothing can detect.
   `command grep -rn 'file\.f90:[0-9]' uacpy --include='*.py'` enumerates
   them; mind the bare `:NNN` continuations beside a full citation, which the
   gate counts as skipped rather than checked.

Touching the vendored sources is a re-validation event, **not** a
refactor.

### 9.2 install.sh

Worth knowing:

- `-y` / `--yes` — non-interactive. Without it every choice no flag gives is
  prompted for, and a prompt that reads end-of-file (a closed stdin,
  `/dev/null`, a Dockerfile `RUN`) stops the run with exit 1 rather than
  taking its default.
- `--bellhop fortran|cxx|cuda` — Fortran always built; `cxx` adds the
  C++ port; `cuda` adds the CUDA build (hard-errors if `nvcc` is
  absent).
- `--oases yes|no` — downloads from acoustics.mit.edu when `yes`.
- A flag that names something to build — `--bellhop` with any value, or
  `--oases yes` — also answers "Build propagation models?" with yes, so
  `--bellhop … --oases … --data …` together leave no prompt and need neither
  `-y` nor a stdin. `--oases no` and `--data` alone leave that question open.
  `--no-models` beside a build flag wins: the run is data-only.
- `--data LIST` — fills `./data_cache` for the offline `*_local.py` fetchers
  (§7.1); `LIST` is a comma list of dataset ids (`gebco`, `woa23`, `sediment`,
  `emodnet`, `coastline`, `globsed`, `crust1`, `diesing`, `seaice`, `glodap`,
  `wind`, `graw`) or `all`. Several fetchers' remediation messages name this
  flag, so it is the one to know when a cached-grid test skips. The grids the
  script fetches with curl itself (`gebco`, `woa23`, `globsed`, `graw`) enter
  the cache only if their first bytes are NetCDF's (`CDF` and a version byte,
  or the HDF5 signature of NetCDF-4): a server's error page served with a 200
  is refused, and one an earlier run cached is removed and fetched again.
  A cached file that cannot be read at all (no permission, as in a cache
  shared between users) is neither removed nor fetched over: its dataset is
  reported `unverified` and the row is `partial`. Redirects are followed to
  https only.
- `--no-models` (`--data-only`) — skip every native build; pure-Python
  install, no compilers needed.
- `--force` — full clean rebuild of every selected component.
- A component built by `make` is also rebuilt from clean, without `--force`, when its
  compiler or flags are not the ones its tree was built with: `make` tracks
  sources, not flags, and would otherwise report nothing to do over objects
  built with the old ones. What each tree (Acoustics Toolbox, mpiramS,
  ramsurf, ramgeo, multimodal_pe, star) was built with is recorded in
  `uacpy/bin/<component>/.build-flags/_tree` — under `uacpy/bin`, which is
  gitignored and which no `make clean` reaches — and a tree with no record
  is cleaned first. That clean removes build products only: the Toolbox's
  own `make clean`, which also deletes `*.png`, `*.eps`, `*.grn`, `*.shd`
  and `*.prt` files and its test outputs, runs under `--force` alone. The
  same directory holds one note per installed
  executable, which is where the `[flags]` section of `BUILD_INFO.txt` reads
  what the installed binaries were built with (`unknown — built before flag
  stamps` when there is none). OASES (fixed flags) and bellhopcuda (CMake
  tracks its own) keep no such record.
- The summary describes this run, and the bin directories outlive it. One rule
  gives every row its status: `installed` when its build returned 0 and this
  run installed every binary of the component; `partial` when it did not and
  at least one binary is installed, by this run or an earlier one; `failed`
  when none is. After a build that failed, the programs it did produce are
  installed (the ones written since the build started), and the run goes on
  to the data downloads, the summary and the build record; the exit status
  is non-zero. No binary of an
  earlier build is deleted — not after a failed build, not for a component
  left unselected — so each row names the ones still in place (`kept from an
  earlier build: …`) and, unless it is skipped, the ones `missing`. The
  Bellhop row ends with the backend a run with no `backend=` gets (the first
  installed of CUDA, C++, Fortran): `--bellhop fortran` over an earlier
  `--bellhop cuda` install leaves bellhopcuda the default, and says so.
- `UACPY_FORTRAN_ARCH_FLAGS` (environment variable) — the architecture flags
  for every Fortran build except OASES. Unset, they are `-march=native
  -mtune=native` (`-mcpu=native` on aarch64), so the OALIB, mpiramS, ramsurf
  and ramgeo binaries run only on CPUs with the build host's instruction set;
  a tree shared across machines, copied into a container image, or built on a
  newer CPU than it runs on stops with an illegal-instruction signal inside the
  binary. `UACPY_FORTRAN_ARCH_FLAGS="-march=x86-64-v3" ./install.sh --force`
  builds for a CPU family instead. This run's value is the `arch` line of
  `uacpy/bin/BUILD_INFO.txt`; the component lines below it carry the flags
  the installed binaries were built with.
- Floating-point flags (the `[flags]` lines of `BUILD_INFO.txt`). The
  Acoustics Toolbox is built `-O1 -ffast-math -fno-finite-math-only`:
  `-ffast-math` is upstream's choice, and `-fno-finite-math-only`, which has
  to follow it, stops the compiler assuming that no value is NaN or Inf — an
  assumption under which the `ISNAN` checks of `Bellhop/bdry3DMod.f90` are
  compiled away. mpiramS, rams0.5 / ramsurf1.5 and ramgeo are built `-O2`
  without `-ffast-math` and with `-ffp-contract=off`: no multiply and add are
  fused into one FMA instruction, whose single rounding would make a PE field
  depend on whether the build host's CPU has it. Both flags come after the
  architecture flags, so `UACPY_FORTRAN_ARCH_FLAGS` does not undo them. A
  `make` run by hand in a vendored directory uses that Makefile's own
  defaults, which carry neither.

---

## 10. Coding conventions

- Public API uses metres / Hz / m/s / g/cm³ / dB/wavelength. A name carries a
  unit suffix only when its unit is not SI (`_km`, `_deg`, `_kn`, `_dbar`,
  `_dB`); an SI unit (m, s, Hz, m/s, rad) goes unsaid, and density (g/cm³),
  attenuation (dB/λ), latitude/longitude, temperature and salinity keep plain
  names ([conventions](guide/conventions.md) §1). `TestNoPublicNameCarriesAnSIUnitSuffix`
  (`tests/test_architecture.py`) refuses `_m`, `_s`, `_rad` and the other SI
  suffixes on a public name or constant (`EARTH_RADIUS`, `DEFAULT_RUN_TIMEOUT`).
- Model configuration is constructor knobs (reassignable, re-checked at the
  next run) — no `set_params()`.
- Use the typed exception hierarchy (`core/exceptions.py`), not bare
  `ValueError`.
- Promote any new "magic number" to a named constant in the module of its
  owner (`core/constants.py` only for the physics reference every layer
  reads).
- Comments state what the code does, in the form "<what it does>
  (<constraint or reason>)", and add the *why* when it is non-obvious (a
  hidden invariant, a workaround for a specific bug, behavior that would
  surprise a reader). When code moves into a shared helper, keep a comment
  at the call site saying what happens there. Do **not** comment on code
  evolution ("this replaces the old…", "after the fix…"). Do **not**
  pin to current line numbers in nearby files; cite source-of-truth
  files (`AttenMod.f90:78`) instead.
  - A uacpy file moves every time anyone edits above the citation, so
    name the symbol (`write_ssp_section`, `Bellhop.run`) rather than
    the line.
  - A line under `uacpy/third_party/` is a stable address only while
    the patch set above it is unchanged. That tree is **not** pristine:
    `third_party/MODIFICATIONS.md` documents patches uacpy applies
    (a 12-line `BLOCK` inserted in `KrakenField/field.f90`, the
    `misc/interpolation.f90` rewrite, RAM kind promotions and enlarged
    array dimensions). Adding or dropping a patch shifts every citation
    below its insertion point in that file, so re-check them alongside
    the patch — a re-vendor is not the only event that invalidates a
    line number.
  - Source that is *not* vendored here cannot be checked by anything in
    the repo, so mark it: prefix the address with `external:`
    (`external:rx.c:413` for the CMRE janus-c reference `comms/janus.py`
    transcribes). `test_vendored_citations_resolve_and_single_line_targets_carry_code`
    fails on an unmarked address that resolves to no vendored file, on a
    marked one that *does* resolve, and on a single-line target that is
    blank; it reads every element of a comma-continued address
    (`RefCoef.f90:139-140,146-147`) separately, and reports how many
    citations it skipped as external or as ambiguous (a bare basename
    shipping twice, e.g. `sspMod.f90`) so the gate's coverage stays
    visible.
  - `external:` marks source code only. A literature citation names the
    work — author, year, title, section or equation — and nothing about
    where the work was read.
- A leading underscore means **not public API** — it does not mean
  module-private. Underscore-prefixed names are imported across *package*
  boundaries in several directions, and each such import is a deliberate
  internal dependency rather than an accident. Renaming such a name is a
  cross-package change and needs its consumers updated in the same edit.
- A subpackage's `__all__` lists functions, classes and constants, never its
  submodules; a submodule stays reachable as an attribute
  (`uacpy.io.oalib_reader`). `tests/test_architecture.py` gates the
  subpackages it names.
- No backwards-compatibility shims. Change code directly; uacpy is
  pre-1.0 and explicitly LLM-bootstrapped per the README roadmap. A renamed
  or removed name is a hard break: no alias, no deprecation warning. Files
  are no exception: uacpy reads only files written by the current version.
  No reader maps an earlier spelling of a settings field or knob, a result
  field or a metadata key, and none drops a field the class does not take;
  a file of an earlier format is refused or fails to load, and the remedy is
  to re-run the computation. A saved signal result that lacks a field is
  refused naming it (`TestASavedResultNamesWhatItLacks`). Fixtures under
  `tests/data` hold the current format and are rewritten by their writer
  when it changes (`python -m uacpy.tests._save_run_settings`, §3 step 5).
- One PR = one logical change. Mention which physics regime / file
  format the change targets in the title.

---

## 11. Cutting a release

uacpy is distributed from GitHub only: the `Private :: Do Not Upload`
classifier in `pyproject.toml` keeps it off PyPI, because no wheel can carry
the model binaries `install.sh` compiles. A release is a tagged commit that a
fresh clone can install, and these steps get it there:

1. **Version.** Set `__version__` in `uacpy/_version.py`; `pyproject.toml`
   reads it from there.
2. **bellhopcuda pin.** The submodule gitlink and `BELLHOPCUDA_COMMIT_SHA` in
   `install.sh` name the same commit
   (`test_the_submodule_gitlink_records_the_sha_install_sh_pins`). Move the
   gitlink with `git -C uacpy/third_party/bellhopcuda checkout <sha>` and
   `git add uacpy/third_party/bellhopcuda`.
3. **Stage every file the code needs.** `git commit -a` records edits and
   deletions but not new files. Before committing, `git status --short` lists
   each untracked (`??`) module, example and test: add every one that tracked
   code imports, and `git rm` the deleted ones. Working notes and scratch
   directories stay out of the commit.
4. **Gate the committed tree.** Run the full suite on the commit, not on the
   working tree it came from, then check that a fresh clone imports:
   `git clone --recurse-submodules <repo> <dir> && cd <dir> &&
   python -m venv v && v/bin/pip install -e . && v/bin/python -c "import uacpy"`.
5. **Artifacts.** Build an sdist or wheel only from a fresh clone, or after
   `rm -rf build/`: setuptools copies sources into `build/lib` and never
   deletes what is already there, so a wheel built next to an old `build/`
   ships every module removed since that tree was made.
6. **Tag.** `git tag v<version>` on the gated commit, and push the tag.

---

## 12. Layering

A module's layer is its subpackage (`core.results` and `core.acoustics`
counted apart from `core`). A layer imports only its own rank or below:

```
1  core, core.acoustics, _log, _version
2  acoustic_signal
3  comms, noise
4  core.results
5  sonar, analytic
6  io, data
7  models
8  parallel, exposure
9  visualization
10 the top-level modules: uacpy/__init__.py, __main__, acoustics, materials,
   metrics, plot, units
```

`tests/test_architecture.py::test_layering` enforces it (`_LAYER_ORDER`) with
three more rules: no module-level import cycle; `core` imports nothing from
`models`, `io`, `visualization` or `data` at module level; and every import
that points up the order is in an allow-list (`_UPWARD_IMPORTS`). The
allow-list only shrinks: a new entry fails the test, and so does an entry
whose import has gone.

When the gate fails, move the code down to the layer that needs it, or pass
the value in as an argument. Two upward seams are sanctioned, both imported
inside the function and both listed in `_UPWARD_IMPORTS`: `.plot()`, where
`core` reaches `visualization` through `plotter()` in `core/_plotting.py`
(§7), and `acoustic_signal/beamforming.py`, where
`BeamformedField.to_time_trace` hands a broadband beam to `Field`'s one
synthesis route rather than implementing a second one and `beamform_field`
reads a pressure `Field` it is handed.

---

## 13. Recipes

Adding an engine is §3. Each recipe below names the test that fails when a
step is skipped.

### 13.1 A new knob

1. Add a keyword-only constructor parameter, store it as `self.<name>`, and
   validate it in the engine's `_check_knobs` with the helpers in
   `models/_knobs.py` (`test_copy_carries_every_constructor_knob`,
   `test_every_constructor_knob_is_keyword_only`).
2. Document it, with its default, in the engine's one Parameters section:
   the class docstring or the `__init__` docstring, whichever the engine
   uses (`test_every_model_constructor_parameter_is_documented` reads both).
   That entry is the knob's only documentation, and
   `test_every_documented_default_equals_the_signature_default` holds its
   `Default is` line to the signature.
3. If the run derives it when it is `None`, resolve it in
   `_resolve_engine_settings` and add a field of the **same name** to the
   engine's Settings record: the record then states the derived value, and
   `from_run_settings` pins it. If it is derived per launch, declare it in
   `_per_launch_knob_values`; if the run takes it from the call or composes
   it from other knobs, list it in `_UNPINNED_FIELDS`. A knob that cannot
   change a result (scratch, logging) is a host option (`_HOST_OPTIONS`; every
   host option but `collapse` stays out of the record, `_unrecorded_knobs`), and
   a binary path goes in the engine's `_BINARY_PATH_KNOBS`
   (`test_the_record_states_every_knob_as_given`).

   A new Settings field changes the form of the record a result carries:
   `test_the_run_settings_record_keeps_its_saved_form` reports it against
   the saved records in `tests/data/run_settings_by_engine.json`, and
   `python -m uacpy.tests._save_run_settings <key>` rewrites the record once
   the change is meant. uacpy reads only records this version writes, so no
   default is needed for a record saved before the field existed.
4. Spell it by the house rules: `<quantity>_max` / `_min`, `dB` never `db`,
   a unit suffix only for a non-SI unit (§10's list: `_km`, `_deg`, …)
   (`tests/test_harmonisation_gates.py`, `tests/test_architecture.py`), and
   a default equal to a package constant written as that constant. The deck
   writer that carries it takes a parameter of the same name and no default
   of its own.

### 13.2 A new run mode for an existing engine

Add the mode to `spec.modes` and an `OutputSpec` to `outputs`, handle it in
the stage hooks, rewrite the engine's saved record
(`python -m uacpy.tests._save_engine_specs <key>`, §3, step 5) and run
`python docs/generate_tables.py`, which rewrites the run-mode cells of the
capability table and the matrices (§8). Then check the per-mode facts the
base reads: whether the mode stacks source depths in one launch
(`traits.native_multi_depth_modes`), whether TIME_SERIES reads the frequency
argument, and whether the mode returns a field (`_FIELD_MODES` in
`models/base.py`, which decides whether a multi-depth source is looped or
refused). The `compute_*` method for that mode suggests the engine from the
registry with no further edit; `compute_field` asks for `COHERENT_TL`, so an
engine that adds only `INCOHERENT_TL` is not offered there. Making the new
mode the engine's default (the first entry of `spec.modes`) changes the
record a default run saves: rewrite the engine's saved record (§3, step 5),
and take the change of default as its own decision.

### 13.3 A new result class

1. Subclass `Result` in `core/results/<name>.py`, implement the export hooks
   (§5.1) plus `to_dict` / `from_dict`, and carry no carriers.
   `ReflectionCoefficient` (`core/results/reflection.py`) is the smallest
   template. The identity block every result shares goes through the base's
   `_identity_dict` / `_identity_from_dict` in `to_dict` / `from_dict`, and
   `_identity_from_attrs` in `_from_export`.
2. Export it from `core/results/__init__.py`, and add it to the
   `uacpy.core.results` block of `_EXPORTS` in `core/__init__.py` and to that
   file's `TYPE_CHECKING` block (`__all__` derives from `_EXPORTS`). `uacpy`
   picks it up from `uacpy.core.__all__`, and its own `TYPE_CHECKING` block
   restates it (`tests/test_lazy_imports.py`).
3. Name its plotter on the class: `_plotter = '_plot_<name>'`, and
   `_draws_env = True` only when the plotter takes `env=` and draws the
   environment under the result; `.plot(env=...)` on any other type is
   refused (`TestEveryDrawableTypeNamesItsPlotter`). The plotter is a
   function in the `visualization/plots/` module of its subject,
   `_plot_<name>(result, ax=None, *, figsize=..., title=None)` returning
   `(fig, ax)`, imported into `plots/__init__.py`. A type whose view depends
   on what it holds picks it in `_plotter_name()`, as `Field` does by kind
   and `VectorField` by its axes and quantity, whose `_draws_env` is then a
   property of the view picked.
4. Add a maker to `MAKERS` in `tests/test_export_protocol.py`. Nothing fails
   if this step is skipped: the round-trip test covers only the classes that
   table names.
5. An engine that returns it names it in `OutputSpec(result_type=...)`.

### 13.4 A new reader

1. Put the public reader in `io/<format>_reader.py`; a raw parser the engines
   share goes in `io/_parsers.py`.
2. Return an `ExportRecord` subclass (`@dataclass(frozen=True, eq=False)`)
   listing every array field in `_ARRAY_FIELDS` and any tabular ones in
   `_TABLE_FIELDS`. `TestEveryRecordFreezesEveryArrayField` finds every
   record subclass by itself.
3. A path that names no file is a `MissingFileError` (a `ConfigurationError`
   and a `FileNotFoundError`), whoever should have written it. Decorate the
   reader with `@typed_format_error` and start it with
   `require_model_output(path, name)` (an engine's output: the remediation
   says the run may have failed) or `require_user_input(path, name)` (a file
   the user writes), all three in `io/_fortran_records.py`; where the reason
   a run writes no such file is known, raise the `MissingFileError` with a
   remediation that names it instead (the OASES readers name the option
   letter, `parse_oasp_trf` the run's stdout). Add the reader to
   `_model_output_readers()` or `_user_input_readers()` in
   `tests/test_exceptions.py`;
   `test_every_public_reader_states_what_an_absent_file_is` fails until every
   public `read_*` is in one of them. A readable but irregular file is an
   `IOWarning`.
   The record also implements the export hooks (`_payload`, `_coords`, §5.1);
   nothing checks that a record exports.
4. Export it from `io/__init__.py`; `docs/api_map.py` places each new public
   name (the reader *and* its record class) on a `docs/reference/io/` page by
   its defining module (a new module needs a rule there), and
   `test_every_public_name_is_on_exactly_one_reference_page` holds every
   exported name to exactly one page.
5. Cite the format's vendored source as `file.f90:NNN` (checked); never a line
   of a uacpy file (§10).

### 13.5 A new warning or exception class

1. Subclass `UACPYWarning` (or `UACPYError`) in `core/exceptions.py`, with a
   docstring stating the cause, and add it to `__all__`.
2. Add it to the `uacpy.core.exceptions` block of `_EXPORTS` in
   `core/__init__.py` and to that file's `TYPE_CHECKING` block (`__all__`
   derives from `_EXPORTS`), and restate it in `uacpy/__init__.py`'s
   `TYPE_CHECKING` block.
3. For a warning, add it to `CAUSES` in
   `tests/test_exceptions.py::TestWarningClasses`, which fails until it lists
   every warning class `core/exceptions.py` defines. The cause sweep
   (`test_every_warning_names_its_cause`) reads the classes from
   `core/exceptions.py` itself. For an exception, add an instance to the
   pickling list in `tests/test_exceptions.py`, so `run_parallel` returns it
   intact; a class that names one situation sets a class-level `code` (§6.5),
   and one with its own `__init__` forwards `code=` / `parameter=` to
   `super().__init__` when its raise sites need them.
4. Add its row to the tables in §6.5; for a warning,
   `test_dev_md_tabulates_every_warning_class` fails until the row is there.
