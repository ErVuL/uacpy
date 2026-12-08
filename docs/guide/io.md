# File I/O — the layer between metres and the native formats

> `uacpy.io` · 77 public names · every reader and writer the models run on

Underneath the Python API, uacpy drives seven native solvers by writing text
and binary files, launching a subprocess, and parsing what comes back. Each of
those solvers has its own file formats, its own record layout, and its own
opinion about units. `uacpy.io` is the only part of the package that knows any
of that.

Two things follow, and they are the spine of this page:

1. **`io` is the only place unit conversion happens.** uacpy is SI-metres
   everywhere else. Kilometres exist inside these file formats and on plot
   axes — no `uacpy.io` function takes or returns a position in km (the
   `uacpy.data` fetchers state a distance in km, by its `_km` name).
2. **`io` is public.** The same functions the models call are importable, so
   you can read a `.shd` another tool produced, or the outputs a pinned
   `work_dir` left behind, without reverse-engineering a record layout.

```python
import uacpy
uacpy.io.read_shd_file('run/model.shd')
```

---

## 1. The one rule: metres in Python, kilometres on disk

Every public reader returns metres. Every public writer accepts metres. The
conversion happens inside, by the public `uacpy.units` helpers
(source: [`uacpy/core/units.py`](../../uacpy/core/units.py)),
which exists so that "did I convert?" is a grep and not an audit.

Write a bathymetry and read it back:

```python
import numpy as np
import uacpy

bathymetry = np.column_stack([[0.0, 5000.0, 10000.0],    # range, metres
                              [100.0, 150.0, 200.0]])    # depth, metres
uacpy.io.write_bty_file('t.bty', bathymetry)
```

The file on disk is in kilometres, because that is what Bellhop's `.bty` reader
expects:

```
'L'
3
0.000000 100.000000
5.000000 150.000000
10.000000 200.000000
```

And reading it gives metres back:

```python
table = uacpy.io.read_bathymetry('t.bty')
table.ranges          # array([    0.,  5000., 10000.])  ← metres
table.depths          # array([  100.,   150.,   200.])
table.interpolation   # 'L'
table.to_bathymetry() # the Bathymetry carrier
```

(`read_bathymetry` returns the file as it is, a `BoundaryTable`: Bellhop reads
negative ranges, a zero depth and the curvilinear `'C'` interpolation, so the
table holds them. `to_bathymetry()` / `to_altimetry()` build the carrier and
refuse — naming the file — what it cannot hold: `'C'` interpolation, a
long-format file's geoacoustics, a range or depth outside its domain. The
writers take `(N, 2)` rows of `(range, depth)`, so
`np.column_stack([table.ranges, table.depths])` is what goes back into
`write_bty_file`; a `(2, N)` array passed to a writer is refused before the
file is opened.)

### What converts, and what does not

| Quantity | Python API | On disk | Helper |
|---|---|---|---|
| Range | metres | **km** for AT `.env` / `.bty` / `.ati` / `.ssp` / `.flp`, OASES `.dat` range specs, and the range axis of mpiramS' SSP and sediment files | `m_to_km` / `km_to_m` |
| Range | metres | **metres** for `ram.in` / `rams.in` / `ramgeo.in`, mpiramS' bathymetry and output-range files, and inside `.shd` (AT converts before writing the header) | — |
| Depth, thickness | metres | **metres** everywhere — the decks above convert their *range* axes only, so `.env` SSP depths and layer thicknesses, `.bty` / `.ati` depth columns and source/receiver depths all stay in metres | — |
| Frequency | Hz | Hz | — |
| Reflection **phase** | radians | degrees | `deg_to_rad` / `rad_to_deg` (in `uacpy.units`) |
| Grazing **angle** | degrees | degrees | — |

The two that catch people: the RAM family keeps even its *range* axes in
metres on disk almost everywhere (unlike the AT decks' km ranges — the
exceptions are the range axes of mpiramS' SSP and sediment decks), and
reflection-coefficient tables are
degrees for the *angle* axis on both sides but radians-in-Python /
degrees-on-disk for the *phase* column: `read_reflection_coefficient` returns
a [`ReflectionCoefficient`](results.md) result whose `phase` is in radians.
(A reflection table comes from a BOUNCE run or from
`write_reflection_coefficient`, which writes one from your own angles and
coefficients; uacpy reads, writes, stages and dedupes them. OASR's `.trc` is a
different file — see §5.)

`units.py` itself is not exported on `uacpy.io.__all__` — it is plumbing the
readers and writers share, not something a caller needs.

---

## 2. Three binary idioms

Almost every format in the package is one of three shapes. Knowing which one
you are looking at is most of the work of reading it.

### (a) Fortran sequential unformatted records

The layout a Fortran `WRITE` to an unformatted sequential unit produces:

```
[int32 N][N bytes of payload][int32 N]
```

The length marker appears twice, which is what makes the format
self-validating: if head and tail disagree you have either a truncated file or
the wrong byte order. `read_fortran_record` reads one, checks both markers,
and raises `FileFormatError` on a mismatch.

**Byte order is detected, not assumed.** `detect_endian` reads the first four
bytes and picks the interpretation that yields a plausible record length — a
sane positive integer under `2**28`. Usually only one byte order qualifies;
when both do it takes the smaller marker, and when neither does the file is
corrupt and it says so. Decoding a big-endian file emits a one-shot
`IOWarning`: it works, but the tests check big-endian detection and the
header words on synthetic bytes only, never a whole big-endian payload.

Used by: OASES `.trf` / `.rpo`, Bellhop's binary `.arr` (RunType `'a'`), the
RAM family's `tl.grid` and `pcomplex.bin`,
and mpiramS' `psif.dat` (which goes through `scipy.io.FortranFile` — it is
written by a binary uacpy just launched on this host, so its byte order is the
host's by construction).

### (b) Direct-access records, read with seeks and `np.fromfile`

The Acoustics-Toolbox `.shd`, `.mod` and `.grn` files are Fortran
*direct-access* files: a fixed record length `recl` (in 4-byte words) sits in
the first four bytes, and every subsequent record starts at `k * 4 * recl`.
There are no per-record length markers, so reading is a sequence of `seek` +
`np.fromfile(count=…)` calls at computed offsets.

This is why `read_shd_bin` can pull a single frequency slice out of a broadband
file without walking the whole thing: the record index is arithmetic.

### (c) `struct`-packed mixed headers

Where a record holds a heterogeneous tuple — `(int, int)`, `(float, float,
int)` — `np.fromfile` is the wrong tool and `struct.unpack` with an explicit
endian prefix is used instead. The OASES `.xsm` and `.rpo` headers are the main
consumers: `n_rcv, n_freq = struct.unpack(endian + 'ii', f.read(8))` and
friends.

### Header counts are bounded before they allocate

Every binary reader that sizes a NumPy array off an integer header field checks
it against the file size first. A corrupt or hostile file claiming
`n_rcv = 0x7fffffff` would otherwise drive a multi-terabyte `np.zeros` before a
single data record is validated. The check is arithmetic — no data item can
occupy fewer than its own itemsize on disk, so no count can exceed
`file_size // item_bytes` — and a violation raises `FileFormatError`.

### And the ASCII decks

The Acoustics-Toolbox `.env`, `.flp`, `.bty` and `.ati` decks are text, but
they are *Fortran* text: list-directed `READ` statements (a trailing `! …`
comment is not Fortran syntax — the runtime ignores the rest of a record only
once its values are read — and uacpy's readers drop it as a leniency),
quoted character literals that may also arrive unquoted, and vector records
that keep consuming lines until `N` values have been read — or until a `/`
terminates them early, which triggers a *generated* vector (two values before
the slash means equally spaced, one means replicated).
`strip_fortran_comment`, `strip_fortran_quotes` and `read_vector` implement
those rules so no reader has to re-derive them. The OASES `.dat` and RAM
`ram.in` decks are plain fixed-layout text that uacpy only writes (uacpy's
build of the Collins codes accepts one extra `(z, attw)` block per section for
`env.absorption`, announced by a fifth number on row 5 — see
`third_party/MODIFICATIONS.md`).

Every helper named in this section — `read_fortran_record`,
`detect_endian`, `read_vector` and the string
strippers — lives in
`uacpy/io/_fortran_records.py` and is
deliberately **private**: mechanism, not interface.

---

## 3. Acoustics Toolbox formats

Bellhop, Kraken, Scooter, SPARC and Bounce share one input format and a family
of outputs. See [Bellhop](../models/bellhop.md), [Kraken](../models/kraken.md),
[Scooter](../models/scooter.md), [SPARC](../models/sparc.md) and
[Bounce](../models/bounce.md) for what each does with them.

| File | Direction | Idiom | Carries |
|---|---|---|---|
| `.env` | in | ASCII | The whole problem: title, frequency, media, SSP, boundaries, source/receiver geometry |
| `.flp` | in | ASCII | Field parameters for `field.exe` — how to sum Kraken's modes into a field |
| `.shd` | out | direct-access binary | Complex pressure, `(Ntheta, Nsz, Nrz, Nrr)` |
| `.arr` | out | ASCII or binary | Bellhop arrivals: amplitude, delay and bounce counts per path — RunType `'A'` writes ASCII, `'a'` Fortran sequential records (`Bellhop/ArrMod.f90:136-178`); `read_arr_file` reads both, the binary one in either byte order |
| `.ray` | out | ASCII | Bellhop ray paths |
| `.mod` | out | direct-access binary | Kraken mode shapes and wavenumbers (the only mode format any AT program writes) |
| `.grn` | out | direct-access binary | Scooter / SPARC wavenumber-domain Green's function |
| `.rts` | out | ASCII | SPARC time series (`read_rts_file` → `RtsFile`) |
| `.prt` | out | ASCII | The binary's diagnostic log — where AT puts fatal errors instead of stderr |

### `.env` — written in pieces

There is no single `write_env_file`. Each model has its own entry point —
`write_bellhop_env_file`, `write_kraken_env_file`, `write_scooter_env_file`,
`write_sparc_env_file`, `write_bounce_input_file` — because the run-type and
option characters diverge; each takes its options by keyword, after the file
and the carriers. They compose the same section writers, for
contributors in `uacpy.io.oalib_writer`: `write_header`, `write_ssp_section`, `write_layer_sections`,
`write_bottom_section`, `write_source_depths`, `write_receiver_depths`,
`write_receiver_ranges`, `write_phase_speed_and_rmax`.

Every model entry point but BOUNCE's, which reads no receivers, takes
`(filepath, env, source, receiver)`, and each writes
what the `Environment` says: the SSP letter from `interp_ssp=` (the name the
models take, resolved by `resolve_ssp_topopt`), the boundary letters from
`env.surface` and the seabed half-space, and — for Bellhop's RunType — the
source type and beam pattern from the `Source` (a beam pattern is staged as
`<base>.sbp` beside the deck; a `source_type=` / `source_beam_pattern=` that
contradicts the Source is refused naming both). The KRAKEN, SCOOTER, SPARC and
BOUNCE decks hold one sound-speed profile: their writers take `interp_ssp=None`
as `'linear'`, refuse `'quad'` (Bellhop's `.ssp` file, which
`ReadEnvironmentMod` cannot read), and refuse a range-dependent `env.ssp`
(collapse it first, or run the model, which collapses or segments it). A
deck's frequency record holds one value: the Bellhop, BOUNCE and multi-profile
KRAKEN writers refuse a `Source` carrying several frequencies, the KRAKEN
and SCOOTER writers write its first with a `FallbackWarning` unless
`frequencies=` gives the band (TopOpt(6) `'B'`; a one-entry `frequencies=` is
written as the frequency record instead, in place of the Source's), and the SPARC writer writes
its first with a `FallbackWarning` (SPARC's band is the pulse's,
`freq_min`/`freq_max`); the models run a band themselves. Their solver options default:
`n_mesh=None` writes 0, which lets the engine size each medium
(`misc/ReadEnvironmentMod.f90:103-109`), Bellhop's `run_type=None` writes
`'C'`, coherent TL (uacpy guidance: `ReadEnvironmentBell.f90:361-377` lists
the letters and names no default), and `rmax` of `None` is the
farthest receiver range (the models pass their own padded RMax); BOUNCE's
`rmax` is required, since it has no receiver to take it from and it sets
the angle count (`NkTab`, `Kraken/bounce.f90:49`). The
phase-speed window `c_low`/`c_high` (m/s) is required: deriving it is the
engines' decision, so a deck written by hand states its own. SPARC's pulse
band and time window have no answer in the `Environment` and are required
too.

```python
uacpy.io.write_kraken_env_file('run/k.env', env, source, receiver,
                               c_low=1400.0, c_high=1800.0)
```

Two `resolve_*` helpers, also in `uacpy.io.oalib_writer`, decide the option
characters before anything is written, so a wrapper can log the resolved
values:

- `resolve_ssp_interp(env, model_interp)` — the user-facing `interp_ssp` after
  auto-resolution (`'quad'` for a range-dependent SSP, `'linear'` otherwise).
- `resolve_ssp_topopt(env, model_interp)` — the AT `TopOpt(1)` character it maps
  to. A pinned scheme is written as given, on an isovelocity profile too (the
  readers take every letter on a two-point medium, `misc/sspMod.f90:61-89`,
  and the scheme also connects the rows' attenuation and density); see
  [environment](environment.md).

`writable_layers(bottom)` keeps every sediment layer: each one has positive
thickness by construction and is written at that thickness — the deck's depth
column is fine enough that none collapses to a zero-thickness AT medium.

`write_multi_profile_env` handles Kraken's range-dependent mode, where
`kraken.exe` reads profile blocks sequentially from one `.env` and writes all
of their modes into one `.mod`. Every block is padded to the same `NMedia`,
because the `.mod` record length is fixed from the first profile and depends
on the medium count; the mesh (`n_mesh`, unset or 0 = KRAKEN sizes each
medium itself) may differ per profile, since the record length carries no mesh term.

### `.env` — read back

`read_env(filepath)` is the inverse, and reads a deck any other tool wrote
the way the Acoustics-Toolbox programs do. Each SSP / half-space row is read
from one line, as the Acoustics Toolbox's shipped decks write them; a row
continued on the next line is not supported. It returns
`(env, source, receiver, options)`, with `options` keyed by the writers' own
keyword names (`c_low`, `c_high`, `rmax`, `n_mesh` (one per medium),
`interp_ssp`, or Bellhop's `run_type`, `beam_type`, `n_beams`,
`launch_angles_deg`, `ray_step`, `z_box`, `r_box`, and `interp_bathymetry` /
`interp_altimetry` — `'linear'` or `'curvilinear'`, the TYPE letter of the
`.bty` / `.ati` the deck reads — …) beside `model` (`'kraken'`,
`'sparc'` or `'bellhop'`) and `title`, which describe the deck; without those
two they write it back unchanged. A SPARC deck is read to its end: its
receiver ranges, and `output_mode`, `pulse_type`, `freq_min`, `freq_max`,
`n_time_samples`, `time_max`, `march_start`, `courant_factor`,
`consistent_mass`, `implicitness` and `convection_velocity` (the deck's
`alpha beta V`) for `write_sparc_env_file`; a Scooter deck's TopOpt(7) `'0'` comes back as
`topopt_extra`. The
sibling files the deck names come with it — a Bellhop
`.bty`/`.ati` (a long-format `.bty` under an `'A'` bottom is a
range-dependent seabed), a `'Q'` deck's `.ssp` — and a reflection table is
referenced by path. A KRAKEN deck beside `field.exe`'s `.flp` takes the
receivers from it (the `.env` depths are the mode-tabulation grid, returned
as `options['mode_depths']`, which also describes the deck: leave it out of
the writer keywords and pass it as the receiver depths to write the `.env`
back); beside Scooter's `fields.exe` `.flp` it takes the ranges. A row a `/` ends early keeps the previous row's values, as AT
reads it; attenuation in dB/(m·kHz), Q or loss parameter becomes the
dB/wavelength it equals row by row; uacpy's own Bellhop guard rows and
columns are dropped, so its decks read back as the `Environment` they were
written from. A construct the carriers cannot hold exactly — Np/m or dB/m
attenuation, the analytic or 3-D SSP, a BELLHOP3D deck, a gradient
sediment, a BOUNCE deck, a multi-profile (range-dependent) KRAKEN deck, a
SPARC tail `write_sparc_env_file` cannot state (output times not from 0
evenly spaced), a Bellhop launch-angle list
that is not one evenly spaced fan — raises `UnsupportedFeatureError` rather
than being approximated. Of the 409 decks the Acoustics Toolbox ships in
its `tests/`, 247 read (the test suite re-reads them all and pins that
count).
Re-running a uacpy Kraken deck from what `read_env`
returns, its solver settings passed as read (a deck's `c_low` of 0 is
Kraken's own lower bound, not an unset one), reproduces its TL exactly.

```python
env, source, receiver, options = uacpy.io.read_env('run/kfield.env')
uacpy.Kraken(c_low=options['c_low'], c_high=options['c_high'],
             n_mesh=options['n_mesh'],
             rmax=options['rmax']).run(env, source, receiver)
```

The re-run pins the deck's `c_high`, so a window above the seabed speed is
announced as a pinned choice is (the manual-citing notice), where the deck's
own run derived it in silence.

### `.shd` — pressure out

`read_shd_file` is the everyday entry point: it returns a
[`Field`](results.md) of complex pressure; a file carrying several source
depths gives one `Field` with a leading `'source_depth'` axis, as a
multi-depth run returns it. A multi-frequency file gives a broadband
`Field` with `'frequency'` as the last axis, in the file's frequency order.
Multi-bearing and multi-source-position files raise `UnsupportedFeatureError`
— use `read_shd_bin` for those.

The pressure is the **engine's own normalisation**. The models bridge each
binary onto the package convention after reading, in the model layer: Kraken
multiplies `field.exe`'s output by −1 (and by `e^{-iπ/4}·√k0` for a line
source, times `i` more for the coupled-mode evaluator, `EvaluateCMMod.f90:60-63`)
and divides by `ρ(z_s)` — `uacpy.models.kraken.shd_to_pressure(field, source,
env, coupled=…)` applies the same factors to a `.shd` you read; an
mpiramS `psif.dat` and a ramgeo / ramsurf `pcomplex.bin` become the run's
travelling-wave pressure through `uacpy.models.ram.envelope_to_pressure(read_psif(path))`
and `envelope_to_pressure(read_pcomplex_grid(path, …), backend='ramgeo',
frequency=f, c0=c0)` (rams0.5's dilatation file is refused: its λ rescaling
needs the deck's profile sections); Bellhop applies its
own sign and line-source factor; SPARC's `'R'` output has its `1/√π` divided
back in the SPARC model (`uacpy.models.sparc.rts_to_pressure`).
SPARC's snapshot `×(−2)` is applied by the `GreensFunction` a `.grn` is read
into (`snapshot_to_time_field`). So a re-read `.shd` can differ from the model's
own result in sign, phase and level — a Kraken one by the `ρ(z_s)` division
(20·log10(1.027) = 0.23 dB for a source in water of the default density,
1.027 g/cm³) and, for a line source, the `√k0` factor — and the re-read field
says so by carrying `backend='shd file'`, `phase_reference=None` and an empty
`model`; its printout reads "values in the engine's own normalisation".

```python
tl = uacpy.Bellhop(work_dir='./run').run(env, source, receiver)
shd = uacpy.io.read_shd_file(tl.metadata['shd_file'])
shd.data.shape      # (100, 250), complex64
```

Example 48 runs this end to end — a `.shd` and an `.arr` read back, then the
results written to NetCDF, xarray and pandas.

`read_shd_bin` returns the file as written, a `ShdFile` record: `title`,
`plot_type`, `frequencies`, the source and receiver coordinates (`bearings_deg`,
`source_x`, `source_y`, `source_depths`, `receiver_depths`,
`receiver_ranges`, in metres) and a single-frequency `pressure` cube, the
frequency it holds being `pressure_frequency`. The pressure is the file's
values as written, exact zeros included: a zero is usually the writer's own
answer (an empty beam sum in a ray shadow zone, an empty modal sum, a receiver on
a pressure-release boundary), which uacpy's dB views report as a loss of
`+inf` (no energy). Where a zero is not a field value — Bellhop's `r = 0` column,
which the engine never evaluates (`Bellhop/influence.f90:786-787`) — the model
wrapper returns NaN there; the reader cannot tell which engine wrote the file,
so it does not.

### `.grn` — the Green's function, and the transform onto ranges

Scooter and SPARC solve in the wavenumber domain, so the `.grn` file is not a
field yet. `read_grn_file` returns a
[`GreensFunction`](results.md) — `data` `G(slot, source depth, receiver
depth, k)`, `phase_speeds`, `receiver_depths`, `source_depths`, `frequencies`
and, for a SPARC snapshot, `times` — and its methods take it the rest of the
way:

| Method | Produces |
|---|---|
| `to_field` | one frequency → complex narrowband `Field` (`frequency=` names it in a multi-frequency file, which otherwise raises) |
| `to_transfer_function` | all frequencies → broadband `Field`, `H(z, r, f)` |
| `snapshot_to_field` | steady-state pressure at one frequency from a SPARC snapshot; `source_waveform=` (the pulse sampled at `times`) deconvolves it to absolute TL |
| `snapshot_to_time_field` | range-domain time evolution of a SPARC snapshot |
| `plot` | the magnitude of `G(k_r, z)` for one frequency slab (`plot_greens_function`) |

The file stores a phase-speed grid, not wavenumbers: `wavenumbers(f)` returns
the `k = 2πf/c` axis (rad/m) the solver sampled at `f` — per frequency for
Scooter, at the header's source frequency for SPARC — which is the axis to plot
or integrate `G` against. The methods call the array functions of
`uacpy.acoustics` (`hankel_transform`, `wavenumber_taper`,
`wavenumbers_from_phase_speeds`, `snapshot_frequency_component`), which take
any `G(k)`, not only a `.grn`'s.

The Hankel transform mirrors `fieldsco.m`, Porter's reference implementation.
SPARC is detected by the `'SPARC'` prefix in the file title, because the two
writers use the header differently: for SPARC the record-4 vector holds output
*times* — read into `times`, never `frequencies` — and the wavenumber grid is
frequency-independent.

### `.prt` — where the errors are

AT binaries write `*** FATAL ERROR ***` to `<base>.prt`, not to stderr.
`read_prt(filepath, tail_bytes=…)` returns the log text (a `MissingFileError` if absent), and
the model layer appends its tail to `ModelExecutionError` so the actual cause
surfaces instead of a "check the .prt file" pointer.

---

## 4. Boundary, reflection and beam-pattern files

These are the small auxiliary decks that hang off an `.env` by base-name
convention. Bellhop opens `<env>.bty`, `<env>.ati`, `<env>.brc`, `<env>.trc`,
`<env>.sbp` — the names are not in the `.env`, they are implied by it.

| File | What it is | Read | Write |
|---|---|---|---|
| `.bty` | Bathymetry vs range | `read_bathymetry` | `write_bty_file`, `write_bty_long_format` |
| `.ati` | Sea-surface altimetry vs range | `read_altimetry` | `write_ati_file` |
| `.ssp` | Range-dependent sound-speed matrix | `read_ssp_2d` | `write_ssp` |
| `.brc` / `.irc` | Bottom / internal reflection coefficient `R(θ)` | `read_reflection_coefficient` (`.brc` only — an `.irc` is a different fixed-format record and is refused) | `write_reflection_coefficient` (`.brc`; BOUNCE writes both; `stage_reflection_file` copies) |
| `.trc` | Top reflection coefficient `R(θ)` | `read_reflection_coefficient` | `write_reflection_coefficient` (`stage_reflection_file` copies) |
| `.sbp` | Source beam pattern, angle vs dB re peak | `read_source_beam_pattern` | `write_source_beam_pattern` |

**Short vs long `.bty`.** The interpolation (`interp_type=`) is the deck
letter `'L'` / `'C'` or the name the models take, `'linear'` /
`'curvilinear'`. `write_bty_file` writes range and depth only.
`write_bty_long_format` adds five geoacoustic columns per range node — `c_p`,
`c_s`, `ρ`, `α_p`, `α_s` — which is how a range-dependent bottom reaches
Bellhop without collapsing it. `read_bathymetry` returns whichever it finds:
a long-format table (the type field says `'L'` in position 2) carries
`sound_speed`, `shear_speed`, `density`, `attenuation` and
`shear_attenuation`.

**Staging** (the helpers are in `uacpy.io.refl_io`). Because the auxiliary
files are found by base name, a table produced somewhere else has to be copied
next to the `.env` that names it.
`stage_reflection_file(reflection_file, env_path, boundary='bottom')` does that
and returns the destination; a table already sitting at the destination — a
[Bounce](../models/bounce.md) run whose `.brc` is in the same pinned `work_dir`
— is left alone. A table it copies keeps every row, with its phase column
unwrapped (no coefficient changes; `misc/RefCoef.f90:119` assumes an unwrapped
phase): the Fortran binaries read a repeated angle without complaint. For a
Bellhop deck written for bellhopcxx or bellhopcuda
(`write_bellhop_env_file(..., backend='cxx'|'cuda')`, which the Bellhop model
passes), the copy also keeps only the first row of each repeated angle, which
those binaries refuse (`reflcoef.hpp:135-141`), and an `IOWarning` names the
rows dropped. The caller's file is never edited. `stage_source_beam_pattern(pattern, dest)` takes either a path
to copy or an `(N, 2)` array of `[angle_deg, level_dB]` to materialise.

**`dedupe_reflection_file`.** BOUNCE tabulates `R(θ)` by sweeping phase
velocity, which produces many samples that round to the same grazing angle —
hundreds of duplicate 0° rows are typical. Bellhop's Fortran tolerates a
non-decreasing angle axis; `bellhopcuda` enforces strict monotonicity and
aborts. This rewrites the file keeping only strictly-increasing angles, and
rewrites the phase column unwrapped: `RefCoef.f90` interpolates phase linearly
on the stated assumption it "has been unwrapped so that it varies smoothly",
while BOUNCE's own unwrap can leave near-360° jumps between adjacent angles.
It is
lossy by exactly one sample per genuine collision, which is a slight
under-resolution near grazing. `write_reflection_coefficient` never runs it;
BOUNCE's own `.brc` goes through it where the Bounce model writes it.

---

## 5. OASES formats

[OASES](../models/oases.md) takes one ASCII input per sub-model and writes a
different binary per output.

| File | Direction | Idiom | Produced by / for |
|---|---|---|---|
| `.dat` | in | ASCII | All six sub-models — `write_oast_input`, `write_oasp_input`, `write_oasr_input`, `write_oasn_input`, `write_oass_input`, `write_oassp_input`; each describes one range-independent waveguide and refuses a range-dependent `Environment` (`ConfigurationError`) — the OASES models collapse it first |
| `.rhs` | out | Fortran sequential binary | Mean field a producer run with option `'s'` leaves for the OASS / OASSP scattering consumers; `read_oases_rhs_header` reads its header so the consumer deck is written from the band that actually ran |
| `.plp` + `.plt` | out | ASCII | OAST transmission loss: `.plp` is the grid metadata, `.plt` the values |
| `.trf` | out | Fortran sequential binary (OASP's ASCII branch is hardwired off) | OASP broadband transfer function |
| `.xsm` | out | direct-access + `struct` headers | OASN sensor cross-spectral (covariance) matrices |
| `.rpo` | out | Fortran sequential + `struct` headers | OASN signal replicas |
| `.rco` / `.trc` | out | ASCII | OASR reflection coefficients, sampled in slowness (`.rco`) or angle (`.trc`) |

`read_oast_tl(filepath, receiver_depths=None, *, frequencies=None)` returns TL on OAST's **native** range
grid, not yours: OAST picks its own range sampling via an FFT, and the `.plp`
metadata file is the only record of it. It is always a list of TL `Field`s,
one per frequency (a list of one for a single frequency), because OAST
rebuilds the range grid inside its frequency loop, so each carries its own
range axis and they are not one `Field`. Resampling onto your receiver grid is
an explicit `Field.resample_to` call, so the interpolation is visible rather
than buried in the reader. Each `Field`'s frequency is the `.plp`'s `Freq:`
label; a `.plp` without them needs `frequencies=` (the deck's frequencies,
one per plotted block), and a `frequencies=` more than 0.05 Hz from the
labels is refused.

Note the `.trc` collision: OASR can write a `.trc` reflection table, and
Bellhop reads a `.trc` top-boundary table. They are different files with
different readers — `read_oasr_reflection_coefficients` versus
`read_reflection_coefficient`.

---

## 6. RAM family formats

[RAM](../models/ram.md) is a dispatcher over four parabolic-equation binaries,
and they do not share an input format.

### mpiramS

| File | Direction | Written by |
|---|---|---|
| `in.pe` | in | `write_mpirams_inpe` |
| SSP file | in | `write_mpirams_ssp` |
| bathymetry file | in | `write_mpirams_bathymetry` |
| output-ranges file | in | `write_mpirams_ranges` |
| sediment file | in | `write_mpirams_sediment` (range-dependent seabed) |
| `water_attn.dat` | in | `write_water_attenuation_file` (depth × bin table of `env.absorption` in dB/wavelength; named on the last line of `in.pe`) |
| `psif.dat` | out | read by `read_psif` |

`psif.dat` is Fortran sequential unformatted, double precision throughout. Its
header record is eight reals, then a frequency vector, then a range vector,
then — for each of the `nr` ranges — `nzo` depth records of `1 + 2·nf` reals
each: depth, followed by interleaved real/imaginary parts of `ψ` at every
frequency. `read_psif` returns a `PsifFile` record with `pe_field` of shape
`(nzo, nf, nr)` and `ranges` in metres. It takes the file or the directory holding it, so the
`work_dir` works as is. This sequential layout is what uacpy's patched build
writes; stock mpiramS writes a direct-access `psif.dat` plus `recl.dat`
(`third_party/mpiramS/README.RECL`), and a file with a `recl.dat` beside it
is refused with that explanation rather than as a truncated run.

The header scalars are renamed on the way out — Fortran's `Nsam`, `cmin`,
`fs` and `Q` become `n_samples`, `water_min`, `sample_rate` and `q_factor`
(`c0` keeps its name) — so a consumer can forward them straight into
`Result.metadata` without a second mapping table.

### The Collins binaries: rams0.5, ramsurf1.5, ramgeo

| File | Direction | Written by / read by |
|---|---|---|
| `rams.in` / `ram.in` / `ramgeo.in` | in | `write_ram_in(..., kind='rams'\|'ramsurf'\|'ramgeo')`; `water_attn=` per segment adds the dB/wavelength block |
| `tl.line` | out | `read_tl_line` — ranges (m) and TL (dB) at the single `zr_line` receiver depth (the RAM wrapper builds its `Field` from `tl.grid` / `pcomplex.bin`) |
| `tl.grid` | out | `read_tl_grid` — Fortran sequential, real TL on the `(z, r)` grid |
| `pcomplex.bin` | out | `read_pcomplex_grid` — **uacpy-patched**, the complex envelope |

`tl.grid` and `pcomplex.bin` have identical record geometry: record 1 is a
single `int32 lz` (stored depth points), records 2..N each hold `lz` samples —
`real*8` for `tl.grid`, `complex*16` for `pcomplex.bin` (uacpy builds the
Collins binaries with `-fdefault-real-8`) — one record per output
range step. Both readers take `dr`, `range_decimation`, `dz` and
`depth_decimation` (the deck's `ndr` and `ndz`) to reconstruct the axes, plus a
`depth_index_offset` that differs between binaries:
`ramsurf1.5` writes from grid index `ndz` (offset 0) while `rams0.5` writes from
`1 + ndz` (offset 1) and skips the `z = 0` node.

### `pcomplex.bin` is a local patch

Stock Collins `outpt` writes only real TL, which discards the phase a broadband
transfer function needs. uacpy patches `rams0.5.f`, `ramsurf1.5.f` and
`ramgeo1.5.f` to also dump the complex PE envelope to a parallel
`pcomplex.bin`, mirroring `tl.grid`'s record geometry. The full diffs and the
reasoning are in
[`uacpy/third_party/MODIFICATIONS.md`](../../uacpy/third_party/MODIFICATIONS.md).

Two details from that record matter when you read the file directly:

- **The binaries store different envelopes.** `ramsurf1.5` and `ramgeo1.5`
  write `u·f3 / sqrt(r)`; `rams0.5` writes `u / sqrt(r)` — its `outpt` takes no
  `f3` argument.
- **They differ in the carrier.** `rams0.5`'s march multiplies by
  `g0 = exp(i k₀ Δr)` at every step, so `exp(+i k₀ r)` is baked into its `u` —
  the same convention as mpiramS' `psif`. `ramsurf1.5` absorbs the carrier into
  its operator coefficients instead, so its `u` carries none. The RAM wrapper
  applies a per-backend correction before tagging the result
  `phase_reference='travelling_wave'`, which is what lets every broadband model
  hand the same shape of `H(f)` to the IFFT pipeline — see
  [results](results.md).

MODIFICATIONS.md also records that the complex envelope is bit-exact against
the existing `tl.grid` magnitude: `-20·log10(|pcomplex|)` reproduces `tl.grid`
to 0.0000 dB on a Pekeris reference run. And that a binary built from unpatched
sources does not silently degrade to real TL — every Collins-backend run reads
`pcomplex.bin`, so it fails outright, naming the file and telling you to
rebuild.

---

## 7. Scratch directories: `work_dir`, `cleanup` and `use_tmpfs`

Every model run executes its binary in a scratch directory, and three
constructor knobs of every model decide where it is and what happens to it:
`work_dir`, `cleanup` and `use_tmpfs`. The class behind them is the models'
own, private machinery (`FileManager`, [DEV.md §6.1](../DEV.md)), not part of
the io namespace.

Whatever `run()` does, it lets go of the directory on the way out: the files
are removed only when `cleanup` is set, and a pinned `work_dir` is always
released, since one scratch directory is never driven by two threads at once.

### Ownership decides what cleanup removes

A directory uacpy created is removed whole. A directory you named and already
had is not: its existing entries are recorded before the run, and cleanup
removes only what this run added. That is why `cleanup=True` with
`work_dir='.'` cannot take your tree.

The before/after comparison — rather than a list of the files uacpy names —
is deliberate: the native binaries write files uacpy never names (`tl.grid`,
`.prt`, `.shd`), so only a comparison catches all of them.

Cleanup failures are swallowed. A stale NFS lock or a file handle a subprocess
has not released must never mask the original exception a caller is trying to
surface.

### `use_tmpfs`

`use_tmpfs=True` puts the scratch directory on `/dev/shm`, which is worth it for
the models that write large intermediate grids. Beside a pinned `work_dir` it is
refused, naming both (`ConfigurationError`, at construction, through
`.copy(work_dir=)` and for a reassigned attribute on every entry point),
because a named directory cannot be relocated to RAM. Point `work_dir` at a
tmpfs mount yourself if you want both.

### The `cleanup` default, and how you tell

| `work_dir` | `cleanup` default | Result |
|---|---|---|
| `None` | `True` | Fresh temp dir, wiped after `run()` |
| pinned | `False` | Your directory, files kept |

Pinning a `work_dir` is how you chain models — [Bounce](../models/bounce.md)
writes a `.brc` that Bellhop then reads — and how you get at the raw solver
output.

**The absence of a `*_file` key in `result.metadata` is the documented signal
that the directory was cleaned.** Paths are attached if and only if the scratch
survives, so a key that exists always points at a file that exists:

```python
kept = uacpy.Bellhop(work_dir='./run').run(env, source, receiver)
sorted(kept.metadata)          # ['prt_file', 'shd_file', 'work_dir']

wiped = uacpy.Bellhop().run(env, source, receiver)
sorted(wiped.metadata)         # []
'shd_file' in wiped.metadata   # False
```

Which keys appear depends on the model — only the Acoustics-Toolbox binaries
write a `.prt`, so `prt_file` is on their results and not on RAM's or OASES'.
Rather than assume, call `result.list_metadata()`, which describes every key
currently attached. See [results](results.md).

One constraint worth knowing before you fan runs out with `run_parallel`: a
pinned `work_dir` must be unique per job. Concurrent workers sharing one
directory collide on the models' fixed scratch filenames, and
[`run_parallel`](utilities.md) raises `ConfigurationError` rather than let them.

---

## 8. Errors

Typed exceptions carry the subpackage's own failures, and the split is by
cause, not by call site:

- **`FileFormatError`** — the file is wrong. Malformed, truncated, the wrong
  format, a record-marker mismatch, a header count the file size cannot
  support.
- **`ConfigurationError`** — the *argument* is wrong. A base directory that
  does not exist or is not writable, an unknown `kind=`, a missing required
  parameter.
- **`MissingFileError`** — the path names no file. Every reader raises it,
  for a deck or recording the user wrote (`read_env`, `read_flp`,
  `read_ssp_2d`, `read_bathymetry`, `read_wav`, …) and for the output a model
  run should have left (`.shd`, `.arr`, `.ray`, `.mod`, `.grn`, `.rts`,
  RAMSurf grids, OASES outputs), whose remediation says the run may have
  failed before writing it. It is a `ConfigurationError` and a
  `FileNotFoundError`, so `except FileNotFoundError` and `except OSError`
  catch it as they would Python's own.

All inherit from `UACPYError`, so one `except` catches the family, and all
carry a `remediation` argument that renders as a *How to fix* line under the
message. See [environment](environment.md) for the wider exception hierarchy.
`typed_format_error` does not convert a missing path: each reader checks its
own and names the provenance in the remediation.

**One rule resolves a path.** Every reader with a conventional extension reads
a path with no suffix that names no file with that extension appended:
`read_shd_file('run/model')` reads `run/model.shd`, `read_bathymetry('run/model')`
`run/model.bty`, `read_wav('take')` `take.wav`. A file that exists is read as
named, so a sibling never shadows it, and a missing path with a suffix is
reported as named. The readers of fixed file names (`read_tl_line`,
`read_tl_grid`, `read_pcomplex_grid`, `read_psif`), of two kinds of file
(`read_boundary_3d`: `.bty` or `.ati`; `read_oasr_reflection_coefficients`:
`.rco` or `.trc`) and `read_oast_tl` (a `.plt`/`.plp` pair by base name) read
the path they are given.

**A malformed file arrives as a `FileFormatError`, not a bare `ValueError`.**
File-format readers do `int()` and `float()` on tokens, call `next()` on line
iterators, and index binary records — so a bad file naturally leaks a
`ValueError`, `IndexError`, `KeyError`, `StopIteration`, `EOFError`,
`ZeroDivisionError`, `OverflowError` or `struct.error`. The
`typed_format_error` decorator converts that set, and only that set, into
`FileFormatError`:

```
FileFormatError: read_reflection_coefficient: could not parse junk.brc — the
file is malformed, truncated, or not the expected format (ValueError: invalid
literal for int() with base 10: 'not a number').

How to fix:
Verify the file was produced by the matching model/writer and downloaded
completely; a partial file or a wrong format triggers this.
```

The conversion set is deliberately narrow. `AttributeError`, `TypeError` and
`NameError` are **not** converted: those signal a defect in uacpy, and dressing
them as `FileFormatError` would send you off to debug a file that is fine.

The decorator is applied per reader, `read_rts_file` and `read_tl_line`
included.

---

## 9. Reference — the whole public surface

Every function and class in `uacpy.io.__all__`, grouped by format family.
The submodules (`uacpy.io.oalib_reader`, …) are importable but not listed in
`__all__`.

### Acoustics Toolbox — readers

| Name | |
|---|---|
| `read_shd_file` | `.shd` → `Field` (a leading `source_depth` axis for several source depths), broadband when the file carries several frequencies; the engine's native normalisation (§3); multi-bearing / multi-source-position files raise `UnsupportedFeatureError` — use `read_shd_bin` |
| `read_shd_bin` | `.shd` binary → `ShdFile`, one frequency's pressure cube as written |
| `ShdFile` | The record `read_shd_bin` / `read_shd_asc` return; `to_dict`, `to_xarray` |
| `read_env` | KRAKEN-family / 2-D Bellhop `.env` (+ its `.bty`/`.ati`/`.ssp`/`.flp`) → `(Environment, Source, Receiver, options)`, read as the AT programs read it; a construct the carriers cannot hold raises `UnsupportedFeatureError` |
| `read_shd_asc` | ASCII shade file → the `ShdFile` `read_shd_bin` returns; one frequency, bearing and source depth (more raises `UnsupportedFeatureError`) |
| `read_arr_file` | `.arr` → `Arrivals` (ASCII RunType `'A'` or binary `'a'`); a `ResultStack` of them for several source depths |
| `read_ray_file` | `.ray` → `Rays`; a `ResultStack` of them for several source depths |
| `read_ssp_2d` | 2-D `.ssp` → `SspTable`: profile `ranges` (m), `sound_speed` `(n_depth, n_profiles)`; `to_ssp(depths)` builds the carrier on the deck's depths |
| `SspTable` | The record `read_ssp_2d` returns |
| `read_ssp_3d` | BELLHOP3D hexahedral `.ssp` → `Ssp3dFile`: `x`/`y` (m), `z` (m), `sound_speed` `(n_z, n_y, n_x)` — **3-D, retained for planned support** |
| `Ssp3dFile` | The record `read_ssp_3d` returns; `to_dict`, `to_xarray` |
| `read_flp` | `.flp` field-parameters deck → `FlpFile`, including the 4-character option word |
| `read_flp3d` | FIELD3D `.flp` → `Flp3dFile`: axes (m), node table and 1-based element table — **3-D, retained for planned support** |
| `FlpFile` | The record `read_flp` returns, in the writer's carrier-level names (`n_modes`, `profile_ranges`, …) |
| `Flp3dFile` | The record `read_flp3d` returns |
| `read_rts_file` | SPARC `.rts` time series → `RtsFile` (`title`, `positions`, `times`, `pressure`) |
| `RtsFile` | The record `read_rts_file` returns; `to_dict`, `to_xarray` |
| `read_prt` | `.prt` diagnostic log (whole file, or a trailing `tail_bytes`) |
| `read_modes` | Binary `.mod` (a path with no suffix that names no file gets `.mod`) or ASCII `.moa` → the `Modes` carrier `Kraken` returns. `frequency=` selects the closest entry of a multi-frequency `.mod`, which without it raises naming its frequencies; `modes=` (1-based) and `profile=` select within the file; `component='H'`/`'V'`/`'T'`/`'N'` keeps one stress-displacement component of an elastic medium; `water_density=` is stored for the modal sums. `metadata` carries the title and the `.mod`'s top/bottom half-space records as the file holds them; `Modes.halfspace_tails` carries, per acoustic half-space, the `k2`/`gamma`/`phi` terms a mode continues into it with (OALIB `read_modes.m`) |
| `read_grn_file` | `.grn` Green's function → `GreensFunction`, whose methods transform it to a `Field` |

### Acoustics Toolbox — writers

| Name | |
|---|---|
| `write_bellhop_env_file` | Bellhop `.env` (run type, beams, boxes) |
| `write_kraken_env_file` | Kraken `.env` |
| `write_scooter_env_file` | Scooter `.env` |
| `write_sparc_env_file` | SPARC `.env` (pulse, time window, output mode) |
| `write_sparc_source_time_series` | SPARC's `STSFIL` source time series beside that deck: the waveform zero-padded to `rows` rows, under every source depth |
| `write_bounce_input_file` | Bounce `.env` |
| `write_multi_profile_env(filepath, segments, source, receiver, *, c_low, c_high, n_mesh=None, rmax=None, interp_ssp=None)` | Multi-profile `.env` for range-dependent Kraken; `c_high` is one value or one per profile |
| `write_fieldflp(filepath, option, *, source_depths, receiver_depths, receiver_ranges, receiver_range_offsets=None, title, n_modes, profile_ranges=None, component=None)` | `.flp` for FIELD/FIELDS, keyed by `read_flp`'s record fields, so `write_fieldflp(path, **dataclasses.asdict(read_flp(other)))` writes a deck back; `receiver_range_offsets` is field.exe's `Rro`, one per receiver depth (array tilt) |
| `write_field3dflp(filepath, option, *, source_x, source_y, source_depths, receiver_depths, receiver_ranges, bearings_deg, bathy, …)` | `.flp` for FIELD3D, the positions keyed by `read_flp3d`'s field names, the node and 1-based element tables from the `bathy` grid — **3-D, retained for planned support** |
| `write_ssp` | Range-dependent `.ssp` matrix (m → km) |

### Boundary, reflection and beam-pattern files

| Name | |
|---|---|
| `read_bathymetry` | `.bty` → `BoundaryTable` (m), interpolation type; long format carries geoacoustics; `to_bathymetry()` |
| `read_altimetry` | `.ati` → `BoundaryTable` (m, positive down as on disk), interpolation type; `to_altimetry()` |
| `BoundaryTable` | The record `read_bathymetry` / `read_altimetry` return; `to_dataframe` |
| `read_reflection_coefficient` | `.brc`/`.trc` → a `ReflectionCoefficient`: `angles_deg`, `magnitude`, `phase` (rad); an `.irc` is refused |
| `read_source_beam_pattern` | `.sbp` → `BeamPatternTable`: `angles_deg`, `levels_dB` (dB re peak) |
| `BeamPatternTable` | The record `read_source_beam_pattern` returns; `to_dataframe`, `to_xarray`; `Source(beam_pattern=)` and `plot_beam_pattern` take it as is, and `np.asarray(record)` is its `(N, 2)` `[angle_deg, level_dB]` table |
| `write_bty_file` | `.bty`, short format (range, depth) |
| `write_bty_long_format` | `.bty` with per-range `c_p`, `c_s`, `ρ`, `α_p`, `α_s` |
| `write_bty_3d` | BELLHOP3D `.bty` grid from `X`/`Y` (m) and a `(ny, nx)` depth array — **3-D, retained for planned support** |
| `read_boundary_3d` | BELLHOP3D `.bty`/`.ati` grid → `Boundary3dFile`: `interpolation` (`'R'`/`'C'`), `x`, `y` (m), `depths` `(n_y, n_x)` (m) — **3-D, retained for planned support** |
| `Boundary3dFile` | The record `read_boundary_3d` returns; `to_dict`, `to_xarray` |
| `write_ati_file` | `.ati` altimetry: an `(N, 2)` array positive down as on disk, or an `Altimetry` (positive up), whose heights it negates — pass `generate_sea_surface`'s positive-up output as the carrier (`Altimetry.from_sea_state`), not as the array |
| `write_reflection_coefficient` | `.brc`/`.trc` from angles (deg) + complex or `[|R|, phase]` (phase in radians) coefficients — the writer side of `read_reflection_coefficient` |
| `write_source_beam_pattern(filepath, angles_deg, levels_dB)` | `.sbp` from angles (deg) + levels (dB re peak) |

### OASES

| Name | |
|---|---|
| `write_oast_input` | OAST `.dat` (transmission loss) |
| `write_oasp_input` | OASP `.dat` (broadband pulse) |
| `write_oasr_input` | OASR `.dat` (reflection coefficients) |
| `write_oasn_input` | OASN `.dat` (noise covariance / replicas) |
| `OasnNoise` | The noise field `write_oasn_input` writes (Blocks VI-IX): surface, white and deep levels, discrete sources, and the phase-speed bounds of their integrations |
| `OasnReplicaGrid` | The replica grid `write_oasn_input` writes (Block X): `(min, max, count)` per axis in metres, `None` ends taking the defaults, and the integration's phase-speed bounds |
| `write_oass_input` | OASS `.dat` (reverberation from a producer's `.rhs` mean field) |
| `write_oassp_input` | OASSP `.dat` (one scattered-field realization from a producer's `.rhs`) |
| `read_oast_tl` | `.plp` + `.plt` → a list of TL `Field`s, one per frequency, each on its own native range grid (length 1 for one frequency); the depths come from the curves' `RD:` labels, refined to full precision by an optional `receiver_depths` |
| `read_oasp_trf` | `.trf` → the pressure `Field`: OASP's default output `'K'`, the bulk pressure, as written (`oasp.tex:178-183`), or the normal stress `'N'` negated (`oasp.tex:185`); any other output parameter is refused; `receiver_depths` is required — the header carries only a uniform `RD`…`RDLOW` grid whatever the deck asked for, so it cannot reproduce a non-uniform array |
| `read_oasr_reflection_coefficients` | `.trc` grazing-angle table → `ReflectionCoefficient`, phase unwrapped along angle; a slowness-sampled `.rco` raises `UnsupportedFeatureError` (no sound speed in the file to convert with) |
| `read_oasn_covariance` | `.xsm` → `Covariance`; `receiver_depths=` fills the positions of a vertical array; the header fields ride in `metadata` |
| `read_oasn_replicas` | `.rpo` → `Replicas`, the file's field parameters (a hydrophone's is the normal stress `σ_zz`, `-p` in a fluid; `OASN.run` returns it negated to pressure), `phase_reference` unset; grid axes in metres; element types and gains (dB) in `metadata` |
| `read_oases_rhs_header` | `.rhs` mean-field header → `OasesRhsHeader`; feeds the OASS / OASSP consumer decks |
| `OasesRhsHeader` | The record `read_oases_rhs_header` returns; `to_dict` |

### RAM family

| Name | |
|---|---|
| `write_mpirams_inpe` | mpiramS `in.pe`; every value by keyword, the source depth `zs` as in `write_ram_in` |
| `write_mpirams_ssp` | mpiramS SSP, 1-D or range-dependent (range axis m → km) |
| `write_mpirams_bathymetry` | mpiramS bathymetry, `range(m) depth(m)` pairs |
| `write_mpirams_ranges` | mpiramS output ranges (m) |
| `write_mpirams_sediment` | mpiramS range-dependent sediment profiles (range axis m → km) |
| `write_water_attenuation_file` | mpiramS water-column attenuation table, depths × sweep bins in dB/wavelength |
| `read_psif` | mpiramS `psif.dat` → `PsifFile`, `pe_field` of shape `(nzo, nf, nr)`; takes the file or its containing directory. Reads the sequential layout uacpy's patched build writes; a stock direct-access file (a `recl.dat` beside it) is refused by name |
| `PsifFile` | The record `read_psif` returns; `to_dict`, `to_xarray` |
| `write_ram_in` | Collins `ram.in` / `rams.in` / `ramgeo.in` (metres) |
| `read_tl_line` | `tl.line` → `PeGrid` (`'transmission_loss'`, dB): ranges (m), TL at the single `zr_line` receiver depth |
| `read_tl_grid` | `tl.grid` → `PeGrid` (`'transmission_loss'`, dB): ranges, depths, TL grid |
| `read_pcomplex_grid` | uacpy-patched `pcomplex.bin` → `PeGrid` (`'pe_envelope'`): the complex envelope before the carrier and Hankel phase — not a pressure |
| `PeGrid` | The record the three Collins readers return: `quantity`, `unit`, `ranges`, `depths`, `data`; `to_xarray` |

### Audio

| Name | |
|---|---|
| `write_wav(filepath, signal, sample_rate, *, encoding, normalize, metadata)` | a real signal to `.wav`; `pcm16`/`pcm24`/`pcm32` for players and recorders, `float32`/`float64` to keep a calibrated level. The samples are written as given (`normalize=False`), so a calibrated signal keeps its level; under PCM a sample above +1 or below the most negative code (`-2**(b-1)` over the symmetric full scale `2**(b-1) - 1`, −1.0000305 for `pcm16`, so a saturated recording `read_wav` returns writes back to its own codes) is clipped with a warning naming `normalize=True`, which scales the peak to full scale (by `-20·log10(peak)` dB) for playback. `metadata` writes a `LIST`/`INFO` chunk |
| `read_wav(filepath, *, start=0, frames=None)` | `.wav` → `(signal, sample_rate)`, mono `(n,)` or `(n, n_channels)`. PCM 16/24/32-bit or IEEE float, in a plain or a `WAVE_FORMAT_EXTENSIBLE` header (what most 24-bit and multichannel recorders write); a malformed file raises `FileFormatError`, a data chunk shorter than its header declares warns and returns the whole frames present. An integer encoding comes back divided by its full scale `2**(b-1) - 1`, so it lands in ±1 whatever its depth (the most negative code just below −1); a float one comes back as written, which is the point of it. `start=` / `frames=` read only that span of frames (a span past the end is refused): the headers are walked without reading the samples and the span is decoded block by block, so a read takes its float64 output (8 bytes per sample) plus under 0.5 MiB, whatever the file's length — `read_wav(path, start=int(600 * fs), frames=int(10 * fs))` is ten seconds of an hour |
| `read_wav_info(filepath)` | the headers alone → `WavInfo`: `encoding` (`write_wav`'s keys), `bits`, `n_channels`, `sample_rate` (Hz), `n_frames`. `bits` is what `uacpy.acoustics.pressure_from_recording(x, sensitivity_dB, gain_dB, volt_params=(bits, v_ref), x_scale='read_wav')` needs to take `read_wav`'s ±1 fractions straight in, exactly |
| `WavInfo` | The record `read_wav_info` returns; `to_dict` |
| `read_wav_metadata(filepath)` | the `LIST`/`INFO` block as `write_wav`'s own keys, or `{}` — most recorders write none, so empty is the common case and not an error |

---

### The deck blocks, for contributors

Not in `uacpy.io.__all__`: the pieces the model wrappers assemble decks from,
for a contributor writing a new engine's deck or one by hand, each imported
from its format module. In `uacpy.io.oalib_writer`, the `.env` section writers
`write_header`, `write_absorption_block`,
`write_fg_params`, `write_bio_layers`, `write_broadband_freqs`,
`write_ssp_section`, `write_layer_sections`, `write_bottom_section`,
`writable_layers`, `write_source_depths`, `write_receiver_depths`,
`write_receiver_ranges` and `write_phase_speed_and_rmax`; the option rules
`resolve_ssp_interp` and `resolve_ssp_topopt`. In `uacpy.io.refl_io`, the
staging helpers `stage_reflection_file`, `stage_source_beam_pattern` and
`dedupe_reflection_file` (§4).

## 10. Where to go next

- **[Results](results.md)** — what the readers hand back: `Field`, `Rays`,
  `Arrivals`, `Modes` (`read_modes`), `Covariance`, `Replicas`,
  `ReflectionCoefficient` (the OASES readers), and the `metadata` keys the
  work dir populates.
- **[Environment](environment.md)** — the carriers the writers serialise, and
  the collapse policy that decides what survives into the file.
- **[Utilities](utilities.md)** — `run_parallel`, TL metrics, material presets,
  logging.
- **[Model index](../models/README.md)** — which model writes which format.
- **[`uacpy/third_party/MODIFICATIONS.md`](../../uacpy/third_party/MODIFICATIONS.md)**
  — every local patch to the vendored Fortran, with diffs.
- **[`DOCUMENTATION.md`](../../DOCUMENTATION.md)** — the terse API reference.

---

**See also:** [documentation index](../README.md) · [results](results.md) ·
[environment](environment.md) · [utilities](utilities.md) ·
[model index](../models/README.md)
