# Examples

All <!-- generated: example-count -->55<!-- /generated --> runnable scripts live in `uacpy/examples/`. Run them **by script
path** from the repo root — `python uacpy/examples/example_01_basic_shallow_water.py`
— the form `run_all_examples.py` and the test suite use. The module form
(`python -m uacpy.examples.example_01_…`) also works, from a source checkout;
the examples are not part of the wheel.

Each script is a linear read: no `main()` and no cross-file helpers, and the
uacpy calls it demonstrates are named in its own docstring.

The Bellhop examples pin `Bellhop(backend='fortran')`, the single-threaded
build whose `.shd` field is byte-identical run to run where the default
build's is not (see the [Bellhop pitfalls](reference/models/bellhop.md#pitfalls)), for reproducible
figures; in your own work `Bellhop()` takes the fastest build installed.

<!-- generated: examples -->

| # | Topic |
|---|-------|
| 01 | Basic shallow-water propagation — Pekeris waveguide |
| 02 | Sound-speed profiles — Munk, Pekeris, thermocline |
| 03 | Seven models on one thermocline environment at a single reference frequency (needs OASES, `./install.sh --oases yes`; runs the other models without it) |
| 04 | Bellhop advanced — all-features showcase, a multi-depth `Field` over `source_depth` summed as a phased array with `superpose(weights=)` |
| 05 | RAM (mpiramS) — range-dependent bottom and bathymetry |
| 06 | Kraken — adiabatic modes over a continental shelf; an antiphase source pair (`Source(weights=[1, -1])` → `Field.superpose()`) |
| 07 | All models — comprehensive comparison (needs OASES, `./install.sh --oases yes`; runs the other models without it) |
| 08 | Deep-water SOFAR channel — long-range propagation in the Munk channel (needs OASES, `./install.sh --oases yes`; runs the other models without it) |
| 09 | Ambient noise (Wenz) + PSD→time-series synthesis + PPSD check |
| 10 | Signal-processing tour |
| 11 | Bellhop run modes — comprehensive |
| 12 | Attenuation models comparison |
| 13 | OASES suite — comprehensive |
| 14 | Plotting features — stacked time series, mode heatmaps |
| 15 | Elastic boundaries — both workflows compared, with STAR |
| 16 | Bellhop + BOUNCE integration, layered / range-dependent bottom |
| 17 | Boundary conditions — top BC and layered bottoms |
| 18 | Range-dependent bottom — adiabatic vs coupled modes vs RAM, MultimodalPE and STAR |
| 19 | Broadband — time series and transfer functions across models (needs OASES, `./install.sh --oases yes`; runs the other models without it) |
| 20 | RAM multi-backend dispatch — mpiramS, RAMS (elastic), RAMSurf (rough) |
| 21 | Bellhop vs RAM(ramsurf) vs STAR on identical altimetry env |
| 22 | RAM Padé-error grid optimizer (Lytaev 2023) |
| 23 | Per-feature collapse-method API |
| 24 | Synthesize a time series from H(f) |
| 25 | Canonical SSP shapes and bottom-loss curves |
| 26 | Animated wave propagation — wave-equation solvers vs a ray solver |
| 27 | Sonar equation, reverberation, detection range |
| 28 | Matched filtering, pulse compression, ambiguity function |
| 29 | Adaptive & high-resolution array processing |
| 30 | Time-frequency, wavenumber & slowness transforms tour |
| 31 | Underwater acoustic communications tour, incl. a modelled channel (`Arrivals.channel_taps` → `simulate_link`) |
| 32 | Real-data underwater modem (text → .wav → text) |
| 33 | OFDM underwater modem (text → .wav → text) |
| 34 | JANUS standard beacon (NATO STANAG 4748) |
| 35 | Underwater noise impact assessment — standards chain |
| 36 | Modeled noise impact — ship SL through a real TL field |
| 37 | Real-world environment — map · transmission loss · section |
| 38 | Matched-field source localization — KRAKEN replicas, Bartlett vs MVDR |
| 39 | OASS reverberation from a rough seabed — the mean-field → scattered-field chain |
| 40 | A vertical source array — one field per source · coherent vs incoherent total · received level · array beam pattern vs mode filter |
| 41 | Beamforming a modelled field on a vertical receive array — the trapped-mode fan · shading · the λ/2 spacing limit |
| 42 | Propagation → array processing → detection, end to end — sources on the array elements, the realised array gain as a grid in the sonar equation, detection maps against the constant plane-wave gain |
| 43 | Which end of the path carries the sources — reciprocity on a range-dependent section, the cost of the mirror geometry against the solver's own residual, and `Source(beam_pattern=)` as per-element receive directivity |
| 44 | Two propagation models through one detection chain — maps that agree where headline ranges do not, and the beam's broadband reception of a tone burst |
| 45 | The level a signal with bandwidth or duration reaches, as a map — broadband propagation loss against the continuous-wave answer and against the incoherent stand-in, the sound exposure level and peak sound pressure level of one burst at a stated source level, and a received chirp |
| 46 | The same acoustics on data that never came from a model — a measured power delay profile, a recorded waveform and a hand-written mode set, through the array-level functions the carriers wrap |
| 47 | The exposure a moving source delivers — single-shot SEL maps unweighted and weighted for two hearing groups, the cumulative SEL of a survey line against distance with the distance to TTS onset, the plan view, and one receiver's record accumulating to the same number |
| 48 | Model files in, labelled data out — Bellhop's `.shd` and `.arr` read back with `uacpy.io.read_shd_file` / `read_arr_file`, and the results exported with `to_netcdf` / `from_netcdf`, `to_xarray` and `to_dataframe` (the export calls need `pip install "uacpy[xarray]"`) |
| 49 | Three engines against closed-form fields — Bellhop against `analytic.lloyd_mirror` (hat and Gaussian beams), Kraken and Scooter against `analytic.ideal_waveguide`, the agreement measured with `uacpy.metrics` |
| 50 | A frequency sweep in parallel, with the PE grid each frequency needs — `models.optimize_grid` before the runs, `run_parallel` with one `Job` per frequency, and `grid_error` on the grid RAM marched |
| 51 | Vector sensors and acoustic intensity in a shallow-water waveguide. |
| 52 | A vector sensor's recording against the model, in north, east and down. |
| 53 | The exposure a survey leaves on a real coast — a track that turns and changes tow depth, a fan of fetched transects at each waypoint, and the shots summed on a map for two firing intervals |
| 54 | The exposure a ship leaves as it passes, slows down and waits. |
| 55 | The echo of a rock step — STAR's two-way traces against MultimodalPE's one-way ones |

<!-- /generated -->

