# Conventions

The conventions every part of uacpy shares, and what to do when a run goes
wrong. The unit, default and refusals of each argument are in its docstring,
in the [API reference](../reference/index.md).

## 1. Units and names

uacpy is SI throughout (metres, seconds, Hz, m/s, radians), and underwater
levels are in dB re 1 µPa (re 1 µPa² for a power, re 1 µPa²/Hz for a
spectral density). An SI unit goes unsaid: a name with no suffix is in SI
(`ranges`, `delays`, `bandwidth`, `phases`). A name carries a unit suffix
only when its unit is not SI, and then the suffix is the unit: `_km`
kilometres, `_deg` degrees, `_kn` knots, `_dbar` decibars, `_dB` a level in
decibels (`max_distance_km`, `grazing_deg`, `wind_speed_kn`,
`source_level_dB`). Every level a name carries, input or result, ends in
`_dB`. Six quantities keep plain names in their stated units: density in
g/cm³ and attenuation in dB per wavelength (`density`, `attenuation`),
latitude and longitude in degrees, temperature in °C and salinity in PSU.
Volume absorption is in dB/km.

Wind speed is in knots everywhere, the unit the Wenz and Chapman-Harris fits
are stated in; `uacpy.units.mps_to_knots` converts a reading in m/s. The
noise and scattering laws take the wind at 10 m (`wind_speed_kn`),
`generate_sea_surface` the Pierson-Moskowitz wind at 19.5 m
(`wind_speed_19_5m_kn`): divide a 10 m reading by 0.94 first (Ainslie,
*Principles of Sonar Performance Modelling*, 2010, Eq. 8.12).

One idea has one spelling: `fc` for a centre or carrier frequency, `centers`
for band centres, `n_frequencies` for a count of frequencies, `rng` for a
random generator, `group_speeds` for modal group speeds and `c_low` /
`c_high` for a phase-speed window.

A sample rate goes where the samples are: a function handed samples takes
their rate positionally right after them (`welch(x, fs)`,
`janus_receive(waveform, fs)`), and a function that creates samples takes
`sample_rate=` keyword-only (`lfm_chirp`, `bpsk_modulate`, `janus_modulate`).

## 2. Coordinates

- Depth is positive down from the sea surface, `z = 0`; sea-surface
  altimetry is positive up.
- Range is the horizontal distance from the source, `r = 0` at the source,
  and a range-dependent carrier indexes its `ranges` from the source too.
- A field is range-depth: azimuthal symmetry is assumed, so a point source
  spreads cylindrically (as $1/\sqrt{r}$) in a waveguide, beyond a few
  water depths.
- Latitude and longitude are WGS84 decimal degrees north and east, a
  longitude in either sign convention, stored as given and written to a
  NetCDF file in [-180, 180); a `date` is a UTC calendar date
  (`datetime.date`).

## 3. Pressure, transmission loss and phase

- A complex `Field` holds the acoustic pressure normalised to a unit point
  source at 1 m, the transmission-loss pressure $p/p_0$ of Jensen et al.,
  *Computational Ocean Acoustics*, §2.3.5: a free point source is
  $e^{-ik_0r}/r$ (Jensen, who writes $e^{-i\omega t}$, prints the
  conjugate). The transmission loss is then $-20\log_{10}|p|$
  (`Field.dB`), in dB re 1 m. A zero pressure is a loss of `+inf`, which
  a map draws in the quietest colour of its scale; `NaN` marks a cell with no
  data, left blank. A real `Field` is already in dB.
- The convention is the same for every engine, so their losses compare
  directly: each binary's own normalisation is bridged in the model layer.
  A raw file reader (`uacpy.io.read_shd_file`, `GreensFunction.to_field`)
  returns the engine's own normalisation.
- A line source's 1 m reference applies per frequency on a band, so a pulse
  synthesised from it has the 1 m free-field spectrum of the
  `source_waveform`.
- Time dependence is $e^{+i\omega t}$, as in the Acoustics-Toolbox binaries,
  so an outgoing wave is $e^{-ikr}$ and a mode that decays with range has a
  wavenumber of negative imaginary part. Magnitudes and losses do not depend
  on the convention; the phase does, which matters to matched-field
  processing and to an inverse FFT, and a result's `phase_reference` records
  the reference its phase is taken from.

## 4. Particle velocity and intensity

- The velocity comes from Euler's equation in that time convention,
  $v = (i/\omega\rho)\,\nabla p$, with the density in kg/m³ (uacpy's g/cm³
  times 1000). $v_r$ is positive away from the source and $v_z$ positive
  down, as depth is; a sensor's own axes are x and y horizontal and z down.
- The complex intensity of a component is $\tfrac12\,p\,v^*$: its real part
  is the active intensity, its imaginary part the reactive one. The phasors
  are peak amplitudes.
- A velocity level is in dB re 1 nm/s, an intensity level in dB re
  1 pW/m², an energy density in dB re 1 pJ/m³; all three are levels, not
  losses.

## 5. Boundaries and water

- The sea surface is pressure-release unless the environment says
  otherwise.
- Reflection coefficients (`Bounce`, `OASR`) are tabulated over the grazing
  angle in degrees, their phase in radians. Over a faster seabed the
  critical grazing angle is $\theta_c = \arccos(c_1/c_2)$.
- One reference water: every deck writes the environment's
  `water_density`, by default `DEFAULT_WATER_DENSITY` (1.027 g/cm³), and the
  engines that fix the water at 1 (the RAM family and Bounce) receive each
  seabed density divided by it, so every engine sees the same impedance
  contrast. To reproduce a textbook benchmark with water of density 1, pass
  `Environment(water_density=1.0)` and the published density ratios. The
  constants are on the [materials and units](../reference/materials_units.md)
  page.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A model will not run: binary not found | The engine binaries are not built: run `./install.sh -y`. `python -m uacpy` lists the binaries found and where. |
| `UnsupportedFeatureError` | The engine cannot honour that run mode or input (`model.supports_mode(...)` says which modes it can). An environment shape it cannot read is collapsed instead, with one `FallbackWarning` per dropped feature; `collapse=` changes that policy. |
| Transmission loss is `NaN` in places | `NaN` marks no data: the `r ≤ 0` columns of a point-source field, cells below the seafloor on the engines that do not compute there (Bellhop, the absorbing layer of RAM and MultimodalPE, STAR below a rigid or vacuum floor, Scooter and SPARC below the deepest interface), and samples a solver did not produce, which a `NumericsWarning` or `ValidityWarning` announces. A cell with no energy is a loss of `+inf` instead. Reductions and `uacpy.metrics` skip `NaN`; plots leave it blank. |
| The OASES tests are skipped | OASES is not bundled: `./install.sh --oases yes`, or run the rest with `pytest -m "not requires_oases and not requires_network"`. |
| `Bellhop()` warns that `bellhopcuda` found no CUDA device | The CUDA build is installed but no GPU is usable (none installed, `CUDA_VISIBLE_DEVICES=""`, a container started without `--gpus`), so the run moved to the next installed build. `Bellhop(backend='cxx')` chooses it directly; `result.backend` names the build that ran. |
| A solver keeps running after its Python process was killed | On Linux with util-linux `setpriv` (2.33 or later) a binary ends with the Python that launched it; elsewhere (macOS, busybox-based images) pass the model's `timeout=` and stop a leftover by its PID (`kill <pid>`). |
| `numpy.ndarray size changed, may indicate binary incompatibility` on a NetCDF load | `netCDF4` or `cftime` was built against an older numpy. The load completes and the arrays are exact; the message shows only with the warning filters reset (`python -W default`) or escalated to errors. Reinstall them: `pip install --force-reinstall --no-cache-dir netCDF4 cftime`. |
| Two runs give slightly different numbers | Expected in three places, all bounded: the default `Bellhop()` build (about 1 ULP), the BLAS thread count (1e-16 to 1e-13 relative) and the CPU-time stamp in a `.prt` listing. The [reproducibility guide](reproducibility.md) says what to pin. |
