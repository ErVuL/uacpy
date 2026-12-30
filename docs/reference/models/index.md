# Propagation models

Every engine takes the same `Environment`, `Source` and `Receiver` through
`PropagationModel.run`; they differ in the approximation they make.

## Choosing an engine

The approximation decides, not speed. The water depth in wavelengths,
$D/\lambda$, is a first filter (uacpy guidance): below about 5 use Kraken or
a wavenumber integral (Scooter, OASES); from 5 to 20 cross-check a Bellhop
answer against a modal one; above 20 Bellhop is accurate and far cheaper.
Stergiopoulos is stricter: rays accurate at $D/\lambda \ge 100$, modes used
at $D/\lambda \lesssim 30$ (*Advanced Signal Processing Handbook*, §10.2.2).
Range dependence leaves RAM, MultimodalPE and Bellhop, Kraken segmenting the
track; MultimodalPE is the parabolic equation for low frequencies, RAM for the
rest. Back-scatter rules out both and calls for STAR, experimental, which also takes shear, an
uneven sea surface and ice, all varying in range, at a cost that grows as the
square of frequency. A seabed with shear needs Scooter, Kraken
(`krakenc`) or OASES, which agree over a stratified one, or RAM's `rams`
or STAR where it varies in range. Only Bellhop returns rays and arrivals, only Kraken
the modes; SPARC marches a transient over a vacuum or rigid seabed, OASES
adds array covariance and reverberation.
[Validation](validation.md) gives each engine's measured
agreement with closed forms and published benchmarks.

## Stating the band

A run states its frequencies once. A `Source` listing them gives every mode
its band: several frequencies run `BROADBAND` under `run_mode=None`, and one
frequency on a broadband mode expands to the engine's default band. A pulse
on `TIME_SERIES` is a `Source` without frequencies and
`run(source_waveform=, sample_rate=)`, which `run_mode=None` runs on the band
the waveform implies; SPARC's canned pulse alone runs `TIME_SERIES` on a
Source band. Frequencies and a waveform together are refused
(`run.band_stated_twice`): to hear several signals through one channel, run
`BROADBAND` once and call `Field.synthesize_time_series` per signal.

## Capability matrix

What each engine reads natively. An environment feature marked ✗ is
collapsed with a `FallbackWarning`; on the source row, `run()` loops over
the depths in the field modes instead. The OASES column is the union of its
six programs.

<!-- generated: features -->

| | Bellhop | Kraken | Scooter | SPARC | RAM | Bounce | OASES | MultimodalPE | STAR |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Range-dep. bathymetry | ✅ | ✅ | ✗ | ✗ | ✅ | ✗ | ✗ | ✅ | ✅ |
| Range-dep. SSP | ✅ | ✅ | ✗ | ✗ | ✅ | ✗ | ✗ | ✅ | ✅ |
| Range-dep. bottom | ✅ | ✅ | ✗ | ✗ | ✅ | ✗ | ✗ | ✅ | ✅ |
| Sea-surface altimetry | ✅ | ✗ | ✗ | ✗ | ✅⁹ | ✗ | ✗ | ✗ | ✅ |
| Layered bottom | ✅¹ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Rough surface/bottom (`sigma`) | ✗ | ✅ | ✅⁴ | ✗ | ✗ | ✗ | ✅¹⁰ | ✗ | ✗ |
| Elastic media (shear) | ✅¹ | ✅² | ✅ | ✗ | ✅³ | ✅ | ✅ | ✗ | ✅ |
| Multiple source depths | ✅ | ✅⁷ | ✅⁷ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Water-column absorption (`env.absorption`) | ✅ | ✅ | ✅ | ✗⁸ | ✅⁵ | ✗ | ✅⁶ | ✅ | ✅ |

<!-- /generated -->

- ¹ An elastic half-space natively; a layered bottom through a BOUNCE table,
  collapsed to one range-independent column.
- ² `backend='krakenc'`, chosen automatically.
- ³ The `rams` backend.
- ⁴ The sea surface only, under a pressure-release surface.
- ⁵ A dB-per-wavelength profile on the water wavenumber, per bin on a band.
- ⁶ Each water layer's dB per wavelength at one frequency, re-applied at every
  frequency of a multi-frequency deck; OASR's water is lossless.
- ⁷ The TL modes, and Kraken's `MODES`; `BROADBAND` and `TIME_SERIES` loop
  per depth.
- ⁸ See [SPARC](sparc.md#pitfalls).
- ⁹ Depressions only, through `ramsurf`; a crest is clamped to the mean sea
  level.
- ¹⁰ OASSP scatters from one rough seabed interface and refuses a rough sea
  surface.

## Per-engine summary

One row per engine, each OASES program on its own row. "Range-dep." is the horizontal axis only: every engine takes a layered seabed. A constructed instance answers for itself (`supported_modes`, `supported_features`), some flags following its constructor arguments.

<!-- generated: capabilities -->

| Model | Run modes | Range-dep. | Elastic | Altimetry | Broadband |
|---|---|---|---|---|---|
| **Bellhop** | COHERENT_TL, INCOHERENT_TL, SEMICOHERENT_TL, RAYS, EIGENRAYS, ARRIVALS, BROADBAND, TIME_SERIES | bathy + SSP + bottom (SSP under `interp_ssp` `None`/`'quad'`) | yes | yes | yes |
| **Kraken** | COHERENT_TL, MODES, INCOHERENT_TL, BROADBAND, TIME_SERIES | bathy + SSP + bottom + layers (field path; MODES reduces to one profile by the collapse policy: deepest bathymetry, median seabed, SSP by its track mean, the surface at r = 0, unless `collapse=` sets the quantity) | yes (`krakenc`) | no | yes |
| **Scooter** | COHERENT_TL, BROADBAND, TIME_SERIES | no (collapsed) | yes | no | yes |
| **RAM** | COHERENT_TL, BROADBAND, TIME_SERIES | bathy + SSP + bottom + layers | yes (`rams`) | yes (`ramsurf`) | yes |
| **SPARC** | TIME_SERIES | no (collapsed) | no | no | (native pulse) |
| **OAST** | COHERENT_TL | no (collapsed) | yes | no | no |
| **OASN** | COVARIANCE, REPLICA | no | yes | no | (multi-freq sweep) |
| **OASR** | REFLECTION | no | yes | no | (multi-freq sweep) |
| **OASP** | COHERENT_TL, BROADBAND, TIME_SERIES | no | yes | no | yes |
| **OASS** | REVERBERATION, COVARIANCE | no | yes | no | no |
| **OASSP** | BROADBAND, TIME_SERIES | no | yes | no | yes |
| **Bounce** | REFLECTION | no | yes | no | no |
| **MultimodalPE** | COHERENT_TL, BROADBAND, TIME_SERIES | bathy + SSP + bottom + layers | no | no | yes |
| **STAR** | COHERENT_TL, BROADBAND, TIME_SERIES | bathy + SSP + bottom + layers | yes | yes | yes |

<!-- /generated -->

## Run modes

<!-- generated: run-modes -->

| | Bellhop | Kraken | Scooter | SPARC | RAM | Bounce | OASES | MultimodalPE | STAR |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| `COHERENT_TL` | ✅ | ✅ | ✅ | ✗ | ✅ | ✗ | ✅ | ✅ | ✅ |
| `INCOHERENT_TL` | ✅ | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `SEMICOHERENT_TL` | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `RAYS` / `EIGENRAYS` | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `ARRIVALS` | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `MODES` | ✗ | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `BROADBAND` | ✅ | ✅ | ✅ | ✗ | ✅ | ✗ | ✅ | ✅ | ✅ |
| `TIME_SERIES` | ✅ | ✅ | ✅ | ✅ | ✅ | ✗ | ✅ | ✅ | ✅ |
| `REFLECTION` | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ | ✅ | ✗ | ✗ |
| `COVARIANCE` / `REPLICA` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ | ✗ | ✗ |
| `REVERBERATION` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ | ✗ | ✗ |

<!-- /generated -->

```{toctree}
:hidden:

validation
```

## API

```{api-page}
```
