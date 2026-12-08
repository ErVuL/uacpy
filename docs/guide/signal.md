# Signal processing — what you do with a waveform

> `uacpy.acoustic_signal` · waveform generation · spectra and levels ·
> time-frequency · gather transforms · active sonar · channel simulation ·
> noise synthesis

A propagation model gives you a field, a set of arrivals or a transfer
function. This page is about everything you do either side of that: building
the waveform you transmit, and taking apart the record that comes back.

The package is called `acoustic_signal` rather than `signal` so it cannot
collide with Python's standard-library module of that name. Nothing here is
re-exported onto `uacpy.*`; you import from the sub-package:

```python
from uacpy.acoustic_signal import (lfm_chirp, welch,
                                   spectrogram, matched_filter)
```

Array processing — steering vectors, conventional and MVDR beamforming, MUSIC —
also lives under `uacpy.acoustic_signal`, but it is documented in
[`arrays.md`](arrays.md). The sonar equation, detection theory and matched-field
processing are in [`sonar.md`](sonar.md).

---

## 1. How the package is laid out

| The question it answers | Modules | What they hold |
|---|---|---|
| give me a signal | `generate` | chirps, tone bursts, Ricker/Gaussian/N-wave, the SPARC pulse library; m-sequences and BPSK; PSD-to-time-series realisation, band-limited noise (SNR mixing is `uacpy.comms.awgn`) |
| measure this signal | `spectral`, `cqt`, `timefreq`, `bands`, `spectrum_at` | `welch`, `constant_q`, `sound_exposure` and a `probabilistic_` twin of each; the constant-Q transform and spectrogram; Hilbert, spectrogram, wavelet, Wigner-Ville, cepstrum; decidecade (ISO 18405) band edges and levels; the phasor of a tone in a record |
| what does this array see | `beamforming`, `gathers` | beamforming and steering vectors (see [`arrays.md`](arrays.md)), plus the f-k, tau-p and Radon gather transforms, **the f-k inverse and the tau-p / Radon adjoints** — the ones that take a receiver spacing `dx` |
| is my transmission in there | `detect` | matched filter, pulse compression, processing gain, ambiguity, CFAR normalisation |
| what did the channel do to it | `frf`, `channel`, `delay_profile`, `dispersion` | frequency-response estimation (`frf_welch`, `etfe`, `periodic_etfe`, `lsfir`, and `FRF` to configure one), impulse response and received-signal simulation, delay spread and coherence bandwidth, modal group speeds and waveguide warping |

You will not type those names: every public name is re-exported from
`uacpy.acoustic_signal`, so it is `uacpy.acoustic_signal.welch`, never
`...spectral.welch`. The boundaries are for whoever maintains the package.

Three conventions hold across all of it:

**Everything is a pure function.** No estimator carries state, and none of them
plot. A transform takes arrays and keyword arguments and returns arrays, or a
small data-only namedtuple (`SpectralEstimate`, `FKResult`, `AmbiguityResult`
…) that
unpacks positionally:

```python
frequencies, power = welch(x, fs)
f, t, Sxx = spectrogram(x, fs, nperseg=1024)
```

A model's received trace is a `Field`; an estimator takes its `.data` and
`.sample_rate`, and the times it returns (`spectrogram`, `stft`,
`constant_q_spectrogram`, `cwt`, a pulse-compression lag) then count from the
array's first sample. A synthesised record opens at `field.times[0]`, not at
0, so add it to read them on the trace's own time axis:
`t = t + trace.times[0]`.

Each result also carries `.units` (the unit of every field) and the export
protocol the model results have: `to_dict()` / `from_dict()`, `to_xarray()` /
`from_xarray()` — every array on its axes, an axis being the earlier 1-D field
of its length, so a spectrogram's `power` sits on `(frequencies, times)` — and
`to_dataframe()` where the fields are equal-length columns (`welch`,
`BandLevels`, a BER curve).

Frequency-response estimation is functions too; `FRF` is a class only to hold
one of them configured, and it keeps no result.

**Levels are reference-free until the last step.** The estimators return
Pa²/Hz, Pa² or Pa²·s — whichever `scaling` was asked for — all linear. The
reference pressure enters only where a dB
number is actually formed: `band_levels(..., ref=)`, the histogram
estimators' `ref=`,
and the plotters. That way an estimate never carries a hidden `1 µPa` baked
into it.

**Plotting lives elsewhere.** Every estimator here has a matching drawer in
[`uacpy.plot`](plotting.md) — `plot_psd`, `plot_spectrogram`,
`plot_fk`, `plot_ambiguity`, `plot_cwt`, `plot_wigner_ville`,
`plot_band_levels`, and so on — which consume exactly what the estimator
returned.

---

## 2. Waveforms

One return convention throughout. A generator that owns its own sampling
returns `(time, signal)` — time first, matching the channel and synthesis
helpers — while one you evaluate on a time vector you already have returns just
the signal.

| Call | Returns | Notes |
|---|---|---|
| `lfm_chirp(freq_start, freq_end, duration, *, sample_rate)` | `(t, s)` | linear sweep; instantaneous frequency ramps `freq_start → freq_end` |
| `hfm_chirp(freq_start, freq_end, duration, *, sample_rate)` | `(t, s)` | hyperbolic sweep, a.k.a. linear period modulation |
| `tone_burst(frequency, n_cycles, *, sample_rate, window='hann')` | `(t, s)` | Hann-gated by default (`None` selects that default); `window='boxcar'` for a hard gate |
| `ricker_wavelet(times, frequency, delay=None)` | `s` | second derivative of a Gaussian, AT centring `u = 2πFt − 8`. `delay` centres it where you ask instead and **broadcasts against `times`**, so one call lays a pulse on every trace of a moveout gather |
| `gaussian_pulse(times, delay, half_width)` | `s` | `exp(−((t − delay)/half_width)²)`: `half_width` is the 1/e half-width, σ·√2 |
| `nwave(times, frequency)` | `s` | `sin(ωt) − ½sin(2ωt)`, forced to zero outside `[0, 1/f]` |
| `sparc_pulse(times, frequency, pulse_type)` | `(s, title)` | the 11-shape SPARC library, `pulse_type` its one-letter code (`'C'` the sinc, `'S'` the single sine; a word is refused); `frequency` is the characteristic frequency in Hz, and the second return is the shape's name |
| `m_sequence(n_register, taps=None)` | `s` | maximum-length sequence, `2**n − 1` chips of ±1 (standard BPSK mapping bit 0 → +1, bit 1 → −1); `taps=None` takes the Acoustics-Toolbox `mseq.m` primitive polynomial for `2 ≤ n ≤ 15`, explicit `taps` any primitive one. The same function is `uacpy.comms.m_sequence` |
| `bpsk_modulate(chips, fc, *, sample_rate, chip_rate)` | `s` | one carrier cycle-block per chip; requires an integer `sample_rate / chip_rate` |
| `make_mseq_probe(freq_min, freq_max, duration, *, sample_rate)` | `probe` | 0.2 s leader + whole periods of `m_sequence(10)`, BPSK'd at `(freq_min + freq_max)/2`, zero-filled to exactly `round(duration · sample_rate)` samples |

```python
import numpy as np
from uacpy.acoustic_signal import (
    lfm_chirp, hfm_chirp, tone_burst, ricker_wavelet,
    gaussian_pulse, nwave, sparc_pulse, m_sequence,
)

fs = 8000.0
t = np.arange(int(0.10 * fs)) / fs

t_lfm, lfm = lfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)
t_hfm, hfm = hfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)
t_burst, burst = tone_burst(400.0, 8, sample_rate=fs)
ricker = ricker_wavelet(t, 200.0)
gauss = gaussian_pulse(t, delay=0.05, half_width=0.012)
nw = nwave(t - 0.02, 200.0)
hann4, hann4_title = sparc_pulse(t - 0.02, 200.0, 'H')
chips = m_sequence(6)

uacpy.plot.plot_waveform(lfm, fs, time_unit='ms')      # one call per panel
```

![Waveform catalogue](figures/signal_waveforms.png)

Reading the panels: both chirps fill the same 100 ms and the same band, but the
LFM's oscillation tightens at a steady rate while the HFM lingers at the low
end and crams the top of the band into its last 20 ms. The tone burst is eight
cycles of 400 Hz under a Hann taper. The Ricker's main lobe is **negative**
(≈ −0.44) with positive side lobes — that is the sign the AT `Ricker.m`
convention gives, and it is worth knowing before you go looking for a bug. The
N-wave and the Hanning-weighted four-sine both sit inside their finite support
and are identically zero outside it; the argument `t - 0.02` is what places them
at 20 ms, since both are defined from `t = 0`. `m_sequence(6)` is 63 chips, not 64.

### The two chirps, and where their frequency actually is

```python
from uacpy.acoustic_signal import spectrogram, instantaneous_frequency

t_lfm, lfm = lfm_chirp(200.0, 1600.0, 0.20, sample_rate=fs)
t_hfm, hfm = hfm_chirp(200.0, 1600.0, 0.20, sample_rate=fs)

spec = spectrogram(lfm, fs, nperseg=256, noverlap=240)
f_inst = instantaneous_frequency(lfm, fs)
fig, ax = spec.plot(reference='peak', dynamic_range_dB=35.0)   # dB re the panel's peak
ax.plot(t_lfm, f_inst)
```

![LFM and HFM sweep laws](figures/signal_chirps.png)

The cyan trace is `instantaneous_frequency`, which differentiates the unwrapped
analytic-signal phase; it lands on the spectrogram ridge in both panels, which
is the point — it is an independent estimate, not a replot of the design law.
The LFM ridge is a straight line. The HFM ridge is not: it spends most of the
pulse below 500 Hz and sweeps the upper half of the band in the last fifth of
the duration. That asymmetry is why the two waveforms behave so differently
under Doppler — see [§7](#7-active-sonar).

The end-of-record excursions are trimmed from the trace on purpose: a phase
derivative taken by centred differences is meaningless where the signal has
just switched on or off.

There is a second caveat, and in the ocean it bites harder. The analytic-signal
instantaneous frequency is only meaningful for a *monocomponent* record like
these chirps. Give it two equal tones at 100 and 130 Hz and it returns 115 Hz —
their mean, which is neither of them and is not a frequency present in the
signal. A multipath or multimode arrival is multicomponent by definition, so
separate the components first — with `spectrogram`, `cwt` or
[`warp_signal`](#8-modal-dispersion-and-warping) — and take the instantaneous
frequency of each.

---

## 3. Spectra, levels and bands

**From a WAV file to pascals.** Every estimator below reads pressure in Pa,
and a recording gets there in two calls documented elsewhere:
[`read_wav` / `read_wav_info`](io.md#audio) read the file (a PCM file comes
back as fractions of full scale, ±1; a multichannel one as
`(n_samples, n_channels)`), and
[`pressure_from_recording`](utilities.md#spl-and-level-conversions) turns
volts into pascals from the hydrophone sensitivity (dB re 1 V/µPa) and the
preamp gain (dB):

```python
from uacpy.io import read_wav
from uacpy.acoustics import pressure_from_recording
from uacpy.acoustic_signal import welch

x, fs = read_wav(path)                     # ±1 of full scale
p = pressure_from_recording(x * v_ref, sensitivity_dB=-165.0, gain_dB=20.0)  # Pa
est = welch(p, fs, axis=0)                 # (n_samples, n_channels): time is axis 0
```

`v_ref` is the recorder's full-scale voltage. `read_wav`'s ±1 fractions also go
in straight, exactly on the ADC convention, with
`volt_params=(bits, v_ref), x_scale='read_wav'` (`bits` from
`read_wav_info(path).bits`); raw ADC counts take `volt_params` alone — see the
utilities guide.

| Call | Returns | Units |
|---|---|---|
| `welch(data, sample_rate, *, scaling='density', nperseg=None, noverlap=None, nfft=None, detrend='constant', average='mean', window=None, freq_min=None, freq_max=None, integration_time=None, axis=None)` | `SpectralEstimate(frequencies, power)` carrying `.scaling`, `.method` | Pa²/Hz or Pa² per bin, linear |
| `constant_q(data, sample_rate, *, scaling='density', freq_min=20.0, freq_max=None, bins_per_octave=24, window='hann', integration_time=None, axis=None)` | same, on geometric bins | Pa²/Hz or Pa² per bin, linear |
| `probabilistic_welch(data, sample_rate, *, scaling='density', segment_duration=1.0, segment_overlap_percent=50, level_step_dB=1.0, level_min_dB=0, level_max_dB=150, nperseg=None, noverlap=None, detrend='constant', window=None, freq_min=None, freq_max=None, integration_time=None, ref=1e-6, axis=None)` | `ProbabilisticSpectralEstimate(frequencies, level_edges_dB, pdf)` carrying `.mean_dB`, `.std_dB`, `.level_step_dB`, `.segment_duration`, `.ref`, `.scaling`, `.method`, `.bands` | dB histogram per frequency |
| `probabilistic_constant_q(data, sample_rate, *, scaling='density', freq_min=20.0, …, level_step_dB=1.0, level_min_dB=0, level_max_dB=150, ref=1e-6)` | same, one sample per frame rather than per segment | dB histogram per frequency |
| `sound_exposure(data, sample_rate, *, band_type='decidecade', n_bands=None, nperseg=None, batch_size=None, freq_min=8.9125, freq_max=22387, integration_time=None, weighting=None, axis=None)` | `SpectralEstimate` carrying `.bands`, `.band_type` | Pa²·s per standard band — the ISO 18405 sound exposure; `.plot()` / `plot_band_levels(result, ref=1e-6)` gives dB re 1 µPa²·s |
| `probabilistic_sound_exposure(data, sample_rate, *, segment_duration=1.0, …, band_type='decidecade', …, ref=1e-6)` | `ProbabilisticSpectralEstimate` carrying `.bands` | dB re 1 µPa²·s histogram, one sample per segment |
| `decidecade_bands(freq_min, freq_max)` | `(lower, centers, upper)` of every IEC 61260-1 base-10 band overlapping the range, `0 < freq_min <= freq_max`; `decidecade_bands(f, f)` is the band holding `f` (every band bounded by `f` when `f` is a band edge) | Hz |
| `octave_bands(freq_min, freq_max, *, base=10)` | the same for the IEC 61260-1 octaves, every third decidecade (`base=2`: exact octaves) | Hz |
| `standard_bands(freq_min, freq_max, *, band_type='decidecade', sample_rate=None, n_bands=None)` | `(lower, centers, upper)`: the bands `sound_exposure` reports that range on | Hz |
| `band_levels(psd, frequencies, *, band_type='decidecade', freq_min=None, freq_max=None, ref=1e-6, axis=-1)` | `BandLevels(centers, levels_dB)` on the `band_type` ladder, the bins of a PSD estimate summed into each band as `sound_exposure` sums them — unset, every band overlapping the grid (one reaching past the grid's bins is `NaN`); `freq_min`/`freq_max` select the bands `sound_exposure` reports that span on — carrying `.lower`, `.upper`, `.band_type`, `.ref`; `psd` may hold one spectrum per channel (frequency along `axis`, the last by default as `welch` returns them), and `levels_dB` then holds one band row per channel, bands last; `.plot()` draws it (`.plot(channel=i)` for one row of a multichannel result); a density estimate gives its own, `welch(x, fs).band_levels(band_type=, freq_min=, freq_max=, ref=)` (another scaling refused) | dB re `ref²` |

`welch`'s unset `nperseg` takes 8192 samples (uacpy guidance: about 1 Hz bins
at an 8 kHz rate), or the whole record when that is shorter; a given `nperseg`
is used as given and refused when longer than the record.

The probabilistic estimators accept a 1-D signal, a multichannel block whose
time axis `axis=` names under `welch`'s rule (the last axis by default, and a
`read_wav`-shaped `(n_samples, n_channels)` block refused rather than guessed
at), or a list of 1-D records; every channel's segments go into the one
histogram. There are
no `psd` / `ppsd` short names: a three-letter alias of a nine-word statistic is
exactly where a density gets read as a spectrum.

**One function per method, and a `scaling` only where it is one divide.**
There is no `method` keyword to cross: the name at the call site says how
frequency is resolved, and each function takes only the parameters that method
can honour.

| function | what it returns | its own parameters |
|---|---|---|
| `welch` | Pa²/Hz or Pa² on equal-width bins | `scaling`, `nperseg`, `noverlap`, `nfft`, `detrend`, `average`, `window` |
| `constant_q` | the same two, on geometric bins | `scaling`, `freq_min`, `freq_max`, `bins_per_octave`, `window` |
| `sound_exposure` | Pa²·s per standard band | `band_type` (one of `BAND_TYPES`), `n_bands`, `nperseg`, `batch_size` |

`scaling='density'` and `'spectrum'` are the same estimate divided, or not, by
the bin's noise-equivalent bandwidth, so they share every other argument and
nothing has to be policed — `window=None` still resolves to `hann` for a
density and `flattop` for a spectrum. An exposure is not a third value of that
keyword: it is an energy, it needs bands, and it must refuse the knobs below,
so it is its own function.

Three arguments are shared, because one sentence describes each everywhere:
`freq_min` / `freq_max`, the frequency range of the estimate, and `integration_time`,
the stretch of record it is taken over (seconds from the start). What an unset
one falls back to is the estimator's own answer — Welch resolves the whole
spectrum and the range crops what comes back, constant-Q runs from 20 Hz to
the last bin a tone's level can be read in (just under Nyquist), the ladder spans the 10 Hz to 20 kHz reporting range.

`batch_size` (on `sound_exposure` alone) is not an estimator choice either: it
is how many samples are read at a time, so a multi-hour record never
materialises as one segment matrix. It changes memory, not the estimate, as
long as each batch holds whole segments — it defaults to a whole number of
them, and warns when a value you pass does not. What `sound_exposure` does not
take, and how it sums the Welch bins into bands, is below.

Welch also forwards scipy's own two estimate-changing knobs: `average='median'`
— the robust choice for a record with transients, where a passing ship moves
the mean of the periodograms and leaves the median at the background (3.7 dB
apart on a tape with one loud burst in it) — and `detrend=`, which
`spectrogram` and `probabilistic_welch` take too, with the same default.
`'constant'` (scipy's default) subtracts each segment's mean. On a stationary
record that removes a DC offset; on a **transient** it fabricates one: a
segment holding part of a pulse has a mean the pulse does not have, and
subtracting it adds a step across the whole segment, which lands in the lowest
bins. Measured at 8 kHz, `nperseg=1024`, lowest bins in dB re the spectral
peak: a Gaussian-windowed 200 Hz tone reads −37.6 dB at DC under the default
against −93.7 dB with `detrend=False` (spectrogram, worst frame: −59.6 against
−98.4); a zero-mean pulse — a Ricker or N-wave — is unchanged. Pass
`detrend=False` for pulses and model time series, where there is no offset to
remove. `axis=` names the time axis
of a multichannel record, and the result carries frequency last (one spectrum
per channel). Left unset it is the last axis, as in scipy — except that an
array shaped like `read_wav`'s `(n_samples, n_channels)` is refused (`axis.ambiguous`) rather than
transformed across its channels (48 000 two-bin "spectra" for a 3-channel
second at 48 kHz); pass `axis=0` for it. `spectrogram`, `constant_q` and
`sound_exposure` take the same `axis=`; `sound_exposure` returns one band row
per channel, bands last, every channel on the one ladder.
`return_onesided` is not forwarded: complex input already produces a two-sided
spectrum with a warning.

Every estimate draws itself: `welch(x, fs).plot()` labels its own
axis from the `scaling` and `method` it carries, the same convenience a model
result's `.plot()` gives, and it returns `(fig, ax)` like every plotter in the
package. `freq_scale='linear'` reads a narrow band the way a spectrum analyser
does; the default `'log'` is what spaces constant-Q's geometric bins evenly.
`.level_dB(ref)` returns the levels the plot draws, `power_to_dB(est.power,
ref)` in dB re `ref²` (1 µPa by default; dB re 1 µPa²/Hz for a density), so
`est.level_dB()` replaces a hand-written `10 * np.log10(est.power / 1e-6**2)`
and its ref-versus-ref² slip. A `SpectrogramResult` and a
`CQSpectrogramResult` have the same method; an `STFTResult` holds complex
coefficients, not a power, and has none. `est.band_levels()` sums the bins of
a density estimate into the standard bands, `band_levels(est.power,
est.frequencies)` in one call (`band_type=`, `ref=` passed on); a per-bin
`scaling='spectrum'` estimate is refused, since the sum would count
each bin's power again by its width.

The histogram estimators draw themselves the same way:
`probabilistic_welch(x, fs).plot()` and the same call on a
`method='constant_q'` estimate both go to `plot_ppsd`, named for the
quantity, not the estimator; its log frequency axis spaces constant-Q's
geometric bins evenly and its title names a constant-Q estimate.

| Estimate | `.plot()` draws | Underlying plotter |
|---|---|---|
| `SpectralEstimate` from `welch` / `constant_q` | the spectrum as a line, dB | `plot_psd` |
| `SpectralEstimate` from `sound_exposure` | one bar per standard band | `plot_band_levels` |
| `ProbabilisticSpectralEstimate` from `probabilistic_welch` / `probabilistic_sound_exposure` | the level histogram | `plot_ppsd` |
| `ProbabilisticSpectralEstimate` from `probabilistic_constant_q` | the same, on geometric bins | `plot_ppsd` |

`scaling='density'` (the default on `welch` and `constant_q`) gives Pa²/Hz,
independent of the window and of `nperseg` — the right choice for noise.
`scaling='spectrum'` gives per-bin power, where an on-bin tone reads its full
`A²/2` — the right choice for tones. The energy a record delivered is
`sound_exposure`, which is a function rather than a third value of `scaling`:
it needs standard bands, and it needs a window and an overlap the caller does
not get to choose. Asking a bin estimator for `scaling='exposure'` **raises**
and names it.

**The window default follows the scaling**, because the two measure different
things. A density uses `hann` (1.50-bin noise-equivalent bandwidth); a spectrum
uses `flattop`, where a tone half a bin off centre reads about 0.01 dB low
instead of hann's **1.42 dB**. That 1.42 dB is *scalloping* loss, set by the
main-lobe shape, and is a different figure of merit from the bandwidth that
makes a density window-independent — both are the estimator, not the signal.
Flat-top pays for it in resolution: its noise-equivalent bandwidth is 3.77 bins
against hann's 1.50 and its main lobe 10 bins against hann's 4, so pass
`window='hann'` when separating neighbouring tones matters more than reading
their level. Constant-Q keeps `hann` under both scalings, because a kernel's
length sets its bin's bandwidth and swapping the window would change the Q the
method is named for.

| | `scaling='density'` | `scaling='spectrum'` | `sound_exposure` |
|---|---|---|---|
| Welch window | `hann` | `flattop` | `boxcar`, not an argument |
| constant-Q window | `hann` | `hann` | — (a band sum needs orthogonal bins) |
| Welch `noverlap` | `nperseg // 2` | 78.3 % of `nperseg`, rounded up | `0`, not an argument |
| Welch `detrend` | `'constant'` | `'constant'` | `False`, not an argument |
| `average` | `'mean'`, `'median'` for robustness | same | `'mean'`, not an argument |
| short record | left as it is | left as it is | padded to whole segments (padding adds no energy) |
| unit | Pa²/Hz | Pa² | Pa²·s per band |
| plot label / title | dB re 1 µPa²/Hz, "Power spectral density" | dB re 1 µPa², "Power spectrum" | dB re 1 µPa²·s, "SEL" (bars) |

The default overlap is the window's: segments may sit at most `N / eta_w`
apart before independent samples of the record go unused (Abraham §9.2.10.1),
`eta_w` being the window's independent sample rate — 2.1 for hann, hence half
a segment, and 4.60 for flat-top, hence 78.3 %. `frf_welch` and
`spectrogram` (hann under both scalings, to resolve where energy sits rather
than read a tone's level) take the same rule. Any other window you pass also
gets half a segment (uacpy guidance: one overlap for every window but
flat-top), which meets the rule only where `eta_w` ≤ 2 (rectangular
1.50, Hamming 1.90): Kaiser β = 2.5π (2.31) needs 56.7 % and Blackman (2.41)
58.5 %, so pass `noverlap=` for those — Abraham adds that overlapping more
still improves the estimate. These `eta_w` are Abraham's Eq. 4.122 on scipy's
periodic windows; his Table 4.2 prints the symmetric N = 128 values, 1.91 /
2.33 / 2.43 for Hamming / Kaiser / Blackman, and the conclusion is the same.

`window=` is yours on `welch`, `probabilistic_welch`, `spectrogram` and
`constant_q`; `noverlap=` and `detrend=` on `welch`, `probabilistic_welch` and
`spectrogram` (constant-Q kernels subtract nothing); `average=` on `welch`. On
`sound_exposure` they do not exist: a band's value is the sum
of the bins inside it, which is the band's energy only when every bin is
counted once and whole, so the enforcement is the signature rather than a
runtime refusal.

**`sound_exposure` is the Welch route, integrated — literally.** It runs the
estimator `welch` runs (the private `_estimate`, with an internal
`scaling='exposure'` that no public call accepts), with a boxcar window and no
overlap, on each batch of the record and sums the bins each band covers; there is no second estimator
underneath. That per-bin exposure is already the energy (the record is padded
to whole segments and the average multiplied by the padded duration, which is
the sum over segments), and energy adds, so the batching is memory rather than
method: a multi-hour record never materialises as one segment matrix.
`nperseg` defaults to `sample_rate`, i.e. 1 Hz bins, and `batch_size` to a
whole number of those segments.

At those 1 Hz bins the seven lowest decidecade bands hold 2 to 7 FFT lines
each, short of the ten a synthesised band level wants (Fahy, *Sound
Intensity*). That is a resolution limit and not an error in the total or the
band width: each bin is split between the bands its interval overlaps, in
proportion to the overlap, so a band integrates exactly its own width. Raising
`nperseg` to about `10·sample_rate/2.3` (4.3 s of record) resolves them, at the
cost of time resolution.

`band_levels` sums the bins of a PSD estimate by the same rule, so the two
measure the same band widths: a band spectrum made from FFT lines takes each
line's constant density by the part of the line inside the band (Randall,
"Spectral Analysis and Correlation" §4, in Havelock, Kuwano and Vorländer,
*Handbook of Signal Processing in Acoustics*). It is the one rule by which
the package integrates a spectral density: `acoustics.integrate_psd`,
`acoustics.band_level` and `noise.weighted_level` sum the bins of a model
curve the same way. Counting whole bins instead — each bin in the band its
centre falls in — measures the 10 Hz band (2.31 Hz wide) over 3 bins, +1.14 dB
on a flat spectrum, and the 16 Hz band (3.66 Hz) over 3 bins, −0.86 dB; the
weights remove that. What remains between the two on one record is the
difference between two estimators (boxcar segments against a Hann-windowed
Welch average), which is estimation noise in the few-line bands.

Banding a constant-Q estimate is not offered: its kernels overlap, so summing
its bins would count the same energy more than once.

`BAND_TYPES` names the ladders, for a caller that wants to loop over them or
validate its own input.

**Two result types, not six.** Every averaging estimator returns a
`SpectralEstimate` and every histogram estimator a
`ProbabilisticSpectralEstimate`, whichever estimator and scaling produced
it — the function you call picks the frequency axis, not the return type. A name that fixes one
scaling would say "density" over band power,
so there is no such name.

Both follow one rule: **the tuple is the measurement, the attributes are what
it means.** `frequencies, power = welch(x, fs)` and
`frequencies, level_edges_dB, pdf = probabilistic_welch(x, fs)` unpack
the numbers; `.scaling`, `.method`, `.ref`, `.bands`, `.segment_duration`,
`.mean_dB`, `.std_dB`, `.level_step_dB` are attributes on whichever type carries
them, identical in name and meaning across the two, so code written against
one reads the other.

A Welch or exposure histogram also keeps the population it was built from:
`.segment_levels_dB` holds every segment's level at every frequency, and
`.segment_times` the centre of each segment. `.percentiles(q)` reads level
percentiles off them, over every segment, where a quantile read off `pdf` is
clipped by `level_min_dB`/`level_max_dB`. A `pdf` bin no segment fell in is 0,
so a column integrates (`pdf[:, i].sum() * level_step_dB == 1`) and cumulates
as it stands; a frequency with no level inside the window is a `NaN` column,
and the plot draws empty bins blank. A silent segment (digital silence, a
zero-padded gap, a duty-cycled recorder's blank) has no level: `power_to_dB`
gives it `-inf` (no energy), and averaged in, one silent second would make
`mean_dB` `-inf`. So a silent level is left out of `pdf`, `mean_dB` and
`std_dB` wherever the population carries energy, with one `FallbackWarning`
counting the levels left out; a frequency that is silent in every segment
has `mean_dB = -inf` and `std_dB = 0`. `.percentiles(q)` keeps a silent
level, below every level: a percentile whose lower order statistic is
silent is `-inf`. Both go through user-level functions on plain
arrays: `level_histogram(levels_dB, level_edges_dB, *, axis=0)` returns
`(pdf, mean_dB, std_dB)`, the histogram every `probabilistic_*` estimator
builds, and `level_percentiles(levels_dB, q, *, axis=0)` returns the
percentiles. A constant-Q histogram keeps no per-segment levels: its frames per
bin differ in number.

### The ladders are base 10: decidecades and octaves

`decidecade_bands` implements the IEC 61260-1 / ISO 18405 **base-10** system:
centre frequencies are `1000 · 10^(n/10)`, band edges are `centre · 10^(±1/20)`,
and a band is therefore `10^(1/10)` wide — one tenth of a decade, or 0.3322
octave. This is the convention underwater soundscape and ship-radiated-noise
reporting uses, and it is also where the familiar third-octave centre
frequencies come from: the standard series is built on powers of `10^(1/10)`,
which is why 1, 10, 100 and 1000 Hz all land on band centres. The base-10
third-octave *is* the decidecade (the term of ISO 18405), "the nearly
equivalent and preferred decidecade" in Abraham's words (§3.3.1.1) — so the
package has that one name for it.

`sound_exposure` is written on that same ladder: its `band_type` defaults to
`'decidecade'` and shares `decidecade_bands`'s edges exactly, so a band level
and a band exposure are stated over the same bands. `band_type='octave'` is
the IEC 61260-1 base-10 octave, every third decidecade (`10^(3/10)` wide, so
the band four octaves above 1 kHz is centred on 15.85 kHz, not 16 kHz), and
`'linear'` cuts `n_bands` equal-width bands — a count it has no default for, so
it is refused unset; given with a standard ladder, whose bands IEC 61260-1
fixes, `n_bands` is not used and a `FallbackWarning` says so. The standard
ladders drop a band Nyquist cuts; `'linear'` bands are used as typed, so one
that reaches above Nyquist — wholly or across it — is `NaN` (the record never
sampled it), named in one `NumericsWarning`. The same names select the same
ladders everywhere: `octave_bands` gives the octave edges (`base=2` for exact
octaves), `standard_bands(band_type=...)` the bands `sound_exposure` reports a
range on, and `band_levels(band_type=...)` a PSD's levels on them.

### Density versus band level

```python
from uacpy.acoustic_signal import (synthesize_noise_from_psd,
                                   welch,
                                   band_levels)
from uacpy.plot import plot_psd, plot_band_levels

# A target soundscape: −17 dB/decade with a narrow 300 Hz tonal on top.
rng = np.random.default_rng(0)
f_target = np.logspace(np.log10(10.0), np.log10(10_000.0), 200)
level_dB = 100.0 - 17.0 * np.log10(f_target / 100.0)
level_dB += 12.0 * np.exp(-0.5 * ((np.log10(f_target / 300.0)) / 0.02) ** 2)
target = 1e-12 * 10.0 ** (level_dB / 10.0)          # Pa²/Hz

fs = 25_000.0
_, x = synthesize_noise_from_psd(
    target, f_target, duration=30.0, sample_rate=fs, method='log', rng=rng)

frequencies, power = welch(x, fs, nperseg=32768)
band = (frequencies >= 20.0) & (frequencies <= 11_000.0)
bands = band_levels(power[band], frequencies=frequencies[band])
centers, levels = bands                              # it unpacks as two arrays

plot_psd(frequencies, power, label='welch() of the realisation',
         ymin=55, ymax=125)
plot_band_levels(bands)                              # = bands.plot()
```

![Spectral density versus band level](figures/signal_levels.png)

The left panel is the check that the synthesis worked: the realisation's Welch
PSD sits on the target across three decades, tonal included. The right panel is
the same data as 28 decidecade band levels, with the *density* level at each
band centre drawn over the bars.

The bars are higher, and the gap widens with frequency — from about 7 dB at the
25 Hz band to about 33 dB at the 7.9 kHz band. That gap is `10·log10` of the
band's width in Hz, and a decidecade band's width is proportional to its centre
frequency — the `10^(±1/20)` edges above give `(10^(1/20) − 10^(−1/20)) · f =
0.2308 · f` — so it grows by 10 dB per decade. **A band level and a
density level are different quantities and are only equal in a 1 Hz band.**
The 316 Hz bar is the one visible departure from the smooth trend: that is the
tonal, whose energy is confined to one band and so survives integration intact.

The two end bands come back `nan` here. The band set is generated *from the
grid you supply* — `band_levels` takes your grid's smallest positive and
largest frequency and asks for every decidecade band that **overlaps** that
span. Overlapping, not contained: the outermost band on each side reaches past
the grid's bins, which end half a bin beyond the first and the last sample,
and a partial sum is not a band level. Such a band is returned as `nan`,
deliberately without a warning: it would fire on every well-formed call. Mask
it with `np.isfinite(levels)`.

To get a complete set, name its span: `band_levels(..., freq_min=25.0,
freq_max=8000.0)` returns the 26 bands from 25.1 Hz to 7.94 kHz here, all
finite, the bands `sound_exposure` reports on that span. A wider crop only
moves the end bands outward. An end band is covered when the grid's end sample
lies within half a bin of the band's outer edge: the last band normally is
not, and stays `nan`; the first is where the bands are narrower than half a
bin, and always on a spectrum that keeps its 0 Hz sample, whose first band
lies inside the bin above 0 Hz.

`band_levels` also warns, once, if any band holds fewer than two PSD samples;
such a band's level is a share of one or two bins rather than a sum over its
own. If you see that warning, your PSD grid is too coarse at the bottom of the
band set — raise `nperseg`.

---

### 3.1 One tone, and a spectrum where you ask for it

| Call | Returns | Use |
|---|---|---|
| `tone_phasor(data, times, frequency, *, window='hann', axis=-1)` | complex | amplitude and phase of **one** tone in a record: the window-weighted least-squares fit at the known frequency (`window=None` is the `'hann'` default, `'boxcar'` the unweighted fit) |
| `waveform_spectrum_at(waveform, sample_rate, frequencies)` | `S(f)` | the **whole** spectrum, at whatever frequencies you ask for in `[-fs/2, fs/2]` (0 outside); a real waveform's negative half is `conj(S(\|f\|))` |


`tone_phasor` evaluates the transform **at** the frequency rather than
sampling the nearest DFT bin. Off a bin, `X[k]` is a leakage sample of the
window transform — neither the phasor at your frequency nor the one at
`freqs[k]` — and a record picks its own `nt` and `fs`, so the frequency of
interest is essentially never on a bin:

| offset from the bin | level error | phase error |
|---|---|---|
| 0.10 bin | −0.06 dB | 18° |
| 0.30 bin | −0.51 dB | 54° |
| 0.50 bin | −1.42 dB | **90°** |

**The phase reaches 90° before the level has moved 1.5 dB**, which is why a
level check alone does not find this. `Field.extract_tone` and `uacpy.models.sparc.rts_to_pressure` both call it, so the two public routes to "the
tone in this record" agree to 1e-15; two separate implementations would
disagree by the table above.

**Near 0 Hz and near Nyquist a real tone's own image gets in, and is solved
for.** A real tone holds a component at `+f` and one at `−f`; the window
passes the second with weight `ρ = Σ w e^{−4πift} / Σ w`, so `2·X/Σw` is
`A + A*·ρ`, off by up to `|ρ|` of the tone's magnitude depending on its phase.
`tone_phasor` returns `A = (E − E*·ρ)/(1 − |ρ|²)` with `E = 2·X/Σw`: the
least-squares fit of `α₁cos + α₂sin` at the known frequency, weighted by the
window (Kay, *Fundamentals of Statistical Signal Processing* Vol. III,
Algorithm 9.2, and Algorithm 9.3's note that the matrix form is needed "to
avoid the 'interference' for the complex components of the real sinusoid at
frequencies near 0 or 1/2"). Under Hann on a 1 s record `|ρ|` is 0.50 at
0.5 Hz, 0.17 at 0.75 Hz and 0.024 at 1.25 Hz, and the same below Nyquist;
mid-band it is ~1e-7 and the fit is the transform. At exactly 0 Hz (or
Nyquist on a uniform grid) `|ρ| = 1` and only the in-phase part is
observable: the phasor is that part (a unit DC level reads 1) and a
`NumericsWarning` says so. A complex (baseband or analytic) record has no
image.

`rts_to_pressure`'s `pulse_type=` deconvolution branch takes the ratio of the
record's and the known pulse's rectangular transforms, both evaluated at the
frequency: taking the same bin on both sides nearly cancels the leakage but
not quite (+0.06 dB and +6° at half a bin against a three-path channel), while
the pair at the frequency is exact off-bin.

---

## 4. Time-frequency

| Call | Returns | Invertible? |
|---|---|---|
| `analytic_signal(data, *, axis=-1)` | complex analytic signal, shaped as `data` | — (raises on complex input) |
| `envelope(data, *, axis=-1)` | instantaneous amplitude, `abs(analytic_signal(data))` | no |
| `instantaneous_frequency(data, sample_rate, *, axis=-1)` | Hz, shaped as `data` | no |
| `spectrogram(data, sample_rate, *, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', scaling='density', axis=None)` | `SpectrogramResult(frequencies, times, power)`, the short-time power spectral density; `nperseg` and `noverlap=None` resolve as on `welch` (8192 samples or the whole shorter record; half a segment) | no |
| `stft(data, sample_rate, *, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', scaling='density', axis=None)` | `STFTResult(frequencies, times, coefficients)`: the complex transform on the same segments, Pa/√Hz (`'density'`) or Pa (`'spectrum'`, a tone of amplitude A reads A/2), no one-sided doubling; `np.abs` / `np.angle` give magnitude and phase; `.plot()` draws `\|coefficients\|²` captioned two-sided; carries the segmentation (`.sample_rate`, `.window`, `.nperseg`, `.noverlap`, `.nfft`, `.detrend`) | `inverse_stft(S)`, the result whole, from `detrend=False` (the default `'constant'` removes each segment's mean): exact over the whole segments (Mallat Th. 4.2, eq. 4.28), a sample no window weights NaN |
| `cwt(data, sample_rate, *, frequencies=None, wavelet='morlet', w0=None, order=None, n_frequencies=64, axis=-1)` | `CWTResult(frequencies, times, coefficients)`; `times` is `arange(n) / sample_rate`; a multichannel record's channel axes come first; carries `.sample_rate`, `.wavelet`, `.w0`, `.order`; unset `w0` is 6 (Morlet), unset `order` 4 (Paul) or 2 (DOG), and a setting the wavelet does not read gets a `FallbackWarning` | `inverse_cwt(W)`, the result whole, every channel, approximately |
| `wigner_ville(data, sample_rate, *, analytic=None, lag_smoothing=None, time_smoothing=None, nfft=None)` | `WignerVilleResult(frequencies, times, distribution)` | no |
| `cepstrum(data, sample_rate=None, *, window='boxcar', nfft=None, lifter=None, axis=-1)` | `Cepstrum(quefrencies, cepstrum)`, the real cepstrum on its quefrency axis: seconds when `sample_rate` is given, samples otherwise; a multichannel record's channel axes come first | no — phase is discarded |
| `complex_cepstrum(data, sample_rate=None, *, axis=-1)` | `ComplexCepstrum(cepstrum, delay)` — the **complex** cepstrum, and the linear-phase samples removed that its inverse needs back; `.quefrencies` is its axis (seconds when `sample_rate` is given); a multichannel record's channel axes come first, the quefrencies last, one `delay` per channel | `inverse_complex_cepstrum`, exactly |
| `constant_q_transform(data, sample_rate, *, freq_min=20.0, freq_max=None, bins_per_octave=24, window='hann')` | `CQTResult(frequencies, coefficients)` — one centred frame, complex | no |
| `constant_q_spectrogram(data, sample_rate, *, freq_min=20.0, freq_max=None, bins_per_octave=24, hop=None, window='hann', scaling='density')` | `CQSpectrogramResult(frequencies, times, power)` carrying `.scaling` | no |
| `constant_q(data, sample_rate, *, scaling='density', freq_min=20.0, freq_max=None, bins_per_octave=24, window='hann', integration_time=None, axis=None)` | `SpectralEstimate(frequencies, power)` — unset `freq_max` stops below the near-Nyquist bins whose image leaks into a tone's level (0.4795·fs at 24 bins per octave and 8 kHz; the ladder is anchored at `freq_min`, so the fraction moves with the sample rate) | no |
| `probabilistic_constant_q(data, sample_rate, *, scaling='density', freq_min=20.0, …, level_step_dB=1.0, level_min_dB=0, level_max_dB=150, ref=1e-6)` | `ProbabilisticSpectralEstimate(frequencies, level_edges_dB, pdf)` with `.segment_duration = None` and `.method = 'constant_q'` | no |

`cwt` offers three analysing wavelets: `'morlet'` (complex, best frequency
resolution), `'paul'` (complex, best time resolution) and `'dog'` (real
derivative-of-Gaussian; `order=2` is the Mexican-hat). `inverse_cwt` uses the
Torrence & Compo eq.-11 reconstruction with constants derived for the order you
actually used, so a non-default `w0` or `order` still reconstructs at the right
amplitude — but a band-limited scale set only reconstructs its own band, which
is why the round trip is approximate rather than exact.

A `frequencies=` array you supply is checked against Nyquist: asking for
700 Hz at `fs = 1000` raises a `ConfigurationError` (a frequency of exactly
`fs/2` — the default grid's own cap — is still analysed).

One thing `cwt` does not do for you: it returns no cone of
influence. The transform is one FFT of the record, so the record is treated as
periodic (Mallat, *A Wavelet Tour of Signal Processing*, §4.3) and near each
end the wavelet reaches round to the other end: a unit impulse five samples
before the end of a 2048-sample record at 8 kHz reads 0.999, 0.992 and 0.812 of
its own peak at `t = 0` at 50, 200 and 1000 Hz. Those coefficients mix the two
ends, over about one wavelet width — wider at low frequency. Nothing marks that
region for you, so give the record margin either side of the feature you care
about, or zero-pad it yourself.

Constant-Q bins geometrically (`bins_per_octave=24` by default) instead of
linearly, which is the right resolution law for a soundscape spanning decades.
It is **not a separate family**: `constant_q(x, fs, freq_min=20)` is the
constant-Q counterpart of `welch(x, fs)` (and `probabilistic_constant_q` of
`probabilistic_welch`), runs the same estimator underneath and returns the same
`SpectralEstimate`, whose `method` reads `'constant_q'`. The transform and the
spectrogram keep their own names because they have no linear twin to share.

The scaling default is the same under both methods — `'density'` — but what a
density means per bin is not: Welch divides by one noise-equivalent bandwidth
for the whole axis, constant-Q by each bin's own, which widens in proportion
to frequency. Compare a constant-Q spectrum against a Welch density without
aligning `scaling=` and the offset is frequency-dependent: on white noise ~4×
at 100 Hz and ~40× at 1 kHz.

The probabilistic constant-Q estimate is the one to read carefully: each of its samples is
a single unaveraged frame, so its per-bin `mean_dB` is the mean of a *single
look's* dB levels. On noise that sits 2.51 dB (`10γ/ln10`) below the power mean
`constant_q(...)` returns from the same record — measured 2.506 ± 0.003 dB (the
median over bins) over four seeds, on 60 s of white noise at 8 kHz and
`bins_per_octave=24`; single bins scatter about it by up to 0.5 dB below 100 Hz,
where a bin holds fewer independent frames. That is the
two-degrees-of-freedom figure, and it holds across the band with
one exception: a bin essentially at Nyquist has no quadrature component left, so
the offset climbs toward the one-dof value of 5.52 dB — measured 5.24 dB at
`f/fs = 0.4995`. The band *power* there is unaffected; what moves is the shape
of its distribution.

The Welch histogram's `mean_dB` carries the same bias, and how much of it
depends on how many
Welch segments a `segment_duration` chunk actually holds. Unset, `nperseg` is
8192 samples or the whole chunk when that is shorter (a given one longer than
the chunk is refused), so at the defaults (`segment_duration=1.0`) a
sample is **one look — the full 2.51 dB — at any `sample_rate` of 8192 Hz or
below**, which is most of this package's own test and example rates. Measured on
white noise: 2.49 dB at both 4 and 8 kHz (one look), 1.19 dB at 16 kHz (two),
0.23 dB at 48 kHz (ten), against `(10/ln10)·(ψ(L) − ln L)` for `L` looks.
Compare a `welch` or `constant_q` spectrum against a target curve; read either `mean_dB`
as the centre of the histogram it describes.

### The resolution trade-off

You cannot buy time resolution and frequency resolution at once. The figure
measures that against a signal with a known answer: two tones 30 Hz apart
burst together at 0.35 s, and a three-cycle 500 Hz click at 0.72 s. The dotted
lines mark all three.

```python
f, t_spec, Sxx = spectrogram(sig, fs, nperseg=64,  noverlap=56)   # Δf ≈ 31 Hz
f, t_spec, Sxx = spectrogram(sig, fs, nperseg=512, noverlap=504)  # Δf ≈ 4 Hz
freqs, t_cwt, W = cwt(sig, fs, frequencies=np.logspace(np.log10(20.0),
                                                       np.log10(900.0), 160))
```

![Time-frequency resolution trade-off](figures/signal_resolution.png)

The short window (left) places the click as a clean vertical line at 0.72 s but
smears the two tones into a single broad blob — 31 Hz bins cannot separate
peaks 30 Hz apart. The long window (middle) resolves the tones into two crisp
horizontal lines at 100 and 130 Hz and turns the click into a fat ellipse
spanning 0.25 s and 500 Hz. Same signal, same estimator, one parameter.

The wavelet (right, on a log frequency axis: its frequencies are geometric) is **not** a way out of the trade — it is a different place
to stand in it, and the place moves with frequency. `Δf/f` is constant, so the
time resolution keeps improving as you go up: at 500 Hz the CWT places the click
in 3.7 ms against the short window's 11.7 ms (−3 dB widths, and the click's own
envelope is 2.0 ms), while at 100 Hz the tones are as merged as they were on the
left. The CWT buys time resolution at high frequency by giving up frequency
resolution there, which is the correct trade for transient arrivals and the
wrong one for closely spaced tonals.

### Wigner-Ville, cross-terms included

The Wigner-Ville distribution is not subject to the window trade-off that shapes
the panels above — there is no window to trade. That is not the same as beating
the uncertainty principle: for a Gaussian atom the distribution sits exactly on
the bound, `σ_t·σ_f = 1/(4π)`, which is the limit a windowed transform cannot
reach. What goes away is the estimator's own smearing, not the limit. It is a
quadratic energy distribution, and the price of the sharpness is an interference
term sitting between every pair of components.

```python
from uacpy.acoustic_signal import wigner_ville

f_w, t_w, W = wigner_ville(sig, fs)
f_p, t_p, P = wigner_ville(sig, fs, lag_smoothing=63, time_smoothing=25)
```

![Wigner-Ville and its cross-terms](figures/signal_wigner_ville.png)

Two Gaussian-tapered atoms, at (0.07 s, 150 Hz) and (0.18 s, 500 Hz); the
dotted cross marks their midpoint. The spectrogram (left) shows two honest,
blurred blobs. `wigner_ville()` (middle) resolves both atoms to a fraction of
the spectrogram's footprint — and puts a third, oscillating blob at exactly
(0.125 s, 325 Hz), where there is no signal at all. That is the cross-term. It
is not noise and it is not a bug — it is what the quadratic kernel
`z(t+τ)z*(t−τ)` does to a two-component signal, and being deterministic it will
not go away by collecting more records. It does oscillate, and that is the
handle: the frequency marginal is exactly `|z(t)|²`, so the interference has to
integrate to nothing — equal positive and negative excursions.

`lag_smoothing` (a lag-domain window — the *pseudo*-WVD) and `time_smoothing` (a
time-domain smoothing — the *smoothed-pseudo*-WVD) trade it back. The right
panel applies both: the cross-term is gone, and the auto-terms have grown
noticeably in both directions and picked up side lobes. That is the actual
choice on offer — cross-terms or resolution — not a free lunch.

Three mechanical notes. Unset, `analytic` is `True`: real input is transformed
to its analytic signal first, which removes the cross-term between the positive
and negative halves of the spectrum before you start (complex input is used as
given; an `analytic=` passed with it gets a `FallbackWarning`). A smoothing
window must have an odd length, centred on its middle sample: an even int or
array is refused. And the kernel doubles
the apparent frequency, so the physical frequency axis is `k·fs/(2·NF)` — read
the axis the function returns, do not build your own.

`wigner_ville` loops over time samples in Python, so cost grows as `n²`. It is a
transient-analysis tool: 512 samples is comfortable, 50 000 is not.

### Cepstra

`cepstrum` is `irfft(log|rfft(x)|)` — the real cepstrum, useful for picking
echo delays and sub-bottom layer spacings, and **not** invertible, because
taking the magnitude throws the phase away. The mechanism is worth stating,
because it is what tells you how to read the axis: the log turns the channel's
convolution into a sum, an echo at delay `τ` ripples `log|X(f)|` with period
`1/τ`, and the inverse transform turns that ripple into a peak at quefrency `τ`.
Convolve a source with `δ(t) + 0.6·δ(t − τ)` and the peak lands exactly on `τ`.
`lifter` weights the quefrency axis: a positive int keeps the low quefrencies
(spectral envelope), a negative int zeroes them (excitation and echo structure),
and an array is applied element-wise.

`complex_cepstrum` keeps the unwrapped phase and therefore returns a complex
array — the imaginary part is significant, not a rounding artefact, and it is
exactly what `inverse_complex_cepstrum` needs. That pair round-trips to machine
precision, which is what makes homomorphic deconvolution possible: transform,
edit the quefrency domain, transform back.

---

## 5. Gather transforms, and why the inverses and adjoints are free functions

Three duals decompose a `(n_time, n_space)` gather by apparent slowness or
wavenumber. The f-k transform has a standalone inverse; the tau-p and Radon
transforms have standalone adjoints.

| Forward | Returns | Inverse (f-k) / adjoint (tau-p, Radon) |
|---|---|---|
| `fk_transform(data, sample_rate, dx, *, nperseg=None, noverlap=None, window='boxcar', nfft=None, scaling='density', axis=None)` | `FKResult(frequencies, wavenumbers, power, spectrum)`, carrying `.scaling` (`'density'` or `'raw'`, the `scaling=` passed) and `.complex_input` (`True` when the gather was complex; `inverse_fk` then returns a complex gather, else the real part) | `inverse_fk(fk)`, the result whole (a masked spectrum: `fk._replace(spectrum=…)`) |
| `taup_transform(data, sample_rate, dx, *, slownesses=None, n_slownesses=None, p_max=None, x0=0.0, window='boxcar', nfft=None, axis=None)` | `TauPResult(slownesses, taus, panel)`; unset, the axis is 201 slownesses over ±1e-3 s/m (uacpy guidance); `n_slownesses`/`p_max` given with `slownesses` get a `FallbackWarning` | `adjoint_taup(taup)`, the result whole, carrying `.sample_rate`, `.dx`, `.nx`, `.x0` |
| `radon_transform(data, sample_rate, dx, *, moveout, kind, x0=0.0, axis=None)` | `RadonResult(moveout, taus, panel)`, carrying `.kind` and the geometry | `adjoint_radon(R)`, the result whole |

Each forward transform takes the gather `(nt, nx)`; `axis=1` names a
`(nx, nt)` one. With `axis=None` (the default) time is axis 0, and a gather
with ≤ 64 time samples and more traces warns that it reads as `(nx, nt)`.
`window='boxcar'` is no taper, and `None` selects that default.

`radon_transform` scans the two curved moveout families, named by `kind`
(no default): `'parabolic'` (`t = τ + q·x²`, `moveout` a curvature in s/m²)
and `'hyperbolic'` (`t = √(τ² + (x/v)²)`, a velocity in m/s). The linear
family `t = τ + p·x` (slowness in s/m) is the slant stack `taup_transform`
computes, and `kind='linear'` is refused with that pointer.

The transforms are the published ones: the slant stack of Claerbout (1985,
*Imaging the Earth's Interior*, §5.2 eq. 6) and Yilmaz (2001, *Seismic Data
Analysis*, §6.3 eq. 6-4b) — the τ-p plane-wave decomposition of Stoffa et al.
(1981) — computed as Beylkin's (1987) fast discrete Radon transform; the
hyperbolic velocity stack of Thorson & Claerbout (1985) and the parabolic
moveout of Hampson (1986, eq. 10), in Yilmaz's discrete forms (§6.4); the f-k
transform with Yilmaz's kernel `exp(−iωt + ikx)` (App. A eq. A-40), whose
density is Blake's wavenumber-frequency spectrum (*Mechanics of Flow-Induced
Sound and Vibration*, vol. 1, §2.7.2). The slant stack's alias bound
`|p| ≤ 1/(2·f·Δx)` is the trace-spacing criterion of Milkereit, Mooney &
Kohler (1985). The least-squares inverses those papers develop are not
computed.

**The design rule: an inverse or adjoint is a free function that takes the forward
result whole, never a method on it.** There is no `fk.inverse()`:
`inverse_fk(fk)`, `adjoint_taup(r)`, `adjoint_radon(R)`, `inverse_stft(S)` and `inverse_cwt(W)`
read the coefficients and the geometry the forward call recorded on its result
(`sample_rate`, `dx`, `nx`, `x0`; Radon's `kind`; the STFT's segmentation; the
CWT's `wavelet`, `w0`, `order`), so nothing is re-typed and a wrong `dx` or `x0` cannot misplace the
back-projection. A gather transform is almost never an end in itself; you run
it *in order to* edit the coefficients and come back, and an edited panel goes
back through `_replace`, which keeps the geometry:
`inverse_fk(fk._replace(spectrum=masked))`. `unwarp_signal` and
`inverse_complex_cepstrum` take their forward results the same way.

`inverse_fk` is a true inverse and round-trips to machine precision: a real
gather comes back real, a complex (analytic or baseband) one complex.
`adjoint_taup` and `adjoint_radon` are adjoints — back-projections, not
inverses — so a round trip comes back *filtered*, not scaled. On the slant
stack the filter is a gain of about `1/(|f|·Δx·Δp)` on a uniform slowness axis
of step `Δp`: the adjoint pair `R*R` of Beylkin (1987) eq. (1.2)–(1.3), whose
sums carry the `Δx` and `Δp` weights uacpy's do not. Low frequencies come back
amplified relative to high ones, so no single scalar restores the amplitudes.
What restores them is the rho filter — each panel trace's spectrum multiplied
by `|f|·Δx·Δp` before the back-projection (`|f|` itself is the rho filter, and
`Δx·Δp` puts back the weights the sums leave out; Claerbout 1985, *Imaging the Earth's
Interior*, §5.2 eq. 15; Yilmaz 2001, *Seismic Data Analysis*, §6.3), exact
only in the limit of an unbounded aperture and slowness range; uacpy does not
apply it. The curved Radon families need a more involved rho-type filter
(Claerbout 1985 §3.5). Do not read the filtered round trip as a bug.

### Filtering between the two

```python
from uacpy.acoustic_signal import fk_transform, inverse_fk

# gather: (n_time, n_depth) from a Bellhop TIME_SERIES run on a 64-element
# vertical array at 1 km; dz is the element spacing.
fk = fk_transform(gather, fs, dz)
frequencies, wavenumbers, power, spectrum = fk

kk, ff = np.meshgrid(wavenumbers, frequencies)
mask = np.ones_like(power)
mask[(ff > 0) & (kk < 0)] = 0.0
mask[(ff < 0) & (kk > 0)] = 0.0
down = inverse_fk(fk._replace(spectrum=spectrum * mask))
fig, ax = fk.plot(reference='peak', dynamic_range_dB=40.0, sound_speed=1500.0)
uacpy.Field(data=down.T, coords={'depth': depths, 'time': times}).plot()
```

![f-k filtering round trip](figures/signal_fk_filter.png)

The gather (top left) is a criss-cross: some events arrive later at deeper
phones, some earlier. In f-k (top right) they separate into the two
half-planes, the coherent energy falling inside the 1500 m/s sound cone that
`sound_speed=1500.0` draws (`draw_sound_cone` on an axes of your own). What lies outside it is spatial leakage, 27 dB or
more below the peak: horizontal bands at the frequencies where the gather is
strongest. The 64-element aperture ends abruptly, a rectangular window in
depth whose sidelobes spread each frequency across k; a Hann taper over the
phones takes the leakage down to −50 dB, at the price of the edge phones'
signal.
Muting the hatched quadrant and inverting gives a panel (bottom left) in which
every event dips the same way — later with increasing depth, which is a
down-going wave. Subtracting it from the original leaves the complement (bottom
right), where every event arrives *earlier* at deeper phones. One transform,
one mask, one inverse.

**Sign convention.** `wavenumbers` is the **angular** wavenumber `k = 2πν` in
rad/m, matching the `k = ω/c` convention the propagation models use, so a wave
of speed `c` lies on the line `ω = c·k`. A linear event `t = t₀ + p·z` maps to
`k = +2πf·p`, so for `f > 0` the down-going half (`p > 0`, later at greater
depth) is `k > 0`. Muting `k < 0` for `f > 0`, and its conjugate `k > 0` for
`f < 0`, is what keeps the down-going field. Forget the conjugate quadrant
and the mask breaks the panel's conjugate symmetry; for a real gather
`inverse_fk` returns the real part of the inverse, which is the inverse of the
masked spectrum's Hermitian part: the down-going field plus half the up-going
one, a real panel that looks plausible.

**Units.** `power` is in one of two scalings, and the result says which in
its `scaling` attribute (a fifth tuple element would have changed every
four-wide unpack for one flag the plotter reads). With the default
`scaling='density'` it is a two-sided density in `x²` per `Hz·rad/m`,
`ΣP·Δf·Δk = ⟨x²⟩`, so for a pressure record the unit is Pa²·m/(Hz·rad) and
`scaling` reads `'density'`. With `scaling='raw'` it is the raw `|FK|²` of the
windowed, zero-padded FFT: it grows with the record (`ΣP = Σx²·NF·NX` for a
boxcar with no padding), carries no physical unit, and `scaling` reads
`'raw'`.
`plot_fk(result)` labels the colour axis from that attribute — "PSD (dB re
1 µPa²·m/(Hz·rad))" for a density, "|FK|² (dB re 1 µPa², unnormalised)" for
the raw panel — and with bare arrays `scaling=` must state it. Its
`wavenumber_unit='cycles/m'` draws the abscissa as `ν = k/2π`; a density is
then multiplied by 2π so that `ΣP·Δf·Δν` is still `⟨x²⟩` and the label reads
Pa²·m/Hz, while a raw panel is left as it is.

**Invertibility is a property of how you called the forward transform.**
`fk_transform` with `nperseg=None` (the default) uses the whole record as one
segment and returns that segment's complex panel in `spectrum`. Set an
`nperseg`/`noverlap` pair that fits more than one block and it Welch-averages
`|FK|²` across them — a far better power estimator, since a single-snapshot f-k
panel is inconsistent — but an averaged power panel has no single phase, so
`spectrum` comes back `None`. A setting that still yields a single block keeps
the phase and stays invertible: on a 256-sample record `nperseg=200` returns a
panel, `nperseg=128` returns `None`. Ask `inverse_fk` to invert a `None` and it
says so explicitly rather than guessing:

```
ConfigurationError: inverse_fk: spectrum is None — an f-k panel averaged over
more than one segment has no phase and cannot be inverted. Re-run fk_transform
with nperseg=None for an invertible spectrum.
```

Decide up front whether you are estimating power or filtering.

---

## 6. From arrivals to a received signal

| Call | Returns | Use |
|---|---|---|
| `impulse_response(amplitudes, delays, *, sample_rate, n_samples=None, fractional=True)` | `(t, h)` | discrete arrivals → channel IR |
| `simulate_reception(amplitudes, delays, *, source_waveform, sample_rate)` | `(t, received)` | transmit waveform convolved with that IR |
| `apply_impulse_response(h, *, source_waveform, sample_rate, t_start=0.0, axis=-1)` | `(t, y)` | a waveform through sampled taps: the linear convolution, `N + M − 1` samples from `t_start` (the time of `h[0]`), by FFT overlap-add; `h` may be a block of cells |
| `apply_impulse_response_blocks(h, blocks, *, block_size=None, axis=-1)` | generator | the same, for a signal that arrives in blocks: overlap-add in `O(block + M)` memory, the blocks concatenating to the in-memory result |
| `impulse_response_from_transfer_function(H, *, frequencies, sample_rate, t_start=0.0, n_samples=None, axis=-1)` | `(t, h)` | one-sided `H(f)` → real taps at exactly `sample_rate`, the record starting at `t_start` (one per cell for an N-D `H`) |
| `synthesize_time_series(H, *, frequencies, source_waveform, sample_rate, t_start, window='boxcar', axis=-1)` | `(t, p)` | `H(f)` and a transmitted waveform → the received pressure signal at exactly `sample_rate`; `t_start` required |
| `channel_response(h, sample_rate=None, *, nfft=None)` | `ChannelResponse` `(f, H)` | complex IR (or a `ChannelTaps`) → two-sided `H(f)`, complex; `sample_rate` required for array taps, a `ChannelTaps` brings its own; `.plot()` draws `\|H\|` in dB |
| `transfer_function_from_impulse_response(h, sample_rate, *, t_start=0.0, band=None, frequencies=None, axis=-1)` | `(f, H)` | real IR → one-sided `H(f)`; given the grid `h` was synthesised on as `frequencies=`, the exact inverse of `impulse_response_from_transfer_function` on any grid, except a line on the Nyquist frequency (it keeps only the cosine; an odd-length record refuses a grid ending there) |
| `arrival_transfer_function(frequencies, amplitudes, delays, *, delays_imag=None, phases=None, phase_offset=0.0, trace_frequency=None, absorption=None)` | `H(f)` | a sparse arrival list → its transfer function; `trace_frequency` and `absorption` scale the `Im τ` absorption to each `f` by the law |
| `arrival_grid_transfer_function(frequencies, cells, *, phase_offset=0.0, trace_frequency=None, absorption=None)` | `H(i, j, f)` | the same at every receiver of a grid (`cells[i][j]`, one arrival list per receiver); a cell whose arrival list is empty is 0, the empty sum — what `Arrivals.transfer_function()` and Bellhop's BROADBAND sum (Bellhop then NaNs its `r = 0` cells, which it never evaluates) |
| `arrival_impulse_response(amplitudes, delays, *, sample_rate, delays_imag=None, phases=None, phase_offset=0.0, trace_frequency=None, absorption=None, t_start=None, n_samples=None, band=None)` | `(t, h)` | a sparse arrival list → its real taps at exactly `sample_rate`: the taps of `arrival_transfer_function` (each path's phase and its absorption at every frequency), the in-phase part of every path built on a record of its own about it (8193 samples at most, so a list costs its arrivals, not its span) and the quadrature part rotated once on the whole record, which keeps the delay span (at least 256 samples) either side and is tapered to zero. A finite record cannot rotate a path's phase below about one over that margin (188 Hz at 48 kHz for a lone arrival); `simulate_arrival_reception` can. An arrival outside a stated record (`t_start=`, `n_samples=`) is left out, with a warning naming its share of the energy; a stated record closer to its arrivals than the margin is built padded to the margin and cut back, so its taps are the response's own samples |
| `arrival_grid_impulse_response(cells, *, sample_rate, phase_offset=0.0, trace_frequency=None, absorption=None, t_start=None, n_samples=None, band=None)` | `(t, h)` | the same at every receiver of a grid, zeros where a cell's arrival list is empty — what `Arrivals.impulse_response()` wraps |
| `broadband_loss(H, weights=None, *, axis=-1)` | dB | Ainslie Eq. 11.46 — the loss a signal with bandwidth actually suffers |
| `truncate_response(H, *, frequencies, duration, origin='peak', window='boxcar', axis=-1)` | `H(f)` | keep only the paths within ±`duration` of the response centre; `'boxcar'` (the default, which `None` selects) is the rectangular gate, `'hann'` the tapered one |
| `rms_delay_spread(delays, powers)` | s | energy-weighted spread of a power delay profile |
| `energy_support(delays, powers, fraction=0.999)` | s | delay span holding that share of the energy — what a synthesis window has to cover |
| `synthesis_band(delays, powers, *, bandwidth, fc, output_duration=None, energy_fraction=None, margin=None, t_start=None, reduction_speed=None, ranges=None)` | Hz | the frequency grid that synthesises the profile un-aliased: a record of `margin × energy_support` (unset `margin` 1.2, uacpy guidance) or `output_duration` (a `margin` given with it gets a `FallbackWarning`: it is not used), never shorter than `1/bandwidth`; `t_start='reduced', reduction_speed=c, ranges=r` budgets each range's own record on `t − |r|/c` (Jensen et al. sect. 8.2.1.3, eq. 8.15), the reduced delays plus the record's lead; warns with the fold when the record does not reach the last arrival (`Arrivals.synthesis_band` wraps it) |
| `received_amplitudes(frequency, amplitudes, *, delays_imag=None, phases=None, trace_frequency=None, absorption=None)` | complex | what each arrival delivers, `\|A\|·exp(e)·exp(i·phase)` with the `Im τ` absorption applied (`Arrivals.received_amplitudes` wraps it) |
| `remove_delay(H, frequencies, delay, *, axis=-1)` | `H(f)` | `H·exp(+2πi·f·τ)`: advance a transfer function by a known delay, magnitude untouched (`Field.remove_delay` wraps it) |
| `spectral_centroid(frequencies, weights, *, axis=-1)` | Hz (one per channel for N-D `weights`) | the weighted mean frequency, the plain mean for zero weights — the frequency a band-collapsing reducer pins |
| `coherence_bandwidth(delays, powers, *, convention=None, factor=None)` | Hz | `1/(k·τ_rms)`; unset, `convention='inverse_spread'` (`k = 1`); `convention` and `factor` together are refused |
| `channel_regime(delays, powers, symbol_rate, *, convention=None, factor=None, rolloff=0.0)` | `ChannelRegime` | flat or frequency-selective at that symbol rate |
| `COHERENCE_BANDWIDTH_FACTORS` | `{name: k}` | the named `k` those two read (`convention=`): `'inverse_spread'` 1, `'rappaport_0.5'` 5, `'rappaport_0.9'` 50 |
| `uniform_frequency_step(frequencies)` | Hz | the `df` of a uniform ascending grid, or a refusal — what every `H(f)` → time route asks first |
| `simulate_arrival_reception(amplitudes, delays, *, source_waveform, sample_rate, trace_frequency=None, delays_imag=None, phases=None, absorption=None, output_duration=None, t_start=None, …)` | `(t, received)` | a reception from a sparse arrival list **with** the carrier rotation and the volume absorption of `Im τ` (traced at `trace_frequency`, required when `delays_imag` holds a non-zero value) applied at every frequency of the waveform, the rotation taken on the waveform's Hilbert transform (exact down to its lowest frequency) |
| `simulate_arrival_grid(cells, *, source_waveform, sample_rate, trace_frequency=None, output_duration=None, t_start=None, phase_offset=0.0, fractional=True, absorption=None)` | `(t, traces)` | the same reception at every receiver of a grid (`cells[i][j]`, one arrival list per receiver) on ONE window spanning the whole grid's arrivals; a cell whose arrival list is empty is silent |
| `delayandsum(rcv_arrivals, *, source_waveform, sample_rate, trace_frequency=None, …)` | `(t, received)` | `simulate_arrival_reception` of one receiver's `.arr` record (the reader's dict), the Acoustics-Toolbox `delayandsum.m` name |
| `uacpy.comms.pulse_shaped_taps(amplitudes, delays, symbol_rate, *, pulse='rc', rolloff=0.25, sps=1, span=8)` | `ChannelTaps` (`.taps` on `.delays`) | arrivals laid down through the modem's own pulse; in `uacpy.comms`, not here |
| `fractional_delay_taps(frac, half_len=8, beta=8.0)` | `2·half_len` taps | the sub-sample kernel `impulse_response` places arrivals with (`simulate_reception` through it) |

`fractional=True` places each arrival with a windowed-sinc fractional-delay
kernel (Kaiser `β = 8`, 8 taps each side, normalised to unit DC gain), so a
delay is not quantised to the sample grid; `False` snaps to the nearest sample.

The kernel is what keeps the arrival's **level** right, not just its timing. A
two-tap linear split — the obvious way to straddle a sub-sample delay — is not
a fractional delay at all: its response `|(1-frac) + frac·e^{-jω}|` is a
lowpass whose attenuation depends on `frac`, −3.0 dB at `f/fs = 0.25`, −10.2 dB
at 0.40, and a full null at Nyquist for `frac = 0.5`. Two arrivals a
propagation model reports as equal would then come back differing by up to
10 dB, decided by the sub-sample part of their travel times — at the right
time, at the wrong level. The windowed sinc is flat to ~0.01 dB below
`f/fs = 0.35` and rolls off above it (worst fractional delay: −0.58 dB at 0.40,
−4.1 dB at 0.45, −11 dB at 0.48), so keep the signal's band below `0.35·fs`
with these taps; `arr.impulse_response(sample_rate=fs)` (below) holds the band up to the
Nyquist frequency.

An arrival sitting within 8 samples of either end of the response has its
kernel truncated, which moves its amplitude in **either** direction (measured
+1.04 dB for an arrival half a sample from the end). That warns; lengthen
`n_samples`, or pass `fractional=False` to quantise instead.

`amplitudes` may be complex, in which case `h` is too: the complex
tap-delay line the comms equalisers and `comms.multipath_channel` consume.
A model's arrival list goes through the arrival family instead, flat to the
Nyquist frequency, each path's phase and its volume absorption applied at
every frequency of the waveform:

```python
from uacpy.acoustic_signal import simulate_arrival_reception

arr = Bellhop(n_beams=6000, launch_angles_deg=(-60.0, 60.0)).run(
    env, source, point, run_mode=RunMode.ARRIVALS)

t, rx = simulate_arrival_reception(
    arr.amplitudes, arr.delays, delays_imag=arr.delays_imag,
    phases=arr.phases, trace_frequency=arr.f0, absorption=arr.absorption,
    source_waveform=tx, sample_rate=fs)
```

`arr.received_amplitudes` is each path's complex amplitude with its volume
absorption applied at the frequency the arrivals were traced at — the
complex tap of `impulse_response` / `simulate_reception`, for a band below
`0.35·fs`; `arr.amplitudes` is the geometric column, lossless water, which
can rank the paths wrongly by tens of dB at high frequency. For a band wide
enough that the
absorption changes across it, `arr.impulse_response(sample_rate=fs)` builds the real
passband taps from the arrival transfer function on the record's own `rfft`
grid — each path's phase and its absorption at every frequency — and
`.apply(source_waveform=tx, sample_rate=fs)` plays the waveform through them
(see "Long signals" below); `arr.synthesize_time_series(source_waveform=tx,
sample_rate=fs)` does the same for every receiver and places the receptions on
one clock for the whole grid.

[`Arrivals`](results.md#7-the-other-result-types) carries exactly what these
functions want — the complex `received_amplitudes` and the `delays` — which is
why a Bellhop `ARRIVALS` run drops straight in. The same machinery underpins
[`uacpy.comms`](comms.md)'s replay benchmarks.

`channel_response` is the other direction: a complex baseband impulse
response to `H(f)`, two-sided and centred on 0 Hz, because a baseband channel
is not conjugate symmetric and the negative half carries information the
positive half does not. `nfft` defaults to `max(1024, 2·h.size)` — the padding
interpolates between DFT bins and resolves nothing the record length cannot,
and the floor of 1024 is there so a short tap set still draws as a curve.
Magnitude in dB is the caller's, since `20·log10|H|` is `-inf` at a perfect
null and the floor chosen sets how deep the null is drawn. It returns a
`ChannelResponse` `(frequencies, response)` — unpacked as two arrays, or
drawn as `|H(f)|` in dB by its `.plot()` (`plot_channel_response`, which
sets that floor); a `ChannelTaps` is transformed at its own rate,
`channel_response(taps)`.

The two are not exact inverses. Composing them puts a 40-tap real `h` back
with a peak error of 1.8e-4, because the inverse zeroes every bin outside the
band it was handed — Nyquist included, which `channel_response`'s grid reaches
and its does not.

`impulse_response_from_transfer_function` turns a one-sided `H(f)` into the
channel's discrete **taps** at exactly `sample_rate`: the band's sum at
`t_start + n/fs` — an unscaled `irfft` when `frequencies` are multiples of
`fs/n`, the same sum by chirp-z when `fs/Δf` is not whole, and never `H`
interpolated between its samples (only a non-uniform `frequencies` is, with a
warning). Left to itself the record is one `1/Δf` period, sized from the
**spacing** of `frequencies`, not their count — a band-limited `H` therefore
returns a full-band-length response rather than a short one that would wrap
late arrivals back onto early ones. A spacing implying more than 2²² samples
raises instead of allocating; `n_samples` sets the record yourself. `t_start`
is the time of `h[0]`: start the record a little before the first arrival
(`range/c_max` for a model `H`) and it holds only the multipath, not the bulk
delay in leading zeros — on a 5 km channel at 0.25 Hz spacing that delay is
83 % of a record started at 0. An N-D `H` transforms every cell at once along
`axis`, with one `t_start` per cell if they differ. Out of
`[frequencies[0], frequencies[-1]]` the response is **zero**, not
extrapolated: a band-limited model result carries no out-of-band energy, and
holding the edge value would fabricate a DC or high-frequency plateau in the
impulse response.

`synthesize_time_series` answers the other question: the received **pressure
signal** when a waveform goes through `H(f)`. It treats `H` as a spectral
density (`p(t) = 2·Re Σ H·S·e^{2πift}·Δf`, `S` the waveform's exact DTFT on
the axis), places a band whose start is not a multiple of `Δf` exactly, and
returns the waveform itself for `H ≡ 1`, sampled at exactly `sample_rate` —
`fs/Δf` samples a record when that is whole, the next whole number above it
otherwise. It is the array form of
[`Field.synthesize_time_series()`](results.md#6-from-hf-to-pt) — same grid,
same windowing, same warnings — which adds a start time estimated from the
model's range and sound speed. Here `t_start` is required: the record is
`1/Δf` long and periodic, so a model `H` whose arrivals lie past it (range
`r`, arrivals near `r/c`) comes back folded into the record, and nothing in
the trace can show it — `H` sampled every `Δf` is identical for a delay `τ`
and `τ + 1/Δf`. Pass a start a little before `r/c_max`, or `0.0` for an `H`
whose response begins at the emission. A waveform longer than the record is
refused: sampled every `Δf`, its spectrum is that of the waveform folded with
period `1/Δf`. Taps and received signal differ by the density scale
(`sample_rate`) and are not interchangeable.

**Long signals.** The Fourier synthesis holds a waveform only as long as one
record, and the record costs a model solve per `1/record` of band. A
recording minutes long goes through the taps instead:
`apply_impulse_response(h, source_waveform=x, sample_rate=fs, t_start=t[0])`
is the linear convolution (FFT overlap-add, `N + M − 1` samples, nothing
folds), and `apply_impulse_response_blocks(h, blocks)` the same for a signal
that arrives in blocks — a WAV read a piece at a time — in memory set by the
transform block and the response, not by the signal (10 s or 10 min at 48 kHz
through a 0.5 s channel use the same few MB); on one cell of an
impulse-response Field it is `cell.apply_blocks(blocks, sample_rate=fs)`, the
first output sample at `cell.stream_start`. The default transform length
grows with the response, `next_fast_len(max(8·M, 65536))`: Abraham's
overlap-and-add analysis has the optimal FFT size grow with the filter's length
(sect. 4.9.4: 512 for 75 taps, 1024 for 100); the factor 8 and the 65 536 floor
are uacpy guidance, not his numbers.

```python
t, h = impulse_response_from_transfer_function(H, frequencies=f, sample_rate=fs,
                                               t_start=r / c_max - 0.05)
t_rx, rx = apply_impulse_response(h, source_waveform=recording,
                                  sample_rate=fs, t_start=t[0])
```

On a model result the two are one method each:
[`Field.impulse_response(sample_rate=fs)`](results.md#6-from-hf-to-pt) and
`Arrivals.impulse_response(sample_rate=fs)` return every cell's `h`, and
`.apply(source_waveform=, sample_rate=)` convolves.

### 6.0 These take plain arrays

Everything in the table above is a function over arrays. `Arrivals` and
`Field` wrap them — `Arrivals.rms_delay_spread()` is `rms_delay_spread` of
one receiver's delays and arrival powers and nothing more — so a
power delay profile from a chirp sounding, a `.mat` file or another model
reaches the same code:

```python
from uacpy.acoustic_signal import rms_delay_spread, coherence_bandwidth

tau  = np.array([0.0, 3.5e-3, 11e-3, 30e-3])     # measured, from anywhere
pwr  = np.array([1.0, 0.30, 0.096, 0.005])       # |a|**2

spread = rms_delay_spread(tau, pwr)               # s
Bc     = coherence_bandwidth(tau, pwr)            # Hz
```

`powers` is `|a|²`, not the complex amplitudes — a negative entry is refused
rather than squared behind your back.

`simulate_arrival_reception` is the reception `Arrivals`-driven Bellhop
synthesis computes for each receiver (through `simulate_arrival_grid`, the
same machinery over a grid; `delayandsum` unpacks its dict into it). It
differs from `simulate_reception` above in the things that matter for a real
passband channel: it takes a real waveform and rotates it by each arrival's
phase itself (`A_r S(t − τ) − A_i Ŝ(t − τ)`, `Ŝ` the Hilbert transform), it
applies the volume absorption carried in `Im τ` at every frequency, and it
sizes an output window from the arrivals (or takes
`output_duration=`/`t_start=`). `Ŝ` is taken in the frequency domain on a
record padded four waveform lengths either side, and `S` and `Ŝ` go through
the arrival list's in-phase and quadrature taps (each path's `A_r` and `−A_i`
as a band-limited impulse at its delay, with its absorption, built on a
record of its own of 8193 samples about it, so a list costs its arrivals and
not its span: 1000 arrivals over 4 s at 48 kHz take about 1 s) in one
convolution, placed on the window. The phase rotation is the waveform's own,
so it holds at every frequency the waveform has: against the exact product
`X·H` at 48 kHz, a 10 kHz pulse through 20 paths each losing up to about
1 dB at 10 kHz comes back within about 1e-8 of its peak (1e-7 when they lose
up to about 11 dB), a 4-cycle 50 Hz pulse through a lone quarter-turn
arrival within 2e-5; white noise up to the Nyquist frequency through a path on a sample at
phase 0 to rounding, through 3 or 50 paths between samples within 1.4e-3 or
4.4e-3 — the impulses' own kernels near the Nyquist frequency — where
`simulate_reception`'s windowed-sinc kernel, flat only to `0.35·fs`, would
lose the top of the band. An echo the window omits (no sample of its
waveform on it, the window notice counts it) is left out whole, the
precursor and tail of its Hilbert transform with it: the window holds the
echoes it holds, not a remnant of the others. The taps of `arrival_impulse_response` (and
`Arrivals.impulse_response`), which a long recording is played through, are a
finite response and cannot rotate content below about one over their margin
— 188 Hz at the 256-sample least margin at 48 kHz, where the same 50 Hz pulse
comes back 0.55 of its peak off; a waveform with content that low goes
through the reception itself. `simulate_reception` refuses complex amplitudes
on a real `source_waveform` — multiplying a real waveform by `e^{iφ}` is not a phase
rotation — so a complex tap list takes `analytic_signal(tx)` there; it
places arrivals with the windowed-sinc kernel of `fractional_delay_taps`.

`arrival_transfer_function` is the same story for the sum itself. Note that
ray codes put volume absorption in the **imaginary travel time**, not in the
amplitude, so `delays_imag` is what gives a band its absorption slope;
without it the list is lossless. `Im τ` is exact at the frequency the list
was traced at; pass that as `trace_frequency` with the environment's
`absorption` and a Thorp or Francois-Garrison slope is exact across the band
(`α(f)/α(f_t)`); without them the slope is linear in `f`, which is exact only
for a constant dB/λ law. `simulate_arrival_reception` applies the same law to
every frequency of the waveform. And an amplitude there is a **magnitude** —
its sign belongs in `phases` as π. Passing a negative amplitude is
refused: two conventions for its sign would disagree on exactly that input, by
up to 10.7 dB per bin, in silence.

### 6.1 Going back: `h` → `H`

Two calls return a spectrum from an impulse response, and they answer
different questions.

`channel_response` is the **two-sided** view of a possibly-complex `h`: every
bin from `-fs/2` to `+fs/2`, no rotation, no band. Use it to look at a
channel, including the negative frequencies a baseband response has.

`transfer_function_from_impulse_response` is the **inverse** of
`impulse_response_from_transfer_function`: one-sided, band-restricted, and
rotated by `t_start`. It takes `axis=`, so a `(depth, range, time)` block of
responses transforms in one call.

```python
from uacpy.acoustic_signal import (impulse_response_from_transfer_function,
                                   transfer_function_from_impulse_response)

t, h = impulse_response_from_transfer_function(H, frequencies=f, sample_rate=fs)
f_back, H_back = transfer_function_from_impulse_response(h, fs, frequencies=f)
```

`frequencies=f` returns `H` at exactly the grid it was built on, on any grid,
except a line on the Nyquist frequency `fs/2`: a real record holds only the
cosine there, so the inverse returns the real part of `H(fs/2)` (the forward
warns when the line carries an imaginary part), and an odd-length record, which
has no sample at `fs/2`, refuses a grid ending there.
A grid whose first frequency is not a multiple of its spacing (most `linspace`
grids, every default BROADBAND grid) is synthesised with a common bin offset,
so its lines fall between the record's `rfft` bins; the inverse rotates that
offset out and removes the mirror image the real record carries at the
negative frequencies. `band=(low, high)` returns the record's own `rfft` bins
instead, which are the grid only when it starts on a multiple of its spacing.

The rotation is what makes it an inverse rather than merely a spectrum. A
record that starts at `t_start` carries that offset in every sample, so a bare
`rfft` returns `H` multiplied by `exp(+2πi f t_start)` — right in modulus, wrong in
angle, which stays invisible until two of them interfere.

**Two conventions live here, and each is self-consistent.** The pair above is
**unscaled**: `irfft` one way, `rfft` the other, so `H = 1` is a unit-height
sample. `Field.impulse_response` and
[`Field.to_transfer_function`](results.md#6-from-hf-to-pt) use the **density**
convention instead (`taps · fs` out, `rfft · dt` back), because a model's `H`
is a density. Both pairs round-trip to floating point; mixing one half of one
with one half of the other is off by `fs`, **with the phase still exact** — so
a test that checks only angles will not see it.

---

## 7. Active sonar

| Call | Returns | Notes |
|---|---|---|
| `matched_filter(received, replica, *, mode='full', normalize=True, axis=None)` | ndarray | correlates against the conjugated, time-reversed replica; complex input supported; `axis` is the time axis of an array recording, as on `welch` (channels first, lag axis last) |
| `pulse_compression(received, replica, sample_rate, *, normalize=True, axis=None)` | `(lags, compressed)` | the same, with a delay axis in seconds |
| `processing_gain_dB(bandwidth, duration)` | float, dB | `10·log10(B·T)`; `bandwidth` is the **waveform's** bandwidth, not the receiver's, so a CW pulse (`B ≈ 1/T`) correctly returns 0 dB |
| `ambiguity_function(waveform, sample_rate, *, doppler_shifts=None, n_doppler_shifts=None)` | `AmbiguityResult(delays, doppler_shifts, amplitude)` | narrowband `\|χ(τ, ν)\|`, normalised to 1 at the origin; unset, 101 shifts over ±`sample_rate/20` (uacpy guidance); `n_doppler_shifts` given with `doppler_shifts` gets a `FallbackWarning` |
| `cfar_normalize(intensity, *, n_training, n_guard=0, method='cell_averaging', rank=None, axis=None)` | ndarray, the shape of `intensity` | `Y/λ̂`: each cell over the background estimated from `n_training/2` cells either side of it, outside `n_guard` guard cells a side; NaN where the window does not fit; `intensity` is `np.abs(z)**2`, not complex. [CFAR in the sonar guide](sonar.md#cfar-normalising-by-the-background) |
| `cfar_threshold(pf, *, n_independent, method='cell_averaging', rank=None)` | float | the linear threshold `h` on that statistic for a false-alarm probability, in exponential noise, from `n_independent` independent training cells (the equivalent count of an oversampled window, not `n_training`); compare `cfar_normalize(...) > h`. [CFAR in the sonar guide](sonar.md#cfar-normalising-by-the-background) |
| `cfar_loss_dB(pd, pf, *, n_independent, method='cell_averaging', rank=None)` | float, dB | the SNR a CFAR normaliser costs against a known background, for a Gaussian-fluctuating signal, one pulse. [CFAR in the sonar guide](sonar.md#cfar-normalising-by-the-background) |

`normalize=True` divides by the replica energy, so a perfectly matched
unit-amplitude echo compresses to unit peak. Feed both arguments as analytic
signals for bandpass data — `matched_filter` handles complex input, and the
envelope of a real correlation is what you actually want to peak-pick.

### Compressing a chirp back out of a modelled channel

```python
from uacpy.acoustic_signal import (
    lfm_chirp, analytic_signal, make_bandlimited_noise,
    envelope, pulse_compression, processing_gain_dB,
)

fs = 20_000.0
rng = np.random.default_rng(0)
freq_start, freq_end, T = 1000.0, 5000.0, 0.05
_, tx = lfm_chirp(freq_start, freq_end, T, sample_rate=fs)

received = arr.synthesize_time_series(source_waveform=tx, sample_rate=fs)  # a Field
rx = received.data[0, 0] * 1e-6 * 10 ** (180.0 / 20)  # 0 dB source -> Pa at SL 180
_, noise = make_bandlimited_noise(3000.0, 4000.0, rx.size / fs, sample_rate=fs,
                                  psd_level_dB=72.0, rng=rng)
noisy = rx + noise

lags, comp = pulse_compression(analytic_signal(noisy), analytic_signal(tx), fs)
lags = lags + received.times[0]        # the record opens there, not at 0
gain = processing_gain_dB(freq_end - freq_start, T)        # 23 dB
```

![Pulse compression against a modelled channel](figures/signal_pulse_compression.png)

The channel is a real Bellhop solve, not a drawn one: 30 arrivals spread over
290 ms at 3 km. The top panel is what a hydrophone sees — a 50 ms transmission
smeared across six times its own duration and buried at about +3 dB in-band
SNR, with `envelope()` in red. There is nothing in it you could call an arrival.

The bottom panel is the same record after correlation with the replica. The
arrival structure appears inside the Bellhop delay window and nowhere else: the
strongest peaks stand about 26 dB above the median correlation floor that fills
the delay axis on either side. Each spike is resolved to `1/B = 0.25 ms`, and the
processing gain is `10·log10(B·T) = 23 dB` — bought purely by spreading the
same energy over 50 ms of sweep instead of 0.25 ms of pulse. Those two decibel
figures are not the same quantity and only look alike here. Processing gain is
the *ratio* of output SNR to input SNR, not a level you can read off the output
trace; it lands next to the peak-to-floor figure only because this record went
in at about +3 dB.

Note what the resolution buys and what it does not. `1/B` sets how finely two
paths can be told apart; it does not thin out the 30 of them, which is why the
window is a picket fence rather than a handful of clean stems.

### Ambiguity: what a waveform costs you

```python
from uacpy.acoustic_signal import ambiguity_function

doppler = np.linspace(-300.0, 300.0, 121)
delays, dop, chi = ambiguity_function(analytic_signal(lfm), fs, doppler_shifts=doppler)
```

![Ambiguity surfaces](figures/signal_ambiguity.png)

Same band, same duration, two waveforms. The LFM's surface is a knife-edge
ridge through the origin, and it is *straight*: the peak stays within 0.7 dB of
full amplitude all the way to ±300 Hz, but it slides in delay at exactly
−12.5 µs/Hz. That number is `−T/B = −1/(sweep rate)`, and it is the classic
range-Doppler coupling — an LFM never loses a Doppler-shifted echo, it
**mis-ranges** it. At ±300 Hz that is a 3.75 ms bias, fifteen resolution cells.

The HFM's surface is a broad X. Under this narrowband model its response spreads
along both diagonals and loses 13 dB by ±300 Hz, so the picture is not the
"HFM is Doppler-tolerant" story you may be expecting — and that is worth being
precise about. `ambiguity_function` computes the **narrowband** surface, where
Doppler is modelled as a pure frequency shift `exp(j2πνt)`. The HFM's celebrated
tolerance is tolerance to a *time-scale change*, which is what wideband Doppler
actually is and which a frequency-shift kernel does not represent. Read this
figure as what it is: the frequency-shift ambiguity of two waveforms. For a
moving target with a genuine scale factor, simulate the scaling.

The default Doppler span, when you leave `doppler_shifts` unset, is `n_doppler_shifts`
points across ±`sample_rate/20`.

---

## 8. Modal dispersion and warping

| Call | Returns | Notes |
|---|---|---|
| `modal_group_speeds(frequencies, *, k_horizontal)` | m/s, same shape as `k_horizontal` | `dω/dk_r` by finite difference; `frequencies` must be strictly increasing, `k_horizontal` is `(n_freq,)` or `(n_freq, n_modes)` |
| `warp_signal(data, sample_rate, range, sound_speed=1500.0, *, oversample=None, method='sinc')` | `Warped(times, data)`, the forward call's settings on it | `t_w = √(t² − t_r²)`, `t_r = range/sound_speed`; `oversample=None` takes Bonnel et al. (2020) Eqs. (13)–(14), a factor `2·(1 + t_r/t_max)` in (2, 4); a number overrides it (≥ 1, fractional allowed) and the linear round-trip error roughly halves per doubling; `method='sinc'` (default, Bonnel et al. App. C) or `'linear'` (fast) |
| `unwarp_signal(warped)` | `(t, signal)` | back onto the original grid, from the `Warped` result whole (or `warped._replace(data=filtered)`) |

`warp_signal` assumes `data` **starts at the direct arrival** `t_r = range/c`.
Feed it a record that starts earlier and the warp is meaningless; slice first.
The warped axis is not uniformly sampled in the original time, so read the
warped sample rate off `warped.times` rather than assuming it equals
`sample_rate`.

**`range` and `c` are trial parameters, not measurements.** They enter only
as `t_r = range/c`, warp→unwarp cancels it exactly, and the source paper warps
every signal in its tutorial at r = 10 km, c = 1500 m/s while the true ranges
are 5–15 km. The choice the result *is* sensitive to is the time origin, and
its failure is asymmetric: too early and the modes smear across the warped
band and interfere; too late and they sharpen but **mode 1 disappears**.

**Why the default grid is prescribed rather than 1.** The map is expansive, so
a warped axis the same length as the input sits *below* the paper's own
Nyquist bound (Eq. C8) by a factor `1 + t_r/t_max` at every range and rate —
not merely coarse. On white noise over 2–10 kHz and 0.1–20 km the round-trip
error with linear interpolation is 46.5–60.5 % at `oversample=1` against
15.6–20.6 % at the prescription. The default `method='sinc'` (Eq. C12,
Whittaker–Shannon, which the paper advises in App. C) takes that to
0.0036–0.0067 % — but only on the prescribed grid: on the `oversample=1` grid
it is *worse* than linear, because an exact reconstruction faithfully
reproduces the aliased content linear interpolation smooths away. It costs of
order 1500–1700× the time of linear interpolation (0.4 s at 2048 samples,
3.1 s at 8192, growing as the square of the length); pass
`method='linear'` when that time matters more than the error.
`unwarp_signal` reads the choice off the result, so both directions use it.

```python
from uacpy.acoustic_signal import (
    impulse_response_from_transfer_function, warp_signal,
)

# Ideal 100 m isovelocity waveguide, perfectly rigid seabed, receiver at 5 km.
mode_sets = [Kraken().compute_modes(env, uacpy.Source(depths=20.0,
                                                      frequencies=float(f)))
             for f in sweep]
uacpy.Modes.dispersion(mode_sets).plot(n_modes=4)   # phase and group speed

H = Kraken().run(env, uacpy.Source(depths=20.0, frequencies=frequencies),
                 uacpy.Receiver(depths=50.0, ranges=5000.0),
                 run_mode=RunMode.BROADBAND)
_, h = impulse_response_from_transfer_function(
    np.asarray(H.data).ravel(), frequencies=frequencies, sample_rate=fs, n_samples=n)

arrival = h[int(round(trial_range / c * fs)):]
t_warp, warped = warp_signal(arrival, fs, trial_range, c)
fs_warp = 1.0 / float(t_warp[1] - t_warp[0])
```

![Modal dispersion and warping](figures/signal_warping.png)

Left: phase (solid) and group (dashed) speed per mode, `Modes.dispersion`
of Kraken's own mode sets across a 30–70 Hz sweep — the group speed the finite
difference of the wavenumbers between neighbouring sets, the arithmetic of
`modal_group_speeds`. Four modes, because that is how many the 100 m rigid-bottom
guide supports at 30 Hz — mode `m` cuts on at `(2m−1)·c/4D`, giving 3.75, 11.25,
18.75 and 26.25 Hz below 30 Hz. Mode 1 is nearly non-dispersive at 1490–1500
m/s; mode 4 runs at 760 m/s near its cutoff and has still not caught up by
70 Hz. That spread is the dispersion.

Middle: the transient that produces. Each mode traces a curve that starts high
and sweeps down toward its own cutoff (the dotted lines), arriving over nine
seconds of record from a source that was impulsive.

Right: the same transient after `warp_signal`. The curves are now horizontal
lines, each sitting on the cutoff frequency of its mode. That is the whole
trick — `t_w = √(t² − t_r²)` is exactly the change of variable that linearises
ideal-waveguide dispersion, so a single hydrophone can separate modes that
overlap in both time and frequency. From there, mode-by-mode filtering in the
warped domain and `unwarp_signal` back is the standard single-receiver
source-range and geoacoustic-inversion route (Bonnel, Thode, Wright & Chapman,
*Nonlinear time-warping made simple*, JASA **147**(3), 1897–1926, 2020,
doi:10.1121/10.0000937 — the operator is Eqs. (7), (10) and (11) on pp. 1906-1907).

The warping is derived for the **ideal isovelocity** waveguide. On a real
profile the warped modes are, in that paper's words, "not the theoretically
predicted pure tones … but instead are tilted and slightly curved" — still
separable, but no longer sitting as cleanly on the cutoffs as they do here,
which is why the figure uses a rigid bottom and isovelocity water.

---

## 9. Noise synthesis

| Call | Returns | Notes |
|---|---|---|
| `synthesize_noise_from_psd(psd, frequencies, duration=1, *, nfft=65536, sample_rate=None, method='linear', rng=None)` | `(t, x)` | realise a time series matching a target one-sided PSD, at that PSD's absolute level; `sample_rate` defaults to `2·frequencies[-1]`, and `nfft` (any even integer ≥ 4) is used as given |
| `make_bandlimited_noise(fc, bandwidth, duration, *, sample_rate, psd_level_dB=None, ref=1e-6, n_channels=1, rng=None)` | `(t, noise)` | band-limited Gaussian noise: **unit-RMS**, or in **Pa** at an in-band density `psd_level_dB` re `ref²`/Hz |
| `uacpy.comms.awgn(signal, snr_dB, *, reference_power=None, rng=None)` | ndarray | white noise set **relative** to the signal's own power |

**Three questions, three functions.** Noise at a stated SNR relative to a
signal is `awgn` — no units ever enter. Noise at an *absolute* level is one of
the other two: `make_bandlimited_noise` for a flat band, and
`synthesize_noise_from_psd` for any spectrum (a Wenz curve, a measured PSD).
Both absolute doors return pressure in the units of their level, Pa for a
level in dB re 1 µPa²/Hz, which is what every level helper in the package
reads.

`make_bandlimited_noise` passes white noise through a zero-phase 4th-order
Butterworth band and scales it. With `psd_level_dB` the scale uses the
filter's *noise-equivalent* bandwidth (about 0.90 × `bandwidth`), not the
nominal one, so the in-band density lands where you asked rather than half a
decibel off: `psd_level_dB=60` over 8-12 kHz at 48 kHz reads 59.995 dB re
1 µPa²/Hz on a Welch estimate over the middle of the band. `n_channels` draws
independent columns, `(n_samples, n_channels)`, so cross-channel noise
correlation is zero — which is what array-gain claims in
[`arrays.md`](arrays.md) depend on.

Putting a received signal at a source level is a separate multiply, not a job
of the noise function. A record `rx` computed for a 0 dB source (pressure re
1 m, what a model's arrivals give) becomes pressure in Pa at source level `SL`
(dB re 1 µPa² m²) as `rx * 1e-6 * 10**(SL/20)`; add the noise to that.

`synthesize_noise_from_psd` resamples the target onto the FFT-native grid, so
`frequencies` may be uniform, log-spaced or coarse — Wenz curves drop straight in. Use
`method='log'` for anything spanning decades; linear interpolation of a
steep PSD in linear frequency will not track it. Frequencies outside
`[frequencies[0], frequencies[-1]]` are zero. `nfft` is used as given — any
even integer of at least 4, the synthesis bin width being `sample_rate/nfft`;
an odd one is refused, because the last one-sided bin is held real as the
Nyquist bin, which only an even length has.

Pass `rng=np.random.default_rng(seed)` to every one of these for a reproducible
realisation.

Physical noise *models* — Wenz curves, wind, shipping, rain, thermal — are in
[`noise.md`](noise.md). This section is only the synthesis machinery that turns
a spectrum into samples.

---

## 10. System identification — `frf_welch`, `etfe`, `periodic_etfe`, `lsfir`

Four functions estimate a transfer function from one input/output record pair
— or from a 2-D block of them, with `measurements_axis=` naming the axis that
runs over the measurements — and return an `FRFResult`, whose fields are the
response and whose attributes carry what else the method produced:

```python
from uacpy.acoustic_signal import frf_welch, lsfir

result = frf_welch(x, y, sample_rate)            # H1, with coherence
frequencies, transfer_function = result
result.coherence

fit = lsfir(x, y, sample_rate, order='CP')       # the order Mallows' Cp selects
fit.order, fit.impulse_response
fit.plot()                                       # plot_frf: magnitude over phase

block = frf_welch(X, Y, sample_rate, measurements_axis=0)   # rows = measurements
```

| Function | Estimate | Attributes beyond the response |
|---|---|---|
| `frf_welch(x, y, sample_rate, *, estimator='H1', nperseg=None, noverlap=None, measurements_axis=None, **welch_options)` | `'H1'` = `Sxy/Sxx`, minimises output-noise bias; `'H2'` = `Syy/Syx`, minimises input-noise bias. For stationary signals | `estimator`, `coherence` |
| `etfe(x, y, sample_rate, *, measurements_axis=None)` | `rfft(y) / rfft(x)` over the whole record: unbiased, not consistent | — |
| `periodic_etfe(x, y, sample_rate, *, period, measurements_axis=None)` | the ETFE of the records averaged over whole periods | — |
| `lsfir(x, y, sample_rate, *, order, n_samples=None, max_order=4096, stop_count=50, nperseg=None, measurements_axis=None)` | a least-squares FIR fit; `order` is the FIR order or a criterion — Akaike's `'AIC'` (`log V + 2m/N`), Schwarz's `'BIC'` (`log V + m·log N/N`), Akaike's `'FPE'` (`V·(N+m)/(N−m)`), or Mallows' `'CP'` — on the fit's loss `V`, the mean squared residual over the `N` samples, for `m` taps | `impulse_response`, `order`, `criterion`, `rcond`, `information_matrix`, `information_vector` |

Every attribute a method does not produce is `None`, and `method` names the
estimator that ran. Given a criterion, `lsfir` searches FIR orders up to
`max_order`, stopping early after `stop_count` consecutive non-improvements;
`order` is the one it settled on and `criterion` the criterion, which is `None`
when the order was given (`max_order` 4096 and `stop_count` 50 are uacpy
guidance). Unset, `lsfir`'s `nperseg` — the grid its response is evaluated
on — is the segment `frf_welch` derives for the same record, 8192 samples or
the whole record when shorter, so the two line up bin for bin. Draw a result with `.plot()`, the coherence with
`plot_coherence(result)` (a `frf_welch` result carries one), and a fit's
normal equations with `plot_lsfir_diagnostics(fit)` (an `lsfir` result; both
also take the arrays, named as the result's attributes).

`FRF` holds one of them as a configuration, set once and run on each record
pair or 2-D block of measurements it is given:

| Constructor | Default | Meaning |
|---|---|---|
| `method` | `'welch'` | `'welch'` (`frf_welch`), `'etfe'`, `'periodic_etfe'` (`periodic_etfe` over periods of `period` samples), `'lsfir'` (`lsfir`) |
| `estimator` | `None` (`'H1'`) | the `frf_welch` estimator |
| `order` | `None` (`512`, uacpy guidance: one fit at a fixed length, where a criterion fits order after order up to `max_order`; no source sets an FIR order apart from the system measured — see *Match the FIR order* below) | the `lsfir` order — **or** an order-selection criterion |
| `period` (keyword) | `None` | the excitation period in samples that `'periodic_etfe'` requires (its rfft grid is the result's); refused under another method |
| `max_order`, `stop_count` (keywords) | `None` (`lsfir`'s `4096`, `50`) | the `lsfir` criterion search's bounds |
| other keywords | `frf_welch`'s | Welch options, as on `frf_welch`; `nperseg` is also the `'lsfir'` grid (unset, `frf_welch`'s: 8192 samples, or the whole record when shorter) |

A setting the chosen `method` does not read is refused, naming the method that
reads it, as `period=` is: `estimator` and the Welch options are `'welch'`'s
(`nperseg` also `'lsfir'`'s), `order` is `'lsfir'`'s, and `max_order` /
`stop_count` are read only by an `'lsfir'` order criterion.

`compute(x, y, sample_rate)` returns an `FRFResult`, the chosen function's (a 2-D block goes to it with `measurements_axis=0`). Given a 2-D block of rows, the measurements' spectra are
averaged first and the transfer function formed from the averages, as a
two-channel analyser does (Jacobsen & Juhl, App. B.6.2 and B.7.3):
`Σ X*·Y / Σ |X|²` for `'etfe'` and `'periodic_etfe'`, H1 or H2 and the coherence from
the averaged Welch spectra for `'welch'`. The mean of the records' ratios
`Y/X` is not that estimate — on 40 noisy white-noise records of a 4-tap FIR its
worst bin erred by up to 9.8 where the averaged spectra erred by 0.26
(measured). For `'lsfir'` the result is the mean of the measurements' FIR
responses, and each `'lsfir'` attribute is a tuple with one entry per
measurement: fits of different orders have no mean.

**Every setting is the constructor's.** `compute` takes the records and their
sample rate only, so every result from one `FRF` comes from the same estimator
and settings; another configuration is another `FRF`. Read the settings back
off the object, and what the run found off its result:

```python
>>> frf = FRF(method='lsfir', order='CP')
>>> result = frf.compute(u, y, 1000.0)
>>> result.order                        # what the search settled on
6
>>> frf.order                           # the constructor's value
'CP'
```

**Match the FIR order to the band you excite.** `lsfir` fits through the
normal equations `X.T @ X`, whose condition number is the square of the design
matrix's, so an order longer than the excited band can support makes the system
numerically singular: a 100 Hz - 20 kHz sweep at `sample_rate=48000` does it at
order 512, `FRF`'s default `order`. `lsfir` solves such a system for its
minimum-norm impulse response and warns, naming the order; the result's `rcond`
carries the reciprocal condition number the fit came out of, and a value at or
below `2.2e-16` means the frequency response is undetermined wherever the input
carries no energy. Lower the order, or excite the whole band up to Nyquist.

---

## 11. Gotchas

**Nothing here is on `uacpy.*`.** Import from `uacpy.acoustic_signal`.

**A density and an exposure are computed differently, on purpose.** Welch
detrends the constant component of every segment, tapers it and overlaps the
segments under `scaling='density'` (so a density's DC bin is suppressed, and
every bin carries the window). An exposure turns detrending and overlap off and
takes a boxcar window, because that is the only way the summed bins equal the
record's energy exactly (Parseval) — which is why `sound_exposure` has no
`window=` argument at all, rather than quietly returning a number a window
factor below the energy that passed the sensor.

**A band level is not a density level.** They differ by `10·log10(bandwidth)`,
which for decidecade bands is proportional to the centre frequency. See
[§3](#3-spectra-levels-and-bands).

**`analytic_signal` refuses complex input.** The Hilbert representation is
defined for a real signal; handing it something already analytic is a mistake
the function will not guess its way past. Same for `cepstrum` and
`complex_cepstrum`.

**The spectral estimators default to 8192-sample segments** (uacpy
guidance). That is right for a long soundscape record and far too long for a
transient. `welch`, `spectrogram`, `stft` and `frf_welch` left unset take the
whole record when it is shorter than 8192 samples, so a short signal comes
back as a single frame; a given `nperseg` longer than the record is refused.
Set `nperseg` deliberately.

**An f-k panel is invertible only when it came from one segment.** Setting
`nperseg` so that more than one block fits buys a consistent power estimate and
costs you `spectrum`, which comes back `None`. See
[§5](#5-gather-transforms-and-why-the-inverses-and-adjoints-are-free-functions).

**`adjoint_taup` and `adjoint_radon` are adjoints, not inverses.** A round trip
comes back filtered — on the slant stack by a gain of about `1/(|f|·Δx·Δp)` —
so no scalar gives the amplitudes back (see
[§5](#5-gather-transforms-and-why-the-inverses-and-adjoints-are-free-functions)).
`inverse_fk` is the exact one.

**`wigner_ville` cross-terms are real output, not artefacts to be ignored.**
Every pair of components contributes one, at their midpoint. If you need a
picture you can hand to someone else, smooth it and accept the resolution loss.

**`ambiguity_function` is the narrowband surface.** Doppler is a frequency
shift in that model, not a time-scale change. Do not read wideband Doppler
tolerance off it.

**`warp_signal` wants a record starting at the direct arrival**, and the warped
time axis it returns is not sampled at the input rate. Take `fs_warp` from
`t_warp`.

**Seed your generators.** `make_bandlimited_noise`, `synthesize_noise_from_psd`
and `uacpy.comms.awgn` all take `rng=`. Without
it a figure or a test is irreproducible.

---

## 12. Where this connects

- **Getting a record to process** — [results](results.md) for `Field`,
  `Arrivals` and the `H(f) → p(t)` path; [Bellhop](../models/bellhop.md) for
  arrivals and time series; [SPARC](../models/sparc.md) for `p(t)` natively.
- **Drawing any of it** — [plotting](plotting.md); every estimator on this page
  has a matching `plot_*` in `uacpy.plot`.
- **Arrays** — [array processing](arrays.md) for beamforming, MVDR and MUSIC,
  which live in `uacpy.acoustic_signal` (sub-module `beamforming`) beside this
  page's estimators.
- **Sonar** — [sonar](sonar.md) for the sonar equation, detection theory and
  matched-field processing; this page supplies the waveform and the
  processing gain that feed it.
- **Communications** — [comms](comms.md), which builds on `impulse_response`
  and `apply_impulse_response` (its tap channels) and the coded sequences
  here.
- **Noise** — [noise](noise.md) for the physical spectra that
  `synthesize_noise_from_psd` realises.
- **Geometry and water** — [environment](environment.md),
  [source and receiver](source-receiver.md).
- **Files** — [I/O](io.md) for reading recorded data in;
  [utilities](utilities.md) for the rest.

Every figure on this page is generated by
[`docs/figure_scripts/signal.py`](../figure_scripts/signal.py); the snippets
above are condensed from it, so the script is the authoritative figure code.

---

**See also:** [guide index](../README.md) · [array processing](arrays.md) ·
[sonar](sonar.md) · [reference](../../DOCUMENTATION.md)
