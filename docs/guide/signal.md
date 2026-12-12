# Signal processing

`uacpy.acoustic_signal` works on waveforms held as NumPy arrays: it
makes source pulses, measures spectra and band levels, draws time-frequency
pictures, turns a modelled channel into a received signal, and compresses,
warps or filters what comes back. The functions are documented on the signal reference pages, from
[signal generation](../reference/signal/generate.md) to
[frequency-response estimation](../reference/signal/frf.md).

<!-- figure-script: signal.py -->
## Make a source waveform

A generator returns the samples, the first at 0 s; a pulse defined on a time
axis takes the axis instead.

```python
import numpy as np
from uacpy import acoustic_signal as sig
from uacpy.plot import plot_waveform

fs = 8000.0
lfm = sig.lfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)
hfm = sig.hfm_chirp(200.0, 1200.0, 0.10, sample_rate=fs)
burst = sig.tone_burst(400.0, 8, sample_rate=fs)
t = np.arange(lfm.size) / fs
ricker = sig.ricker_wavelet(t, 200.0)
chips = sig.m_sequence(6)                      # 63 chips of ±1
plot_waveform(lfm, fs, time_unit='ms')
```

![The 200 to 1200 Hz LFM chirp against time, 100 ms](figures/signal_waveform.png)

<!-- figure-script: signal.py -->
## Measure a spectrum and its band levels

{py:func}`uacpy.acoustic_signal.welch` estimates the power spectral density of
a pressure record, in Pa²/Hz; {py:func}`uacpy.acoustic_signal.band_levels`
sums it into decidecade bands. The record here is noise drawn to a target
spectrum by {py:func}`uacpy.acoustic_signal.synthesize_noise_from_psd`.

```python
import numpy as np
from uacpy.acoustic_signal import synthesize_noise_from_psd, welch, band_levels

rng = np.random.default_rng(0)
f_target = np.logspace(np.log10(10.0), np.log10(10_000.0), 200)
level_dB = 100.0 - 17.0 * np.log10(f_target / 100.0)
level_dB += 12.0 * np.exp(-0.5 * ((np.log10(f_target / 300.0)) / 0.02) ** 2)
target = 1e-12 * 10.0 ** (level_dB / 10.0)          # Pa²/Hz

fs = 25_000.0
x = synthesize_noise_from_psd(
    target, f_target, duration=30.0, sample_rate=fs, method='log',
    rng=rng)
frequencies, power = welch(x, fs, nperseg=32768)
band = (frequencies >= 20.0) & (frequencies <= 11_000.0)
bands = band_levels(power[band], frequencies=frequencies[band])
```

```{image} figures/signal_levels.png
:alt: Welch spectrum of the synthesized noise against its target, and its decidecade band levels
:width: 100%
```

Long records have their level distribution in
{py:func}`uacpy.acoustic_signal.probabilistic_welch`, and band exposure over
time in {py:func}`uacpy.acoustic_signal.sound_exposure`.

## See a signal in time and frequency

A spectrogram, a wavelet scalogram, a Wigner-Ville distribution and the
instantaneous frequency of the same chirp.

```python
fs = 8000.0
sweep = sig.lfm_chirp(200.0, 1600.0, 0.20, sample_rate=fs)
sig.spectrogram(sweep, fs, nperseg=256, noverlap=240).plot(
    reference='peak', dynamic_range_dB=35.0)
scalogram = sig.cwt(sweep, fs)
f_w, t_w, W = sig.wigner_ville(sweep, fs)
f_inst = sig.instantaneous_frequency(sweep, fs)
print(scalogram.coefficients.shape, W.shape, round(float(np.median(f_inst))))
```

## Model a channel

A propagation model gives the multipath: Bellhop in `ARRIVALS` mode returns
the amplitude and delay of every path to a receiver.

```python
import uacpy
from uacpy.models import Bellhop, RunMode

env = uacpy.Environment(
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(sound_speed=1650.0, density=1.8,
                                    attenuation=0.6))
source = uacpy.Source(depths=25.0, frequencies=3000.0)
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
arr = Bellhop(n_beams=6000, launch_angles_deg=(-60.0, 60.0)).run(
    env, source, point, run_mode=RunMode.ARRIVALS)
print(arr.delays.min(), arr.delays.max())
```

<!-- figure-script: signal.py -->
## Send a pulse through it and compress it

{py:meth}`uacpy.Arrivals.synthesize_time_series` places a copy of the chirp on
every arrival; {py:func}`uacpy.acoustic_signal.pulse_compression` correlates
the noisy record with the chirp, and its output is the channel's impulse
response, resolved to the inverse of the bandwidth.

```python
from uacpy.acoustic_signal import lfm_chirp, make_bandlimited_noise
from uacpy.acoustic_signal import analytic_signal, pulse_compression
from uacpy.acoustic_signal import processing_gain_dB

rng = np.random.default_rng(0)
fs = 20_000.0
freq_start, freq_end, T = 1000.0, 5000.0, 0.05
tx = lfm_chirp(freq_start, freq_end, T, sample_rate=fs)

received = arr.synthesize_time_series(source_waveform=tx, sample_rate=fs)
t_rx = received.times
rx = received.data[0, 0]
clean = rx * 1e-6 * 10.0 ** (180.0 / 20.0)       # 180 dB source level, Pa
noise = make_bandlimited_noise(3000.0, 4000.0, rx.size / fs, sample_rate=fs,
                               psd_level_dB=72.0, rng=rng)
noisy = clean + noise

lags, comp = pulse_compression(analytic_signal(noisy), analytic_signal(tx), fs)
lags = lags + t_rx[0]
gain = processing_gain_dB(freq_end - freq_start, T)
```

![The received chirp smeared by multipath, and the matched-filter output resolving the arrivals](figures/signal_pulse_compression.png)

Amplitudes and delays held as plain arrays go through
{py:func}`uacpy.acoustic_signal.simulate_arrival_reception` instead.

## Check what a waveform resolves

The ambiguity surface shows how a waveform trades delay against Doppler.

```python
doppler = np.linspace(-300.0, 300.0, 121)
chi = sig.ambiguity_function(sig.analytic_signal(tx), fs,
                             doppler_shifts=doppler)
chi.plot(reference='peak', dynamic_range_dB=30.0)
```

![The delay-Doppler ambiguity surface of the 1 to 5 kHz chirp, a tilted ridge](figures/signal_ambiguity.png)

## Undo modal dispersion

In a waveguide each mode arrives with its own group speed;
{py:func}`uacpy.acoustic_signal.warp_signal` maps the received transient onto
a time axis where each mode becomes a tone. The impulse response comes from a
Kraken run over a band.

```python
from uacpy.models import Kraken

ideal = uacpy.Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
fs, n, r = 150.0, 2048, 5000.0
frequencies = np.arange(110, 956) * fs / n            # 8-70 Hz, FFT bins
H = Kraken().run(ideal, uacpy.Source(depths=20.0, frequencies=frequencies),
                 uacpy.Receiver(depths=50.0, ranges=r))
_, h = sig.impulse_response_from_transfer_function(
    np.asarray(H.data).ravel(), frequencies=frequencies, sample_rate=fs,
    n_samples=n)
arrival = h[int(round(r / 1500.0 * fs)):]
t_warp, warped = sig.warp_signal(arrival, fs, r, 1500.0)
sig.spectrogram(warped, 1.0 / (t_warp[1] - t_warp[0]), nperseg=256,
                noverlap=252).plot(reference='peak', dynamic_range_dB=30.0)
```

## Filter an array gather

An array gather (time by sensor) goes to the frequency-wavenumber plane with
{py:func}`uacpy.acoustic_signal.fk_transform`; masking half of it and
inverting with {py:func}`uacpy.acoustic_signal.inverse_fk` keeps the
down-going wave of a down-going and an up-going pair.

```python
fs, dz = 2000.0, 1.0
t = np.arange(512) / fs
z = np.arange(64) * dz
down = np.stack([np.sinc(200.0 * (t - 0.05 - zi / 1500.0)) for zi in z], axis=1)
up = np.stack([np.sinc(200.0 * (t - 0.15 + zi / 1500.0)) for zi in z], axis=1)

fk = sig.fk_transform(down + up, fs, dz)
frequencies, wavenumbers, power, spectrum = fk
kk, ff = np.meshgrid(wavenumbers, frequencies)
mask = np.ones_like(power)
mask[(ff > 0) & (kk < 0)] = 0.0
mask[(ff < 0) & (kk > 0)] = 0.0
kept = sig.inverse_fk(fk._replace(spectrum=spectrum * mask))
share = [float(np.sum(kept * w) / np.sum(w ** 2)) for w in (down, up)]
print(np.round(share, 2))                    # most of down, little of up
```

The slant-stack and Radon transforms are on the
[array gathers](../reference/signal/gathers.md) page.

## Estimate a frequency response

{py:class}`uacpy.acoustic_signal.FRF` estimates a system's transfer function
from its input and output records.

```python
rng = np.random.default_rng(0)
x = rng.standard_normal(2 ** 15)
y = np.convolve(x, [1.0, 0.6, -0.2])[:x.size] + 0.01 * rng.standard_normal(x.size)
frf = sig.FRF('lsfir', order='AIC', nperseg=1024).compute(x, y, 8000.0)
print(frf.order, np.round(frf.impulse_response[:3], 2))
```

Arrays of sensors are steered and beamformed in the [arrays guide](arrays.md);
detection on a matched-filter output is in the [sonar guide](sonar.md).
