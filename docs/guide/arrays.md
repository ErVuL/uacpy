# Array processing

A line of sensors measures the direction a sound comes from and gains on the
noise. `uacpy.acoustic_signal` builds the steering vectors of an array,
shades it, forms the sample covariance from recorded time series, and scans
it with the Bartlett, MVDR and MUSIC processors; `beamform_field` beamforms a
modelled field directly. The functions are on the
[beamforming](../reference/signal/beamforming.md) reference page.

<!-- figure-script: arrays.py -->
## Steer an array and draw its beam pattern

{py:func}`uacpy.acoustic_signal.steering_vectors` gives one unit-norm vector
per look angle; scanning them over the covariance of one plane wave draws the
array's beam pattern.

```python
import numpy as np
from uacpy import acoustic_signal as sig
from uacpy.plot import plot_beam_power

c, f = 1500.0, 1500.0                         # a 1 m wavelength
z = np.arange(16) * 0.5                       # 16 elements at λ/2
angles = np.linspace(-90.0, 90.0, 721)
e = sig.steering_vectors(z, angles, f, c)
wave = sig.steering_vectors(z, [0.0], f, c)[0]
R = np.outer(wave, wave.conj())               # a plane wave from broadside
plot_beam_power(angles, sig.bartlett(R, e))
```

![The Bartlett beam pattern of a 16-element half-wavelength line, main lobe at broadside](figures/arrays_beam_pattern.png)

## Choose the element spacing

Elements further apart than half a wavelength narrow the main lobe but let
grating lobes in: copies of it at other angles.

```python
wide = np.arange(16) * 2.0                    # 2 λ spacing
w0 = sig.steering_vectors(wide, [0.0], f, c)[0]
R_wide = np.outer(w0, w0.conj())
lobes = sig.steering_vectors(wide, [-30.0, 0.0, 30.0], f, c)
print(np.round(sig.bartlett(R_wide, lobes), 3))   # full height at ±30°
plot_beam_power(angles, sig.bartlett(R_wide,
                                     sig.steering_vectors(wide, angles, f, c)))
```

## Shade the array

A taper lowers the side lobes at the cost of a wider main lobe and some
array gain.

```python
hann = sig.shading_taper(16, 'hann')
print(round(sig.plane_wave_array_gain(np.ones(16)), 2),
      round(sig.plane_wave_array_gain(hann), 2))
shaded = sig.bartlett(R, e * hann)
plot_beam_power(angles, shaded)
```

<!-- figure-script: arrays.py -->
## Estimate bearings from recorded data

{py:func}`uacpy.acoustic_signal.snapshots` cuts the time series of every
element into Fourier snapshots at one frequency; their covariance goes to the
processors. Two sources 4° apart, closer than a beamwidth: Bartlett merges
them into one peak at 20°, MVDR and MUSIC show a dip there between two peaks.

```python
fs, f0 = 4000.0, 250.0
z = 3.0 * np.arange(16)
t = np.arange(16384) / fs
rng = np.random.default_rng(0)
data = 0.5 * rng.standard_normal((t.size, z.size))
for bearing, tone in ((18.0, 250.0), (22.0, 251.0)):
    delay = z * np.sin(np.radians(bearing)) / c
    data += np.cos(2 * np.pi * tone * (t[:, None] - delay))
snaps = sig.snapshots(data, fs, f0, nperseg=256)
R = snaps.covariance()
scan = np.arange(-60.0, 60.5, 0.5)
e = sig.steering_vectors(z, scan, snaps.frequency, c)
at = np.isin(scan, [18.0, 20.0, 22.0])
for power in (sig.bartlett(R, e), sig.mvdr(R, e),
              sig.music_spectrum(R, e, n_sources=2)):
    print(np.round(10 * np.log10(power[at] / power.max()), 1))  # 18, 20, 22°
    plot_beam_power(scan, power)
```

![The MUSIC scan of the recording, the last of the three: two peaks, at 18° and 22°](figures/arrays_bearings.png)

<!-- figure-script: arrays.py -->
## Beamform a modelled field

{py:func}`uacpy.acoustic_signal.beamform_field` reads a vertical array off a
model run (depths, frequency) and returns the beam power at every look angle,
with the best angle and the array gain realised.

```python
import uacpy

env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
source = uacpy.Source(depths=30.0, frequencies=250.0)
array = uacpy.Receiver(depths=np.linspace(20.0, 80.0, 21), ranges=2000.0)
field = uacpy.Kraken().run(env, source, array)
beams = sig.beamform_field(field, np.linspace(-30.0, 30.0, 121),
                           weights=sig.shading_taper(21))
print(beams.best_angle_deg, beams.array_gain())
beams.plot()
```

![The beam power of the modelled field against look angle, at 2 km](figures/arrays_beamformed_field.png)

## Count the independent looks

A scan over many angles holds only a few independent beams; that count, not
the number of angles, sets the false-alarm rate of a scan.

```python
print(sig.independent_beams(z, scan, f0),
      sig.independent_beams(z, scan, f0, weights=sig.shading_taper(16)))
```

The beam power and the array gain enter the sonar equation in the
[sonar guide](sonar.md); time series and spectra are in the
[signal processing guide](signal.md).
