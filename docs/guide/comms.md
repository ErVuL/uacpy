# Communications

`uacpy.comms` simulates digital modems over the underwater channel: bits are
coded, modulated and shaped to a passband, sent through a multipath channel
(a model run or a few taps), then synchronised, Doppler-corrected and
equalised back to bits, with the error rate at the end. The functions are
documented on the communications reference pages, from
[modulation](../reference/comms/modulation.md) to
[links and error rates](../reference/comms/link.md).

<!-- figure-script: comms.py -->
## Simulate a link

{py:func}`uacpy.comms.simulate_link` runs bits through a modem and a channel
and returns the error rate; {py:func}`uacpy.comms.ber_sweep` repeats it over
several Eb/N0, to compare with theory.

```python
import numpy as np
from uacpy import comms

rng = np.random.default_rng(0)
link = comms.simulate_link('qpsk', 6.0, rng=rng)
print(link.ber)
ebn0 = np.arange(0.0, 9.0, 2.0)
measured = comms.ber_sweep('qpsk', ebn0, 20000, rng=rng)
fig, ax = measured.plot(label='QPSK measured')
comms.ber_theory_curve('qpsk', ebn0).plot(ax=ax, label='QPSK theory')
```

![The measured and theoretical QPSK bit error rates against Eb/N0](figures/comms_ber.png)

## Modulate bits to a passband and back

A {py:class}`uacpy.comms.Transmitter` maps bits to a real passband waveform;
a {py:class}`uacpy.comms.CommsReceiver` takes it back to bits.

```python
tx, rx = comms.Transmitter('qpsk'), comms.CommsReceiver('qpsk')
bits = rng.integers(0, 2, 512)
x = tx.transmit_passband(bits, sample_rate=48000.0, fc=12000.0)
back = rx.receive_passband(x, 48000.0, 12000.0)[:512]
print(np.array_equal(back, bits))
```

## Frame and code the bits

A frame carries a length and a CRC; a convolutional code with an interleaver
corrects a burst of errors.

```python
frame = comms.pack_frame(b'hello')
code = comms.ConvCode(interleave_depth=8)
coded = code.encode(frame)
coded[100:106] ^= 1                                     # a burst of errors
payload, crc_ok = comms.unpack_frame(code.decode(coded))
print(payload, crc_ok)
```

## Send symbols through a channel

A channel is a set of taps from path gains and delays, plus noise at a given
SNR; {py:func}`uacpy.comms.fading_taps` makes the taps vary in time.

```python
fs = 1000.0
h = comms.multipath_channel([1.0, 0.5j], [0.0, 0.003], sample_rate=fs)
symbols = comms.psk_qam_modulate(rng.integers(0, 2, 200), 'qpsk')
received = comms.awgn(comms.apply_channel(symbols, h), 15.0, rng=rng)
fading = comms.fading_taps(2, 4096, 2.0, sample_rate=fs, rng=rng)
print(h.size, received.size, fading.shape)
```

## Equalise the multipath

A decision-feedback equaliser, {py:class}`uacpy.comms.DFE`, trains on known
symbols and removes the intersymbol interference.

```python
taps = comms.pulse_shaped_taps([1.0, 0.4j], [0.0, 0.0025], symbol_rate=1000.0)
eq_link = comms.simulate_link('16qam', 14.0, channel=taps,
                              equalizer=comms.DFE(forget=0.99), rng=rng)
print(eq_link.ber, round(eq_link.evm, 3))
```

## Correct Doppler

A moving platform compresses or stretches the signal;
{py:func}`uacpy.comms.estimate_doppler_scale` measures the scale against a
known probe and {py:func}`uacpy.comms.compensate_doppler` undoes it.

```python
probe = rng.standard_normal(4800)
scale = comms.doppler_from_speed(2.0)                    # closing at 2 m/s
heard = np.r_[np.zeros(200), comms.compensate_doppler(probe, -scale),
              np.zeros(200)]
estimate = comms.estimate_doppler_scale(heard, probe)
print(round(scale * 1500, 2), round(float(estimate.best_scale) * 1500, 2))
```

## Use OFDM

OFDM spreads the symbols over subcarriers, each a flat channel after the
cyclic prefix; a pilot block gives the channel to divide by.

```python
nsc, cp = 64, 16
pilot = comms.psk_qam_modulate(rng.integers(0, 2, 2 * nsc), 'qpsk')
data = comms.psk_qam_modulate(rng.integers(0, 2, 8 * nsc), 'qpsk')
frame = np.r_[comms.ofdm_symbol(pilot, nsc, cp), comms.ofdm_modulate(data, nsc, cp)]
rx_frame = comms.awgn(comms.apply_channel(frame, [1.0, 0.3j, 0.0, 0.2]), 25.0,
                      rng=rng)
H = comms.estimate_channel(rx_frame[:nsc + cp], pilot, nsc, cp)
y = comms.ofdm_demodulate(rx_frame[nsc + cp:frame.size], nsc, cp,
                          channel_response=H)
c = comms.constellation('qpsk')
print(comms.symbol_error_rate(reference=data, received=comms.slicer(y, c)))
```

## Send a JANUS packet

JANUS (NATO STANAG 4748) is the standard first-contact packet; the receiver
detects and decodes it from a noisy record.

```python
packet = comms.JanusPacket(class_id=16, app_type=1)
signal = comms.janus_transmit(packet, sample_rate=48000.0)
record = comms.awgn(np.r_[np.zeros(9600), signal, np.zeros(9600)], 0.0,
                    reference_power=float(np.mean(signal ** 2)), rng=rng)
got, reception = comms.janus_receive(record, 48000.0)
print(got == packet, reception.crc_ok)
```

<!-- figure-script: comms.py -->
## Drive the modem with a modelled channel

The arrivals of a Bellhop run, turned into taps at the symbol rate, replace a
guessed channel.

```python
import uacpy
from uacpy.models import Bellhop, RunMode

BAUD = 1000.0
env = uacpy.Environment(
    name='Shallow-water channel',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1650.0, density=1.8, attenuation=0.6,
    ),
)
source = uacpy.Source(depths=25.0, frequencies=200.0)
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
arrivals = Bellhop(n_beams=4000, launch_angles_deg=(-10.0, 10.0)).run(
    env, source, point, run_mode=RunMode.ARRIVALS)

fc = source.frequencies[0]
gains = (arrivals.received_amplitudes
         * np.exp(-2j * np.pi * fc * arrivals.delays))
delays = arrivals.delays - arrivals.delays.min()
channel = comms.multipath_channel(gains, delays, sample_rate=BAUD)
channel /= np.abs(channel).max()

rng = np.random.default_rng(0)
dfe = comms.DFE(n_ff=24, n_fb=32, forget=0.999)
link = comms.simulate_link('qpsk', 20.0, 20000, channel=channel,
                           equalizer=dfe, n_train=2000, rng=rng)
```

```{image} figures/comms_bellhop_channel.png
:alt: The modelled channel's taps and response, and the QPSK constellation after the equaliser
:width: 100%
```

{py:func}`uacpy.plot.plot_channel` and
{py:func}`uacpy.plot.plot_received_symbols` draw the taps and the
constellation. Waveform and channel tools shared with sonar are in the
[signal processing guide](signal.md).
