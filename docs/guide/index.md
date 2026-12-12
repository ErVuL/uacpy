# Guides

- [Working with results](results.md): slice, plot, save and trace back a model run's result.
- [Making figures](plotting.md): draw every result and carrier with `.plot()`.
- [Building an environment](environment.md): describe the ocean a model runs in: seafloor, sound speed, seabed, surface.
- [Sources and receivers](source-receiver.md): place the source, set its frequencies, and lay out the receiver grid.
- [Files and I/O](io.md): read and write the input decks and output files of the engines.
- [Utilities](utilities.md): look up materials, score models, compute closed-form physics, run batches, control logging.
- [Reproducibility](reproducibility.md): get the same number twice: seeds, binaries and thread counts.
- [Signal processing](signal.md): make source pulses, measure spectra and band levels, process received waveforms.
- [Sonar](sonar.md): turn a propagation result into a detection answer.
- [Getting ocean data](data.md): build an environment for a real place and date from public databases.
- [Communications](comms.md): simulate digital modems over the underwater channel, from bits to error rate.
- [Array processing](arrays.md): measure the direction a sound comes from with a line of sensors.
- [Noise](noise.md): describe ambient noise and the noise a ship makes.
- [Conventions](conventions.md): check units, signs and coordinates, and fix a run that goes wrong.

```{toctree}
:hidden:

results
plotting
environment
source-receiver
io
utilities
reproducibility
signal
sonar
data
comms
arrays
noise
conventions
```
