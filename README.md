<p align="center">
  <img src="./logo.png" alt="UACPY logo" width="350">
</p>

# 🌊 Underwater Acoustics for Python 🌊

<p align="center">
  <a href="https://github.com/ErVuL/uacpy/actions/workflows/ci.yml"><img src="https://github.com/ErVuL/uacpy/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://www.gnu.org/licenses/gpl-3.0"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="GPLv3 License"></a>
  <a href="#"><img src="https://img.shields.io/badge/Status-Beta-yellow.svg" alt="Beta"></a>
  <a href="#"><img src="https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows%20(WSL)-lightgrey.svg" alt="Platform"></a>
</p>

## 🚀 Vision & Motivation

For decades, underwater acoustic propagation models have been implemented in
highly optimized Fortran/C code and wrapped in MATLAB. Python has since become a
dominant language in scientific computing, yet despite several efforts to wrap
or re-implement these models, its users still lack a unified, comprehensive and
up-to-date solution.

**UACPY is an attempt to close that gap.**\
It is made for researchers, engineers, oceanographers and acousticians who need
underwater acoustic modeling to be open, consistent, transparent and
reproducible. It builds on decades of pioneering work in the field and aims to
be a shared foundation for comparing models, validating results, running
experiments and developing new ideas.

This project began as an AI-assisted (Anthropic models) initiative to reduce
early development time. Community feedback, verification and contributions are
warmly encouraged: the codebase is far too large for one person to maintain in
their spare time, and the goal is for this module to be truly community-driven.

> ### **⚠️ Notes**
>
> UACPY is *not* production‑ready. Expect missing features,
> inconsistencies, and the need for validation.
>
> #### Use of LLM and definitive API
>
> Development now focuses on stabilization, simplification, bug fixes and human
> review, not on new features, and AI usage is slowing down. The API will soon be
> fixed, and from then on backward compatibility will be maintained; until then it
> may still change where an important architectural drawback requires it.
> Reviewing such a large, multi-disciplinary code base needs community usage and
> feedback.

## 🔍 What's in UACPY?

A unified Python API over the classical underwater‑acoustic propagation
models — consistent `Environment` / `Source` / `Receiver` construction and
`Result` objects — plus first‑class toolkits for everything around them.

**Propagation models**

| Model             | Kind                                                               |
|-------------------|--------------------------------------------------------------------|
| **Bellhop**       | Ray / beam tracing                                                 |
| **Kraken**        | Normal modes                                                       |
| **Scooter**       | Wavenumber integration for range independent env                   |
| **SPARC**         | Experimental time-marched FFP for pulses in range independent env  |
| **RAM**           | Parabolic equation                                                 |
| **MultimodalPE**  | Wide-angle parabolic equation on sine functions in depth           |
| **STAR**          | Experimental two-way wave equation, fluid and elastic, on a mesh fitted to surface, seabed and ice |
| **OASES**         | OAST (TL) · OASN (covariance / MFP replicas) · OASR (reflection) · OASP (broadband TRF) · OASS (reverberation) · OASSP (scattered pulse) |
| **Bounce**        | Reflection coefficients                                            |

**Toolkits** — first‑class modules, not just glue around the models:

- **Real‑world environments** (`uacpy.data`) — an `Environment` from GPS coordinates and a date: bathymetry, sound speed, seabed, sea ice and sea state from public ocean databases (GEBCO, GMRT, EMODnet, World Ocean Atlas, Argo, Copernicus, NSIDC, NOAA winds and waves…; see [External data sources](#external-data-sources)).
- **Signal processing** (`uacpy.acoustic_signal`) — waveforms, matched filtering, beamforming, time‑frequency transforms, channel simulation.
- **Sonar performance** (`uacpy.sonar`) — sonar equation, scattering, reverberation, detection & range, and matched-field source localization (KRAKEN replicas, Bartlett/MVDR).
- **Communications** (`uacpy.comms`) — digital modems (PSK/QAM/OFDM…), equalization, FEC, and the **NATO JANUS** standard.
- **Modelled channels for modems** — a Bellhop arrivals result becomes the baseband taps a link simulator runs, with its coherence bandwidth and channel regime.
- **Multi-source superposition** — a source with several depths and complex weights runs in one call on every field model, so a phased vertical array is one run.
- **Particle velocity and intensity** — the velocity a vector sensor measures, the active and reactive intensity and the impedances, from a Bellhop, Kraken, Scooter, RAM, MultimodalPE, STAR or OASP pressure field, along the transect or a sensor's own axes, and as time series (examples 51 and 52).
- **Ambient noise** (`uacpy.noise`) — Wenz spectra (turbulence / wind / shipping / rain / thermal).
- **Noise impact** — auditory-weighted SEL against the Southall et al. (2019) `EXPOSURE_THRESHOLDS`, and the cumulative exposure of a moving source: along a straight track, or on a map around a GPS track over the real seafloor, up to the coast, for pulses or a continuous source such as a ship (examples 47, 53 and 54).
- **Standards & metrics** — sound speed, decidecade bands, ship source levels (ISO 17208, or the Wales & Heitmeyer 2002 mean spectrum), marine‑mammal weighting.
- **Visualization** — TL maps, rays, modes, fields, cross‑model comparisons.

**Example — from GPS to a modelled field:** the figure below, from the core of
[example 37](./uacpy/examples/example_37_realworld_environment.py)
(`docs/figure_scripts/readme.py` draws it with the example's full settings).

<div align="center">
  <img src="./docs/readme_realworld.png" alt="Real-world environment fetched from GPS, modelled, and plotted" width="820">
</div>

``` python
import numpy as np, matplotlib.pyplot as plt
import uacpy
from uacpy import data

# A real range-dependent environment from GPS + date (bathymetry, sound speed,
# seabed, absorption), across the North Sea shelf into the Norwegian Trench.
A, B = (61.0, 2.0), (58.0, 5.0)                            # (lat, lon)
env  = data.fetch_environment(A, transect_to=B, date='2026-01-15',
                              bottom_sources='auto', with_absorption=True)
grid = data.fetch_bathy_grid((56.5, 62.0), (-2.0, 9.0), n_lat=400, n_lon=400)

# Bellhop at 800 Hz, source at 100 m, receivers over the whole transect.
src   = uacpy.Source(depths=100, frequencies=800)
rcv   = uacpy.Receiver(depths=np.linspace(1, env.depth, 150),
                       ranges=np.linspace(100, env.range_max, 350))
field = uacpy.Bellhop().run(env, src, rcv)

# Map · transmission loss · environment, in one call.
uacpy.plot.plot_overview(env, grid, transect=(A, B), tl=field, source=src, receiver=rcv)
plt.show()
```

Every model has that shape: an environment, a source and a receiver in, one
result out. Swap `Bellhop` for `Kraken`, `RAM` or `Scooter` and the same call
runs unchanged; give the source a band of frequencies and it returns the
broadband transfer function, from which uacpy synthesises the signal received
from any waveform. The documentation's
[quick start](./docs/index.md#quick-start) goes further.

## 📦 Installation

uacpy installs from this GitHub repository only, not from PyPI: `./install.sh`
compiles the propagation models on your machine, which no wheel can carry.
**Linux is the primary supported platform.** macOS works with Homebrew, and
Windows [via WSL2](#-windows-via-wsl2).

`install.sh` checks for these tools and stops with a clear message if one is
missing; it does *not* install system packages itself.

| Tool                     | Required for                                      |
|--------------------------|---------------------------------------------------|
| `python3` (3.12 to 3.15) | `install.sh` and uacpy itself (always)            |
| `gfortran`, `make`       | the Fortran models: OALIB, mpiramS, ramsurf, ramgeo, multimodal PE, OASES (always) |
| LAPACK (OpenBLAS)        | the multimodal PE, not built without it; macOS has its own |
| `g++`/`clang++`, Eigen 3 | STAR, not built without them                      |
| `git`                    | cloning uacpy and its submodules (always)         |
| `tar`, `curl`            | downloading OASES (`--oases yes`)                 |
| `cmake`, `g++`/`clang++` | C++ Bellhop (`--bellhop cxx`)                     |
| CUDA toolkit (`nvcc`)    | GPU Bellhop (`--bellhop cuda`); required, with no fallback to cxx. STAR on a GPU: added where `nvcc` is found |

---

### 🐧 Linux

**1. Install dependencies**

```bash
# Debian / Ubuntu
sudo apt-get update
sudo apt-get install -y gfortran make git libopenblas-dev \
                        libeigen3-dev cmake g++ curl tar python3-venv python3-pip

# Fedora / RHEL
sudo dnf install -y gcc-gfortran make git openblas-devel \
                    eigen3-devel cmake gcc-c++ curl tar python3-virtualenv python3-pip

# Arch / Manjaro
sudo pacman -S --needed gcc-fortran make git openblas \
                        eigen cmake gcc curl tar python python-pip
```

> **Ubuntu 26.04:** install `liblapack-dev libblas-dev` in place of
> `libopenblas-dev`. If OpenBLAS is already there, remove `libopenblas-dev`
> and every `libopenblas0*` package, then run `./install.sh` again: its
> `LAPACK` line reads `-llapack -lblas`. The `amd64v3` build of OpenBLAS
> 0.3.32 [returns wrong eigenvectors](https://bugs.launchpad.net/bugs/2175491),
> and `MultimodalPE` levels are then wrong by up to a few dB, with no error.
> The plain LAPACK is right, and slower on range-dependent runs.

For GPU Bellhop, or STAR on a GPU, additionally install the CUDA toolkit from your
distribution or NVIDIA's site.

**2. Clone, create venv, install**

```bash
git clone --recurse-submodules https://github.com/ErVuL/uacpy.git
cd uacpy
python3 -m venv uacpy_venv
source uacpy_venv/bin/activate
pip install -e .
./install.sh
```

`pip install -e .` installs every Python package uacpy needs, and
`./install.sh` builds the propagation models. Optional extras add to the
first, and combine with a comma, as in `pip install -e ".[xarray,copernicus]"`:

| Command                          | Adds                                                        |
|----------------------------------|-------------------------------------------------------------|
| `pip install -e ".[xarray]"`     | results to and from xarray and pandas, and NetCDF export    |
| `pip install -e ".[copernicus]"` | Copernicus Marine ocean data (needs a free account)         |
| `pip install -e ".[dev]"`        | the test and lint tools: pytest, flake8, mypy               |
| `pip install -e ".[docs]"`       | Sphinx, to build the documentation site                     |

> **Python 3.15:** `h5py` has no ready-made package for it yet (3.16.0,
> December 2026). uacpy does not need it: NetCDF files are written with
> `netCDF4`, which it installs. Only `engine='h5netcdf'` is unavailable there.

`./install.sh` is interactive by default; pass `-y`, or a flag for every choice,
to run it unattended:

| Flag                      | Effect                                                      |
|---------------------------|-------------------------------------------------------------|
| `-y` / `--yes`            | Non-interactive: auto-detect everything                     |
| `--bellhop fortran` / `cxx` / `cuda` | Fortran Bellhop only (always built), or also the C++ (CPU) or CUDA (GPU, needs `nvcc`) variant |
| `--oases yes` / `no`      | Download and build OASES, or skip it                        |
| `--data LIST`             | Download datasets for the offline `uacpy.data` backend into `./data_cache` (gitignored): a comma list (`gebco`, `woa23`, `sediment`, `emodnet`, `coastline`, `globsed`, `crust1`, `diesing`, `seaice`, `glodap`, `wind`, `graw`) or `all`. `./install.sh --help` gives sizes and licences. |
| `--no-models` / `--data-only` | No native build (no compilers needed): a pure-Python install; pair with `--data` for offline data |
| `--force`                 | Full clean rebuild of every selected component              |

---

### 🍎 macOS

**1. Install dependencies**

```bash
# Install Homebrew (skip if 'brew' is already on PATH). See https://brew.sh
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Xcode Command Line Tools (provides make, clang, git, tar)
xcode-select --install

# Build dependencies. The 'gcc' formula provides gfortran on macOS.
brew install gcc cmake curl python eigen
```

CUDA Bellhop is **not** available on macOS (no NVIDIA toolkit). The C++
Bellhop variant (`--bellhop cxx`) builds fine with Apple's clang.

**2. Clone, create venv, install:** as in the Linux section; the `install.sh`
flags are identical.

---

### 🪟 Windows (via WSL2)

**uacpy on Windows runs inside WSL2 (Windows Subsystem for Linux).** WSL2 needs
CPU virtualization, which some computers ship disabled: enable it in the
BIOS/UEFI first. Then, in an **elevated PowerShell** (Run as Administrator):

```powershell
wsl --install -d Ubuntu
```

Reboot when prompted, open Ubuntu from the Start menu and follow the
[Linux](#-linux) steps for Debian / Ubuntu.

### Check the install

```bash
python -m uacpy
```

prints the version and, for each engine, which binaries it found, where, and
which backend it uses by default. It exits 1 if an engine has no binary.

### Update

```bash
cd uacpy
git pull
source uacpy_venv/bin/activate
pip install -e .
rm -rf uacpy/bin   # Optional
rm -rf data_cache  # Optional
./install.sh       # Optional
```

### Uninstall

```bash
pip uninstall uacpy
rm -rf uacpy
```

## 📚 Documentation & Examples

- **[`docs/`](./docs/index.md) — the guided documentation.** Published at
  <https://ervul.github.io/uacpy/>: an entry page with a quick start; the API
  reference, generated from the docstrings, one page per class or family with a
  worked example, the pitfalls and the theory, among them one page per model and
  a [validation page](./docs/reference/models/validation.md); and short guides to
  conventions, environments, sources and receivers, results, plotting, signal
  processing, arrays, communications, noise, sonar, external data, I/O,
  utilities and reproducibility. Build it locally with
  `pip install -e ".[docs]"` then `sphinx-build docs docs/_build/html`.
- **[`docs/DEV.md`](./docs/DEV.md) — internals**, for extending the package or
  adding a model wrapper.

`uacpy/examples/` holds numbered example scripts (the
[examples index](./docs/examples.md) describes each one), from a first TL field
to communications modems, a noise-impact assessment, real-world environments,
matched-field localization and end-to-end detection chains. Run them **by
script path**, in the environment uacpy is installed in:

```bash
python uacpy/examples/example_01_basic_shallow_water.py
```

## 📏 Validation at a glance

The engines against closed forms and published benchmarks, as the tests state
them; the [validation page](./docs/reference/models/validation.md) gives the
cases, bounds, null controls and known limits. The plots under the table rerun
each row's case in order (click for full size).

| Benchmark (reference) | Metric | Measured |
|---|---|---|
| Pekeris waveguide, 50 Hz (KRAKEN manual eq. 2.19) | median \|ΔTL\| | Kraken 0.015 dB · Scooter 0.017 dB · OAST 0.02 dB (strong-field cells) · OASP 0.0068 dB · MultimodalPE 0.0119 dB · STAR 0.0007 dB · RAM 0.52 dB |
| Ideal (pressure-release) waveguide | median \|ΔTL\| | Kraken 0.014 dB · RAM 0.0085 dB |
| Rigid-bottom waveguide | median \|ΔTL\| | SPARC 0.17 dB |
| Ideal wedge, 25 Hz (ASA Problem I, Buckingham & Tolstoy) | median \|ΔTL\| at 30 m / 150 m | Bellhop (line source) 0.47 / 0.384 dB |
| Lloyd mirror, 100 Hz, paths to 70° | median \|ΔTL\| | Bellhop 0.0029 dB · MultimodalPE 0.0005 dB (0.0007 dB marching) · STAR 0.0005 dB · Scooter 0.0315 dB · OAST 0.0403 dB · RAM 0.0693 dB (pinned grid; defaults 0.251 dB to 20°) |
| Rayleigh reflection, fluid half-space | largest \|R\| difference | Bounce 3.3e-16 · OASR about 1e-6 |
| ASA upslope wedge, 25 Hz (COUPLE07) | RMS ΔTL at 30 m / 150 m | RAM 0.110 / 0.133 dB (pinned grid) · MultimodalPE 0.197 / 0.130 dB · STAR 0.030 / 0.038 dB · Bellhop 1.834 / 2.141 dB · Kraken adiabatic 2.221 / 2.502 dB · Kraken coupled 2.756 / 2.392 dB |
| NORDA PE Workshop 3b, 250 Hz (COUPLE07) | median \|ΔTL\| | Kraken 0.067 dB · STAR 0.149 dB · MultimodalPE 0.153 dB · RAM 0.160 dB · Scooter 0.192 dB · Bellhop 4.41 dB (loses the near-bed field) |
| Corrugated seafloor, 25 Hz (COUPLE07, two-way) | mean TL offset, 10–18.09 km | two-way: STAR −0.09 dB; one-way: MultimodalPE +1.65 dB · Kraken coupled +2.83 dB · RAM +4.70 dB (mpiramS) / +5.82 dB (ramgeo) |
| Bucker waveguide, 100 Hz (Scooter, checked against OAST) | median \|ΔTL\|, 2–20 km | OAST 0.0145 dB · Kraken with leaky modes 0.0198 dB (defaults 0.1235 dB) · MultimodalPE 0.0087 dB · STAR 0.0081 dB · RAM with a 2000 m deep domain 0.0776 dB (defaults 0.1188 dB) |
| NORDA PE Workshop 4c, 25 Hz (COUPLE07) | median \|ΔTL\|, flat 5–150 km, at 150 m / 700 m | STAR 0.061 / 0.110 dB · Kraken adiabatic 0.101 / 0.153 dB · RAM 0.282 / 0.412 dB · Kraken coupled fails on the shelf (mean −21.761 dB) |
| Reverberation Modeling Workshop Problem XI, 250 Hz – 3.5 kHz (Scooter, checked against OAST) | median \|ΔTL\|, 0.1–10 km, at 250 Hz / 1 kHz / 3.5 kHz | Bellhop 0.401 / 0.1027 / 0.0302 dB · OAST 0.0272 / 0.0277 / 0.0381 dB · MultimodalPE 0.0156 dB and STAR 0.0205 dB at 250 Hz |
| Four-layer wedge, 100 Hz (RAM on a fine grid: a cross-check) | median \|ΔTL\| | STAR 0.093 dB · MultimodalPE 0.141 dB |

<p>
<a href="./docs/models/figures/validation_pekeris.png"><img src="./docs/models/figures/validation_pekeris.png" width="49%" alt="Kraken, Scooter, OAST, RAM, MultimodalPE and STAR over the Pekeris modal sum"></a>
<a href="./docs/models/figures/validation_ideal_waveguide.png"><img src="./docs/models/figures/validation_ideal_waveguide.png" width="49%" alt="Kraken and RAM over the pressure-release modal sum"></a>
<a href="./docs/models/figures/validation_rigid_waveguide.png"><img src="./docs/models/figures/validation_rigid_waveguide.png" width="49%" alt="SPARC's deconvolved spectrum over the rigid-bottom modal sum"></a>
<a href="./docs/models/figures/validation_ideal_wedge.png"><img src="./docs/models/figures/validation_ideal_wedge.png" width="49%" alt="Bellhop line source over the ideal-wedge series"></a>
<a href="./docs/models/figures/validation_lloyd_mirror.png"><img src="./docs/models/figures/validation_lloyd_mirror.png" width="49%" alt="MultimodalPE, STAR, Bellhop, Scooter, OAST and RAM over the Lloyd mirror"></a>
<a href="./docs/models/figures/validation_rayleigh.png"><img src="./docs/models/figures/validation_rayleigh.png" width="49%" alt="Bounce and OASR reflection over the Rayleigh coefficient"></a>
<a href="./docs/models/figures/validation_asa_wedge.png"><img src="./docs/models/figures/validation_asa_wedge.png" width="49%" alt="RAM, MultimodalPE, STAR, Bellhop and Kraken over COUPLE07 in the ASA wedge"></a>
<a href="./docs/models/figures/validation_pe_workshop_3b.png"><img src="./docs/models/figures/validation_pe_workshop_3b.png" width="49%" alt="Kraken, RAM, MultimodalPE, STAR, Scooter and Bellhop over COUPLE07 in Test Case 3b"></a>
<a href="./docs/models/figures/validation_corrugated_seafloor.png"><img src="./docs/models/figures/validation_corrugated_seafloor.png" width="49%" alt="Kraken coupled, MultimodalPE, STAR and two RAM backends over the two-way COUPLE07 field"></a>
<a href="./docs/models/figures/validation_bucker_waveguide.png"><img src="./docs/models/figures/validation_bucker_waveguide.png" width="49%" alt="OAST, Kraken, RAM, MultimodalPE and STAR over the Bucker wavenumber-integration table"></a>
<a href="./docs/models/figures/validation_pe_workshop_4c.png"><img src="./docs/models/figures/validation_pe_workshop_4c.png" width="49%" alt="Kraken, RAM and STAR over COUPLE07 in Test Case 4c"></a>
<a href="./docs/models/figures/validation_problem_xi.png"><img src="./docs/models/figures/validation_problem_xi.png" width="49%" alt="Bellhop over the wavenumber-integration table in Problem XI at 3.5 kHz"></a>
<a href="./docs/models/figures/validation_layered_wedge.png"><img src="./docs/models/figures/validation_layered_wedge.png" width="49%" alt="MultimodalPE and STAR over RAM in the four-layer wedge"></a>
</p>

## 🧪 Testing

UACPY uses **pytest**. The `dev` extra installs it with `pytest-xdist`,
flake8, mypy and pytest-cov.

``` bash
pip install -e ".[dev]"
pytest uacpy/tests/
```

### Test markers

- `slow` -- long-running tests (broadband, large grids, slow examples)
- `requires_binary` -- needs the compiled native binaries (Fortran/C)
- `requires_oases` -- needs the OASES binaries or sources (`./install.sh --oases yes`)
- `requires_network` -- hits a live external service (the `uacpy.data`
  fetchers); **deselected by default**
- `benchmark` -- checks model output against a closed form or a published reference
- `convention` -- pins repo conventions rather than runtime behaviour; a failure
  signals doc/convention drift, not a runtime defect

``` bash
# Fast pure-Python dev loop: no binaries, no slow tests
pytest uacpy/tests/ -m "not requires_binary and not slow and not requires_network"

# Skip slow tests
pytest uacpy/tests/ -m "not slow and not requires_network"

# Skip OASES tests (if OASES is not installed)
pytest uacpy/tests/ -m "not requires_oases and not requires_network"

# Run the live-service tests (deselected by default)
pytest uacpy/tests/ -m requires_network

# Every engine binary installed: fail, not skip, a test that finds one missing
UACPY_REQUIRE_BINARIES=1 pytest uacpy/tests/
```

A `-m` on the command line replaces the default selection, so every expression
keeps `and not requires_network`.

## 🗺️ Roadmap

Because the initial codebase was LLM‑bootstrapped, *auditing* comes before new
features. The first list is the priority; the second collects ideas. Open an
issue or PR for anything you investigate. Native-model changes are listed in
[MODIFICATIONS.md](./uacpy/third_party/MODIFICATIONS.md).

### 🛠️ Hardening & validation (priority)

- **🔎 Audit & human validation** — the code is audited line by line and every
  engine is checked against closed forms and published benchmarks
  ([validation page](./docs/reference/models/validation.md)), but it still needs
  review by human experts, for the models and regimes they use.

> **If you are evaluating UACPY for a project: do not trust any specific number it
> produces until it has been validated for the model and regime you care about.**

### 💡 Ideas for the future

Possible directions, not commitments; discussion and contributions are welcome.

- **🧊 Full 3‑D propagation** — Bellhop3D and 3‑D modes; most of the plumbing already exists.
- **🧭 Nx2D propagation** — Bellhop3D's 2‑D runs along each receiver bearing over a 3‑D environment.
- **🚤 Moving platforms** — per‑arrival Doppler for a moving source or receiver, then arrivals recomputed along a track.
- **🎯 Geoacoustic inversion & uncertainty** — seabed fits to array data with the matched‑field tools, and ensembles giving TL and detection ranges with percentile bands.
- **🎚️ Vector-sensor noise** — a directional 3‑D ambient-noise model for vector sensors, with cross-spectra between elements and noise time series.
- **📡 Vector-sensor beamforming** — conventional and adaptive beamformers over pressure and velocity channels, compared with hydrophone arrays.
- **📏 Exact receiver ranges for RAM's elastic and rough-surface backends** — `rams` and `ramsurf` marching to each requested range, as mpiramS does.
- **🛰️ Scenario "digital twin"** — from a ship track and a date: environment → propagation → detection, communication and noise‑exposure maps.
- **🖥️ GUI** — scenario‑based simulations, interactive TL / modes / noise level, dashboards.

## 🙏 Acknowledgments

UACPY would not exist without decades of prior work by the underwater acoustics
community: every propagation model here was designed, implemented and validated
elsewhere, and UACPY only provides a unified Python interface around them. The
[licensing table](#-licensing) says which codebases are vendored or modified;
[MODIFICATIONS.md](./uacpy/third_party/MODIFICATIONS.md) holds the diffs.

### Acoustics Toolbox --- Bellhop, Kraken, Scooter, SPARC, Bounce

Michael B. Porter --- http://oalib.hlsresearch.com/AcousticsToolbox/
- Porter, *The BELLHOP Manual and User's Guide*, 2011
- Porter, *The KRAKEN Normal Mode Program*, SACLANT Undersea Research Centre, 2001

### bellhopcxx / bellhopcuda

Marine Physical Lab, Scripps Institution of Oceanography (The Regents of the
University of California), 2021-2026 --- https://github.com/A-New-BellHope/bellhopcuda
- C++/CUDA port of BELLHOP / BELLHOP3D (Michael B. Porter, 1983-2022)

### RAM

Michael D. Collins (Naval Research Laboratory)
- Collins, "A split-step Padé solution for the parabolic equation
  method," *JASA*, 1993

### mpiramS

Brian D. Dushaw --- https://zenodo.org/records/10818570

### ramsurf --- Collins RAM family (rams0.5 elastic, ramsurf1.5 rough surface)

Vendored from the Quiet Oceans repackaging of David C. Calvo's NRL
distribution --- https://github.com/quiet-oceans/ramsurf

- Collins, *A split-step Padé solution for the parabolic equation method*, JASA, 1993
- Collins, *Higher-order Padé approximations for accurate and stable elastic parabolic equations with application to interface wave propagation*, JASA 89, 1050–1057, 1991 (RAMS / elastic)
- Collins, Coury & Siegmann, *Beach acoustics* (variable surface / ramsurf), JASA 97, 2767–2770, 1995


### ramgeo --- Collins RAM family (RAMGEO 1.5g, range-dependent layered fluid PE)

Michael D. Collins (Naval Research Laboratory). The source carries no copyright
or licence notice; uacpy takes it as a U.S. Government work. Vendored from the Acoustics
Toolbox `RAM/` bundle (http://oalib.hlsresearch.com/Modes/AcousticsToolbox/),
which redistributes Collins' original.

- Collins, *A split-step Padé solution for the parabolic equation method*, JASA 93, 1736–1742, 1993
- Collins, *Users Guide for RAM versions 1.0 and 1.0p / RAMGeo*, NRL, 1999

### Multimodal PE

uacpy's own solver; the theory is that of Tengjiao He and Wei Guo
- He & Guo, "Wide-angle multimodal parabolic equations: modelling of directional
  sound propagation in stratified range-dependent fluid waveguides,"
  *Proc. R. Soc. A* 482, 20251036, 2026,
  https://doi.org/10.1098/rspa.2025.1036

### STAR

uacpy's own solver, experimental; its sweep, its open boundaries and its iteration are those of
- Eslaminia & Guddati, "A double-sweeping preconditioner for the Helmholtz
  equation," *J. Comput. Phys.* 314, 800–823, 2016
- Guddati & Lim, "Continued fraction absorbing boundary conditions for convex
  polygonal domains," *Int. J. Numer. Methods Eng.* 66, 949–977, 2006
- Druskin, Güttel & Knizhnerman, "Near-optimal perfectly matched layers for
  indefinite Helmholtz problems," *SIAM Rev.* 58, 90–116, 2016
- Saad & Schultz, "GMRES: A generalized minimal residual algorithm for solving
  nonsymmetric linear systems," *SIAM J. Sci. Stat. Comput.* 7, 856–869, 1986

It is built on the [Eigen](https://eigen.tuxfamily.org) headers (MPL 2.0), found on the machine.

### OASES --- OAST, OASN, OASR, OASP, OASS, OASSP

Henrik Schmidt (Massachusetts Institute of Technology) --- https://acoustics.mit.edu/faculty/henrik/oases.html

## 📄 Licensing

### Third party code

UACPY aggregates code from multiple projects, each under its own
license. Downstream users are responsible for respecting each license
when redistributing or modifying UACPY or its outputs.


| Component                  | Location                           | How it ships                                     | License                                          |
|----------------------------|------------------------------------|--------------------------------------------------|--------------------------------------------------|
| UACPY, its multimodal PE and STAR solvers included | this repository | source + Python package                          | GPL-3.0                                          |
| Acoustics Toolbox (Porter) | `uacpy/third_party/Acoustics-Toolbox/`   | vendored Fortran sources, **modified**           | GPL-3.0                                          |
| bellhopcuda (Scripps MPL)  | `uacpy/third_party/bellhopcuda/`         | git submodule pinned to uacpy's fork (`ErVuL/bellhopcuda`): upstream `v1.5` + the Francois-Garrison fix in `MODIFICATIONS.md` | GPL-3.0                                       |
| mpiramS (Dushaw)           | `uacpy/third_party/mpiramS/`             | vendored Fortran sources, **modified** (see `MODIFICATIONS.md`) | CC BY 4.0, as its Zenodo record states |
| ramsurf (Calvo / Quiet Oceans) | `uacpy/third_party/ramsurf/`         | vendored Fortran sources, **modified** (see `MODIFICATIONS.md`) | BSD-3-Clause |
| ramgeo (Collins, NRL)      | `uacpy/third_party/ramgeo/`              | vendored Fortran source, **modified** (see `MODIFICATIONS.md`) | No licence or copyright notice in the source; taken as a U.S. Government work (author at NRL) |
| OASES (Schmidt, MIT)       | `uacpy/third_party/oases/` (gitignored)  | **optional** download at install time, **not redistributed**| No licence file in the distribution (copyright H. Schmidt, MIT); academic use |

### Python dependencies

UACPY's runtime dependencies are installed from PyPI, not bundled; all are
permissive and GPL-3.0-compatible.

| Package | Used for | License |
|---------|----------|---------|
| **numpy** | arrays / numerics (core) | BSD-3-Clause |
| **scipy** | interpolation, FFT, nearest-neighbour search | BSD-3-Clause |
| **matplotlib** | visualization | Matplotlib License (PSF-based, BSD-style) |
| **netCDF4** | reading WOA23 / GEBCO / GlobSed grids | MIT |
| **shapely** | EMODnet seabed-substrate polygon lookups | BSD-3-Clause |
| **pyproj** | map projections (sea-ice / Diesing reprojection) | MIT |
| **tifffile** | NSIDC sea-ice raster reads | BSD-3-Clause |
| **pillow** | image encode/decode behind the map and animation writers; Diesing lithology raster reads | HPND (MIT-style) |
| **copernicusmarine** | Copernicus operational sound speed — the optional `[copernicus]` extra, not installed by default | EUPL-1.2 (lists GPL-3.0 as compatible) |
| **xarray** | results to and from xarray (and NetCDF through it) — the optional `[xarray]` extra, not installed by default | Apache-2.0 |

The test and development tooling (the `[dev]` extra) is not
needed at runtime; all of it is MIT-, Apache-2.0- or BSD-3-Clause-licensed.

### External data sources

`uacpy.data` fetches these public datasets on demand; they are **not
redistributed** with UACPY. Whoever fetches the data is its licensee, bound to
honour its licence and cite its source. Every live fetcher and every
`download_*_db` installer can point at your own mirror for heavy use.

| Source | Used for | License | Required attribution / citation |
|--------|----------|---------|---------------------------------|
| **GEBCO** grid (served via [OpenTopoData](https://www.opentopodata.org/), MIT) | bathymetry | Public domain (attribution requested) | "GEBCO Compilation Group, *GEBCO Grid*" (see [GEBCO terms](https://www.gebco.net/data-products/gridded-bathymetry/terms-of-use) for the grid DOI). OpenTopoData public API is fair-use: **≤1000 req/day, ≤1 req/s** --- self-host for heavy use |
| **GMRT** Global Multi-Resolution Topography | bathymetry (multibeam, higher-res) | **CC-BY 4.0** | Ryan, W.B.F., *et al.* (2009). *Global Multi-Resolution Topography synthesis.* Geochem. Geophys. Geosyst. 10, Q03014. doi:[10.1029/2008GC002332](https://doi.org/10.1029/2008GC002332) |
| **EMODnet Bathymetry DTM** | bathymetry (European seas + Caribbean, ~115 m) | **CC-BY 4.0** | "EMODnet Bathymetry (emodnet.ec.europa.eu), CC-BY 4.0"; EMODnet Bathymetry Consortium (2024), *EMODnet Digital Bathymetry (DTM 2024)* |
| **World Ocean Atlas 2023** (NOAA NCEI) | sound speed (climatology), absorption | U.S. Government work --- public domain | Reagan, J.R., *et al.* (2024). *World Ocean Atlas 2023.* NOAA National Centers for Environmental Information |
| **Copernicus Marine Service** (free account required) | sound speed (operational) | [Copernicus Marine License](https://marine.copernicus.eu/user-corner/service-commitments-and-licence) (free; **commercial use allowed**; free account required) | "Generated using E.U. Copernicus Marine Service Information; *&lt;product DOI&gt;*" |
| **Argo** float profiles (via Ifremer ERDDAP) | sound speed (real in-situ profiles) | **Free and unrestricted** (Argo data policy) | "These data were collected and made freely available by the International Argo Program (argo.ucsd.edu)"; Argo (2024), Argo GDAC, SEANOE, doi:[10.17882/42182](https://doi.org/10.17882/42182) |
| **GLODAPv2.2016b** Mapped Climatology (`--data glodap`, feeds `with_absorption`) | seawater pH (Francois-Garrison absorption) | **CC-BY 4.0** | Lauvset, S.K., *et al.* (2016). *A new global interior ocean mapped climatology: the 1×1 GLODAP version 2.* Earth Syst. Sci. Data 8, 325--340. doi:[10.5194/essd-8-325-2016](https://doi.org/10.5194/essd-8-325-2016) |
| **Copernicus BGC** global biogeochemistry reanalysis (with the Copernicus sound speed and `with_absorption`) | seawater pH (operational, date-specific) | [Copernicus Marine License](https://marine.copernicus.eu/user-corner/service-commitments-and-licence) (free; **commercial use allowed**) | "E.U. Copernicus Marine Service Information; *&lt;product DOI&gt;*"; GLOBAL_MULTIYEAR_BGC_001_029 |
| **EMODnet Geology** --- seabed substrate | sediment (European seas + Caribbean) | **CC-BY 4.0** | "EMODnet Geology seabed substrate (emodnet.ec.europa.eu), CC-BY 4.0" |
| **AusSeabed MARS** database | sediment (Australian margin, point samples) | **CC-BY 4.0** | Geoscience Australia (2020). *Marine Sediments (MARS) Database.* AusSeabed data portal |
| **NCEI Seafloor Sediment Grain-Size Database** (NOAA, G00127) | sediment (global, public-domain samples) | U.S. Government work --- public domain | National Geophysical Data Center (1976), *The NGDC Seafloor Sediment Grain Size Database*, NOAA NCEI, doi:[10.7289/V5G44N6W](https://doi.org/10.7289/V5G44N6W) |
| **DECK41** Surficial Seafloor Sediment Descriptions (NOAA NCEI, G02094; a hand-placed `deck41.csv` read with the grain-size source, never downloaded) | sediment (global, dominant-lithology descriptions) | U.S. Government work --- public domain | Bershad, S. & Weiss, M. (1976). *Deck41 Surficial Seafloor Sediment Description Database.* NOAA NCEI (G02094), doi:[10.7289/V5VD6WCZ](https://doi.org/10.7289/V5VD6WCZ) |
| **Diesing 2020** global deep-sea seafloor lithology | sediment (global deep-sea, >500 m) | **CC-BY 4.0** | Diesing, M. (2020). *Deep-sea sediments of the global ocean.* Earth Syst. Sci. Data 12, 3367--3381. doi:[10.5194/essd-12-3367-2020](https://doi.org/10.5194/essd-12-3367-2020); data: PANGAEA doi:[10.1594/PANGAEA.911692](https://doi.org/10.1594/PANGAEA.911692) |
| **Pelagic model** (depth/latitude classifier) | sediment (global open-ocean fallback, modelled) | **Public domain** (an empirical depth/latitude rule) | after Diesing (2020) & Berger, W.H. (1974), *Deep-sea sedimentation* |
| **GlobSed** total sediment thickness (NOAA NCEI) | sediment thickness (low-frequency seabed) | U.S. Government work --- public domain | Straume, E.O., *et al.* (2019). *GlobSed: Updated total sediment thickness in the world's oceans.* Geochem. Geophys. Geosyst. 20, 1756--1772. doi:[10.1029/2018GC008115](https://doi.org/10.1029/2018GC008115) |
| **CRUST1.0** global crustal model | layered seabed Vp/Vs/density (low-frequency) | **No formal licence** --- verify before commercial use | Laske, G., Masters, G., Ma, Z. & Pasyanos, M. (2013). *Update on CRUST1.0 --- a 1-degree global model of Earth's crust.* Geophys. Res. Abstr. 15, EGU2013-2658 |
| **Graw 2021** predicted seabed bulk density (`--data graw`) | seabed density (measured-density half-space) | **CC-BY 4.0** | Graw, J.H., Wood, W.T. & Phrampus, B.J. (2021). *Predicting global marine sediment density using the random forest regressor machine learning algorithm.* J. Geophys. Res. Solid Earth 126; data: Zenodo doi:[10.5281/zenodo.3762390](https://doi.org/10.5281/zenodo.3762390) |
| **NSIDC Sea Ice Index** | sea-ice concentration → elastic ice surface (monthly climatology) | U.S. Government work --- public domain | Fetterer, F., Knowles, K., Meier, W.N., Savoie, M., Windnagel, A.K. & Stafford, T. (2025). *Sea Ice Index*, Version 4 (G02135), NSIDC, doi:[10.7265/a98x-0f50](https://doi.org/10.7265/a98x-0f50) |
| **NOAA/NCEI Blended Seawinds** (`data.fetch_wind`; `--data wind` climatology) | 10 m wind → ambient noise + sea surface | U.S. Government work --- public domain | Saha, K. & Zhang, H.-M. (2022). *Hurricane and typhoon storm wind resolving NOAA NCEI Blended Sea Surface Wind (NBS) product.* Front. Mar. Sci. 9, 935549, doi:[10.3389/fmars.2022.935549](https://doi.org/10.3389/fmars.2022.935549) (NBS v2); method: Zhang, H.-M., *et al.* (2006), Geophys. Res. Lett. 33, L17714 |
| **NOAA WaveWatch III** (`data.fetch_waves`) | significant wave height → sea surface (recent) | U.S. Government work --- public domain | Tolman, H.L. (2009). *User manual and system documentation of WAVEWATCH III.* NOAA/NWS/NCEP Tech. Note 276 |
| **Copernicus WAVERYS** (`data.fetch_waves`, needs login) | significant wave height → sea surface (reanalysis, 1980→) | [Copernicus Marine License](https://marine.copernicus.eu/user-corner/service-commitments-and-licence) (free; **commercial use allowed**) | "E.U. Copernicus Marine Service Information (WAVERYS); *&lt;product DOI&gt;*"; GLOBAL_MULTIYEAR_WAV_001_032 |
| **Natural Earth** land polygons (bathymetry-map coastline) | map backdrop | **Public domain** | none required |

> A fetched environment records its provenance per layer in `env.data_sources`:
> each dataset with the **actual date and coordinates** the fetch returned, from
> which `uacpy.data` prints the required attribution and citation.

## 📬 Contact

Questions, bug reports, and contributions are welcome. For matters not
suited to a GitHub issue (collaboration proposals, private questions,
etc.), the maintainer can be reached at:

**ervul.github@gmail.com**


## 📖 Citation

``` bibtex
@software{uacpy2026,
  title   = {UACPY: Underwater ACoustics for PYthon},
  author  = {ErVuL and UACPY Contributors},
  year    = {2026},
  url     = {https://github.com/ErVuL/uacpy}
}
```


## Other interesting projects

- https://github.com/hunterakins/pykrak
- https://github.com/signetlabdei/WOSS?tab=readme-ov-file
- https://github.com/nposdalj/PropaMod
- https://github.com/marcuskd/pyram
- https://github.com/org-arl/UnderwaterAcoustics.jl
- https://github.com/SPECFEM
- https://github.com/TengjiaoHE/Multimodal-PE
