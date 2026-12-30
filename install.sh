#!/usr/bin/env bash
#
# install.sh - Build and install all UACPY native model binaries
#
# Compiles the following acoustic propagation models:
#   - OALIB (Acoustics-Toolbox): Kraken, KrakenC, KrakenField, Scooter, SPARC,
#     Bounce, Bellhop (Fortran)
#   - BellhopCUDA: C++/CUDA Bellhop (optional, for GPU acceleration)
#   - OASES: Ocean Acoustics and Seismics (optional, downloaded from MIT)
#   - mpiramS: Parabolic Equation model (broadband PE)
#   - ramsurf: Collins-style PE family (rams0.5 elastic, ramsurf1.5 rough surface)
#   - RAMGEO: Collins PE for range-dependent layered fluid seabeds
#   - multimodal_pe: uacpy's own multimodal PE solver (needs LAPACK)
#   - star: uacpy's own two-way solver (needs a C++17 compiler and Eigen; uses
#     a CUDA device where nvcc is found)
#
# Layout produced:
#   uacpy/bin/oalib/       — Kraken, KrakenC, KrakenField, Scooter, SPARC,
#                            Bounce, Bellhop (Fortran)
#   uacpy/bin/bellhopcuda/ — BellhopCXX / BellhopCUDA (C++/CUDA)
#   uacpy/bin/oases/       — OASES suite
#   uacpy/bin/mpirams/     — mpiramS PE model
#   uacpy/bin/ramsurf/     — Collins rams0.5 (elastic), ramsurf1.5 (rough surface)
#   uacpy/bin/ramgeo/      — RAMGEO
#   uacpy/bin/multimodal_pe/ — multimodal PE
#   uacpy/bin/star/       — STAR
#
# By default runs interactively. Use -y/--yes for non-interactive mode.
#
set -euo pipefail

# Per-run build logs live under a mktemp dir (fixed /tmp names collide
# between users on a shared machine and can be pre-created as symlinks);
# allocated after argument parsing so --help leaves nothing behind.
BUILD_LOG_DIR=""

# What the durable build record actually managed to leave on disk. Empty means
# it could not be written; the summary reads these rather than asserting.
BUILD_RECORD_WRITTEN=""
BUILD_LOGS_COPIED=""

# -------------------------
# Colors for pretty output
# -------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# -------------------------
# Directories & defaults
# -------------------------
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
OALIB_DIR="${SCRIPT_DIR}/uacpy/third_party/Acoustics-Toolbox"   # Fortran suite
BHC_DIR="${SCRIPT_DIR}/uacpy/third_party/bellhopcuda"           # C++/CUDA bellhop
OASES_DIR="${SCRIPT_DIR}/uacpy/third_party/oases"               # OASES
MPIRAMS_DIR="${SCRIPT_DIR}/uacpy/third_party/mpiramS"           # mpiramS PE
RAMSURF_DIR="${SCRIPT_DIR}/uacpy/third_party/ramsurf"           # Collins RAM family
RAMGEO_DIR="${SCRIPT_DIR}/uacpy/third_party/ramgeo"             # RAMGEO (RD layered fluid)
MULTIMODAL_PE_DIR="${SCRIPT_DIR}/uacpy/native/multimodal_pe"    # multimodal PE (uacpy's own source)
STAR_DIR="${SCRIPT_DIR}/uacpy/native/star"    # STAR (uacpy's own source)
BIN_ROOT="${SCRIPT_DIR}/uacpy/bin"

BIN_DIR_OALIB="${BIN_ROOT}/oalib"
BIN_DIR_BELLHOP="${BIN_ROOT}/bellhopcuda"
BIN_DIR_OASES="${BIN_ROOT}/oases"
BIN_DIR_MPIRAMS="${BIN_ROOT}/mpirams"
BIN_DIR_RAMSURF="${BIN_ROOT}/ramsurf"
BIN_DIR_RAMGEO="${BIN_ROOT}/ramgeo"
BIN_DIR_MULTIMODAL_PE="${BIN_ROOT}/multimodal_pe"
BIN_DIR_STAR="${BIN_ROOT}/star"

# Offline data cache (downloaded public datasets for uacpy.data's local backend;
# gitignored, never bundled). Override at runtime with $UACPY_DATA_CACHE.
DATA_CACHE_DIR="${UACPY_DATA_CACHE:-${SCRIPT_DIR}/data_cache}"
# WOA23 download settings: 1° annual+monthly temperature & salinity (decav).
WOA_RESOLUTION="1.00"
WOA_CODE="01"
WOA_DECADE="decav"
# GEBCO 2025 ice-surface elevation grid, direct NetCDF from CEDA (no auth,
# ~7.5 GB). The digest is checked before the download is promoted into the
# cache; clear it to disable that check.
GEBCO_NC_URL="https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2025/ice_surface_elevation/netcdf/GEBCO_2025.nc?download=1"
GEBCO_MD5="cd18ddc4162134465af310f714d50f01"

# GlobSed v3 total sediment thickness NetCDF (NOAA NCEI archive). Fetched with
# curl: NCEI/Akamai throttles Python urllib to a trickle, but serves curl fast.
GLOBSED_NC_URL="https://www.ncei.noaa.gov/data/oceans/archive/arc0231/0305030/1.1/data/0-data/GlobSed/GlobSed_package3/GlobSed-v3.nc"

# Bellhopcuda commit we build against, on uacpy's fork of the upstream
# (github.com/ErVuL/bellhopcuda, see .gitmodules): upstream v1.5 plus the
# Francois-Garrison fix recorded in third_party/MODIFICATIONS.md. Tags are
# mutable, so an immutable commit SHA is preferred. When
# BELLHOPCUDA_COMMIT_SHA is non-empty install.sh checks out that exact
# commit; otherwise it falls back to BELLHOPCUDA_TAG with a loud warning.
# The tag is left empty on purpose: the SHA is the pin, and upstream's v1.5
# tag (which the fork inherits) does not carry the fix.
BELLHOPCUDA_TAG=""
BELLHOPCUDA_COMMIT_SHA="e9f464a7df0c0ec4711da4246bd094ca8a26c8cc"

# Default behavior: interactive
AUTO_YES=0         # 0 = interactive (prompt the user); 1 = assume "yes"
FORCE=0
BELLHOP_VERSION="" # "fortran", "cxx", or "cuda" (empty => prompt/auto)
INSTALL_OASES=""   # "yes" or "no" (empty => prompt/auto)
INSTALL_DATA=""    # comma list of $DATA_IDS | "all" | "no" (empty => skip)
# Every dataset id a download_* function below implements — the one source of
# truth for both --data validation and the "all" expansion.
DATA_IDS="gebco woa23 sediment emodnet coastline globsed crust1 diesing seaice glodap wind graw"
BUILD_MODELS=1     # 0 with --no-models: skip all native builds (data-only install)

# -------------------------
# Per-component build status
# -------------------------
# Every build phase sets one of these to "ok" / "partial" / "failed" by one
# rule (component_status), or leaves it "skipped", and (optionally) appends a
# one-line note. The final summary prints every component in the same format
# so the user sees a single, consistent report.
STATUS_OALIB="skipped"        # Bellhop (Fortran) + Kraken/KrakenC/Bounce/Scooter/SPARC/KrakenField
STATUS_BELLHOPCUDA="skipped"  # bellhopcxx / bellhopcuda (optional)
STATUS_OASES="skipped"        # OAST / OASN / OASR / OASP / OASS / OASSP (optional)
STATUS_MPIRAMS="skipped"      # mpiramS PE
STATUS_RAMSURF="skipped"      # rams0.5 + ramsurf1.5
STATUS_RAMGEO="skipped"       # RAMGEO (RD layered fluid)
STATUS_MULTIMODAL_PE="skipped"  # multimodal PE
STATUS_STAR="skipped"  # STAR
STATUS_DATA="skipped"         # offline data cache (the --data datasets)
NOTE_OALIB=""
NOTE_BELLHOPCUDA=""
NOTE_OASES=""
NOTE_MPIRAMS=""
NOTE_RAMSURF=""
NOTE_RAMGEO=""
NOTE_MULTIMODAL_PE=""
NOTE_STAR=""
NOTE_DATA=""

# A status describes this run; the bin directories outlive it. Nothing in them
# is deleted when a build fails or a component is not selected, and uacpy runs
# whatever they hold. So each component records the executables this run
# installed, and the summary names the ones an earlier run left in place.
# Space-padded names: membership is a `case` glob (bash 3.2 has no
# associative arrays).
INSTALLED_NOW_OALIB=" "
INSTALLED_NOW_BELLHOPCUDA=" "
INSTALLED_NOW_OASES=" "
INSTALLED_NOW_MPIRAMS=" "
INSTALLED_NOW_RAMSURF=" "
INSTALLED_NOW_RAMGEO=" "
INSTALLED_NOW_MULTIMODAL_PE=" "
INSTALLED_NOW_STAR=" "

# The executables the OALIB and OASES rows answer for; the package launches
# every one of them. Defined here because the summary reads them on a
# --no-models run too, which skips the build block.
OALIB_REQUIRED_BASENAMES=(field.exe kraken.exe krakenc.exe bounce.exe scooter.exe sparc.exe bellhop.exe bellhop3d.exe)
POSSIBLE_OASES_BINS=(oasn2_bin oast2 oasr2 oasp2 oass2 oassp2)

# Pretty-print one component status row. Used by the final summary.
print_status_row() {
    local label="$1" status="$2" note="$3"
    local color symbol
    case "$status" in
        ok)      color="$GREEN";  symbol="✓ installed" ;;
        partial) color="$YELLOW"; symbol="◐ partial  " ;;
        failed)  color="$RED";    symbol="✗ failed   " ;;
        skipped) color="$YELLOW"; symbol="– skipped  " ;;
        *)       color="$NC";     symbol="? unknown  " ;;
    esac
    printf "  ${color}%s${NC}  %-22s %s\n" "$symbol" "$label" "$note"
}

# Fortran architecture flags shared by every Fortran build in this script
# (OALIB, mpiramS, ramsurf). OASES is excluded — it ships -O2 with no
# -march and is already portable. Default targets the build host: -march=native
# on x86, -mcpu=native on aarch64. gfortran on aarch64 rejects CPU names like
# apple-m2 under -march= (which only accepts the fixed armv8.x-a/armv9.x-a
# list) — the equivalent knob there is -mcpu=. Set UACPY_FORTRAN_ARCH_FLAGS
# (e.g. "-march=x86-64-v3") to produce binaries portable across a CPU family
# instead of pinned to the build host.
case "$(uname -m)" in
    arm64|aarch64) FORTRAN_ARCH_FLAGS="${UACPY_FORTRAN_ARCH_FLAGS:--mcpu=native}" ;;
    *)             FORTRAN_ARCH_FLAGS="${UACPY_FORTRAN_ARCH_FLAGS:--march=native -mtune=native}" ;;
esac

# -------------------------
# Helpers
# -------------------------
command_exists() {
    command -v "$1" &> /dev/null
}

get_nproc() {
    nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2
}

# Reads the answer to one interactive prompt into $ANSWER; $1 is the prompt.
# Every prompt of this script reads through here, for one rule: no input is
# not an answer. Enter alone is one — a line was read and it is empty, the
# caller's default. End-of-file with nothing read (a closed stdin, /dev/null,
# a pipe that ran dry) stops the run instead: taken as the default it answers
# "No" to "Build propagation models?", so `RUN ./install.sh` in a Dockerfile
# builds nothing and exits 0. A last line without its newline is an answer.
# The test is read's status and not whether stdin is a terminal, so
# `yes | ./install.sh` keeps answering.
read_answer() {
    ANSWER=""
    if read -r -p "$1" ANSWER || [[ -n "$ANSWER" ]]; then
        return 0
    fi
    echo "" >&2
    echo -e "${RED}No answer to read for the prompt: $1${NC}" >&2
    echo -e "${YELLOW}install.sh asks its questions on standard input, which is closed or has run out.${NC}" >&2
    echo -e "${YELLOW}Run without prompts with -y/--yes, or answer every question with a flag:${NC}" >&2
    echo -e "${YELLOW}  --bellhop fortran|cxx|cuda --oases yes|no --data LIST|no${NC}" >&2
    echo -e "${YELLOW}or, for a data-only run, --no-models --data LIST|no.${NC}" >&2
    exit 1
}

prompt_yes_no() {
    if [[ $AUTO_YES -eq 1 ]]; then
        return 0
    fi
    while true; do
        read_answer "$1 [y/N]: "
        case "$ANSWER" in
            [Yy]* ) return 0 ;;
            [Nn]*|"" ) return 1 ;;
            * ) echo "Please answer y or n." ;;
        esac
    done
}

# install.sh is a pure builder — it does not install system packages itself.
# When a dependency is missing we print the per-OS install command and exit so
# the user (or CI image) can provision once and rerun. The full per-OS list
# also lives in README.md → "Install dependencies".
fail_missing() {
    # $1 = tool / library name, $2 = pre-formatted install hint
    echo -e "${RED}Missing dependency: $1${NC}" >&2
    echo -e "${YELLOW}$2${NC}" >&2
    echo -e "See README.md → 'Install dependencies' for the full per-OS list." >&2
    exit 1
}

# Render an install hint for the detected package manager.
# Args: $1 apt-pkg  $2 dnf/yum-pkg  $3 pacman-pkg  $4 brew-pkg
hint_for() {
    case "$PACKAGE_MANAGER" in
        apt)    echo "Install with: sudo apt-get install -y $1" ;;
        dnf)    echo "Install with: sudo dnf install -y $2" ;;
        yum)    echo "Install with: sudo yum install -y $2" ;;
        pacman) echo "Install with: sudo pacman -S --noconfirm $3" ;;
        brew)   echo "Install with: brew install $4" ;;
        *)      echo "Install one of: $1 (apt) / $2 (dnf) / $3 (pacman) / $4 (brew)" ;;
    esac
}

# Completes one summary row's note with what the component's bin directory
# holds apart from this run's products:
#   kept from an earlier build: …  executables there that this run did not
#                                  install. uacpy runs them all the same.
#   missing: …                     executables that are not there, unless the
#                                  row is skipped.
# Args: $1 the note so far, $2 the row's status, $3 the bin directory,
#       $4 the space-padded names this run installed there,
#       $5.. the executables the row answers for.
row_note() {
    local note="$1" status="$2" dir="$3" now="$4" kept="" missing="" name
    shift 4
    for name in "$@"; do
        case "$now" in *" $name "*) continue ;; esac
        if [ -x "$dir/$name" ]; then
            kept="${kept}${name}, "
        else
            missing="${missing}${name}, "
        fi
    done
    if [[ -n "$kept" ]]; then
        note="${note:+${note}; }kept from an earlier build: ${kept%, }"
    fi
    if [[ -n "$missing" && "$status" != "skipped" ]]; then
        note="${note:+${note}; }missing: ${missing%, }"
    fi
    printf '%s\n' "$note"
}

# The sentence the Bellhop row ends with: the backend a uacpy run that names
# none gets. That is the first of CUDA > C++ > Fortran whose binary is
# installed (BELLHOP_BINARIES in uacpy/models/bellhop/_backend.py), whichever
# run installed it — so a bellhopcuda kept from an earlier build stays the
# default over the bellhopcxx or the Fortran bellhop.exe this run built.
bellhop_default_note() {
    local label name now
    if [ -x "$BIN_DIR_BELLHOP/bellhopcuda" ]; then
        label="CUDA"; name="bellhopcuda"; now="$INSTALLED_NOW_BELLHOPCUDA"
    elif [ -x "$BIN_DIR_BELLHOP/bellhopcxx" ]; then
        label="C++"; name="bellhopcxx"; now="$INSTALLED_NOW_BELLHOPCUDA"
    elif [ -x "$BIN_DIR_OALIB/bellhop.exe" ]; then
        label="Fortran"; name="bellhop.exe"; now="$INSTALLED_NOW_OALIB"
    else
        echo "no Bellhop binary installed"
        return 0
    fi
    case "$now" in
        *" $name "*) echo "default Bellhop backend: ${label} (${name})" ;;
        *)           echo "default Bellhop backend: ${label} (${name}, kept from an earlier build)" ;;
    esac
}

# The status of a component this run built, by one rule for all of them:
#   ok       the build returned 0 and this run installed every executable
#   partial  it did not, and the bin directory holds at least one of them —
#            installed by this run or kept from an earlier one
#   failed   it holds none
# Args: $1 build exit status, $2 the bin directory, $3 the space-padded names
#       this run installed there, $4.. the executables the component makes.
component_status() {
    local rc="$1" dir="$2" now="$3" name complete=1 installed=0
    shift 3
    for name in "$@"; do
        case "$now" in *" $name "*) ;; *) complete=0 ;; esac
        if [ -x "$dir/$name" ]; then
            installed=1
        fi
    done
    if [[ "$rc" -eq 0 && "$complete" -eq 1 ]]; then
        echo "ok"
    elif [[ "$installed" -eq 1 ]]; then
        echo "partial"
    else
        echo "failed"
    fi
}

# Copies the executables a build made from its tree into the component's bin
# directory; INSTALLED_LIST then holds their names, space-padded, and
# INSTALLED_NUMBER how many they are.
# After a make that returned 0 the whole tree is this run's — make rebuilt
# what was out of date and vouches for the rest — and every executable in it
# is installed. After one that failed the tree also holds what earlier builds
# left, so only an executable written since this run's builds started ($2, a
# file created before the first of them) is copied. The binary an earlier run
# installed for any other stays in place, and the summary names it. Without
# that file nothing can be shown to be this run's — `-nt` against a missing
# file would call every leftover fresh — so nothing is copied, and
# INSTALL_CAVEAT holds the clause the row's note says it with.
# Beside each executable it installs goes a note of the compiler and flags it
# was built with ($3; no note when empty), which the build record reads.
# Args: $1 build exit status, $2 the start-of-builds marker, $3 compiler and
#       flags, $4 the build tree, $5 the bin directory, $6.. executable paths
#       under $4, each installed under its basename.
install_built() {
    local rc="$1" started="$2" built_with="$3" src="$4" dest="$5" path name
    shift 5
    INSTALLED_LIST=" "
    INSTALLED_NUMBER=0
    INSTALL_CAVEAT=""
    if [[ "$rc" -ne 0 ]] && [ ! -f "$started" ]; then
        INSTALL_CAVEAT="; the marker of when the builds started is gone, so nothing of this failed build was installed"
        echo -e "  ${YELLOW}No marker of when this run's builds started (${started:-none}): what the failed build made cannot be told from what an earlier one left.${NC}"
    fi
    for path in "$@"; do
        name="$(basename "$path")"
        if [ ! -f "$src/$path" ]; then
            echo -e "  ${YELLOW}Not built: ${path}${NC}"
        elif [[ "$rc" -ne 0 ]] && { [ ! -f "$started" ] || [ "$started" -nt "$src/$path" ]; }; then
            echo -e "  ${YELLOW}Not shown to be this run's, not installed: ${path}${NC}"
        else
            cp "$src/$path" "$dest/$name"
            chmod +x "$dest/$name"
            echo -e "  ✓ Installed: ${GREEN}${name}${NC}"
            INSTALLED_LIST="${INSTALLED_LIST}${name} "
            INSTALLED_NUMBER=$((INSTALLED_NUMBER + 1))
            if [[ -n "$built_with" ]]; then
                mkdir -p "$dest/.build-flags" 2>/dev/null || true
                rm -f "$dest/.build-flags/$name" 2>/dev/null || true
                printf '%s\n' "$built_with" 2>/dev/null > "$dest/.build-flags/$name" || true
            fi
        fi
    done
}

# Readies a component's build tree for this run's compiler and flags. Run from
# the tree, before make.
# make rebuilds a file whose sources changed, not one whose flags did: over a
# tree built with other flags it finds nothing to do, the binary keeps the old
# ones, and the build record would state the new. So what the tree's objects
# were built with is recorded, and the tree is cleaned first when that is not
# this run's compiler and flags — or when there is no record, as for a tree
# built before one was kept. --force cleans whatever the record says.
# The record is <bin dir>/.build-flags/_tree: under uacpy/bin, which is
# gitignored and which no `make clean` reaches, not in the vendored tree.
# --force runs the tree's own `make clean`. So does a clean for changed flags
# when that recipe removes nothing but what the build writes (mpiramS,
# ramsurf, ramgeo). The Toolbox's also deletes every *.png, *.eps, *.grn,
# *.shd and *.prt under its tree and the outputs of its test cases — files a
# user's own runs leave there, and nobody asked for them to go. For it the
# directories the build writes in are given ($4..), and the clean nobody
# asked for removes from them, and no deeper, the objects, module files,
# libraries and executables.
# Args: $1 component name, $2 its bin directory, $3 compiler and flags,
#       $4.. the directories of the tree to clean of build products, when its
#       own `make clean` removes more than those.
prepare_build_tree() {
    local name="$1" record="$2/.build-flags/_tree" built_with="$3" recorded=""
    shift 3
    if [ -f "$record" ]; then
        recorded="$(cat "$record" 2>/dev/null || true)"
    fi
    if [ "$FORCE" -eq 1 ]; then
        echo -e "${YELLOW}Cleaning previous ${name} builds (--force)...${NC}"
    elif [[ "$recorded" == "$built_with" ]]; then
        return 0
    elif [[ -n "$recorded" ]]; then
        echo -e "${YELLOW}${name}: compiler or flags changed since the last build — rebuilding from clean.${NC}"
        echo "    was: ${recorded}"
        echo "    now: ${built_with}"
    else
        echo -e "${YELLOW}${name}: no record of what an earlier build used — building from clean.${NC}"
    fi
    rm -f "$record" 2>/dev/null || true
    if [ "$FORCE" -eq 1 ] || [ "$#" -eq 0 ]; then
        make clean 2>/dev/null || true
    else
        find "$@" -maxdepth 1 -type f \
            \( -name '*.o' -o -name '*.mod' -o -name '*.a' -o -name '*.exe' \) \
            -exec rm -f {} + 2>/dev/null || true
    fi
    mkdir -p "${record%/*}" 2>/dev/null || true
    printf '%s\n' "$built_with" 2>/dev/null > "$record" \
        || echo -e "${YELLOW}Cannot write ${record}: ${name} is built from clean again on the next run.${NC}"
}

# What the installed executables $2.. of bin directory $1 were built with, as
# the build record states it: the note install_built left beside each one.
# One line when they agree; one line per executable when they do not, as
# after a failed build that installed some programs beside an earlier run's.
built_with() {
    local dir="$1" name note first="" each="" same=1 found=0
    shift
    for name in "$@"; do
        if [ ! -x "$dir/$name" ]; then
            continue
        fi
        note=""
        if [ -f "$dir/.build-flags/$name" ]; then
            note="$(cat "$dir/.build-flags/$name" 2>/dev/null || true)"
        fi
        if [[ -z "$note" ]]; then
            note="unknown — built before flag stamps"
        fi
        if [[ "$found" -eq 0 ]]; then
            first="$note"
        elif [[ "$note" != "$first" ]]; then
            same=0
        fi
        found=1
        each="${each}"$'\n'"    ${name}: ${note}"
    done
    if [[ "$found" -eq 0 ]]; then
        echo "<not installed>"
    elif [[ "$same" -eq 1 ]]; then
        echo "$first"
    else
        echo "differs by executable${each}"
    fi
}

# A component's status as the build record states it: this run's, except that
# a component this run skipped whose bin directory holds executables from an
# earlier run is "kept from an earlier build", with the UTC time of the newest
# of them — uacpy runs those binaries, so "skipped" would leave them unrecorded.
# Args: $1 the component's status, $2 the bin directory, $3.. its executables.
record_status() {
    local status="$1" dir="$2" name newest=""
    shift 2
    if [[ "$status" == "skipped" ]]; then
        for name in "$@"; do
            if [ -x "$dir/$name" ] && { [ -z "$newest" ] || [ "$dir/$name" -nt "$newest" ]; }; then
                newest="$dir/$name"
            fi
        done
    fi
    if [[ -n "$newest" ]]; then
        echo "kept from an earlier build ($(date -u -r "$newest" '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null || echo 'date unknown'))"
    else
        echo "$status"
    fi
}

# Sorts file $1 by its first four bytes. Returns
#   0  a NetCDF dataset: "CDF" then 1, 2 or 5 (the classic, 64-bit-offset and
#      64-bit-data formats), or 0x89 "HDF" (NetCDF-4, which is an HDF5 file)
#   1  four bytes were read, and they are none of those
#   2  nothing could be read — not a regular file, no permission, od missing
#      or failing — and NETCDF_UNREAD says which
#   3  the file was read and is shorter than four bytes
# curl exits 0 on any 200, whatever the body — an error page, a login page, a
# JSON refusal — and none of those starts like a grid, so the four bytes tell
# a grid from what a server says in its place. 1 and 2 are kept apart because
# they are not the same knowledge: a file known to be something else, and a
# file nothing is known about, which may be a good grid this user cannot read.
netcdf_kind() {
    local magic="" status=0
    NETCDF_UNREAD=""
    if [ ! -f "$1" ]; then
        NETCDF_UNREAD="it is not a regular file"
        return 2
    fi
    if ! command_exists od; then
        NETCDF_UNREAD="od, which reads its first bytes, is not installed"
        return 2
    fi
    magic="$(od -An -tx1 -N4 "$1" 2>/dev/null)" || status=$?
    if [ "$status" -ne 0 ]; then
        NETCDF_UNREAD="it cannot be read (od exit ${status})"
        return 2
    fi
    magic="${magic//[[:space:]]/}"
    case "$magic" in
        43444601|43444602|43444605|89484446) return 0 ;;
    esac
    if [ "${#magic}" -eq 8 ]; then
        return 1
    fi
    return 3
}

# Whether file $1 is a NetCDF dataset (netcdf_kind 0).
is_netcdf() {
    local kind=0
    netcdf_kind "$1" || kind=$?
    [ "$kind" -eq 0 ]
}

# What file $1 starts with, for the line that says it is not the dataset: its
# first bytes in hex and, as far as they read as text, the text.
file_start() {
    local hex="" text=""
    if [ -s "$1" ]; then
        hex="$(od -An -tx1 -N8 "$1" 2>/dev/null || true)"
        IFS= read -r -n 48 text 2>/dev/null < "$1" || true
    fi
    hex="${hex//[[:space:]]/}"
    if [[ -z "$hex" ]]; then
        echo "nothing (an empty or unreadable file)"
    else
        echo "0x${hex} \"${text//[^[:print:]]/.}\""
    fi
}

# Moves a downloaded NetCDF grid from its staging name ($1) to its place in
# the cache ($2), if a NetCDF grid is what it is. Returns
#   0  moved
#   1  it is something else: the staging file is removed, and the lines say
#      what was expected and what arrived
#   2  it could not be checked: the staging file is left where it is — it may
#      be the grid, and it may predate this run, which resumes a partial file
#      it finds — and the line says where
# In neither failure does anything take the final name. NETCDF_REFUSAL holds
# the word the caller records in NOTE_DATA.
promote_netcdf() {
    local kind=0
    netcdf_kind "$1" || kind=$?
    if [ "$kind" -eq 0 ]; then
        mv -f "$1" "$2"
        return 0
    fi
    if [ "$kind" -eq 2 ]; then
        NETCDF_REFUSAL="unchecked"
        echo -e "  ${RED}✗ ${2##*/}: the download could not be checked — ${NETCDF_UNREAD} — and is not installed. It is left at $1${NC}"
        return 2
    fi
    NETCDF_REFUSAL="not-netcdf"
    echo -e "  ${RED}✗ ${2##*/}: what the server sent is not a NetCDF file — not installed.${NC}"
    echo "      expected: a file starting with CDF 01, CDF 02, CDF 05 or 0x89 HDF"
    echo "      got:      $(file_start "$1")"
    rm -f "$1"
    return 1
}

# Whether the grid an earlier run left at $1 can be used as cached. Returns
#   0  it is there and it is NetCDF
#   1  it has to be fetched: it is not there; or it is shorter than any
#      NetCDF file; or four bytes were read and say it is something else — an
#      error page an earlier run moved into the cache on curl's exit status —
#      and that file has been removed, so that nothing opens it meanwhile
#   2  it is there and could not be checked. It is left exactly as it is, and
#      the caller must not fetch over it: in a cache shared between users it
#      may be a good grid, gigabytes of it, that this user cannot read.
# Being there and non-empty decides nothing: an error page is both.
cached_netcdf() {
    local kind=0
    if [ ! -e "$1" ] && [ ! -L "$1" ]; then
        return 1
    fi
    netcdf_kind "$1" || kind=$?
    case "$kind" in
        0)  return 0 ;;
        1)  echo -e "  ${YELLOW}${1##*/} in the cache is not a NetCDF file (it starts with $(file_start "$1")) — removed; fetching it again.${NC}"
            if rm -f "$1" 2>/dev/null; then
                return 1
            fi
            NETCDF_UNREAD="it is not a NetCDF file and cannot be removed"
            ;;
        3)  echo -e "  ${YELLOW}${1##*/} in the cache is shorter than any NetCDF file — fetching it again.${NC}"
            return 1 ;;
    esac
    echo -e "  ${YELLOW}${1##*/} in the cache could not be checked — ${NETCDF_UNREAD} — and is left as it is; nothing is fetched over it.${NC}"
    return 2
}

# What a dataset function returns once a fetch has failed: 2 when the cache
# still holds a good grid at $1 — a forced re-fetch that did not come through
# leaves the earlier one — and 1 when it holds none.
after_failed_fetch() {
    if is_netcdf "$1"; then
        return 2
    fi
    return 1
}

# One resilient-download policy shared by EVERY curl fetch (OASES + each data
# grid). For multi-GB single streams this matters:
#   --http1.1          HTTP/2 mid-stream CANCELs (curl exit 92) on long transfers
#   -C -               resume the partial `-o` file from its current size
#   --retry-all-errors plain --retry ignores transport errors like exit 92 / 18
#   --retry 3 / delay  quick in-process retries for transient blips
#   --connect-timeout  bound the connect phase so a dead host fails fast
#   --proto-redir      -L follows a redirect wherever it points; =https keeps
#                      it from sending the transfer on over plain http
#                      (in curl since 7.20.2)
# Curl's *internal* --retry does not reliably resume mid-stream (it restarts from
# the launch offset), so a flaky server that closes the connection early (curl
# exit 18, "bytes missing") makes no forward progress. We therefore wrap it in an
# outer loop that RE-INVOKES curl: each fresh call resumes from the partial via
# `-C -`, and because these hosts (CEDA/NCEI/WOA) answer a Range request with
# `206 Partial Content`, the file grows monotonically across a flaky link instead
# of restarting a 7.5 GB download from zero. Bounded so a no-range / dead host
# still terminates.
# Usage: robust_curl <url> <output-path> [extra curl args…]  (extras precede URL).
robust_curl() {
    local url="$1" out="$2"; shift 2
    local attempt=0 max_attempts=20 rc http_code
    while :; do
        # Fetches with resume, and leaves retrying to the outer loop. curl
        # fixes the ``-C -`` offset when it starts, so an internal ``--retry``
        # restarts at that offset and discards whatever the failed attempt
        # wrote -- a multi-gigabyte grid is then fetched repeatedly from zero.
        # Each pass of the loop is a fresh curl that re-reads the partial file,
        # so every retry resumes.
        #
        # ``--speed-limit``/``--speed-time`` end a transfer that has stalled at
        # under 1 kB/s for 30 s, which the next pass resumes, rather than
        # holding a dead connection until ``--connect-timeout`` or the server
        # drops it.
        http_code=$(curl -fL --proto-redir =https --http1.1 --connect-timeout 30 \
                --speed-limit 1024 --speed-time 60 \
                -C - -o "$out" -w '%{http_code}' "$@" "$url")
        rc=$?
        if (( rc == 0 )); then
            return 0
        fi
        # Exit 1 is a protocol curl will not speak: here, a redirect to
        # something other than https. That is a refusal, not a transfer to
        # resume, and the next pass would be refused the same way.
        if (( rc == 1 )); then
            echo -e "  ${RED}${url} redirects to a protocol other than https — refused, not retrying${NC}" >&2
            return 1
        fi
        # Exit 22 means the server answered with an HTTP error (>= 400, since
        # -f). Those are permanent apart from the rate-limit codes, so
        # continuing the outer loop just burns the budget: a renamed URL would
        # cost 20 requests and 100 s of sleeps before the caller heard about
        # it, and a 26-file download loop far more. Report it now.
        if (( rc == 22 )) && [[ "$http_code" != "429" && "$http_code" != "408" ]]; then
            echo -e "  ${RED}HTTP ${http_code} for ${url} — permanent, not retrying${NC}" >&2
            return 1
        fi
        # Exit 7 is "could not connect": the host answers instantly with a
        # rejection, or nothing listens at all. Two more invocations cover a
        # balancer blip, and further rounds only multiply sleeps against a
        # down host — the same policy the python fetchers apply to
        # ECONNREFUSED.
        if (( rc == 7 )); then
            if (( attempt >= 2 )); then
                echo -e "  ${RED}cannot connect for ${url} — host down or refusing; not retrying further${NC}" >&2
                return 1
            fi
            attempt=$((attempt + 1))
            continue
        fi
        attempt=$((attempt + 1))
        if (( attempt >= max_attempts )); then
            return 1
        fi
        local have=0; [ -f "$out" ] && have=$(wc -c < "$out" 2>/dev/null || echo 0)
        echo -e "  ${YELLOW}download interrupted (outer retry ${attempt}/${max_attempts}," \
                "have ${have} bytes) — resuming in 5s...${NC}" >&2
        sleep 5
    done
}


# -------------------------
# Parse CLI args
# -------------------------
print_help() {
    cat <<EOF
Usage: $0 [options]

Builds all native acoustic model binaries for UACPY.
By default, runs interactively and prompts for options.

Options:
  -y, --yes            Non-interactive mode - assume yes and auto-detect
  --force              Force rebuild even if binaries exist
  --bellhop [fortran|cxx|cuda]
                       Pre-select which Bellhop variant to build *in addition
                       to* Fortran Bellhop. Fortran Bellhop is always built as
                       the reference implementation.
                         fortran — Fortran only (no C++/CUDA build)
                         cxx     — Fortran + C++ Bellhop (CPU, requires CMake)
                         cuda    — Fortran + CUDA Bellhop (GPU, needs nvcc + CMake)
                       Naming a variant also answers "Build propagation
                       models?" with yes.
  --oases [yes|no]     Download and build OASES (MIT, distributed separately):
                         yes — Download from MIT and build OAST/OASN/OASR/OASP/OASS/OASSP
                               (also a yes to "Build propagation models?")
                         no  — Skip OASES entirely
  --data [LIST]        Download public datasets for uacpy.data's offline backend
                       into ./data_cache (gitignored). LIST is a comma list of:
                         gebco     — GEBCO 2025 bathymetry grid (~7.5 GB, CEDA)
                         woa23     — WOA23 T/S climatology grids (NCEI)
                         sediment  — NCEI grain-size DB (public domain, ~3 MB)
                         emodnet   — EMODnet seabed substrate, Folk 5cl,
                                     European seas (CC-BY, ~200 MB; needs shapely)
                         coastline — Natural Earth land polygons (public domain)
                         globsed   — GlobSed total sediment thickness, global
                                     (NOAA NCEI, public domain, ~11 MB)
                         crust1    — CRUST1.0 layered Vp/Vs/density, global,
                                     low-frequency seabed (~1 MB, no formal licence)
                         diesing   — Diesing 2020 global deep-sea seafloor
                                     lithology map (CC-BY, ~40 MB; needs pyproj)
                         seaice    — NSIDC sea-ice concentration monthly
                                     climatology (public domain; needs tifffile)
                         glodap    — GLODAPv2.2016b mapped seawater pH, global
                                     (CC-BY, ~211 MB tarball → pH grid)
                         wind      — NBS 10 m wind-speed monthly climatology
                                     (NOAA, public domain; needs netCDF4)
                         graw      — Graw 2021 predicted seabed bulk density,
                                     global 5' (Zenodo, CC-BY, ~37 MB; needs netCDF4)
                         all       — all of the above   |   no — skip (default)
  --no-models          Skip ALL native propagation-model builds (no compilers
       (--data-only)   needed). Pure-Python install — pairs with --data for an
                       offline data-only setup. Build prerequisites are skipped.
  -h, --help           Show this help

Examples:
  ./install.sh                     # Interactive: prompts for choices
  ./install.sh -y                  # Auto-detect everything, no prompts
  ./install.sh --bellhop cuda      # Use CUDA Bellhop, prompt for rest
  ./install.sh --oases no          # Skip OASES, prompt for rest
  ./install.sh --bellhop cxx --oases yes --data no   # Every choice by flag: no prompts
  ./install.sh --data sediment     # Only the small public-domain sediment DB
  ./install.sh --data crust1,globsed    # Low-frequency layered seabed stack
  ./install.sh --data all          # Full stack (gebco,woa23,sediment,emodnet,coastline,globsed,crust1,diesing,seaice,glodap,wind,graw)
  ./install.sh --no-models --data all   # Data-only: no compilers, offline stack
EOF
}

# Guard the value of a flag that takes one.
# Args: $1 flag, $2 the next token (may be absent), $3 the accepted spellings.
# An option-shaped token is never a value: `--data --yes` would otherwise set
# INSTALL_DATA='--yes' and drop the -y the user did pass, committing a
# multi-hour run to choices they never made.
require_value() {
    if [[ -z "${2:-}" || "$2" == -* ]]; then
        echo -e "${RED}$1 requires an argument: $3${NC}" >&2
        echo "Run '$0 --help' for the accepted values." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -y|--yes)
            AUTO_YES=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --bellhop)
            require_value --bellhop "${2:-}" 'fortran|cxx|cuda'
            BELLHOP_VERSION="$2"
            shift 2
            ;;
        --oases)
            require_value --oases "${2:-}" 'yes|no'
            INSTALL_OASES="$2"
            shift 2
            ;;
        --data)
            require_value --data "${2:-}" 'gebco,woa23,sediment,emodnet,coastline,globsed,crust1,diesing,seaice,glodap,wind,graw|all|no'
            INSTALL_DATA="$2"
            shift 2
            ;;
        --no-models|--data-only)
            BUILD_MODELS=0
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            # Stop rather than warn and continue: the run that follows is hours
            # long, and a misspelt flag means it is not the run that was asked
            # for.
            echo -e "${RED}Unknown argument: $1${NC}" >&2
            echo "Run '$0 --help' for the accepted flags." >&2
            exit 1
            ;;
    esac
done

# The one interpreter every uacpy.data probe and download below runs under.
# Resolved once so the import probes and the downloads agree on which Python
# they mean, and printed in the banner so a "not importable" note names the
# interpreter that was tried. Precedence: an explicit UACPY_PYTHON in the
# environment, the repo's own uacpy_venv, the active virtualenv, then the
# python3 on PATH.
UACPY_PYTHON="${UACPY_PYTHON:-}"
resolve_uacpy_python() {
    if [ -n "$UACPY_PYTHON" ]; then
        return 0
    fi
    if [ -x "$SCRIPT_DIR/uacpy_venv/bin/python" ]; then
        UACPY_PYTHON="$SCRIPT_DIR/uacpy_venv/bin/python"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        UACPY_PYTHON="$VIRTUAL_ENV/bin/python"
    else
        UACPY_PYTHON="python3"
    fi
}
resolve_uacpy_python

# Per-run build logs (kept after the run for post-mortem reading).
BUILD_LOG_DIR="$(mktemp -d -t uacpy_build_logs.XXXXXX)"

# -------------------------
# OS detection
# -------------------------
OS=""
PACKAGE_MANAGER=""
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="Linux"
    if command_exists apt-get; then
        PACKAGE_MANAGER="apt"
    elif command_exists dnf; then
        PACKAGE_MANAGER="dnf"
    elif command_exists yum; then
        PACKAGE_MANAGER="yum"
    elif command_exists pacman; then
        PACKAGE_MANAGER="pacman"
    fi
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macOS"
    PACKAGE_MANAGER="brew"
    # Apple Silicon's Homebrew lives under /opt/homebrew/bin and isn't on
    # the default user PATH. Without this, `command_exists brew` and
    # subsequently `gfortran` fail even when the user has installed them.
    if [ -d /opt/homebrew/bin ]; then
        export PATH="/opt/homebrew/bin:$PATH"
    fi
    if command_exists brew; then
        BREW_GCC_PREFIX="$(brew --prefix gcc 2>/dev/null || true)"
        if [ -n "$BREW_GCC_PREFIX" ] && [ -d "$BREW_GCC_PREFIX/bin" ]; then
            export PATH="$BREW_GCC_PREFIX/bin:$PATH"
        fi
    fi
else
    echo -e "${RED}Unsupported OS: $OSTYPE${NC}"
    exit 1
fi

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  UACPY Model Installer${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Detected OS: ${GREEN}$OS${NC}"
echo -e "python: ${GREEN}${UACPY_PYTHON}${NC}"
if [[ $AUTO_YES -eq 1 ]]; then
    echo -e "Mode: ${YELLOW}Non-interactive (auto-detect)${NC}"
else
    echo -e "Mode: ${GREEN}Interactive${NC}"
fi
echo ""

# OpenMP usage per component:
#   - OALIB (AT):     no OpenMP directives
#   - bellhopcxx/cuda: no OpenMP in the cmake config
#   - ramsurf:        no OpenMP directives
#   - mpiramS:        !$OMP loop in peramx.f90 — requires -fopenmp
#   - multimodal_pe:  !$OMP loops over the Padé terms — requires -fopenmp
#   - star:           omp pragmas over the slabs — built without -fopenmp where
#                     the C++ compiler has none, for the same field
# The Fortran ones link libgomp, which gfortran provides natively on every
# supported platform (brew's libomp is the LLVM/clang runtime and is
# unrelated).

# Offer a data-only install interactively (mirrors choose_oases / choose_data).
# The command line answers the question itself with --no-models (no), with -y
# (yes), and with a flag that names something to build — --bellhop, whatever
# its value, or --oases yes: nobody picks a Bellhop variant or asks for OASES
# for a run that builds nothing. --oases no and --data name no build and leave
# the question open.
choose_models() {
    if [[ "$BUILD_MODELS" != "1" ]]; then
        return 0          # --no-models already set on the command line
    fi
    if [[ $AUTO_YES -eq 1 ]]; then
        return 0          # non-interactive default: build the models
    fi
    if [[ -n "$BELLHOP_VERSION" || "$INSTALL_OASES" == "yes" ]]; then
        return 0          # --bellhop <variant> / --oases yes: a build is asked for
    fi
    echo -e "${BLUE}Build native propagation models (Bellhop, Kraken, RAM, OASES, ...)?${NC}"
    echo "  Compiling them needs gfortran/make (and optionally cmake/nvcc)."
    echo "  Answer No for a pure-Python, data-only install (no compilers needed)."
    echo ""
    if ! prompt_yes_no "Build propagation models?"; then
        BUILD_MODELS=0
    fi
    return 0
}

choose_models

# --no-models: a data-only install. Preset the model selections so their prompts
# are skipped, mark every model component "skipped", and gate the build region
# below. The offline data cache (choose_data + download) still runs. The
# presets also overwrite a --bellhop / --oases yes given beside --no-models:
# of the two contradictory requests, the data-only one is the run.
if [[ "$BUILD_MODELS" != "1" ]]; then
    echo -e "${YELLOW}--no-models: skipping native propagation-model builds (data-only).${NC}"
    echo ""
    BELLHOP_VERSION="fortran"   # value unused; just bypasses the prompt
    INSTALL_OASES="no"
    NOTE_OALIB="skipped (--no-models)"
    NOTE_BELLHOPCUDA="skipped (--no-models)"
    NOTE_OASES="skipped (--no-models)"
    NOTE_MPIRAMS="skipped (--no-models)"
    NOTE_RAMSURF="skipped (--no-models)"
    NOTE_RAMGEO="skipped (--no-models)"
    NOTE_MULTIMODAL_PE="skipped (--no-models)"
    NOTE_STAR="skipped (--no-models)"
fi

# -------------------------
# Choose Bellhop variant
# -------------------------
choose_bellhop() {
    if [[ -n "$BELLHOP_VERSION" ]]; then
        case "$BELLHOP_VERSION" in
            fortran|cxx|cuda) return 0 ;;
            *)
                # Stop rather than fall through to the default, as above: a
                # misspelt value otherwise silently selects a different -- and
                # more expensive -- backend than the one asked for.
                echo -e "${RED}Invalid --bellhop argument: ${BELLHOP_VERSION}${NC}" >&2
                echo "Expected 'fortran', 'cxx' or 'cuda' (lowercase)." >&2
                exit 1
                ;;
        esac
    fi

    # Non-interactive: auto-detect best available
    if [[ $AUTO_YES -eq 1 ]]; then
        if command_exists nvcc; then
            BELLHOP_VERSION="cuda"
        elif command_exists cmake && (command_exists g++ || command_exists clang++); then
            BELLHOP_VERSION="cxx"
        else
            BELLHOP_VERSION="fortran"
        fi
        return 0
    fi

    # interactive selection
    # Fortran Bellhop is always built as the reference implementation; this
    # prompt only controls whether to *also* build a C++/CUDA variant.
    echo -e "${BLUE}Fortran Bellhop will be built.${NC}"
    echo "Additionally build a C++/CUDA variant?"
    echo ""
    echo "  1) No           — Fortran only"
    echo "  2) Yes, C++ CPU — Also build bellhopcxx (requires CMake + C++ compiler)"
    if command_exists nvcc; then
        echo -e "  3) Yes, CUDA    — Also build bellhopcuda (GPU) ${GREEN}(nvcc detected)${NC}"
    else
        echo -e "  3) Yes, CUDA    — Also build bellhopcuda (GPU) ${YELLOW}(nvcc not found)${NC}"
    fi
    echo ""
    read_answer "Enter choice [1]: "
    ch="${ANSWER:-1}"
    case "$ch" in
        1) BELLHOP_VERSION="fortran" ;;
        2) BELLHOP_VERSION="cxx" ;;
        3) BELLHOP_VERSION="cuda" ;;
        *) echo -e "${YELLOW}Invalid choice; defaulting to Fortran only${NC}"; BELLHOP_VERSION="fortran" ;;
    esac
}

if [[ "$BUILD_MODELS" == "1" ]]; then
    choose_bellhop
    echo -e "Selected Bellhop variant: ${GREEN}${BELLHOP_VERSION}${NC}"
    echo ""
fi

# -------------------------
# Choose whether to install OASES
# -------------------------
# OASES is not redistributable with UACPY and must be downloaded from MIT.
# We ask up-front so the user can opt out before any network traffic or build
# time is spent.
choose_oases() {
    if [[ -n "$INSTALL_OASES" ]]; then
        case "$INSTALL_OASES" in
            yes|no) return 0 ;;
            *)
                # Stop, for the same reason an unknown FLAG stops the run: the
                # build that follows is hours long. Warning and clearing the
                # value handed the run to the AUTO_YES default below, so
                # `--oases NO` (a plausible typo for `no`) downloaded ~100 MB
                # from acoustics.mit.edu and built the whole OASES suite --
                # the exact opposite of the request, at exit 0.
                echo -e "${RED}Invalid --oases argument: ${INSTALL_OASES}${NC}" >&2
                echo "Expected 'yes' or 'no' (lowercase)." >&2
                exit 1
                ;;
        esac
    fi

    # Non-interactive mode defaults to yes; the build section below skips
    # the download when the source tree is already present locally.
    if [[ $AUTO_YES -eq 1 ]]; then
        INSTALL_OASES="yes"
        return 0
    fi

    echo -e "${BLUE}Install OASES (OAST, OASN, OASR, OASP, OASS, OASSP)?${NC}"
    echo "  OASES is distributed separately by MIT and is not bundled with UACPY."
    echo "  Saying yes will download the source from acoustics.mit.edu and build it."
    echo ""
    if prompt_yes_no "Download and install OASES?"; then
        INSTALL_OASES="yes"
    else
        INSTALL_OASES="no"
    fi
}

if [[ "$BUILD_MODELS" == "1" ]]; then
    choose_oases
    if [[ "$INSTALL_OASES" == "yes" ]]; then
        echo -e "OASES: ${GREEN}will be installed${NC}"
    else
        echo -e "OASES: ${YELLOW}skipped${NC}"
    fi
    echo ""
fi

# Choose which (if any) offline datasets to download for uacpy.data's local
# backend. Mirrors choose_oases: respects an explicit --data flag, otherwise
# prompts interactively. Because the grids are large (GEBCO ~7.5 GB), -y does NOT
# auto-download — the user must opt in via --data or the prompt.
validate_data_selection() {
    # Drop unknown ids from a --data list, the way choose_bellhop / choose_oases
    # reject their flags. Unvalidated, a typo matches no ``data_requested``
    # below, short-circuits every download, and still reports the cache as
    # installed — a green summary row for a directory that was never filled.
    local kept="" dropped="" tok
    local IFS=','
    for tok in $INSTALL_DATA; do
        [[ -z "$tok" ]] && continue
        if [[ " $DATA_IDS " == *" $tok "* ]]; then
            kept="${kept}${tok},"
        else
            dropped="${dropped}${tok} "
        fi
    done
    dropped="${dropped% }"
    if [[ -n "$dropped" ]]; then
        echo -e "${YELLOW}Unknown --data dataset(s): ${dropped}${NC}"
        echo -e "${YELLOW}Valid ids: ${DATA_IDS// /, } (or 'all' / 'no').${NC}"
        NOTE_DATA="${NOTE_DATA} unknown:${dropped// /,}"
    fi
    INSTALL_DATA="${kept%,}"
    if [[ -z "$INSTALL_DATA" ]]; then
        # Nothing recognised: the request cannot be honoured at all, so the
        # summary says failed rather than skipped or ok.
        INSTALL_DATA="no"
        [[ -n "$dropped" ]] && STATUS_DATA="failed"
        return 1
    fi
    return 0
}

choose_data() {
    if [[ -n "$INSTALL_DATA" ]]; then
        case "$INSTALL_DATA" in
            all|no) ;;
            *) validate_data_selection || true ;;
        esac
        return 0
    fi
    if [[ $AUTO_YES -eq 1 ]]; then
        INSTALL_DATA="no"
        return 0
    fi
    echo -e "${BLUE}Offline data cache (uacpy.data local backend → ./data_cache)?${NC}"
    echo "  Optional public datasets so uacpy.data works offline, with no rate"
    echo "  limits. Downloaded only if you opt in; never bundled. Mostly public"
    echo "  domain / CC-BY; CRUST1.0 has no formal licence (verify for commercial)."
    echo ""
    if ! prompt_yes_no "Configure offline datasets now?"; then
        INSTALL_DATA="no"
        return 0
    fi
    local sel=""
    prompt_yes_no "  • Coastline: Natural Earth land polygons (~tens of MB, public domain)?" \
        && sel="${sel}coastline,"
    prompt_yes_no "  • Sediment samples: NCEI grain-size DB (~3 MB, public domain)?" \
        && sel="${sel}sediment,"
    prompt_yes_no "  • EMODnet seabed substrate: Folk 5cl, European seas + Caribbean (~200 MB, CC-BY 4.0)?" \
        && sel="${sel}emodnet,"
    prompt_yes_no "  • GlobSed total sediment thickness, global (~11 MB, public domain)?" \
        && sel="${sel}globsed,"
    prompt_yes_no "  • CRUST1.0 layered Vp/Vs/density, global, low-freq (~1 MB, no formal licence)?" \
        && sel="${sel}crust1,"
    prompt_yes_no "  • Diesing 2020 global deep-sea seafloor lithology (~40 MB, CC-BY 4.0)?" \
        && sel="${sel}diesing,"
    prompt_yes_no "  • Graw 2021 predicted seabed bulk density, global 5' (~37 MB, CC-BY 4.0)?" \
        && sel="${sel}graw,"
    prompt_yes_no "  • NSIDC sea-ice monthly climatology (built from ~120 grids, public domain)?" \
        && sel="${sel}seaice,"
    prompt_yes_no "  • NBS 10 m wind-speed monthly climatology (NOAA/NCEI 1991-2020, public domain)?" \
        && sel="${sel}wind,"
    prompt_yes_no "  • WOA23 sound-speed climatology grids (~hundreds of MB, public domain)?" \
        && sel="${sel}woa23,"
    prompt_yes_no "  • GLODAPv2.2016b mapped seawater pH, global (~211 MB tarball → pH grid, CC-BY 4.0)?" \
        && sel="${sel}glodap,"
    prompt_yes_no "  • GEBCO 2025 bathymetry grid (~7.5 GB, public domain)?" \
        && sel="${sel}gebco,"
    INSTALL_DATA="${sel%,}"
    if [[ -z "$INSTALL_DATA" ]]; then
        INSTALL_DATA="no"
    fi
    return 0
}

choose_data

if [[ -n "$INSTALL_DATA" && "$INSTALL_DATA" != "no" ]]; then
    echo -e "Offline data: ${GREEN}${INSTALL_DATA}${NC}"
else
    echo -e "Offline data: ${YELLOW}skipped${NC}"
fi
echo ""

# =====================================================================
# Native model builds (prerequisites + compilation). Gated by --no-models:
# a data-only install skips this entire block (no compilers required) and
# proceeds straight to the offline data cache + summary. The helper functions
# defined inside are only used inside; the data block below does not need them.
# =====================================================================
if [[ "$BUILD_MODELS" == "1" ]]; then

# -------------------------
# Check and install prerequisites
# -------------------------

# gfortran (always required: OALIB, mpiramS, OASES are all Fortran)
if ! command_exists gfortran; then
    fail_missing "gfortran" \
        "$(hint_for gfortran gcc-gfortran gcc-fortran gcc)"
fi
# The compiler's own identification, part of what each Fortran component is
# recorded as built with: a tree another gfortran built is rebuilt.
FC_ID="$(gfortran --version 2>/dev/null | head -n1 || true)"
echo -e "✓ gfortran: ${GREEN}${FC_ID}${NC}"

# make (always required)
if ! command_exists make; then
    if [[ "$OS" == "macOS" ]]; then
        fail_missing "make" \
            "Install Xcode Command Line Tools: xcode-select --install"
    else
        fail_missing "make" "$(hint_for make make make make)"
    fi
fi
echo -e "✓ make: ${GREEN}$(make --version | head -n1)${NC}"

# LAPACK (multimodal_pe only: without it that solver is not built). Sets LAPACK_LIBS to the first
# library set a program calling it links with: OpenBLAS, which factorises
# several times faster than the reference library, then the reference one;
# on macOS, Accelerate, which ships with the system.
find_lapack() {
    local probe candidate
    probe="$(mktemp -d)"
    printf 'external zsytrf\ncall zsytrf()\nend\n' > "${probe}/probe.f90"
    LAPACK_LIBS=""
    for candidate in "-framework Accelerate" "-lopenblas" "-llapack -lblas"; do
        if [[ "$candidate" == -framework* && "$OS" != "macOS" ]]; then
            continue
        fi
        # shellcheck disable=SC2086  # the candidate is a list of link flags
        if gfortran -o "${probe}/probe" "${probe}/probe.f90" $candidate >/dev/null 2>&1; then
            LAPACK_LIBS="$candidate"
            break
        fi
    done
    rm -rf "$probe"
    [ -n "$LAPACK_LIBS" ]
}
if find_lapack; then
    echo -e "✓ LAPACK: ${GREEN}${LAPACK_LIBS}${NC}"
else
    echo -e "${YELLOW}⚠ LAPACK not found: the multimodal PE will not be built.${NC}"
    echo -e "${YELLOW}$(hint_for libopenblas-dev openblas-devel openblas openblas)${NC}"
fi

# A C++17 compiler and the Eigen headers (star only: without them that solver
# is not built). Sets STAR_CXX, EIGEN_CFLAGS to the first include path a
# program using Eigen compiles with, and STAR_OPENMP to -fopenmp where the
# compiler links it, empty otherwise.
find_eigen() {
    local probe candidate
    STAR_CXX="${CXX:-g++}"
    EIGEN_CFLAGS=""
    STAR_OPENMP=""
    probe="$(mktemp -d)"
    printf '#include <Eigen/Dense>\nint main() { return Eigen::MatrixXd::Zero(1, 1)(0, 0); }\n' > "${probe}/probe.cpp"
    for candidate in "$(pkg-config --cflags eigen3 2>/dev/null || true)" \
                     -I/usr/include/eigen3 -I/usr/local/include/eigen3 \
                     -I/opt/homebrew/include/eigen3; do
        [ -n "$candidate" ] || continue
        # shellcheck disable=SC2086  # the candidate is a list of flags
        if "$STAR_CXX" -std=c++17 $candidate -o "${probe}/probe" "${probe}/probe.cpp" >/dev/null 2>&1; then
            EIGEN_CFLAGS="$candidate"
            break
        fi
    done
    printf '#include <omp.h>\nint main() { return omp_get_max_threads() < 1; }\n' > "${probe}/omp.cpp"
    if "$STAR_CXX" -fopenmp -o "${probe}/omp" "${probe}/omp.cpp" >/dev/null 2>&1; then
        STAR_OPENMP="-fopenmp"
    fi
    rm -rf "$probe"
    [ -n "$EIGEN_CFLAGS" ]
}
if find_eigen; then
    STAR_CXX_ID="$("$STAR_CXX" --version 2>/dev/null | head -n1 || true)"
    echo -e "✓ Eigen: ${GREEN}${EIGEN_CFLAGS}${NC}"
else
    echo -e "${YELLOW}⚠ a C++17 compiler with Eigen not found: STAR will not be built.${NC}"
    echo -e "${YELLOW}$(hint_for libeigen3-dev eigen3-devel eigen eigen)${NC}"
fi

# The CUDA part of star: STAR_NVCC is nvcc where it compiles that part, empty
# otherwise. A host compiler newer than the ones nvcc knows has to be allowed.
# STAR runs with or without it.
find_star_nvcc() {
    local probe option
    STAR_NVCC=""
    command_exists nvcc || return 1
    probe="$(mktemp -d)"
    printf 'int main() { return 0; }\n' > "${probe}/main.cu"
    for option in "" " -allow-unsupported-compiler"; do
        # shellcheck disable=SC2086  # an empty option is no argument
        if nvcc$option -std=c++17 -DSTAR_CUDA -o "${probe}/probe" "${probe}/main.cu" "${STAR_DIR}/star_cuda.cu" >/dev/null 2>&1; then
            STAR_NVCC="nvcc$option"
            break
        fi
    done
    rm -rf "$probe"
    [ -n "$STAR_NVCC" ]
}
if find_star_nvcc; then
    echo -e "✓ nvcc compiles: ${GREEN}STAR will use a CUDA device where there is one${NC}"
fi

# CMake (required for bellhopcxx/bellhopcuda only — not for the Fortran build)
check_cmake() {
    if command_exists cmake; then
        echo -e "✓ cmake: ${GREEN}$(cmake --version | head -n1)${NC}"
        return 0
    fi
    fail_missing "cmake" "$(hint_for cmake cmake cmake cmake)"
}

# C++ compiler (required for bellhopcxx/bellhopcuda only)
check_cxx_compiler() {
    if command_exists g++; then
        echo -e "✓ g++: ${GREEN}$(g++ --version | head -n1)${NC}"
        return 0
    elif command_exists clang++; then
        echo -e "✓ clang++: ${GREEN}$(clang++ --version | head -n1)${NC}"
        return 0
    fi
    fail_missing "C++ compiler (g++ or clang++)" \
        "$(hint_for g++ gcc-c++ gcc gcc)"
}

# git (required when fetching GLM for bellhopcxx/bellhopcuda)
check_git() {
    if command_exists git; then
        return 0
    fi
    fail_missing "git" "$(hint_for git git git git)"
}

# curl (required only if downloading OASES)
check_curl() {
    if command_exists curl; then
        return 0
    fi
    fail_missing "curl" "$(hint_for curl curl curl curl)"
}


# tar (required only when extracting the OASES tarball)
check_tar() {
    if command_exists tar; then
        return 0
    fi
    fail_missing "tar" "$(hint_for tar tar tar tar)"
}


# CUDA
check_cuda() {
    if command_exists nvcc; then
        cuda_ver=$(nvcc --version | grep -o -E "release [0-9]+\.[0-9]+" | head -n1 || true)
        echo -e "✓ nvcc found: ${GREEN}${cuda_ver}${NC}"
        return 0
    fi
    echo -e "${YELLOW}CUDA (nvcc) not found.${NC}"
    return 1
}

# bellhopcuda + GLM submodule sanity check. bellhopcuda is a git submodule
# pinned to a commit on uacpy's fork (see .gitmodules); GLM is a nested submodule of
# bellhopcuda. Both are populated by `git submodule update --init --recursive`,
# which we attempt automatically if the directory looks empty.
check_bellhopcuda_submodule() {
    if [ -f "$BHC_DIR/CMakeLists.txt" ] && [ -f "$BHC_DIR/glm/glm/glm.hpp" ]; then
        echo -e "✓ bellhopcuda submodule (with GLM) initialized"
        fixup_bhc_dotgit
        pin_bellhopcuda_tag
        return 0
    fi

    # Try to initialize automatically — works when the user did a fresh clone
    # without --recurse-submodules.
    if [ -f "$SCRIPT_DIR/.gitmodules" ] && command_exists git; then
        echo -e "${BLUE}Initializing bellhopcuda + GLM submodules...${NC}"
        (cd "$SCRIPT_DIR" && git submodule update --init --recursive) 2>&1 | tail -5 || true
        if [ -f "$BHC_DIR/CMakeLists.txt" ] && [ -f "$BHC_DIR/glm/glm/glm.hpp" ]; then
            echo -e "${GREEN}✓ submodules initialized${NC}"
            fixup_bhc_dotgit
            pin_bellhopcuda_tag
            return 0
        fi
    fi

    fail_missing "bellhopcuda submodule" \
        "Run: git submodule update --init --recursive (from the uacpy repo root)"
}

# bellhopcuda's config/CMakeLists.txt installs a clang-format pre-commit hook
# with file(COPY ... ${PROJECT_SOURCE_DIR}/.git/hooks/), which needs .git to be
# a real directory. In a submodule checkout .git is a one-line
# "gitdir: <path>" pointer file, so that copy fails with "Not a directory".
# This replaces the pointer file with a symlink to the directory it names.
# The link target is relative to $BHC_DIR, the way git's own pointer is, so a
# checkout that is copied or moved as a whole keeps a link that resolves; an
# absolute target dangles as soon as the tree moves. A link that is already
# relative and resolves is left untouched; an absolute or dangling one is
# rebuilt from the directory it resolves to, or from git's standard
# .git/modules/<submodule path> location when it no longer resolves.
fixup_bhc_dotgit() {
    local dotgit="$BHC_DIR/.git" gitdir_rel gitdir_abs link_target
    if [ -L "$dotgit" ]; then
        link_target="$(readlink "$dotgit")"
        if [[ "$link_target" != /* ]] && [ -d "$dotgit/" ]; then
            return 0
        fi
        gitdir_abs="$(cd "$dotgit/" 2>/dev/null && pwd -P)" \
            || gitdir_abs="$SCRIPT_DIR/.git/modules/uacpy/third_party/bellhopcuda"
    elif [ -f "$dotgit" ]; then
        gitdir_rel="$(sed -n 's|^gitdir: ||p' "$dotgit")"
        if [ -z "$gitdir_rel" ]; then
            return 0
        fi
        gitdir_abs="$(cd "$BHC_DIR" && cd "$gitdir_rel" 2>/dev/null && pwd -P)" || return 0
    else
        return 0   # a real .git directory (not a submodule checkout) or nothing
    fi
    if [ ! -f "$gitdir_abs/HEAD" ]; then
        return 0   # not a git directory: leave whatever is there alone
    fi
    if realpath --relative-to=/ / >/dev/null 2>&1; then
        link_target="$(realpath --relative-to="$BHC_DIR" "$gitdir_abs")"
    else
        link_target="$("${UACPY_PYTHON:-python3}" -c 'import os, sys; print(os.path.relpath(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))' "$gitdir_abs" "$BHC_DIR")"
    fi
    rm -f "$dotgit"
    ln -s "$link_target" "$dotgit"
}

# Force the bellhopcuda submodule HEAD to $BELLHOPCUDA_COMMIT_SHA (preferred,
# immutable) or $BELLHOPCUDA_TAG (mutable upstream alias) as a fallback.
pin_bellhopcuda_tag() {
    if ! command_exists git; then
        echo -e "${YELLOW}git not available; skipping bellhopcuda tag verification${NC}"
        return 0
    fi

    # Refuse to clobber uncommitted work in the submodule. A developer running
    # install.sh after editing third_party/bellhopcuda/ would otherwise lose
    # those changes silently.
    if [ -n "$(git -C "$BHC_DIR" status --porcelain 2>/dev/null)" ]; then
        echo -e "${YELLOW}bellhopcuda submodule has uncommitted changes; skipping pin to avoid clobbering work.${NC}"
        return 0
    fi

    # Prefer the commit SHA when set — tags are mutable upstream and a SHA
    # locks the supply chain.
    local pin_ref
    if [ -n "$BELLHOPCUDA_COMMIT_SHA" ]; then
        pin_ref="$BELLHOPCUDA_COMMIT_SHA"
    else
        echo -e "${YELLOW}BELLHOPCUDA_COMMIT_SHA is unset; pinning to mutable tag ${BELLHOPCUDA_TAG}. Set the SHA in install.sh for supply-chain integrity.${NC}"
        pin_ref="$BELLHOPCUDA_TAG"
    fi

    local current_sha current_tag
    current_sha="$(git -C "$BHC_DIR" rev-parse HEAD 2>/dev/null || true)"
    current_tag="$(git -C "$BHC_DIR" describe --tags --exact-match 2>/dev/null || true)"
    if [ -n "$BELLHOPCUDA_COMMIT_SHA" ] && [[ "$current_sha" == "$BELLHOPCUDA_COMMIT_SHA"* ]]; then
        echo -e "✓ bellhopcuda at commit ${GREEN}${BELLHOPCUDA_COMMIT_SHA}${NC}"
        return 0
    fi
    if [ -z "$BELLHOPCUDA_COMMIT_SHA" ] && [[ "$current_tag" == "$BELLHOPCUDA_TAG" ]]; then
        echo -e "✓ bellhopcuda at tag ${GREEN}${BELLHOPCUDA_TAG}${NC}"
        return 0
    fi

    echo -e "${BLUE}Pinning bellhopcuda to ${pin_ref}...${NC}"

    # Shallow clones (CI) may not have tags — fetch on demand.
    if ! git -C "$BHC_DIR" rev-parse --verify --quiet "${pin_ref}^{commit}" >/dev/null 2>&1; then
        echo -e "  Fetching from origin..."
        git -C "$BHC_DIR" fetch --tags origin 2>&1 | tail -3 || true
    fi
    if ! git -C "$BHC_DIR" rev-parse --verify --quiet "${pin_ref}^{commit}" >/dev/null 2>&1; then
        fail_missing "bellhopcuda ref '${pin_ref}'" \
            "Ref not found in ${BHC_DIR}. Edit BELLHOPCUDA_TAG / BELLHOPCUDA_COMMIT_SHA in install.sh or fetch manually."
    fi

    if ! git -C "$BHC_DIR" checkout --quiet "${pin_ref}"; then
        fail_missing "bellhopcuda checkout" \
            "Could not check out '${pin_ref}' in ${BHC_DIR}"
    fi

    # GLM (nested submodule) commit may differ between revisions — re-sync it.
    git -C "$BHC_DIR" submodule update --init --recursive 2>&1 | tail -3 || true

    echo -e "${GREEN}✓ bellhopcuda pinned to ${pin_ref}${NC}"
}

# Pre-checks for build paths
if [ ! -d "$OALIB_DIR" ]; then
    echo -e "${RED}Acoustics-Toolbox (OALIB) not found at:${NC}"
    echo "  $OALIB_DIR"
    echo "Please place the Acoustics-Toolbox in uacpy/third_party/Acoustics-Toolbox"
    exit 1
fi
echo -e "✓ Found OALIB (Acoustics-Toolbox): ${GREEN}$OALIB_DIR${NC}"

if [[ "$BELLHOP_VERSION" == "cxx" || "$BELLHOP_VERSION" == "cuda" ]]; then
    check_cmake
    check_cxx_compiler
    # bellhopcuda comes via the git submodule + nested GLM; both need git.
    check_git
    if [[ "$BELLHOP_VERSION" == "cuda" ]]; then
        # If we landed on cuda the user explicitly asked for it (auto-detect
        # only picks cuda when nvcc is present). Refuse to silently downgrade —
        # the user's intent (GPU build) wouldn't be honoured and the resulting
        # CPU binary would surprise downstream tooling.
        if ! check_cuda; then
            echo -e "${RED}--bellhop cuda was requested but nvcc is not on PATH.${NC}" >&2
            echo -e "${YELLOW}Install the CUDA toolkit, or pass --bellhop cxx for the CPU-only C++ build, or --bellhop fortran for the reference Fortran build.${NC}" >&2
            exit 1
        fi
    fi
    check_bellhopcuda_submodule
fi

echo ""

# -------------------------
# Make bin dirs
# -------------------------
# Clean up anything at the target path that isn't a real directory — e.g. a
# dangling symlink left over from a previous install (mkdir -p would fail with
# "File exists" on those, even though the target doesn't resolve).
ensure_dir() {
    local d="$1"
    if [ -L "$d" ] && [ ! -d "$d" ]; then
        echo -e "${YELLOW}Removing dangling symlink: $d${NC}"
        rm -f "$d"
    elif [ -e "$d" ] && [ ! -d "$d" ]; then
        echo -e "${YELLOW}Removing non-directory at: $d${NC}"
        rm -f "$d"
    fi
    mkdir -p "$d"
}

ensure_dir "$BIN_DIR_OALIB"
ensure_dir "$BIN_DIR_OASES"
ensure_dir "$BIN_DIR_BELLHOP"
ensure_dir "$BIN_DIR_MPIRAMS"
ensure_dir "$BIN_DIR_RAMSURF"
ensure_dir "$BIN_DIR_RAMGEO"
ensure_dir "$BIN_DIR_MULTIMODAL_PE"
ensure_dir "$BIN_DIR_STAR"

# Marks the start of this run's builds: after a build that fails, what its
# tree holds from before this moment is an earlier build's (install_built).
# The file is under uacpy/bin, on the file system the trees are on, so both
# dates are kept to the same precision.
BUILD_STARTED="$BIN_ROOT/.build-started"
touch "$BUILD_STARTED" 2>/dev/null || BUILD_STARTED=""

# -------------------------
# Build bellhopcxx / bellhopcuda (if selected)
# -------------------------
if [[ "$BELLHOP_VERSION" == "cxx" || "$BELLHOP_VERSION" == "cuda" ]]; then
    echo -e "${BLUE}=== Building Bellhop (${BELLHOP_VERSION}) ===${NC}"
    cd "$BHC_DIR"

    BUILD_DIR="$BHC_DIR/build"
    # Default to incremental rebuilds (CMake handles dirty-source dependency
    # tracking). --force wipes the build dir so cmake reconfigures from scratch.
    if [ "$FORCE" -eq 1 ]; then
        rm -rf "$BUILD_DIR"
    fi
    mkdir -p "$BUILD_DIR"

    # BHC_BUILD_EXAMPLES=OFF skips the bellhopcuda/examples/*.cpp programs.
    # uacpy doesn't use them, and at least examples/background.cpp depends
    # on a transitive #include <cstring> that GCC >= 13 no longer provides,
    # so leaving examples enabled breaks the overall build.
    # bellhopcuda v1.5+ sets CMAKE_CUDA_ARCHITECTURES=native via SetupCommon,
    # so nvcc auto-targets the local GPU.
    CMAKE_OPTIONS="-DCMAKE_BUILD_TYPE=Release -DBHC_BUILD_EXAMPLES=OFF"
    if [[ "$BELLHOP_VERSION" == "cuda" ]]; then
        CMAKE_OPTIONS="${CMAKE_OPTIONS} -DBHC_ENABLE_CUDA=ON"
        echo -e "  - CUDA support: ON (compute arch: native — auto-targeted)"
    else
        CMAKE_OPTIONS="${CMAKE_OPTIONS} -DBHC_ENABLE_CUDA=OFF"
        echo -e "  - CUDA support: OFF (CPU build)"
    fi

    # Run cmake under set +e so a CMake failure (missing CUDA arch, broken GLM
    # checkout, etc.) doesn't abort the whole installer — OALIB/mpiramS/ramsurf
    # are independent of bellhopcxx/cuda and should still get a chance to build.
    echo -e "${BLUE}Configuring CMake...${NC}"
    set +e
    cmake -S "$BHC_DIR" -B "$BUILD_DIR" $CMAKE_OPTIONS
    BHC_CONFIGURE_RC=$?

    if [ $BHC_CONFIGURE_RC -eq 0 ]; then
        echo -e "${BLUE}Building (this may take a while)...${NC}"
        NPROC=$(get_nproc)
        cmake --build "$BUILD_DIR" --config Release -j"$NPROC"
        BHC_BUILD_RC=$?
    else
        BHC_BUILD_RC=1
    fi
    set -e

    if [ $BHC_CONFIGURE_RC -eq 0 ] && [ $BHC_BUILD_RC -eq 0 ]; then
        echo -e "${GREEN}✓ Bellhop (${BELLHOP_VERSION}) build finished${NC}"
        STATUS_BELLHOPCUDA="ok"
        NOTE_BELLHOPCUDA="${BELLHOP_VERSION} → $BIN_DIR_BELLHOP"
    else
        echo -e "${YELLOW}⚠ Bellhop (${BELLHOP_VERSION}) build failed (cmake exit codes: configure=$BHC_CONFIGURE_RC, build=$BHC_BUILD_RC); continuing with other components.${NC}"
        STATUS_BELLHOPCUDA="failed"
        NOTE_BELLHOPCUDA="cmake exit codes (configure=$BHC_CONFIGURE_RC, build=$BHC_BUILD_RC)"
    fi
    echo ""
fi

# -------------------------
# Build OALIB (Acoustics-Toolbox) Fortran models
# -------------------------
# We always build via `make all` from the root of the toolbox. Running
# `make -C <subdir>` directly bypasses the root Makefile's `export FC=gfortran`
# (so $(FC) falls back to GNU make's built-in default `f77`) and also skips
# the `misc/` and `tslib/` static libraries that Kraken/Scooter depend on.
#
# We override FC/FFLAGS/etc. on the command line so they take precedence over
# the hardcoded values in the root Makefile (command-line overrides beat
# Makefile assignments unless -e is used). -k carries on past a failed target
# inside a sub-directory — the root recipe hands it to every sub-make — so one
# program that does not compile leaves the others of its directory built. It
# does not carry the root recipe past a sub-directory that failed: the ones
# after it are not visited. Either way the install step further down copies
# the programs this run did build, and the run goes on to the summary.
echo -e "${BLUE}=== Building OALIB (Acoustics-Toolbox) ===${NC}"

cd "$OALIB_DIR"

# AT has no OpenMP directives and no C in our build path
# (misc/tslib/Bellhop/Kraken/KrakenField/Scooter are pure Fortran; the .c
# files under Matlab/ aren't built). FFLAGS-only injection; the AT root
# Makefile's `export CC=gcc CFLAGS=-g` covers the C side.
# -O1 is required: KRAKENC's root finder fails at higher optimisation on
# at/tests/Noise/Sduct (documented in the AT root Makefile).
# -ffast-math is the AT root Makefile's own choice. -fno-finite-math-only
# takes back one assumption it makes, that no value is ever NaN or Inf: under
# it the compiler folds every NaN test to false, so the ISNAN checks on the
# boundary coordinates in Bellhop/bdry3DMod.f90 are compiled away and a NaN
# goes through unreported. It must follow -ffast-math — gfortran applies the
# two in command-line order. The sub-makes put FFLAGS on the link line as
# well, so it reaches both steps.
OALIB_FFLAGS="${FORTRAN_ARCH_FLAGS} -O1 -ffast-math -fno-finite-math-only -funroll-loops -fomit-frame-pointer -I../misc -I../tslib"

# Default rebuild is incremental — make tracks dependencies, though not the
# flags: prepare_build_tree cleans first when the tree was built with another
# compiler or other flags, as --force always does (a from-scratch build,
# slower but past any stale .mod / .o issue). The directories named are the
# ones the root Makefile's `all` builds in.
OALIB_BUILT_WITH="${OALIB_FFLAGS}  [${FC_ID}]"
prepare_build_tree "OALIB" "$BIN_DIR_OALIB" "$OALIB_BUILT_WITH" misc tslib Bellhop Kraken KrakenField Scooter

# OALIB is built serially (no -j). The subdirectory Makefiles (misc/, Kraken/…)
# declare Fortran module dependencies incompletely — e.g. the rule for
# AttenMod.o lists only AttenMod.o as its target, not the attenmod.mod that
# sspMod.o depends on — so a parallel build races and fails with
# "No rule to make target 'attenmod.mod'". Serial build is fast enough.
echo -e "  - Compiler: gfortran"
echo -e "  - FFLAGS:   $OALIB_FFLAGS"
echo -e "  - Parallelism: serial (upstream Makefiles race under -j)"

set +e
make -k all \
    FC=gfortran \
    FFLAGS="$OALIB_FFLAGS" \
    MAKEFLAGS= \
    2>&1 | tee "${BUILD_LOG_DIR}"/oalib_build.log
OALIB_STATUS=${PIPESTATUS[0]:-1}
set -e

if [[ $OALIB_STATUS -eq 0 ]]; then
    echo -e "${GREEN}✓ OALIB build finished${NC}"
    STATUS_OALIB="ok"
    NOTE_OALIB="$BIN_DIR_OALIB"
else
    echo -e "${YELLOW}⚠ OALIB build had issues (exit $OALIB_STATUS). See ${BUILD_LOG_DIR}/oalib_build.log${NC}"
    echo -e "${YELLOW}  Continuing. The programs this run did build are installed further down;${NC}"
    echo -e "${YELLOW}  an older binary of any other stays as it is.${NC}"
    STATUS_OALIB="partial"
    NOTE_OALIB="make exited $OALIB_STATUS (see ${BUILD_LOG_DIR}/oalib_build.log)"
fi
echo ""

# -------------------------
# Build OASES
# -------------------------
OASES_URL="https://acoustics.mit.edu/faculty/henrik/LAMSS/pub/Oases/oases.tar.gz"

# Pin the OASES tarball to a known-good sha256 to defend against supply-chain
# tampering on the acoustics.mit.edu download. install.sh refuses to extract a
# tarball whose digest does not match; on CI ($CI set) an empty pin is fatal,
# on dev workstations it triggers a one-time warning and proceeds.
# Recompute with: sha256sum "$OASES_TMP/oases.tar.gz" after a verified install.
OASES_EXPECTED_SHA256="5822e0f039eb97fc4c02405848d115d4f05ea6be00feb7c1bd5689560ad3731b"

if [[ "$INSTALL_OASES" != "yes" ]]; then
    echo -e "${YELLOW}=== Skipping OASES (not selected) ===${NC}"
    NOTE_OASES="not selected (rerun with --oases yes)"
    echo ""
else
echo -e "${BLUE}=== Building OASES ===${NC}"
if [ ! -d "$OASES_DIR" ]; then
    # curl + tar are only needed when fetching OASES — check here so a
    # cxx-only build without OASES selected doesn't require them.
    check_curl
    check_tar
    echo -e "${BLUE}Downloading OASES from $OASES_URL ...${NC}"
    OASES_TMP="$(mktemp -d)"
    # An abort between here and the rm at the end of this function must not
    # leak the scratch dir (plus its ~100 MB tarball).
    trap 'rm -rf "$OASES_TMP"' EXIT
    trap 'rm -rf "$OASES_TMP"; exit 130' INT TERM
    OASES_TARBALL="$OASES_TMP/oases.tar.gz"

    # --proto-redir =https blocks a redirect from downgrading to HTTP (kept as an
    # extra arg through the shared resilient-download policy).
    set +e
    robust_curl "$OASES_URL" "$OASES_TARBALL" \
        --proto '=https' --proto-redir '=https' --tlsv1.2
    OASES_CURL_RC=$?
    set -e

    if [ $OASES_CURL_RC -ne 0 ]; then
        echo -e "${RED}✗ Failed to download OASES (curl exit $OASES_CURL_RC). Skipping build.${NC}"
        STATUS_OASES="failed"
        NOTE_OASES="download failed (curl exit $OASES_CURL_RC)"
    else
        # Optional supply-chain pin: if a known-good digest is set, refuse to
        # extract a tarball that doesn't match. We never enforce on an empty
        # pin (first-install / dev workflow) but we do warn.
        # macOS ships `shasum -a 256` instead of `sha256sum`; pick whichever
        # is available so the pin enforces on either platform.
        OASES_SHA_OK=1
        SHA256_CMD=""
        if command_exists sha256sum; then
            SHA256_CMD="sha256sum"
        elif command_exists shasum; then
            SHA256_CMD="shasum -a 256"
        fi
        if [ -n "$OASES_EXPECTED_SHA256" ] && [ -n "$SHA256_CMD" ]; then
            OASES_ACTUAL_SHA=$($SHA256_CMD "$OASES_TARBALL" | awk '{print $1}')
            if [ "$OASES_ACTUAL_SHA" != "$OASES_EXPECTED_SHA256" ]; then
                echo -e "${RED}✗ OASES tarball checksum mismatch — refusing to extract.${NC}"
                echo -e "${RED}    expected: ${OASES_EXPECTED_SHA256}${NC}"
                echo -e "${RED}    got:      ${OASES_ACTUAL_SHA}${NC}"
                STATUS_OASES="failed"
                NOTE_OASES="sha256 mismatch (expected ${OASES_EXPECTED_SHA256}, got ${OASES_ACTUAL_SHA})"
                OASES_SHA_OK=0
            fi
        elif [ -n "$OASES_EXPECTED_SHA256" ] && [ -z "$SHA256_CMD" ]; then
            echo -e "${YELLOW}Neither sha256sum nor shasum found; cannot verify OASES tarball checksum. Install coreutils or perl-shasum to enable verification.${NC}"
        elif [ -z "$OASES_EXPECTED_SHA256" ]; then
            if [ -n "${CI:-}" ]; then
                echo -e "${RED}✗ OASES_EXPECTED_SHA256 is unset and \$CI is set — refusing to proceed.${NC}"
                echo -e "${RED}  Pin OASES_EXPECTED_SHA256 in install.sh before running on CI.${NC}"
                STATUS_OASES="failed"
                NOTE_OASES="OASES_EXPECTED_SHA256 unset on CI"
                OASES_SHA_OK=0
            else
                echo -e "${YELLOW}OASES_EXPECTED_SHA256 is unset; skipping checksum verification. Pin it for supply-chain integrity.${NC}"
            fi
        fi

        if [ "$OASES_SHA_OK" -eq 1 ]; then
            set +e
            tar -xzf "$OASES_TARBALL" -C "$OASES_TMP"
            OASES_TAR_RC=$?
            set -e
            if [ $OASES_TAR_RC -ne 0 ]; then
                echo -e "${RED}✗ tar extraction failed (exit $OASES_TAR_RC). Skipping OASES build.${NC}"
                STATUS_OASES="failed"
                NOTE_OASES="tar extract failed (exit $OASES_TAR_RC)"
            else
                # Locate the extracted root by finding the Makefile rather
                # than hard-coding "Oases_export/" — upstream has changed
                # tarball layouts before and silent fallthrough to a "skipped"
                # status row was masking real failures. BSD find on macOS
                # has no -printf, so derive the parent dir with dirname.
                OASES_MAKEFILE=$(find "$OASES_TMP" -maxdepth 2 -name Makefile 2>/dev/null | head -n 1)
                OASES_EXTRACTED_ROOT=""
                if [ -n "$OASES_MAKEFILE" ]; then
                    OASES_EXTRACTED_ROOT=$(dirname "$OASES_MAKEFILE")
                fi
                if [ -n "$OASES_EXTRACTED_ROOT" ] && [ -d "$OASES_EXTRACTED_ROOT" ]; then
                    mv "$OASES_EXTRACTED_ROOT" "$OASES_DIR"
                    echo -e "${GREEN}✓ OASES source downloaded and placed at $OASES_DIR${NC}"
                else
                    echo -e "${RED}✗ Could not locate Makefile in extracted archive (depth ≤ 2). Skipping OASES build.${NC}"
                    STATUS_OASES="failed"
                    NOTE_OASES="unexpected archive layout (no Makefile found)"
                fi
            fi
        fi
    fi
    rm -rf "$OASES_TMP"
fi

if [ -d "$OASES_DIR" ]; then
    cd "$OASES_DIR"

    # Do not overwrite shell OSTYPE; use OASES-specific variables
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OASES_HOSTTYPE="i386"
        OASES_OSTYPE="linux-linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OASES_HOSTTYPE="i386"
        OASES_OSTYPE="darwin-darwin"
    else
        OASES_HOSTTYPE="$(uname -m)"
        OASES_OSTYPE="${OSTYPE//[^[:alnum:]\.-]/}"
    fi

    # Builds OASES through a private symlink whose path holds no spaces,
    # whatever the checkout is called. Every write lands in the real tree,
    # because that is where the link points; only the name the makefiles see
    # differs.
    #
    # The link is necessary rather than tidy: ``make`` splits targets on
    # whitespace and ``$(BIN)/oast`` is a target, so a root path containing a
    # space cannot be expressed at all, quoted or not, and the vendored
    # makefiles carry that path at 48 sites across two files. A parenthesis in
    # it also breaks the shell before any file compiles --
    # "mkdir -p ${BIN} ${LIB}" (Makefile:275) reaches /bin/sh as a subshell.
    OASES_LINK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/uacpy-oases-XXXXXX")"
    ln -s "$OASES_DIR" "$OASES_LINK_DIR/oases"
    OASES_BUILD_DIR="$OASES_LINK_DIR/oases"

    export OASES_ROOT="$OASES_BUILD_DIR"
    export OASES_BIN="$OASES_BUILD_DIR/bin/${OASES_HOSTTYPE}-${OASES_OSTYPE}"
    export OASES_LIB="$OASES_BUILD_DIR/lib/${OASES_HOSTTYPE}-${OASES_OSTYPE}"

    mkdir -p "$OASES_BIN" "$OASES_LIB" \
             "$OASES_BUILD_DIR/src/${OASES_HOSTTYPE}-${OASES_OSTYPE}"
    # And build FROM the link, so a rule reaching for $(PWD) gets the plain
    # name too rather than the one it cannot use.
    cd "$OASES_BUILD_DIR"

    # The OASES root Makefile looks up per-platform settings using the key
    # "${HOSTTYPE}-${OSTYPE}" (e.g. "FC.i386-linux-linux" at line 196). Bash's
    # $HOSTTYPE / $OSTYPE are shell builtins that aren't exported, so without
    # passing them explicitly the key becomes "-" and we fall through to the
    # "FC.- = f77" stub (writes into bin/-/, lib/-/, src/-/).
    #
    # Setting HOSTTYPE=i386 / OSTYPE=linux-linux picks the Linux entry, but
    # that entry is wedged in 1996: FC=g77 (gone since ~2005) and
    # FFLAGS="-O3 -m486 -malign-double -fstrength-reduce -fexpensive-optimizations"
    # (-m486 is rejected by modern gcc/gfortran). We override FC_STMNT, CC_STMNT,
    # FFLAGS, and CFLAGS on the make command line so they beat the in-Makefile
    # platform-keyed assignments.
    #
    # The compile flags must be embedded in FC_STMNT rather than passed via
    # FFLAGS: src/makefile has a handful of rules that invoke bare "$(FC)"
    # without "$(FFLGS)" (e.g. oasgun21.o at line 69), so flags via FFLAGS
    # never reach those files. Putting them in FC_STMNT means every
    # invocation of the compiler picks them up.
    #
    #   -fallow-argument-mismatch  — demote type-mismatch errors (F77 code
    #                                relies on these; gfortran 10+ rejects by default)
    #   -std=legacy                — re-enable F77 extensions (Hollerith, etc.)
    #   -fno-automatic             — SAVE locals by default (F77 semantics)
    OASES_FC="gfortran -fallow-argument-mismatch -std=legacy -fno-automatic"
    OASES_FFLAGS="-O2"
    OASES_CFLAGS="-O2"

    echo -e "${BLUE}Starting OASES make (log -> ${BUILD_LOG_DIR}/oases_build.log)${NC}"
    echo -e "  - HOSTTYPE=${OASES_HOSTTYPE}  OSTYPE=${OASES_OSTYPE}"
    echo -e "  - FC_STMNT='${OASES_FC}'  FFLAGS=${OASES_FFLAGS}"

    # RANLB=ranlib: the OASES root Makefile only defines RANLIB.<host>-<os>
    # for the platforms it shipped with (linux, sun4-solaris, alpha-osf1, …).
    # There is no i386-darwin-darwin entry, so the lookup returns empty and
    # src/makefile's `$(RANLIB) $@` rule becomes ` /…/oaslib.a` — make then
    # tries to execute the archive as a command ("Permission denied"). Both
    # GNU and BSD `ranlib` produce a Mach-O/ELF archive index, so passing
    # it unconditionally is portable.
    set +e
    make \
        HOSTTYPE="$OASES_HOSTTYPE" \
        OSTYPE="$OASES_OSTYPE" \
        OASES_ROOT="$OASES_BUILD_DIR" \
        FC_STMNT="$OASES_FC" \
        CC_STMNT=gcc \
        FFLAGS="$OASES_FFLAGS" \
        CFLAGS="$OASES_CFLAGS" \
        LFLAGS="" \
        RANLB=ranlib \
        oases 2>&1 | tee "${BUILD_LOG_DIR}"/oases_build.log
    OASES_STATUS=${PIPESTATUS[0]:-1}
    set -e

    # Points the paths back at the real tree, then drops the link. The order
    # matters: the copy step below reads $OASES_BIN, and a link-relative value
    # there names a directory that no longer exists, so a successful build
    # installs nothing.
    export OASES_BIN="$OASES_DIR/bin/${OASES_HOSTTYPE}-${OASES_OSTYPE}"
    export OASES_LIB="$OASES_DIR/lib/${OASES_HOSTTYPE}-${OASES_OSTYPE}"
    export OASES_ROOT="$OASES_DIR"
    cd "$OASES_DIR"
    rm -rf "$OASES_LINK_DIR"

    if [[ $OASES_STATUS -eq 0 ]]; then
        echo -e "${GREEN}✓ OASES build completed${NC}"
    else
        echo -e "${YELLOW}⚠ OASES build had issues. See ${BUILD_LOG_DIR}/oases_build.log${NC}"
    fi

    # Installs the programs this build made: all six after a make that
    # returned 0, and after one that failed the ones written since the build
    # started (install_built) — the tree can hold executables of an earlier
    # build, or of a restored CI cache, and copying those would install an old
    # binary as this run's. What $BIN_DIR_OASES already holds of the others
    # stays in place and is named in the summary.
    mkdir -p "$BIN_DIR_OASES"
    install_built "$OASES_STATUS" "$BUILD_STARTED" "" "$OASES_BIN" "$BIN_DIR_OASES" "${POSSIBLE_OASES_BINS[@]}"
    INSTALLED_NOW_OASES="$INSTALLED_LIST"

    # Create compatibility symlinks if appropriate
    (cd "$BIN_DIR_OASES" || true; \
        [[ -f oast2 && ! -f oast ]] && ln -sf oast2 oast || true; \
        [[ -f oasp2 && ! -f oasp ]] && ln -sf oasp2 oasp || true; \
        [[ -f oasr2 && ! -f oasr ]] && ln -sf oasr2 oasr || true; \
        [[ -f oasn2_bin && ! -f oasn ]] && ln -sf oasn2_bin oasn || true; \
    ) || true

    if [[ $OASES_STATUS -ne 0 ]]; then
        NOTE_OASES="make exited $OASES_STATUS (see ${BUILD_LOG_DIR}/oases_build.log)${INSTALL_CAVEAT}"
        echo -e "${YELLOW}OASES is not complete: ${NOTE_OASES}${NC}"
    elif [[ $INSTALLED_NUMBER -ne ${#POSSIBLE_OASES_BINS[@]} ]]; then
        NOTE_OASES="make built $INSTALLED_NUMBER of ${#POSSIBLE_OASES_BINS[@]} programs (see ${BUILD_LOG_DIR}/oases_build.log)"
        echo -e "${YELLOW}OASES is not complete: ${NOTE_OASES}${NC}"
    else
        echo -e "${GREEN}✓ Installed $INSTALLED_NUMBER OASES components${NC}"
        NOTE_OASES="$INSTALLED_NUMBER binaries → $BIN_DIR_OASES"
    fi
fi
# One rule for the row (component_status), whether make ran or the download
# stopped before it.
STATUS_OASES="$(component_status "${OASES_STATUS:-1}" "$BIN_DIR_OASES" "$INSTALLED_NOW_OASES" "${POSSIBLE_OASES_BINS[@]}")"
echo ""
fi  # end of INSTALL_OASES gate

# -------------------------
# Build mpiramS (Fortran PE model)
# -------------------------
echo -e "${BLUE}=== Building mpiramS (Parabolic Equation) ===${NC}"
if [ -d "$MPIRAMS_DIR" ]; then
    cd "$MPIRAMS_DIR"

    # Ensure obj/ and mod/ directories exist
    mkdir -p obj mod

    echo -e "${BLUE}Compiling mpiramS (single-processor version, double precision)...${NC}"
    # -O2 without -ffast-math: PE with complex Padé recursion accumulates
    # phase over thousands of range steps, where reassociation, reciprocal
    # approximations, and -ffinite-math-only would all be unsafe.
    # -ffp-contract=off keeps the compiler from fusing a multiply and an add
    # into one FMA instruction. It does that by default wherever the target
    # CPU has the instruction — which -march=native makes the build host's —
    # and the fused operation rounds once where the two round twice, so the
    # field would depend on the machine that compiled the binary. The flag
    # follows the architecture flags, so it holds whatever
    # UACPY_FORTRAN_ARCH_FLAGS carries, and it is in LDFLAGS as -O2 and the
    # architecture flags are: under -flto the link step is the one that
    # generates the code of any object compiled for it.
    # -fopenmp is required for the !$OMP loop in peramx.f90; -flto links
    # objects with link-time optimisation.
    MPIRAMS_FFLAGS="-O2 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off -fopenmp -I mod -Wall -fuse-linker-plugin"
    MPIRAMS_LDFLAGS="-O2 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off -fopenmp -flto"
    MPIRAMS_BUILT_WITH="${MPIRAMS_FFLAGS}; LDFLAGS ${MPIRAMS_LDFLAGS}  [${FC_ID}]"
    prepare_build_tree "mpiramS" "$BIN_DIR_MPIRAMS" "$MPIRAMS_BUILT_WITH"
    # FC=gfortran is required: GNU make's built-in default is FC=f77, which
    # is set before the Makefile's `FC ?= gfortran` runs (so ?= no-ops). On
    # Ubuntu the f77 symlink resolves to gfortran; on macOS no such alias
    # exists and the build fails with "f77: No such file or directory".
    set +e
    make FC=gfortran FFLAGS="$MPIRAMS_FFLAGS" LDFLAGS="$MPIRAMS_LDFLAGS" 2>&1 | tee "${BUILD_LOG_DIR}"/mpirams_build.log
    MPIRAMS_STATUS=${PIPESTATUS[0]:-1}
    set -e

    install_built "$MPIRAMS_STATUS" "$BUILD_STARTED" "$MPIRAMS_BUILT_WITH" "$MPIRAMS_DIR" "$BIN_DIR_MPIRAMS" s_mpiram
    INSTALLED_NOW_MPIRAMS="$INSTALLED_LIST"
    STATUS_MPIRAMS="$(component_status "$MPIRAMS_STATUS" "$BIN_DIR_MPIRAMS" "$INSTALLED_NOW_MPIRAMS" s_mpiram)"
    if [[ "$STATUS_MPIRAMS" == "ok" ]]; then
        NOTE_MPIRAMS="$BIN_DIR_MPIRAMS"
    else
        echo -e "${YELLOW}⚠ mpiramS build failed. See ${BUILD_LOG_DIR}/mpirams_build.log${NC}"
        NOTE_MPIRAMS="see ${BUILD_LOG_DIR}/mpirams_build.log${INSTALL_CAVEAT}"
    fi
else
    echo -e "${YELLOW}mpiramS source not found at: $MPIRAMS_DIR. Skipping.${NC}"
    STATUS_MPIRAMS="skipped"
    NOTE_MPIRAMS="source missing: $MPIRAMS_DIR"
fi
echo ""

# -------------------------
# Build ramsurf (Collins RAM family: rams0.5 elastic, ramsurf1.5 rough surface)
# -------------------------
echo -e "${BLUE}=== Building ramsurf (Collins RAM family) ===${NC}"
if [ -d "$RAMSURF_DIR" ]; then
    cd "$RAMSURF_DIR"

    echo -e "${BLUE}Compiling rams0.5 (elastic) / ramsurf1.5 (rough surface)...${NC}"
    # -O2 without -ffast-math: long-range PE with complex Padé recursion is
    # too sensitive to reassociation, reciprocal approximations, and
    # -ffinite-math-only for unsafe-math to be acceptable. -ffp-contract=off,
    # placed after the architecture flags, keeps the compiler from fusing a
    # multiply and an add into one FMA instruction where the build host's CPU
    # has it: the fused operation rounds differently, so the field would
    # depend on the machine that compiled the binary. `-std=legacy -w`
    # accepts the F77-era idioms in Calvo's sources.
    # -fdefault-real-8 -fdefault-double-8: the Collins march outside epade is
    # single precision in stock (ram.pdf section 3), which makes refining dz past
    # ~lambda/120 lose more to round-off than the finer grid gains — measured
    # 2.19 dB against KrakenC at dz=0.0125 m, against 0.11 dB in double. The
    # epade interface declarations are promoted in the sources to match
    # (third_party/MODIFICATIONS.md). These flags are REQUIRED, not optional:
    # io/ramsurf_reader.py reads tl.grid / pcomplex.bin as 8-byte records, so a
    # single-precision build produces files uacpy cannot parse.
    RAMSURF_FFLAGS="-O2 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off -std=legacy -w -fdefault-real-8 -fdefault-double-8"
    RAMSURF_BUILT_WITH="${RAMSURF_FFLAGS}  [${FC_ID}]"
    prepare_build_tree "ramsurf" "$BIN_DIR_RAMSURF" "$RAMSURF_BUILT_WITH"
    # FC=gfortran: same reason as mpiramS — make's built-in FC=f77 wins
    # over the Makefile's `FC ?= gfortran`, and no f77 alias exists on macOS.
    set +e
    make FC=gfortran FFLAGS="$RAMSURF_FFLAGS" 2>&1 | tee "${BUILD_LOG_DIR}"/ramsurf_build.log
    RAMSURF_STATUS=${PIPESTATUS[0]:-1}
    set -e

    install_built "$RAMSURF_STATUS" "$BUILD_STARTED" "$RAMSURF_BUILT_WITH" "$RAMSURF_DIR" "$BIN_DIR_RAMSURF" rams0.5 ramsurf1.5
    INSTALLED_NOW_RAMSURF="$INSTALLED_LIST"
    STATUS_RAMSURF="$(component_status "$RAMSURF_STATUS" "$BIN_DIR_RAMSURF" "$INSTALLED_NOW_RAMSURF" rams0.5 ramsurf1.5)"
    if [[ "$STATUS_RAMSURF" == "ok" ]]; then
        NOTE_RAMSURF="$BIN_DIR_RAMSURF"
    else
        echo -e "${YELLOW}⚠ ramsurf build failed. See ${BUILD_LOG_DIR}/ramsurf_build.log${NC}"
        NOTE_RAMSURF="see ${BUILD_LOG_DIR}/ramsurf_build.log${INSTALL_CAVEAT}"
    fi
else
    echo -e "${YELLOW}ramsurf source not found at: $RAMSURF_DIR. Skipping.${NC}"
    STATUS_RAMSURF="skipped"
    NOTE_RAMSURF="source missing: $RAMSURF_DIR"
fi
echo ""

# -------------------------
# Build RAMGEO (range-dependent layered fluid PE)
# -------------------------
echo -e "${BLUE}=== Building RAMGEO (range-dependent layered fluid) ===${NC}"
if [ -d "$RAMGEO_DIR" ]; then
    cd "$RAMGEO_DIR"

    echo -e "${BLUE}Compiling ramgeo (Collins layered fluid PE)...${NC}"
    # Same numerics rationale as ramsurf: -O2 (no -ffast-math) and
    # -ffp-contract=off (no FMA fusion, which would tie the field to the
    # build host's CPU) for the complex Padé recursion, -std=legacy -w for
    # the F77-era source.
    # -fdefault-real-8 -fdefault-double-8: the Collins march outside epade is
    # single precision in stock (ram.pdf section 3), which makes refining dz past
    # ~lambda/120 lose more to round-off than the finer grid gains — measured
    # 2.19 dB against KrakenC at dz=0.0125 m, against 0.11 dB in double. The
    # epade interface declarations are promoted in the sources to match
    # (third_party/MODIFICATIONS.md). These flags are REQUIRED, not optional:
    # io/ramsurf_reader.py reads tl.grid / pcomplex.bin as 8-byte records, so a
    # single-precision build produces files uacpy cannot parse.
    RAMGEO_FFLAGS="-O2 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off -std=legacy -w -fdefault-real-8 -fdefault-double-8"
    RAMGEO_BUILT_WITH="${RAMGEO_FFLAGS}  [${FC_ID}]"
    prepare_build_tree "RAMGEO" "$BIN_DIR_RAMGEO" "$RAMGEO_BUILT_WITH"
    # FC=gfortran: make's built-in FC=f77 would otherwise win over the
    # Makefile's `FC ?= gfortran`, and no f77 alias exists on macOS
    # (gfortran ships via the Homebrew `gcc` formula). No OpenMP — RAMGEO is
    # single-threaded, like ramsurf.
    set +e
    make FC=gfortran FFLAGS="$RAMGEO_FFLAGS" 2>&1 | tee "${BUILD_LOG_DIR}"/ramgeo_build.log
    RAMGEO_STATUS=${PIPESTATUS[0]:-1}
    set -e

    install_built "$RAMGEO_STATUS" "$BUILD_STARTED" "$RAMGEO_BUILT_WITH" "$RAMGEO_DIR" "$BIN_DIR_RAMGEO" ramgeo
    INSTALLED_NOW_RAMGEO="$INSTALLED_LIST"
    STATUS_RAMGEO="$(component_status "$RAMGEO_STATUS" "$BIN_DIR_RAMGEO" "$INSTALLED_NOW_RAMGEO" ramgeo)"
    if [[ "$STATUS_RAMGEO" == "ok" ]]; then
        NOTE_RAMGEO="$BIN_DIR_RAMGEO"
    else
        echo -e "${YELLOW}⚠ RAMGEO build failed. See ${BUILD_LOG_DIR}/ramgeo_build.log${NC}"
        NOTE_RAMGEO="see ${BUILD_LOG_DIR}/ramgeo_build.log${INSTALL_CAVEAT}"
    fi
else
    echo -e "${YELLOW}RAMGEO source not found at: $RAMGEO_DIR. Skipping.${NC}"
    STATUS_RAMGEO="skipped"
    NOTE_RAMGEO="source missing: $RAMGEO_DIR"
fi
echo ""

# -------------------------
# Build multimodal_pe (uacpy's own multimodal PE solver)
# -------------------------
echo -e "${BLUE}=== Building multimodal_pe (multimodal PE) ===${NC}"
if [ -z "$LAPACK_LIBS" ]; then
    echo -e "${YELLOW}LAPACK not found. Skipping multimodal_pe.${NC}"
    STATUS_MULTIMODAL_PE="skipped"
    NOTE_MULTIMODAL_PE="needs LAPACK"
elif [ -d "$MULTIMODAL_PE_DIR" ]; then
    cd "$MULTIMODAL_PE_DIR"

    echo -e "${BLUE}Compiling multimodal_pe...${NC}"
    # -ffp-contract=off as for the other PEs (no FMA fusion, which would tie
    # the field to the build host's CPU). The Makefile adds -fopenmp.
    MULTIMODAL_PE_FFLAGS="-O2 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off"
    MULTIMODAL_PE_BUILT_WITH="${MULTIMODAL_PE_FFLAGS}; LAPACK ${LAPACK_LIBS}  [${FC_ID}]"
    prepare_build_tree "multimodal_pe" "$BIN_DIR_MULTIMODAL_PE" "$MULTIMODAL_PE_BUILT_WITH"
    set +e
    make FC=gfortran FFLAGS="$MULTIMODAL_PE_FFLAGS" LAPACK_LIBS="$LAPACK_LIBS" 2>&1 | tee "${BUILD_LOG_DIR}"/multimodal_pe_build.log
    MULTIMODAL_PE_STATUS=${PIPESTATUS[0]:-1}
    set -e

    install_built "$MULTIMODAL_PE_STATUS" "$BUILD_STARTED" "$MULTIMODAL_PE_BUILT_WITH" "$MULTIMODAL_PE_DIR" "$BIN_DIR_MULTIMODAL_PE" multimodal_pe
    INSTALLED_NOW_MULTIMODAL_PE="$INSTALLED_LIST"
    STATUS_MULTIMODAL_PE="$(component_status "$MULTIMODAL_PE_STATUS" "$BIN_DIR_MULTIMODAL_PE" "$INSTALLED_NOW_MULTIMODAL_PE" multimodal_pe)"
    if [[ "$STATUS_MULTIMODAL_PE" == "ok" ]]; then
        NOTE_MULTIMODAL_PE="$BIN_DIR_MULTIMODAL_PE"
    else
        echo -e "${YELLOW}⚠ multimodal_pe build failed. See ${BUILD_LOG_DIR}/multimodal_pe_build.log${NC}"
        NOTE_MULTIMODAL_PE="see ${BUILD_LOG_DIR}/multimodal_pe_build.log${INSTALL_CAVEAT}"
    fi
else
    echo -e "${YELLOW}multimodal_pe source not found at: $MULTIMODAL_PE_DIR. Skipping.${NC}"
    STATUS_MULTIMODAL_PE="skipped"
    NOTE_MULTIMODAL_PE="source missing: $MULTIMODAL_PE_DIR"
fi
echo ""

# -------------------------
# Build star (uacpy's own two-way solver)
# -------------------------
echo -e "${BLUE}=== Building star (STAR) ===${NC}"
if [ -z "$EIGEN_CFLAGS" ]; then
    echo -e "${YELLOW}Eigen not found. Skipping star.${NC}"
    STATUS_STAR="skipped"
    NOTE_STAR="needs a C++17 compiler and Eigen"
elif [ -d "$STAR_DIR" ]; then
    cd "$STAR_DIR"

    echo -e "${BLUE}Compiling star...${NC}"
    # -ffp-contract=off as for the PEs (no FMA fusion, which would tie the
    # field to the build host's CPU).
    STAR_CXXFLAGS="-O3 ${FORTRAN_ARCH_FLAGS} -ffp-contract=off"
    STAR_BUILT_WITH="${STAR_CXXFLAGS} ${STAR_OPENMP}${STAR_NVCC:+ ${STAR_NVCC}}  [${STAR_CXX_ID}]"
    prepare_build_tree "star" "$BIN_DIR_STAR" "$STAR_BUILT_WITH"
    set +e
    make CXX="$STAR_CXX" CXXFLAGS="$STAR_CXXFLAGS" EIGEN_CFLAGS="$EIGEN_CFLAGS" OPENMP="$STAR_OPENMP" NVCC="$STAR_NVCC" 2>&1 | tee "${BUILD_LOG_DIR}"/star_build.log
    STAR_STATUS=${PIPESTATUS[0]:-1}
    set -e

    install_built "$STAR_STATUS" "$BUILD_STARTED" "$STAR_BUILT_WITH" "$STAR_DIR" "$BIN_DIR_STAR" star
    INSTALLED_NOW_STAR="$INSTALLED_LIST"
    STATUS_STAR="$(component_status "$STAR_STATUS" "$BIN_DIR_STAR" "$INSTALLED_NOW_STAR" star)"
    if [[ "$STATUS_STAR" == "ok" ]]; then
        NOTE_STAR="$BIN_DIR_STAR${STAR_NVCC:+ (with CUDA)}"
    else
        echo -e "${YELLOW}⚠ star build failed. See ${BUILD_LOG_DIR}/star_build.log${NC}"
        NOTE_STAR="see ${BUILD_LOG_DIR}/star_build.log${INSTALL_CAVEAT}"
    fi
else
    echo -e "${YELLOW}star source not found at: $STAR_DIR. Skipping.${NC}"
    STATUS_STAR="skipped"
    NOTE_STAR="source missing: $STAR_DIR"
fi
echo ""

# -------------------------
# Install executables to bin directories
# -------------------------
echo -e "${BLUE}=== Installing executables to ${BIN_ROOT} ===${NC}"

# Install bellhopcxx/bellhopcuda artifacts (if built).
# SetupCommon.cmake sets CMAKE_RUNTIME_OUTPUT_DIRECTORY = ${CMAKE_SOURCE_DIR}/bin,
# so the linked binaries actually land in $BHC_DIR/bin, NOT $BUILD_DIR. Search
# both to stay robust against future CMake changes.
#
# Only after a build that succeeded, and only the names that build makes: the
# tree keeps what earlier builds left in it, and uacpy runs the first of
# CUDA > C++ > Fortran it finds installed. A failed build would otherwise
# install an old binary as this run's, and a C++ build — configured with CUDA
# off — would copy along the bellhopcuda of an earlier --bellhop cuda build,
# which then runs by default in place of the bellhopcxx just built. The CUDA
# configuration builds its port in addition to the C++ one.
if [[ "$BELLHOP_VERSION" == "cxx" || "$BELLHOP_VERSION" == "cuda" ]]; then
    BUILD_DIR="$BHC_DIR/build"
    BHC_OUT_DIR="$BHC_DIR/bin"
    SEARCH_NAMES=(bellhopcxx bellhopcxx2d bellhopcxx3d bellhopcxxnx2d)
    if [[ "$BELLHOP_VERSION" == "cuda" ]]; then
        SEARCH_NAMES+=(bellhopcuda bellhopcuda2d bellhopcuda3d bellhopcudanx2d)
    fi
    BHC_RC=0
    if [ "$BHC_CONFIGURE_RC" -ne 0 ] || [ "$BHC_BUILD_RC" -ne 0 ]; then
        BHC_RC=1
    fi

    # bash 3.2 (macOS default) has no associative arrays, so track seen
    # basenames as a space-padded string and test membership with a case glob.
    # find -perm -u+x replaces GNU find's -executable (absent from BSD find).
    SEEN_BHC=" "
    BHC_INSTALLED=0
    for search_root in "$BHC_OUT_DIR" "$BUILD_DIR"; do
        [ "$BHC_RC" -eq 0 ] || break
        [ -d "$search_root" ] || continue
        for name in "${SEARCH_NAMES[@]}"; do
            while IFS= read -r -d $'\0' file; do
                base=$(basename "$file")
                case "$SEEN_BHC" in *" $base "*) continue ;; esac
                SEEN_BHC="$SEEN_BHC$base "
                cp "$file" "$BIN_DIR_BELLHOP/$base"
                chmod +x "$BIN_DIR_BELLHOP/$base"
                echo -e "  ✓ Installed bellhop binary: ${GREEN}$base${NC}"
                BHC_INSTALLED=$((BHC_INSTALLED + 1))
            done < <(find "$search_root" -type f -perm -u+x -name "$name" -print0 2>/dev/null || true)
        done
    done

    INSTALLED_NOW_BELLHOPCUDA="$SEEN_BHC"

    # The row answers for the port that was asked for, under the names uacpy
    # launches: bellhopcxx, and bellhopcuda as well for a CUDA build.
    if [[ "$BELLHOP_VERSION" == "cuda" ]]; then
        STATUS_BELLHOPCUDA="$(component_status "$BHC_RC" "$BIN_DIR_BELLHOP" "$SEEN_BHC" bellhopcuda bellhopcxx)"
    else
        STATUS_BELLHOPCUDA="$(component_status "$BHC_RC" "$BIN_DIR_BELLHOP" "$SEEN_BHC" bellhopcxx)"
    fi
    if [[ "$BHC_RC" -eq 0 && "$STATUS_BELLHOPCUDA" != "ok" ]]; then
        echo -e "${YELLOW}The Bellhop (${BELLHOP_VERSION}) build left no bellhop${BELLHOP_VERSION} in $BHC_OUT_DIR or $BUILD_DIR ($BHC_INSTALLED executables found).${NC}"
        NOTE_BELLHOPCUDA="the build returned 0 without making bellhop${BELLHOP_VERSION}"
    fi
fi

# Install OALIB (Fortran) executables. Bellhop Fortran is only installed when
# the user picked the fortran variant — the cxx/cuda binaries live in
# $BIN_DIR_BELLHOP and uacpy picks them up from there.
OALIB_EXECUTABLES=(
    "KrakenField/field.exe"
    "Kraken/kraken.exe"
    "Kraken/krakenc.exe"
    "Kraken/bounce.exe"
    "Scooter/scooter.exe"
    "Scooter/sparc.exe"
)
# Fortran Bellhop is always built and installed as the reference implementation,
# regardless of whether a C++/CUDA variant was also selected.
OALIB_EXECUTABLES+=("Bellhop/bellhop.exe" "Bellhop/bellhop3d.exe")

# Every uacpy model wrapper depends on one of these binaries
# ($OALIB_REQUIRED_BASENAMES): a missing one turns the corresponding wrapper
# into an ExecutableNotFoundError at run time. After a make that failed, the
# programs it did build are installed all the same (install_built); the row
# is ok only when this run built and installed all eight, and the summary
# names the ones that are missing and the ones kept from an earlier build.
install_built "$OALIB_STATUS" "$BUILD_STARTED" "$OALIB_BUILT_WITH" "$OALIB_DIR" "$BIN_DIR_OALIB" "${OALIB_EXECUTABLES[@]}"
INSTALLED_NOW_OALIB="$INSTALLED_LIST"
STATUS_OALIB="$(component_status "$OALIB_STATUS" "$BIN_DIR_OALIB" "$INSTALLED_NOW_OALIB" "${OALIB_REQUIRED_BASENAMES[@]}")"
if [[ "$STATUS_OALIB" != "ok" ]]; then
    if [[ $OALIB_STATUS -eq 0 ]]; then
        NOTE_OALIB="make returned 0 without building every binary (see ${BUILD_LOG_DIR}/oalib_build.log)"
    fi
    NOTE_OALIB="${NOTE_OALIB}${INSTALL_CAVEAT}"
    echo -e "${RED}✗ OALIB is not complete: this run installed $INSTALLED_NUMBER of ${#OALIB_REQUIRED_BASENAMES[@]} binaries.${NC}"
fi
echo ""

# Install OASES copies were already attempted above (BIN_DIR_OASES)

# No build of this run starts after this point.
if [[ -n "$BUILD_STARTED" ]]; then
    rm -f "$BUILD_STARTED"
fi

# -------------------------
# Sanity tests (non-invasive)
# -------------------------
echo -e "${BLUE}=== Checking the built binaries are executable (not run) ===${NC}"

test_runnable() {
    local exe="$1"
    if [ -x "$exe" ]; then
        # Acoustics-Toolbox binaries read CLI args as env-file roots; do
        # not invoke them here. This checks the executable bit only.
        echo -e "  ✓ Executable: ${GREEN}$(basename "$exe")${NC}"
        return 0
    else
        echo -e "  ${YELLOW}Not executable or missing: $(basename "$exe")${NC}"
        return 1
    fi
}

# Test a sample of installed binaries (if present)
if [ -f "$BIN_DIR_OALIB/kraken.exe" ]; then
    test_runnable "$BIN_DIR_OALIB/kraken.exe" || true
fi
if [ -f "$BIN_DIR_OALIB/bellhop.exe" ]; then
    test_runnable "$BIN_DIR_OALIB/bellhop.exe" || true
fi
# test bellhopcuda if present
if ls "$BIN_DIR_BELLHOP"/bellhop* 1> /dev/null 2>&1; then
    for f in "$BIN_DIR_BELLHOP"/bellhop*; do
        [ -x "$f" ] && test_runnable "$f" || true
        break
    done
fi
# test OASES first binary if present
if ls "$BIN_DIR_OASES" 1> /dev/null 2>&1; then
    for f in "$BIN_DIR_OASES"/*; do
        [ -x "$f" ] && test_runnable "$f" || true
        break
    done
fi
# test mpiramS
if [ -f "$BIN_DIR_MPIRAMS/s_mpiram" ]; then
    test_runnable "$BIN_DIR_MPIRAMS/s_mpiram" || true
fi
# test ramsurf (just one — they share the build path)
if [ -f "$BIN_DIR_RAMSURF/ramsurf1.5" ]; then
    test_runnable "$BIN_DIR_RAMSURF/ramsurf1.5" || true
fi
# test multimodal_pe
if [ -f "$BIN_DIR_MULTIMODAL_PE/multimodal_pe" ]; then
    test_runnable "$BIN_DIR_MULTIMODAL_PE/multimodal_pe" || true
fi

# test star
if [ -f "$BIN_DIR_STAR/star" ]; then
    test_runnable "$BIN_DIR_STAR/star" || true
fi

echo ""

fi   # end native model builds (--no-models skips the block above)

# -------------------------
# Offline data cache (uacpy.data local backend)
# -------------------------
# Public, fetched-not-bundled datasets for the offline backend. Downloaded into
# DATA_CACHE_DIR (gitignored) only when requested via --data; like OASES, never
# committed. GEBCO + WOA23 are stable public-domain URLs; the sediment sources
# are NCEI public-domain point databases.
data_requested() {
    case ",${INSTALL_DATA_NORM}," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

download_gebco() {
    local dir="${DATA_CACHE_DIR}/gebco"
    mkdir -p "$dir"
    # Any NetCDF grid in the directory counts as the cached one, under whatever
    # name it was put there. A *.nc that is not NetCDF does not; the one this
    # function installs is removed when it is known not to be (cached_netcdf).
    # A *.nc that could not be checked is left alone, and nothing is fetched
    # over it or beside it: it may be 7.5 GB of someone's good grid. That
    # holds under --force and beside another grid that reads fine: the
    # download would land on GEBCO_2025.nc whatever else the directory holds.
    local final="${dir}/GEBCO_2025.nc" grid kind found=0 unverified=0 state=0
    cached_netcdf "$final" || state=$?
    for grid in "$dir"/*.nc; do
        if [ ! -e "$grid" ] && [ ! -L "$grid" ]; then
            continue
        fi
        kind=0
        netcdf_kind "$grid" || kind=$?
        case "$kind" in
            0) found=1 ;;
            2) unverified=1 ;;
        esac
    done
    if [[ "$state" == "2" && "$FORCE" == "1" ]] || [[ "$found" != "1" && "$unverified" == "1" ]]; then
        echo -e "${YELLOW}◐ GEBCO: a grid in ${dir} could not be checked; not downloading another.${NC}"
        NOTE_DATA="${NOTE_DATA} gebco:unverified"; return 2
    fi
    if [[ "$FORCE" != "1" && "$found" == "1" ]]; then
        echo -e "${GREEN}✓ GEBCO grid already cached → ${dir}${NC}"; return 0
    fi
    echo -e "${BLUE}Downloading GEBCO 2025 grid (~7.5 GB) — this is large...${NC}"
    # Download to a temp name and rename only on success (atomic; a partial file
    # never looks like a valid cached grid).
    # Keep the partial ``.part`` on failure so a re-run resumes (robust_curl's
    # ``-C -``) instead of restarting 7.5 GB from zero.
    local tmp="${dir}/GEBCO_2025.nc.part"
    if ! robust_curl "$GEBCO_NC_URL" "$tmp"; then
        echo -e "${RED}✗ GEBCO download failed — re-run --data gebco to resume from the partial file${NC}"
        NOTE_DATA="${NOTE_DATA} gebco:failed"
        after_failed_fetch "$final" || return $?
    fi
    # Verify the digest before the file is promoted to the cache, the way the
    # OASES tarball is pinned. ``-C -`` resumes onto whatever ``.part`` a
    # previous run left, so a remote file that changed between runs would
    # otherwise be spliced together from two versions and installed as a valid
    # grid. A mismatch drops the .part: resuming it again could only reproduce
    # the same bad file.
    if [[ -n "$GEBCO_MD5" ]]; then
        local md5_cmd="" actual_md5=""
        if command_exists md5sum; then
            md5_cmd="md5sum"
        elif command_exists md5; then       # macOS
            md5_cmd="md5 -q"
        fi
        if [[ -n "$md5_cmd" ]]; then
            actual_md5=$($md5_cmd "$tmp" | awk '{print $1}')
            if [[ "$actual_md5" != "$GEBCO_MD5" ]]; then
                echo -e "${RED}✗ GEBCO grid md5 mismatch — refusing to install it.${NC}"
                echo -e "${RED}    expected: ${GEBCO_MD5}${NC}"
                echo -e "${RED}    got:      ${actual_md5}${NC}"
                rm -f "$tmp"
                NOTE_DATA="${NOTE_DATA} gebco:md5-mismatch"
                after_failed_fetch "$final" || return $?
            fi
        else
            echo -e "${YELLOW}Neither md5sum nor md5 found; cannot verify the GEBCO grid.${NC}"
        fi
    fi
    if ! promote_netcdf "$tmp" "$final"; then
        NOTE_DATA="${NOTE_DATA} gebco:${NETCDF_REFUSAL}"
        after_failed_fetch "$final" || return $?
    fi
    echo -e "${GREEN}✓ GEBCO grid ready → ${dir}${NC}"; return 0
}

download_woa23() {
    local dir="${DATA_CACHE_DIR}/woa23"; mkdir -p "$dir"
    local base="https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA"
    local grids="" grid var folder p fname staged url header_shown=0 got=0 why="" state kind
    local total=0 present=0 unverified=0 missing fetched=0 stale=0
    for var in t s; do
        for p in 00 01 02 03 04 05 06 07 08 09 10 11 12; do
            grids="${grids} ${var}${p}"
        done
    done
    for grid in $grids; do
        if [[ "${grid%??}" == "t" ]]; then folder="temperature"; else folder="salinity"; fi
        fname="woa23_${WOA_DECADE}_${grid}_${WOA_CODE}.nc"
        staged="${dir}/${fname}.part"
        state=0
        cached_netcdf "${dir}/${fname}" || state=$?
        if [[ "$state" == "2" ]]; then continue; fi
        if [[ "$state" == "0" && "$FORCE" != "1" ]]; then continue; fi
        url="${base}/${folder}/netcdf/${WOA_DECADE}/${WOA_RESOLUTION}/${fname}"
        if [[ "$header_shown" == "0" ]]; then
            echo -e "${BLUE}Downloading WOA23 ${WOA_RESOLUTION}° T/S grids (annual + 12 months)...${NC}"
            header_shown=1
        fi
        # Fetch to .part and move into place only when the transfer completed
        # and what it brought is a NetCDF grid: neither a truncated file nor
        # an error page served with a 200 may take the name the guard above
        # reads as cached.
        if ! robust_curl "$url" "$staged"; then
            why="unreachable"
            rm -f "$staged"
        elif promote_netcdf "$staged" "${dir}/${fname}"; then
            got=1
            fetched=$((fetched + 1))
            continue
        else
            why="$NETCDF_REFUSAL"
        fi
        echo -e "${RED}  ✗ ${fname}${NC}"
        # The first grid asked for in this run did not come: the others are
        # not asked for — one request is enough to a server that is down, or
        # that is serving something else.
        if [[ "$got" == "0" ]]; then
            echo -e "${YELLOW}  Not asking for the remaining grids in this run.${NC}"
            break
        fi
    done
    # What the cache holds of the set now, whatever this run fetched or left
    # unasked.
    for grid in $grids; do
        fname="woa23_${WOA_DECADE}_${grid}_${WOA_CODE}.nc"
        total=$((total + 1))
        kind=0
        netcdf_kind "${dir}/${fname}" || kind=$?
        if [[ "$kind" == "0" ]]; then
            present=$((present + 1))
        elif [[ "$kind" == "2" ]] && { [ -e "${dir}/${fname}" ] || [ -L "${dir}/${fname}" ]; }; then
            unverified=$((unverified + 1))
        fi
    done
    missing=$((total - present - unverified))
    # A forced re-fetch asks for every grid again. One that did not come, or
    # was not asked for after the first that did not, keeps its cached copy:
    # the set is complete and it is not the refreshed set that was asked for.
    if [[ "$FORCE" == "1" && -n "$why" ]]; then
        stale=$((present - fetched))
    fi
    if [[ "$missing" == "0" && "$unverified" == "0" && "$stale" == "0" ]]; then
        if [[ "$header_shown" == "0" ]]; then
            echo -e "${GREEN}✓ WOA23 grids already cached → ${dir}${NC}"
        else
            echo -e "${GREEN}✓ WOA23 grids ready → ${dir}${NC}"
        fi
        return 0
    fi
    if [[ "$why" == "not-netcdf" || "$why" == "unchecked" ]]; then
        NOTE_DATA="${NOTE_DATA} woa23:${why}"
    fi
    # "Unreachable" is said of a server that gave nothing to a cache that
    # holds nothing. With grids in the cache the set is partial, and the note
    # counts the ones that are missing.
    if [[ "$present" == "0" && "$unverified" == "0" ]]; then
        if [[ "$why" == "unreachable" ]]; then
            echo -e "${YELLOW}◐ WOA23: the first grid failed with none fetched and none cached — the server looks unreachable. Re-run --data woa23 when it answers.${NC}"
            NOTE_DATA="${NOTE_DATA} woa23:unreachable"
        else
            echo -e "${YELLOW}◐ WOA23: none of the ${total} grids is in the cache.${NC}"
        fi
        return 1
    fi
    echo -e "${YELLOW}◐ WOA23: ${present} of ${total} grids are in the cache; ${missing} missing, ${unverified} that could not be checked, ${stale} not refreshed (their cached copies are kept).${NC}"
    if [[ "$missing" != "0" ]]; then
        NOTE_DATA="${NOTE_DATA} woa23:partial(${missing}/${total} missing)"
    fi
    if [[ "$stale" != "0" ]]; then
        NOTE_DATA="${NOTE_DATA} woa23:not-refreshed(${stale}/${total})"
    fi
    if [[ "$unverified" != "0" ]]; then
        NOTE_DATA="${NOTE_DATA} woa23:unverified(${unverified}/${total})"
    fi
    return 2
}

download_sediment() {
    local dir="${DATA_CACHE_DIR}/sediment"; mkdir -p "$dir"
    if [[ "$FORCE" != "1" && ( -s "${dir}/grainsize.csv" || -s "${dir}/deck41.csv" ) ]]; then
        echo -e "${GREEN}✓ Sediment samples already cached → ${dir}${NC}"; return 0
    fi
    # Automatic: the NCEI grain-size DB (G00127, public domain) is downloaded and
    # normalized to grainsize.csv by uacpy.data.download_sediment_db — if uacpy is
    # importable in this Python. Otherwise fall back to a manual-placement note.
    if "$UACPY_PYTHON" -c "import uacpy.data" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading + normalizing NCEI grain-size DB (~3 MB)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; import uacpy.data as d; d.download_sediment_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ Sediment grain-size DB ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic sediment download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy not importable by ${UACPY_PYTHON} — sediment needs manual placement.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"import uacpy.data as d; d.download_sediment_db()\""
    echo "    or drop a CSV into ${dir}/grainsize.csv (cols: latitude, longitude, mean_phi)."
    NOTE_DATA="${NOTE_DATA} sediment:manual"
    return 1
}

download_emodnet() {
    local dir="${DATA_CACHE_DIR}/emodnet"; mkdir -p "$dir"
    # .npz, not the .pkl this used to be: the index was unpickled on every read,
    # which runs whatever code the file contains. A cache still holding the .pkl
    # must fall through and rebuild — emodnet_local refuses to read it.
    if [[ "$FORCE" != "1" && -s "${dir}/seabed_substrate.npz" ]]; then
        echo -e "${GREEN}✓ EMODnet seabed substrate already cached → ${dir}${NC}"; return 0
    fi
    # EMODnet Geology seabed substrate (Folk 5cl, 1:1M, CC-BY) is paged from the
    # public WFS and stored as a local polygon index by emodnet_local.
    if "$UACPY_PYTHON" -c "import uacpy.data.emodnet_local" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading EMODnet seabed substrate (European seas)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import emodnet_local; emodnet_local.download_emodnet_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ EMODnet seabed substrate ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic EMODnet download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy (shapely) not importable by ${UACPY_PYTHON} — EMODnet skipped.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import emodnet_local; emodnet_local.download_emodnet_db()\""
    NOTE_DATA="${NOTE_DATA} emodnet:manual"
    return 1
}

download_coastline() {
    local dir="${DATA_CACHE_DIR}/coastline"; mkdir -p "$dir"
    # All three resolutions, or the component rebuilds: an interrupted run
    # can leave one file of the set, and a one-file check would accept that
    # partial set as cached on every later install.
    if [[ "$FORCE" != "1" && -s "${dir}/ne_110m_land.geojson" \
          && -s "${dir}/ne_50m_land.geojson" \
          && -s "${dir}/ne_10m_land.geojson" ]]; then
        echo -e "${GREEN}✓ Coastline polygons already cached → ${dir}${NC}"; return 0
    fi
    if "$UACPY_PYTHON" -c "import uacpy.visualization.basemap" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading Natural Earth coastline (public domain)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.visualization.basemap import download_coastline; download_coastline(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ Coastline polygons ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic coastline download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy not importable by ${UACPY_PYTHON} — coastline skipped.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.visualization.basemap import download_coastline; download_coastline()\""
    NOTE_DATA="${NOTE_DATA} coastline:manual"
    return 1
}

download_globsed() {
    local dir="${DATA_CACHE_DIR}/globsed"; mkdir -p "$dir"
    local final="${dir}/GlobSed-v3.nc" state=0
    cached_netcdf "$final" || state=$?
    if [[ "$state" == "2" ]]; then
        NOTE_DATA="${NOTE_DATA} globsed:unverified"; return 2
    fi
    if [[ "$state" == "0" && "$FORCE" != "1" ]]; then
        echo -e "${GREEN}✓ GlobSed grid already cached → ${dir}${NC}"; return 0
    fi
    # curl, not python: NCEI throttles urllib to a trickle but serves curl fast.
    echo -e "${BLUE}Downloading GlobSed v3 sediment thickness (~11 MB)...${NC}"
    local tmp="${dir}/GlobSed-v3.nc.part"
    if ! robust_curl "$GLOBSED_NC_URL" "$tmp"; then
        echo -e "${RED}✗ GlobSed download failed${NC}"; rm -f "$tmp"
        NOTE_DATA="${NOTE_DATA} globsed:failed"
        after_failed_fetch "$final" || return $?
    fi
    if ! promote_netcdf "$tmp" "$final"; then
        NOTE_DATA="${NOTE_DATA} globsed:${NETCDF_REFUSAL}"
        after_failed_fetch "$final" || return $?
    fi
    echo -e "${GREEN}✓ GlobSed grid ready → ${dir}${NC}"; return 0
}

download_crust1() {
    local dir="${DATA_CACHE_DIR}/crust1"; mkdir -p "$dir"
    # All four grids, or the component rebuilds: extraction writes them
    # one by one, so an interrupted run can leave a partial set that a
    # one-file check would accept as cached forever.
    if [[ "$FORCE" != "1" && -s "${dir}/crust1.bnds" \
          && -s "${dir}/crust1.vp" && -s "${dir}/crust1.vs" \
          && -s "${dir}/crust1.rho" ]]; then
        echo -e "${GREEN}✓ CRUST1.0 grids already cached → ${dir}${NC}"; return 0
    fi
    if "$UACPY_PYTHON" -c "import uacpy.data.crust1_local" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading CRUST1.0 layered crustal model (~1 MB, no formal licence)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import crust1_local; crust1_local.download_crust1_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ CRUST1.0 grids ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic CRUST1.0 download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy not importable by ${UACPY_PYTHON} — CRUST1.0 skipped.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import crust1_local; crust1_local.download_crust1_db()\""
    NOTE_DATA="${NOTE_DATA} crust1:manual"
    return 1
}

download_diesing() {
    local dir="${DATA_CACHE_DIR}/diesing"; mkdir -p "$dir"
    if [[ "$FORCE" != "1" && -s "${dir}/lithology_classes.tif" ]]; then
        echo -e "${GREEN}✓ Diesing lithology map already cached → ${dir}${NC}"; return 0
    fi
    # Diesing 2020 global deep-sea seafloor lithology (CC-BY); zip downloaded and
    # the lithology raster extracted by diesing_local (PANGAEA serves urllib fast).
    if "$UACPY_PYTHON" -c "import uacpy.data.diesing_local" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading Diesing 2020 deep-sea lithology (CC-BY, ~40 MB)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import diesing_local; diesing_local.download_diesing_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ Diesing lithology map ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic Diesing download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy not importable by ${UACPY_PYTHON} — Diesing skipped.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import diesing_local; diesing_local.download_diesing_db()\""
    echo "    (querying it also needs uacpy's pyproj)"
    NOTE_DATA="${NOTE_DATA} diesing:manual"
    return 1
}

download_seaice() {
    local dir="${DATA_CACHE_DIR}/seaice"; mkdir -p "$dir"
    # .npz, not the .pkl this used to be — see download_emodnet.
    if [[ "$FORCE" != "1" && -s "${dir}/seaice_climatology.npz" ]]; then
        echo -e "${GREEN}✓ Sea-ice climatology already cached → ${dir}${NC}"; return 0
    fi
    # Builds a monthly climatology from NSIDC Sea Ice Index grids (needs tifffile).
    if "$UACPY_PYTHON" -c "import uacpy.data.seaice_local, tifffile" >/dev/null 2>&1; then
        echo -e "${BLUE}Building NSIDC sea-ice monthly climatology (downloads ~120 grids; a few minutes)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import seaice_local; seaice_local.download_seaice_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ Sea-ice climatology ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic sea-ice build failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy (tifffile) not importable by ${UACPY_PYTHON} — sea ice skipped.${NC}"
    fi
    echo "    Build it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import seaice_local; seaice_local.download_seaice_db()\""
    NOTE_DATA="${NOTE_DATA} seaice:manual"
    return 1
}

download_glodap() {
    local dir="${DATA_CACHE_DIR}/glodap"; mkdir -p "$dir"
    if [[ "$FORCE" != "1" && -s "${dir}/GLODAPv2.2016b.pHtsinsitutp.nc" ]]; then
        echo -e "${GREEN}✓ GLODAP pH grid already cached → ${dir}${NC}"; return 0
    fi
    # GLODAPv2.2016b mapped seawater pH (CC-BY); the ~211 MB product tarball is
    # downloaded and only the in-situ pH grid extracted by glodap_local.
    if "$UACPY_PYTHON" -c "import uacpy.data.glodap_local" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading GLODAPv2.2016b mapped pH (CC-BY, ~211 MB tarball)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import glodap_local; glodap_local.download_glodap_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ GLODAP pH grid ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic GLODAP download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy not importable by ${UACPY_PYTHON} — GLODAP skipped.${NC}"
    fi
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import glodap_local; glodap_local.download_glodap_db()\""
    NOTE_DATA="${NOTE_DATA} glodap:manual"
    return 1
}

download_wind() {
    local dir="${DATA_CACHE_DIR}/wind"; mkdir -p "$dir"
    if [[ "$FORCE" != "1" && -s "${dir}/wind_climatology.npz" ]]; then
        echo -e "${GREEN}✓ NBS wind climatology already cached → ${dir}${NC}"; return 0
    fi
    # Caches NOAA/NCEI's published NBS 10 m wind-speed climatology: one file
    # already averaged over 1991-2020, ~237 MB, of which the ~28 MB wind-speed
    # field is kept (needs netCDF4). Public domain.
    if "$UACPY_PYTHON" -c "import uacpy.data.wind_local, netCDF4" >/dev/null 2>&1; then
        echo -e "${BLUE}Downloading NBS wind monthly climatology (NOAA/NCEI 1991-2020, ~237 MB)...${NC}"
        if UACPY_INSTALL_CACHE_DIR="$dir" "$UACPY_PYTHON" -c "import os; from uacpy.data import wind_local; wind_local.download_wind_db(cache_dir=os.environ['UACPY_INSTALL_CACHE_DIR'], verbose=True)"; then
            echo -e "${GREEN}✓ NBS wind climatology ready → ${dir}${NC}"; return 0
        fi
        echo -e "${YELLOW}◐ Automatic wind download failed.${NC}"
    else
        echo -e "${YELLOW}◐ uacpy (netCDF4) not importable by ${UACPY_PYTHON} — wind skipped.${NC}"
    fi
    echo "    Build it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import wind_local; wind_local.download_wind_db()\""
    NOTE_DATA="${NOTE_DATA} wind:manual"
    return 1
}

download_graw() {
    local dir="${DATA_CACHE_DIR}/graw"; mkdir -p "$dir"
    local out="${dir}/Dataset_S2.nc"
    local state=0
    cached_netcdf "$out" || state=$?
    if [[ "$state" == "2" ]]; then
        NOTE_DATA="${NOTE_DATA} graw:unverified"; return 2
    fi
    if [[ "$state" == "0" && "$FORCE" != "1" ]]; then
        echo -e "${GREEN}✓ Graw density grid already cached → ${dir}${NC}"; return 0
    fi
    # Graw 2021 predicted global seabed bulk density (Zenodo, CC-BY 4.0, ~37 MB).
    echo -e "${BLUE}Downloading Graw 2021 seabed density grid (~37 MB)...${NC}"
    # Staged .part + robust_curl (the shared download policy), then the
    # NetCDF check: neither a truncated file nor an error page served with a
    # 200 may take the name the guard above reads as cached.
    if robust_curl "https://zenodo.org/records/3762390/files/Dataset_S2.nc" "${out}.part"; then
        if promote_netcdf "${out}.part" "$out"; then
            echo -e "${GREEN}✓ Graw density grid ready → ${dir}${NC}"; return 0
        fi
        NOTE_DATA="${NOTE_DATA} graw:${NETCDF_REFUSAL}"
        after_failed_fetch "$out" || return $?
    fi
    rm -f "${out}.part"
    echo "    Fetch it from Python once uacpy is installed:"
    echo "      python -c \"from uacpy.data import graw_local; graw_local.download_graw_db()\""
    NOTE_DATA="${NOTE_DATA} graw:manual"
    after_failed_fetch "$out" || return $?
}

case "$INSTALL_DATA" in
    all) INSTALL_DATA_NORM="${DATA_IDS// /,}" ;;
    no|"") INSTALL_DATA_NORM="" ;;
    # Already reduced to known ids by validate_data_selection.
    *) INSTALL_DATA_NORM="$INSTALL_DATA" ;;
esac

if [[ -n "$INSTALL_DATA_NORM" ]]; then
    if ! command -v curl >/dev/null 2>&1; then
        echo -e "${RED}--data needs curl, which was not found. Skipping data download.${NC}"
        STATUS_DATA="failed"; NOTE_DATA="curl not found"
    else
        mkdir -p "$DATA_CACHE_DIR"
        # Each requested dataset in turn, in the order of $DATA_IDS, and the
        # row by the rule of the model rows: ok when every one of them is in
        # the cache, failed when none is, partial in between. A dataset
        # function returns 0 when its files are all there and checked, 1 when
        # the cache holds nothing of it, and 2 when it holds some of it, or
        # all of it with a reservation: part of a set, a grid that could not
        # be checked, an earlier grid a forced re-fetch failed to replace.
        DATA_OK=1
        DATA_GOT=0
        for dataset in $DATA_IDS; do
            if data_requested "$dataset"; then
                DATASET_RC=0
                "download_${dataset}" || DATASET_RC=$?
                if [[ "$DATASET_RC" == "0" ]]; then
                    DATA_GOT=1
                elif [[ "$DATASET_RC" == "2" ]]; then
                    DATA_GOT=1
                    DATA_OK=0
                else
                    DATA_OK=0
                fi
            fi
        done
        if [[ "$DATA_OK" == "1" ]]; then
            STATUS_DATA="ok"
        elif [[ "$DATA_GOT" == "1" ]]; then
            STATUS_DATA="partial"
        else
            STATUS_DATA="failed"
        fi
        echo -e "${BLUE}Data cache: ${DATA_CACHE_DIR}${NC}"
    fi
fi

# -------------------------
# Final harmonized summary
# -------------------------
# If the GPU/CXX build wasn't selected, mark it explicitly so the row prints
# with a useful "skipped" reason instead of an empty default.
if [[ "$BUILD_MODELS" == "1" && "$BELLHOP_VERSION" == "fortran" ]]; then
    NOTE_BELLHOPCUDA="not selected (rerun with --bellhop cxx|cuda)"
fi

# Each note ends with what the row's bin directory holds apart from this run's
# products (row_note): a failed build and an unselected component both leave
# the binaries of an earlier run in place, and uacpy runs them.
NOTE_OALIB="$(row_note "$NOTE_OALIB" "$STATUS_OALIB" "$BIN_DIR_OALIB" "$INSTALLED_NOW_OALIB" "${OALIB_REQUIRED_BASENAMES[@]}")"
NOTE_MPIRAMS="$(row_note "$NOTE_MPIRAMS" "$STATUS_MPIRAMS" "$BIN_DIR_MPIRAMS" "$INSTALLED_NOW_MPIRAMS" s_mpiram)"
NOTE_RAMSURF="$(row_note "$NOTE_RAMSURF" "$STATUS_RAMSURF" "$BIN_DIR_RAMSURF" "$INSTALLED_NOW_RAMSURF" rams0.5 ramsurf1.5)"
NOTE_RAMGEO="$(row_note "$NOTE_RAMGEO" "$STATUS_RAMGEO" "$BIN_DIR_RAMGEO" "$INSTALLED_NOW_RAMGEO" ramgeo)"
NOTE_MULTIMODAL_PE="$(row_note "$NOTE_MULTIMODAL_PE" "$STATUS_MULTIMODAL_PE" "$BIN_DIR_MULTIMODAL_PE" "$INSTALLED_NOW_MULTIMODAL_PE" multimodal_pe)"
NOTE_STAR="$(row_note "$NOTE_STAR" "$STATUS_STAR" "$BIN_DIR_STAR" "$INSTALLED_NOW_STAR" star)"
NOTE_OASES="$(row_note "$NOTE_OASES" "$STATUS_OASES" "$BIN_DIR_OASES" "$INSTALLED_NOW_OASES" "${POSSIBLE_OASES_BINS[@]}")"
# The Bellhop row answers for the port that was asked for: a C++ build does
# not make bellhopcuda, so its row does not report one as missing. A
# bellhopcuda kept from an earlier build is named by the sentence that ends
# the row — the backend uacpy runs by default.
if [[ "$BELLHOP_VERSION" == "cxx" ]]; then
    NOTE_BELLHOPCUDA="$(row_note "$NOTE_BELLHOPCUDA" "$STATUS_BELLHOPCUDA" "$BIN_DIR_BELLHOP" "$INSTALLED_NOW_BELLHOPCUDA" bellhopcxx)"
else
    NOTE_BELLHOPCUDA="$(row_note "$NOTE_BELLHOPCUDA" "$STATUS_BELLHOPCUDA" "$BIN_DIR_BELLHOP" "$INSTALLED_NOW_BELLHOPCUDA" bellhopcuda bellhopcxx)"
fi
NOTE_BELLHOPCUDA="${NOTE_BELLHOPCUDA:+${NOTE_BELLHOPCUDA}; }$(bellhop_default_note)"

# Decide overall outcome: any "failed" row → failed, else any "partial" row →
# partial, otherwise ok. A component that failed outright is not a warning.
OVERALL="ok"
for s in "$STATUS_OALIB" "$STATUS_BELLHOPCUDA" "$STATUS_OASES" \
         "$STATUS_MPIRAMS" "$STATUS_RAMSURF" "$STATUS_RAMGEO" \
         "$STATUS_MULTIMODAL_PE" \
         "$STATUS_STAR" \
         "$STATUS_DATA"; do
    if [[ "$s" == "failed" ]]; then
        OVERALL="failed"
        break
    elif [[ "$s" == "partial" ]]; then
        OVERALL="partial"
    fi
done

# -------------------------------------------------------------------
# Durable build record
# -------------------------------------------------------------------
# uacpy/bin/ is gitignored and machine-specific, and the per-run logs live
# under the mktemp dir allocated at the top of this file — deliberately, since
# a fixed /tmp name collides between users on a shared machine and can be
# pre-created as a symlink — which $TMPDIR clears on reboot. So "which
# compiler, which flags, which commit produced these binaries" has no on-disk
# answer the next morning, and that is the question a numerical result that
# will not reproduce on another machine asks first. Write the answer next to
# the binaries and copy the logs alongside it.
tool_version() {
    local tool="$1"
    if command_exists "$tool"; then
        "$tool" --version 2>/dev/null | head -1 || true
    else
        echo "not installed"
    fi
}

# Best-effort throughout, and called with `|| true`: the record is strictly
# less important than the build it records. Under `set -e` an unwritable
# BIN_ROOT — a root-owned uacpy/bin/ left by an earlier `sudo ./install.sh`, a
# read-only checkout, a full disk — would otherwise abort a run in which every
# component built, skipping the summary and exiting non-zero on a complete
# install.
write_build_record() {
    local info="${BIN_ROOT}/BUILD_INFO.txt"
    local rc=0
    ensure_dir "$BIN_ROOT" 2>/dev/null || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo -e "${YELLOW}Cannot create ${BIN_ROOT}; build record skipped${NC}"
        return 0
    fi
    # `2>/dev/null` precedes `> "$info"` so a refused output redirect is silent
    # here and reported by the line below instead of as a bare "Permission
    # denied"; and the status is captured with `|| rc=$?` rather than tested by
    # `if !`, which does not see a failed redirect on a compound command.
    {
        echo "uacpy build record — written by install.sh"
        echo "written        : $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        echo "host           : $(uname -srm)"
        echo "checkout       : ${SCRIPT_DIR}"
        echo "outcome        : ${OVERALL}"
        echo ""
        echo "[toolchain]"
        echo "gfortran       : $(tool_version gfortran)"
        echo "gcc            : $(tool_version gcc)"
        echo "g++            : $(tool_version g++)"
        echo "cmake          : $(tool_version cmake)"
        echo "make           : $(tool_version make)"
        echo "nvcc           : $(tool_version nvcc)"
        echo ""
        # What the installed binaries were built with, from the note beside
        # each one (built_with): this run's compiler and flags for what it
        # installed, an earlier run's for what it kept. The arch line alone
        # is this run's setting whatever was built.
        echo "[flags]"
        echo "arch, this run : ${FORTRAN_ARCH_FLAGS:-<unset>}"
        echo "OALIB FFLAGS   : $(built_with "$BIN_DIR_OALIB" "${OALIB_REQUIRED_BASENAMES[@]}")"
        echo "mpiramS FFLAGS : $(built_with "$BIN_DIR_MPIRAMS" s_mpiram)"
        echo "ramsurf FFLAGS : $(built_with "$BIN_DIR_RAMSURF" rams0.5 ramsurf1.5)"
        echo "ramgeo FFLAGS  : $(built_with "$BIN_DIR_RAMGEO" ramgeo)"
        echo "multimodal_pe FFLAGS : $(built_with "$BIN_DIR_MULTIMODAL_PE" multimodal_pe)"
        echo "star CXXFLAGS        : $(built_with "$BIN_DIR_STAR" star)"
        echo ""
        echo "[components]"
        echo "OALIB          : $(record_status "$STATUS_OALIB" "$BIN_DIR_OALIB" "${OALIB_REQUIRED_BASENAMES[@]}")"
        echo "bellhopcuda    : $(record_status "$STATUS_BELLHOPCUDA" "$BIN_DIR_BELLHOP" bellhopcuda bellhopcxx) (${BELLHOP_VERSION:-<unset>})"
        echo "mpiramS        : $(record_status "$STATUS_MPIRAMS" "$BIN_DIR_MPIRAMS" s_mpiram)"
        echo "ramsurf        : $(record_status "$STATUS_RAMSURF" "$BIN_DIR_RAMSURF" rams0.5 ramsurf1.5)"
        echo "ramgeo         : $(record_status "$STATUS_RAMGEO" "$BIN_DIR_RAMGEO" ramgeo)"
        echo "multimodal_pe  : $(record_status "$STATUS_MULTIMODAL_PE" "$BIN_DIR_MULTIMODAL_PE" multimodal_pe)"
        echo "star           : $(record_status "$STATUS_STAR" "$BIN_DIR_STAR" star)"
        echo "OASES          : $(record_status "$STATUS_OASES" "$BIN_DIR_OASES" "${POSSIBLE_OASES_BINS[@]}")"
        echo "data cache     : ${STATUS_DATA}"
        echo ""
        echo "[provenance]"
        echo "OASES tarball sha256 (expected): ${OASES_EXPECTED_SHA256:-<not fetched>}"
        echo "submodules:"
        if command_exists git && [ -d "${SCRIPT_DIR}/.git" ]; then
            echo "  HEAD $(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
            git -C "$SCRIPT_DIR" submodule status --recursive 2>/dev/null \
                | sed 's/^/  /' || echo "  (submodule status unavailable)"
        else
            echo "  (not a git checkout, or git is not installed)"
        fi
        echo ""
        echo "Vendored-source modifications and their rationale:"
        echo "  uacpy/third_party/MODIFICATIONS.md"
    } 2>/dev/null > "$info" || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo -e "${YELLOW}Cannot write ${info}; build record skipped${NC}"
        return 0
    fi
    BUILD_RECORD_WRITTEN="$info"
    echo -e "${BLUE}Build record: ${info}${NC}"

    # The logs themselves, copied out of the mktemp dir that a reboot clears.
    # Staged and swapped: removing the previous copy before a `cp` that is
    # allowed to fail would leave the user with neither.
    if [ -d "$BUILD_LOG_DIR" ]; then
        local staged="${BIN_ROOT}/build_logs.incoming"
        rm -rf "$staged" 2>/dev/null || true
        if cp -a "$BUILD_LOG_DIR" "$staged" 2>/dev/null; then
            rm -rf "${BIN_ROOT}/build_logs" 2>/dev/null || true
            if mv "$staged" "${BIN_ROOT}/build_logs" 2>/dev/null; then
                BUILD_LOGS_COPIED="${BIN_ROOT}/build_logs"
            else
                BUILD_LOGS_COPIED="$staged"
            fi
        else
            rm -rf "$staged" 2>/dev/null || true
        fi
    fi
}

write_build_record || true

if [[ "$OVERALL" == "ok" ]]; then
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}  UACPY installation completed${NC}"
    echo -e "${GREEN}============================================${NC}"
elif [[ "$OVERALL" == "partial" ]]; then
    echo -e "${YELLOW}============================================${NC}"
    echo -e "${YELLOW}  UACPY installation finished with warnings${NC}"
    echo -e "${YELLOW}============================================${NC}"
else
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}  UACPY installation FAILED${NC}"
    echo -e "${RED}============================================${NC}"
fi
echo ""
echo "Component summary:"
print_status_row "OALIB (Fortran)"   "$STATUS_OALIB"      "$NOTE_OALIB"
print_status_row "Bellhop (cxx/cuda)" "$STATUS_BELLHOPCUDA" "$NOTE_BELLHOPCUDA"
print_status_row "mpiramS (PE)"      "$STATUS_MPIRAMS"    "$NOTE_MPIRAMS"
print_status_row "Collins RAM family" "$STATUS_RAMSURF"   "$NOTE_RAMSURF"
print_status_row "RAMGEO (RD layered)" "$STATUS_RAMGEO"   "$NOTE_RAMGEO"
print_status_row "Multimodal PE"     "$STATUS_MULTIMODAL_PE" "$NOTE_MULTIMODAL_PE"
print_status_row "STAR"              "$STATUS_STAR" "$NOTE_STAR"
print_status_row "OASES suite"       "$STATUS_OASES"      "$NOTE_OASES"
print_status_row "Offline data cache" "$STATUS_DATA"      "$NOTE_DATA"
echo ""
echo -e "${BLUE}Notes:${NC}"
echo "  - OALIB row covers Bellhop (Fortran), Kraken, KrakenC, Bounce, Scooter, SPARC, KrakenField."
echo "  - Per-build logs (this run): ${BUILD_LOG_DIR}/{oalib,oases,mpirams,ramsurf,ramgeo,multimodal_pe,star}_build.log"
if [[ -n "$BUILD_LOGS_COPIED" ]]; then
    echo "  - Copied durably to: ${BUILD_LOGS_COPIED}/"
else
    echo "  - Not copied durably: \$TMPDIR above is cleared on reboot."
fi
if [[ -n "$BUILD_RECORD_WRITTEN" ]]; then
    echo "  - Build record: ${BUILD_RECORD_WRITTEN}"
else
    echo "  - Build record: not written (${BIN_ROOT} is not writable)."
fi
echo ""
if [[ "$OVERALL" == "ok" ]]; then
    echo "Quick test (from this directory):"
    echo "  python -m uacpy      # the engine binaries found, one row each"
    echo "  python uacpy/examples/example_01_basic_shallow_water.py"
    echo ""
fi

if [[ "$OVERALL" != "ok" ]]; then
    echo -e "${RED}One or more components ${OVERALL}. Exiting non-zero.${NC}"
    exit 1
fi
exit 0

