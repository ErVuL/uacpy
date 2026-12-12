# Modifications to Vendored Native Codebases

This document summarizes all changes applied to the original Fortran/C source
code shipped with uacpy, with exact diffs.

Patching a vendored file shifts the line numbers uacpy's comments cite into
it. See `docs/DEV.md` §9.1 for what a patch owes those citations.

---

## Collins RAM family — double-precision build

`ramgeo1.5.f`, `ramsurf1.5.f` and `rams0.5.f` are built with
`-fdefault-real-8 -fdefault-double-8` (their `Makefile`s), and the six explicit
kind-declaration lines at the three `epade` interfaces are promoted to match:

| file | was | now |
|---|---|---|
| `ramgeo1.5.f:451,453` | `complex*8 pd1,pd2` / `real*4 k0,c0,dr` | `complex*16` / `real*8` |
| `ramsurf1.5.f:461,463` | same | same |
| `rams0.5.f:900,901` | `complex*8 ci8,g0,pd1,pd2,nu8` / `real*4 k0,c0,dr,theta` | `complex*16` / `real*8` |

**Why.** Collins' own guide (`mpiramS/doc/ram.pdf` §3) states the stock policy —
*"The subroutines that compute the coefficients of the rational approximation are
written in double precision. Everything else is written in single precision"* —
and its limit: *"Double precision is required for both ram.f and ramp.f when the
number of depth grid points is large."* `matrc` scales its discretisation terms
as `1/dz**2` while the physical terms stay O(0.1), so on a fine grid each matrix
entry becomes a small difference of large numbers. Measured on a 250 Hz Pekeris
guide against KrakenC, refining `dz` made the answer **worse**:

| `dz` (m) | single build | double build |
|---|---|---|
| 0.1 | 0.192 dB | 0.163 dB |
| 0.025 | 0.486 dB | 0.116 dB |
| 0.0125 | **2.186 dB** | **0.106 dB** |

i.e. the convergence test both manuals prescribe returned a *diverging* sequence.
uacpy's own array widening (below) had raised the reachable grid size into that
regime. mpiramS was already double via its `kinds.f90` patch; this brings the
Collins trio in line.

**The promotions are required, not cosmetic.** `-fdefault-real-8` does not touch
an explicit `complex*8`/`real*4`, so without them the caller passes `complex*16`
to an `epade` still expecting `complex*8` and the run produces NaN from the first
range step — it does not degrade quietly.

**Consequence for readers.** `tl.grid` and `pcomplex.bin` are now 8-byte records;
`io/ramsurf_reader.py` reads `'f8'`/`'c16'` accordingly. Every RAM number moves
slightly.


## Acoustics Toolbox (Bellhop, Kraken, Scooter, Bounce, SPARC)

Vendored from https://github.com/oalib-acoustics/Acoustics-Toolbox at commit
`8b4682b` ("sync with 2024_12_25 sources" plus repo housekeeping). Three
source patches are applied:

### `KrakenField/field.f90` -- out-of-bounds sentinel fix

`EvaluateADMod` and `EvaluateCMMod` both declare their `rProf` argument as
`rProf(NProf + 1)` and use the extra element as a sentinel value
(`EvaluateAD` writes it; `EvaluateCM` reads it in loop guards — Fortran
`.AND.` does not short-circuit).  However, `ReadVector` (in
`misc/SourceReceiverPositions.f90`) only allocates `MAX(3, NProf)` elements,
so for `NProf >= 3` the access to `rProf(NProf + 1)` goes past the end of
the array.  The adiabatic path hits it unconditionally: `EvaluateADMod.f90:43`
writes the sentinel at initialization on every `NProf >= 3` run.  The coupled
path (`EvaluateCMMod.f90:68,86`) reads `rProf(NProf + 1)` only once a
receiver range lies beyond the last profile interface — though passing the
`NProf`-element actual to the `NProf + 1` explicit-shape dummy is
non-conforming on every coupled call (a bounds-checked build flags the call
itself).  Submitted upstream from the ErVuL fork as
branch `fix-field-rprof-out-of-bounds`.

**Fix:** after `ReadVector` returns, reallocate `rProf` with `NProf + 1`
elements and set `rProf(NProf + 1) = HUGE(rProf(1))`.

```diff
@@ -106,6 +106,18 @@
   CALL ReadVector( NProf, RProf, 'Profile ranges, RProf', 'km' )
   RProf = RProf / 1000.0   ! convert m back to km (undoing what ReadVector did)
 
+  ! EvaluateAD and EvaluateCM declare their rProf dummy as rProf( NProf + 1 )
+  ! and use the extra element as a range sentinel (EvaluateAD writes it).
+  ! ReadVector only allocates MAX( 3, NProf ) elements, so for NProf >= 3 the
+  ! actual argument is one element too small; extend it and set the sentinel.
+  BLOCK
+    REAL (KIND=8), ALLOCATABLE :: rProfTmp( : )
+    ALLOCATE( rProfTmp( NProf + 1 ) )
+    rProfTmp( 1 : NProf ) = rProf( 1 : NProf )
+    rProfTmp( NProf + 1 ) = HUGE( rProf( 1 ) )
+    CALL MOVE_ALLOC( rProfTmp, rProf )
+  END BLOCK
+
   IF ( NProf == 1      ) THEN
      WRITE( PRTFile, * ) 'Range-independent calculation'
   ELSE
```

### `KrakenField/field.f90` -- source beam pattern on a multi-source, multi-frequency run

`FIELD` applies a `.sbp` source beam pattern by shading the modal excitation
vector `C`.  The shading factor `S` is a function of the mode angles
`RadDeg*ATAN(SQRT(kz2)/k)`, which depend on the eigenvalues `k`, the
frequency and the hard-coded reference speed `c0` -- **not** on the source
depth.  It is therefore loop-invariant over `SourceDepths`, and upstream
hoists its computation under `iS == 1`:

```fortran
        IF ( SBPFlag == '*' .AND. iS == 1 ) THEN
           ALLOCATE( kz2( MSrc ), thetaT( MSrc ), S( MSrc ) )
           ...
           CALL interp1( SrcBmPat( :, 1 ), SrcBmPat( :, 2 ), thetaT, S )
           C( 1 : Msrc ) = C( 1 : Msrc ) * REAL( S )         ! apply the shading
        END IF
```

The hoist is correct for the computation and wrong for the last line.  `C` is
reloaded from `phiS( :, iS )` at the top of every iteration, so **only the
first source depth is shaded**; every later one propagates omnidirectionally
while the run still reports that a pattern was used.  Measured on a 200 m
isovelocity guide at 200 Hz with a +-20 deg / -40 dB pattern, driving
`field.exe` directly against one `.mod` so nothing else differs: the field at
`z = 70 m` as the *second* source depth is **bit-identical to the same run
with the pattern switched off** (max relative difference `0.0`), and differs
from the same depth run as the first source by a factor of 19.5.

The same `IF` carries a second defect.  `ALLOCATE` runs once per *frequency*
(the guard is `iS == 1`, not "first time through"), while the matching
`DEALLOCATE` sits after `FreqLoop` closes, so the second frequency of a
broadband run re-allocates an already-allocated array and gfortran
terminates.  uacpy previously refused that combination with a typed
`UnsupportedFeatureError`; the patch removes the need for it.

**Fix:** enter the block for every source depth, keep the invariant setup
under `iS == 1`, and release the arrays there before reallocating them, since
`MSrc` may change between frequencies:

```diff
-        IF ( SBPFlag == '*' .AND. iS == 1 ) THEN
-           ALLOCATE( kz2( MSrc ), thetaT( MSrc ), S( MSrc ) )
+        IF ( SBPFlag == '*' ) THEN
+           IF ( iS == 1 ) THEN
+              IF ( ALLOCATED( kz2 ) ) DEALLOCATE( kz2, thetaT, S )
+              ALLOCATE( kz2( MSrc ), thetaT( MSrc ), S( MSrc ) )
            ...
-           CALL interp1( SrcBmPat( :, 1 ), SrcBmPat( :, 2 ), thetaT, S )
-           C( 1 : Msrc ) = C( 1 : Msrc ) * REAL( S )
+              CALL interp1( SrcBmPat( :, 1 ), SrcBmPat( :, 2 ), thetaT, S )
+           END IF
+           C( 1 : Msrc ) = C( 1 : Msrc ) * REAL( S )
         END IF
```

Neither half is reachable from `Bellhop`, which brackets the pattern itself
at `bellhop.f90:265-274` and never calls this code.  Both are invisible with
one source depth and one frequency -- `iS == 1` always holds and `ALLOCATE`
runs once -- which is every deck in AT's own `at/tests` tree and the example
in `doc/field.htm`.

The two restrictions that remain are not defects and are pinned as
behaviour in `tests/test_kraken.py`
(`TestKrakenSourceBeamPatternRestrictions`): `c0` is hard-coded to 1500 m/s
rather than the speed at the source depth (Porter's own `!!!` note says so),
and `WHERE ( kz2 < 0 ) kz2 = 0` followed by `ATAN` of a non-negative root
confines the queried angles to `[0, 90)`, so the negative half of a `.sbp`
table is unreachable from `FIELD`.

### `misc/interpolation.f90` -- non-terminating segment search

`interp1` walks a segment index `iseg` over the tabulated abscissa `x(1:N)`.
Valid segments are `1 : N-1`, but the right-hand search clamps at `N-2`:

```fortran
DO WHILE ( xi( I ) > x( iseg + 1 ) )
   IF ( iseg < N - 2 ) THEN
      iseg = iseg + 1
   END IF
END DO
```

Once `iseg` is clamped the `IF` stops incrementing while the `DO WHILE`
keeps testing the same condition, so **any query point in the final segment
`[x(N-1), x(N)]` loops forever**.  The left-hand search has the same defect
at `iseg == 1` for any query below `x(1)`.  Neither hangs on typical input:
a finely sampled table makes the final segment a narrow sliver, and the
callers query well inside the range.  It is reachable from
`KrakenField/field.f90:209`, which shades modes by a `.sbp` source beam
pattern at angles `RadDeg*ATAN(SQRT(kz2)/k)` — bounded by the critical
angle, so a *coarse* pattern (e.g. the three points `-90, 0, 90`) puts
`x(N-1)` at `0` deg and every mode angle then spins.  Reproduced standalone:
with `x = [-90,-45,0,45,90]`, `xi = 30` returns, `xi = 70` never does.
`Bellhop` is unaffected — `bellhop.f90:267-274` does its own `maxloc`
bracket search and never calls `interp1`.

**Fix:** move the clamp into the loop condition, so each search stops when
`iseg` can no longer move, making the last segment reachable.  Out-of-table
queries are handled by the separate `R` clamp described below.  Other callers:
`Scooter/fields.f90`,
`KrakenField/EvaluatepdqMod.f90`, `KrakenField/Evaluate3DMod.f90`.

**Why `N-1` is the intended bound, not `N-2`.**  `Bellhop/bellhop.f90:265-274`
performs the same operation — bracket a beam-pattern angle, then interpolate
linearly — but hand-rolled rather than via `interp1`, and clamps its segment
index explicitly:

```fortran
IBP = MAX( IBP, 1 )               ! don't go before beginning of table
IBP = MIN( IBP, NSBPPts - 1 )     ! don't go past end of table
```

Same codebase, same author, same task, bound `N-1`, with the comment stating
the intent.  Bellhop's own out-of-range behaviour is to extrapolate: with `IBP`
pinned at `NSBPPts-1` and an angle past the table its `s` exceeds 1, and below
the table `s` goes negative.

Note that extrapolating a beam pattern can yield a negative shading factor
(a query past the table on a decaying pattern gives e.g. `-0.167`).  That is
pre-existing AT behaviour.  The interpolation parameter is therefore clamped to
`[0, 1]` here, so an out-of-table query holds the end value instead of
extrapolating:

```diff
-       R       = ( xi( I ) - x( iseg ) ) / ( x( iseg + 1 ) - x( iseg ) )
+       R       = ( xi( I ) - x( iseg ) ) / ( x( iseg + 1 ) - x( iseg ) )
+       R       = MIN( MAX( R, 0.0D0 ), 1.0D0 )
        yi( I ) = ( 1.0 - R ) * y( iseg ) + R * y( iseg + 1 )
```

The clamp is inert for in-range queries — verified bit-identical before and
after (`xi = 30` on `x = [-90,-45,0,45,90]` gives `0.66666666666666674` either
way); it only changes queries outside `[ x(1), x(N) ]`.

The equivalent inline interpolation in `Bellhop/bellhop.f90:273` and
`Bellhop/bellhop3D.f90` is **deliberately left unclamped**.  Bellhop has three
implementations — the Fortran binary plus `bellhopcxx` / `bellhopcuda`, and
`Bellhop(backend=None)` selects CUDA first — and the port extrapolates too:
`bellhopcuda/src/common_run.hpp:61-80` returns `0` below the table and `n-1`
above, `trace.hpp:139` clamps only that *index* to `n-2`, and `trace.hpp:144`
uses `s` unclamped.  Clamping one of three back ends would make the same input
shade differently depending on `backend=`, which is worse than the uniform
pre-existing behaviour.  `interp1` has no such counterpart.

### Root `Makefile` -- intentionally unpatched

The upstream root `Makefile` bakes a CPU-specific flag into its default
`FFLAGS` (`-mcpu=apple-m2`), which does not compile on x86.  No source patch
is needed: `install.sh` passes `FFLAGS=` as a *make command-line variable*
(`make all FC=gfortran FFLAGS="..."`), which takes precedence over any
Makefile-level `export FFLAGS=` assignment, including in the sub-makes.
Building this tree outside uacpy requires passing `FFLAGS=` explicitly.

What `install.sh` passes is `-O1 -ffast-math -fno-finite-math-only
-funroll-loops -fomit-frame-pointer` after its architecture flags. `-O1` and
`-ffast-math` are the root `Makefile`'s own. `-ffast-math` lets the compiler
assume that no value is ever NaN or Inf and fold every NaN test to false,
which compiles away the `ISNAN` checks on the boundary coordinates
(`Bellhop/bdry3DMod.f90:147`, `:310`, `:477`, `:632`); `-fno-finite-math-only`
withdraws that one assumption and leaves the rest of `-ffast-math` in force.
It has to follow `-ffast-math` on the command line, and reaches the link as
well as the compile, since the sub-makes pass `FFLAGS` to both.

---

## bellhopcuda (C++ / CUDA port of Bellhop)

A git **submodule** at `third_party/bellhopcuda/`. Upstream is
`A-New-BellHope/bellhopcuda`; uacpy pins the submodule (and
`install.sh`'s `BELLHOPCUDA_COMMIT_SHA`) to a commit on its **fork**
`ErVuL/bellhopcuda` — `e9f464a7`, upstream `v1.5` (`b396d40b`, plus one
README-only commit) with the fix below committed on top — because a
submodule's working tree is not carried by uacpy's commits. The fix is
offered upstream as a pull request from that fork; the entries below record
what the fork commit changes. `bellhopcxx*` and `bellhopcuda*` are built from the
same sources, and `Bellhop(backend=None)` prefers them over the Fortran
binary. The blocks below are text rather than `diff` fences on purpose: the
ledger's diff gate compares `+` lines against the working tree, which is
whatever commit the submodule is checked out at.

### `src/module/atten.cpp` -- Francois-Garrison boric-acid relaxation frequency

The port transcribes `Franc_Garr` from `misc/AttenMod.f90:141-171` with one
slip: the boric-acid relaxation frequency `f1 = 2.8 sqrt(S/35) 10^(4 - 1245/(T+273))`
kHz (Francois & Garrison, JASA 72, 1879 (1982), Part II, Eq. 7 — their Fig. 2
caption defines it as the best-fit line in θ = T + 273; the equation is
printed in full in Medwin & Clay, *Fundamentals of Acoustical Oceanography*,
§3.4 "Boric Acid Component in Sea Water", p. 110) was written with base `1.0`
instead of `10.0`, so `f1` came out as a constant
2.8 kHz (1.12 kHz at 10 °C in the original) and the boric-acid term roughly
doubled. Found (2026-09-13) as a cross-engine disagreement: on a 100 m Pekeris
guide at 5 kHz the port's Francois-Garrison loss increment was 1.34 x Kraken's
and the Fortran Bellhop's for a byte-identical deck, while its Thorp increment
matched them exactly. The excess it predicts — 0.146 / 0.111 / 0.071 dB/km at
0 / 10 / 20 °C and 0.018 dB/km at pH 7 — reproduces the measured 0.150 / 0.114 /
0.073 / 0.019 dB/km. An instrumented Fortran build confirmed both Fortran
programs compute the same coefficient (3.7226e-5 Np/m, the closed-form value).

```text
-        * STD::pow(FL(1.0), FL(4.0) - FL(1245.0) / (atten->t + FL(273.0)));
+        * STD::pow(FL(10.0), FL(4.0) - FL(1245.0) / (atten->t + FL(273.0)));
```

### `src/module/topopt.hpp` -- `z_bar` echo

The print-file line for the Francois-Garrison parameters wrote the label and
the field width but not the value, so `z_bar` echoed as a blank field (the
lead that pointed at the port).

```text
-                    << " z_bar = " << std::setw(11) << " m\n";
+                    << " z_bar = " << std::setw(11) << atten->z_bar << " m\n";
```

### Install-time fix-up: `.git` pointer file replaced by a relative symlink

Not a source change. `config/CMakeLists.txt` installs a clang-format
pre-commit hook with `file(COPY ... ${PROJECT_SOURCE_DIR}/.git/hooks/)`,
which needs `.git` to be a directory; in a submodule checkout it is a
one-line `gitdir: <path>` pointer file and the copy fails with "Not a
directory". `install.sh`'s `fixup_bhc_dotgit` replaces that file with a
symlink to the directory it names. The link target is relative to the
submodule directory (`../../../.git/modules/uacpy/third_party/bellhopcuda`
for a standard clone), the way git's own pointer is, so a checkout copied
or moved as a whole keeps a link that resolves. A relative link that
resolves is left as is; an absolute or dangling one is rebuilt relative.
The working tree therefore differs from a fresh `git submodule update`
only in the type of `.git`, never in tracked content.

---

## ramsurf (Collins-style RAM family)

Vendored from https://github.com/quiet-oceans/ramsurf — BSD-3
(Calvo / Guelton). Files live flat at `third_party/ramsurf/`. The
Fortran solvers actually built by `install.sh` are:

- `rams0.5.f` — *elastic* PE (RAMS), flat surface, layered piecewise
  bottom with shear (cs/attns/Lamé)
- `ramsurf1.5.f` — fluid PE with variable surface zsrf(r) for rough
  surfaces / beach geometry [Collins, JASA 97 (1995)]

`ram1.5.f` (Collins's original fluid PE) is also vendored as a
reference but is not built — uacpy's RAM dispatcher uses mpiramS for
that regime. The file is byte-identical to quiet-oceans upstream; its
`parameter (mr=505,mz=8000,mp=10)` (`ram1.5.f:53`) is upstream stock, not
a uacpy patch. `ramclr.f` (PostScript plotter) and the autotools
artefacts (`configure.ac`, `Makefile.am`) are kept untouched alongside
a plain top-level `Makefile` actually used for the build. LICENSE is
kept verbatim.

### `outpt` patch — complex-envelope dump

Calvo's original `outpt` writes only real TL to `tl.grid`, which discards
the phase needed to assemble a broadband transfer function. Both
`rams0.5.f` and `ramsurf1.5.f` are patched to also dump the complex PE
envelope to a parallel `pcomplex.bin`, mirroring `tl.grid`'s record
geometry. The two binaries store *different* envelopes: `ramsurf1.5.f`
writes `u·f3 / sqrt(r)`, while `rams0.5.f` writes `u / sqrt(r)` (its
`outpt` takes no `f3` argument). They also differ in the travelling-wave
carrier `exp(+i k0 r)` — baked into `u` in `rams0.5.f` (via the `g0`
march step), factored out in `ramsurf1.5.f` — so the RAM Python wrapper
applies a per-backend correction (conjugate ψ and the Hankel phase
`exp(-iπ/4)` for both, `models/ram/_pe_phase.py::psi_to_travelling_wave`; an extra
`exp(-i k0 r)` for ramsurf only) before tagging the result
`phase_reference='travelling_wave'`, so every broadband-capable model
presents the same shape of H(f) to the IFFT pipeline. See the per-binary
discussion below for the full derivation.

#### `ramsurf1.5.f` diff

```diff
@@ -31,6 +31,11 @@
       open(unit=1,status='old',file='ram.in')
       open(unit=2,status='unknown',file='tl.line')
       open(unit=3,status='unknown',file='tl.grid',form='unformatted')
+c     UACPY: complex envelope u*f3/sqrt(r) per output range, sequential
+c     unformatted records mirroring tl.grid geometry. Used by uacpy's
+c     RAM dispatcher to assemble broadband H(f) by looping frequencies.
+      open(unit=11,status='unknown',file='pcomplex.bin',
+     >  form='unformatted')
@@ -50,6 +55,7 @@
       close(1)
       close(2)
       close(3)
+      close(11)
@@ -140,6 +146,7 @@
     7 continue
       write(3)lz
+      write(11)lz
@@ -414,7 +421,7 @@
       subroutine outpt(mz,mdr,ndr,ndz,iz,nzplt,lz,ir,dir,eps,r,f3,u,tlg)
-      complex ur,u(mz)
+      complex ur,u(mz),urg(mz)
       real f3(mz),tlg(mz)
@@ -431,9 +438,13 @@
       ur=u(i)*f3(i)
       j=j+1
       tlg(j)=-20.0*alog10(cabs(ur)+eps)+10.0*alog10(r+eps)
+c     UACPY: same envelope as tlg uses, with cylindrical-spreading
+c     factor included. Carrier exp(+i k0 r) is still factored out
+c     here; the Python wrapper bakes the engineering travelling-wave
+c     carrier exp(-i k0 r) in before tagging.
+      urg(j)=ur/sqrt(r+eps)
     1 continue
       write(3)(tlg(j),j=1,lz)
+      write(11)(urg(j),j=1,lz)
       end if
```

#### `rams0.5.f` diff

Same shape as `ramsurf1.5.f` — open unit 11 in the main, mirror `lz`
header into it, declare a local complex `urg(mz)` in `outpt`, store
`ur/sqrt(r+eps)`, write the array per range step, close unit 11. Its
in-source `UACPY:` comment states rams0.5's own carrier convention —
the `g0` factor at the end of each `solve` step bakes
`exp(+i k0 r·rot0)` into `u`, and the wrapper applies `conj` and
`exp(-iπ/4)` only — where ramsurf's comment describes the
factored-out-carrier convention that holds for the fluid codes.

Every Collins launch reads `pcomplex.bin` via `read_pcomplex_grid`
(`uacpy.models.ram._collins.read_collins_grid`): one launch for narrowband
`COHERENT_TL` (`ram._collins.assemble_collins_tl_field`), and one per frequency
of the Q/T-derived vector for `BROADBAND` / `TIME_SERIES`
(`ram._collins.assemble_collins_band_field` stacks them into a broadband `Field`,
complex `data` over `coords={depth, range, frequency}`). Every Collins-backend
run returns complex pressure, so a binary built from unpatched sources
does not degrade to real TL — it fails outright, with the wrapper
naming `pcomplex.bin` and telling the user to rebuild. The complex
envelope is bit-exact w.r.t. the existing `tl.grid` magnitude
(`-20·log10(|pcomplex|)` reproduces `tl.grid` to 0.0000 dB on a Pekeris
reference run).

`rams0.5.f` and `ramsurf1.5.f` store *different* envelopes despite the
identical-looking `outpt` patch: rams0.5's `solve(... g0)` multiplies
the field by `g0 = exp(i k₀ Δr)` at every range step (`rams0.5.f:849-850`),
so its `u` accumulates the full `exp(+i k₀ r)` carrier — same
convention as mpiramS' `psif`. ramsurf1.5's `solve` has no `g0`
argument (`ramsurf1.5.f:310`); the carrier is absorbed into the
matrix coefficients by the operator function
`g(x) = (1−νx)²·exp(α·log(1+x) + i σ (√(1+x)−1))` (`ramsurf1.5.f:566-567`),
so its `u` carries no `exp(+i k₀ r)`. ramsurf1.5 stores
`u · f3 / sqrt(r+eps)` (the density-jump-rescaled, range-rescaled
envelope; matches what `tlg` is computed from). Since `f3 ∈ ℝ`, the
wrapper's `conj(H) · exp(−i k₀ r)` post-multiply still recovers the
engineering travelling-wave convention.
The travelling-wave conversion therefore branches on `kind`: rams gets
`np.conj(H) · exp(−iπ/4)`, ramsurf gets
`np.conj(H) · exp(−i k₀(ω) r) · exp(−iπ/4)` — the `exp(−iπ/4)` is the
Hankel-asymptotic cylindrical-spreading phase both Collins branches
apply (`models/ram/_pe_phase.py::psi_to_travelling_wave`; mpiramS bakes it into `psif`
itself). After this convention bookkeeping all
three RAM backends land the IFFT peak at `r/c₀` (matching JKPS
*Computational Ocean Acoustics* §8.2 eq. 8.1–8.4 within real
waveguide modal dispersion ~20 ms).

### `ramsurf1.5.f` — array dimensions (upstream stock)

The declaration reads:

```fortran
      parameter (mr=505,mz=20002,mp=10)   ! ramsurf1.5.f:24
```

These are quiet-oceans upstream's stock values — uacpy applies no dimension
change to this file (the full vendored-vs-upstream diff holds only the
`outpt` patch above and the two `epade` kind promotions). They give a usable
depth grid of `nz ≤ 20000` (the code indexes to `nz+2`, as the other fluid
backends do), and they are the size ramgeo's genuine enlargement (see the
ramgeo section) was matched *to*. Of the three files vendored from
quiet-oceans, only `rams0.5.f` (below) carries a uacpy dimension patch.

Upstream's own bounds checks (`Need to increase parameter …`,
`ramsurf1.5.f:123-134`) are left as they are: their conditions are written
against `nz+2` / `np` / `i`, so they keep working at the larger dimensions and
still stop the run rather than overrun. `uacpy.models.ram._collins._COLLINS_ARRAY_LIMITS`
carries the matching per-backend limit and `tests/test_ram_backends.py` asserts
the two agree by parsing these guard expressions out of the source.

### `rams0.5.f` — enlarged array dimensions and bounds checks

Stock RAMS dimensions `parameter (mr=100,mz=10000,mp=10)` are too small for
uacpy's Lytaev grids, and unlike its siblings rams0.5 shipped with **no
bounds checks at all**, so an overrun corrupted memory instead of failing.
Both are fixed:

```diff
-      parameter (mr=100,mz=10000,mp=10)
+      parameter (mr=505,mz=40004,mp=10)
```

```diff
+      if(2*nz+4.gt.mz)then
+      write(*,*)'   Need to increase parameter mz to ',2*nz+4
+      stop
+      end if
+      if(np.gt.mp)then
+      write(*,*)'   Need to increase parameter mp to ',np
+      stop
+      end if
+      if(i.gt.mr)then
+      write(*,*)'   Need to increase parameter mr to ',i
+      stop
+      end if
       do 3 i=1,2*nz+4
```

**Why `mz` is 40004 here but 20002 for the fluid codes.** rams0.5 is elastic
and interleaves the field vector, so it indexes the depth arrays to `2*nz+4`
(the stock field-init loop `do 3 i=1,2*nz+4` at `rams0.5.f:154`, and `2*nz`
at `:690-692`, `:795-842`) where ramgeo/ramsurf index `nz+2`. `mz=40004`
therefore gives all three the same usable depth grid, `nz ≤ 20000`. Cost in
the double-precision build uacpy ships is ~95 MB of static arrays (measured:
`size rams0.5` reports 94 729 504 B of BSS, of which the 14 `(mz,mp)`
`complex*16` arrays account for ~90 MB) — about 4× the stock `mz=10000`
footprint; single-precision accounting would halve both figures.

The bounds-check condition is `2*nz+4`, not the `nz+2` its siblings use —
copying theirs would have understated rams' capacity by 2×.
`uacpy.models.ram._collins._COLLINS_ARRAY_LIMITS` carries the same per-backend rate,
and `tests/test_ram_backends.py` asserts the two agree by parsing these
guard expressions out of the sources.

Verified inert: on an input that fits the stock dimensions, builds from the
pre-patch and post-patch sources produce **byte-identical** `tl.grid` and
`pcomplex.bin`. (Note separately that a rebuild on a newer gfortran than the
one that produced a given binary shifts TL by ~0.005 dB — `mz` is the leading
dimension of the `(mz,mp)` arrays, so it also changes column stride and hence
vectorisation. Both effects are far below any physical tolerance.)

### `rams0.5.f` — `jter` initialised in `guerre`

The same one-line patch as ramgeo's (`iter=0; jter=0` at `rams0.5.f:1181`;
rotation counter read at `:1215-1218`), for the same reason; measured
`tl.line` shift 3.5e-12 dB between pre- and post-patch builds. See the
ramgeo section for the full entry.

### Water-column attenuation block — `ramsurf1.5.f`

Collins' codes assume a lossless water column (RAM guide: *"In the water
column, the density is assigned the value 1 g/cc and the attenuation is assumed
to vanish"*), while the seabed's loss enters through the complex wavenumber
`k(1 + iηβ)`, β in dB/wavelength, `η = 1/(40π log10 e)` (Collins 1989). The
patch applies the same factor to the water wavenumber from one more profile
block per section — `z attw` in dB/wavelength, read right after the attenuation
block(s) — announced by a **fifth number** on the `c0 np ns rs` row
(`c0 np irot theta` on rams0.5). `uacpyh` reads that row as a string and tries
five items, falling back to four, so a stock four-number deck reads exactly as
before; a list-directed five-item read would have swallowed the next line.
`attw` lives in a `COMMON` block zeroed by a `BLOCK DATA` unit, so no argument
list moves; every edit above the new procedures replaces a line in place (a
blank `c` line or a declaration), so **no citation into the file shifts**.
`wattn` recomputes the water rows only when `iattw=1`; with no block the
original statement runs untouched, and a rebuilt binary given a stock deck
reproduces the pre-patch binary's `tl.grid` / `pcomplex.bin` / `tl.line`
**byte for byte** (measured on the upstream sample decks for all three codes).
A block of zeros reproduces them byte for byte on ramgeo and rams and to
1.6e-9 dB on ramsurf, where the complex square rounds differently from the
real one under FMA contraction. A 0.5 dB/wavelength water column (167
wavelengths over the ramgeo sample's 10 km) costs 61 dB at 10 km where the
plane wave predicts 83 — the remainder travels in the less lossy seabed; over
the first kilometre of the mpiramS sample, where the seabed has no such
shortcut, 25.2 dB against 25.0 predicted.

`ramsurf1.5.f` already carried `ksqw` complex; `rams0.5.f` holds the water as
a Lamé constant `lamw = cw²`, which becomes `(cw/(1 + iηβ))²` — the form its
own `lamb` uses for the seabed — so `lamw` is promoted to complex in every
routine that declares it (all in place).

```diff
@@ -77,7 +77,7 @@
       read(1,*)freq,zs,zr
       read(1,*)rmax,dr,ndr
       read(1,*)zmax,dz,ndz,zmplt
-      read(1,*)c0,np,ns,rs
+      call uacpyh(c0,np,ns,rs)
 c
       i=1
     1 read(1,*)rsrf(i),zsrf(i)
@@ -171,12 +171,12 @@
      >   attn,alpw,alpb,ksqw,ksqb)
       complex ci,ksqb(mz),ksqw(mz)
       real k0,cw(mz),cb(mz),rhob(mz),attn(mz),alpw(mz),alpb(mz)
-c
+      common /uacpyw/ iattw,attw(20002)
       call zread(mz,nz,dz,cw)
       call zread(mz,nz,dz,cb)
       call zread(mz,nz,dz,rhob)
       call zread(mz,nz,dz,attn)
-      rp=2.0*rmax
+      if(iattw.eq.1)call zread(mz,nz,dz,attw); rp=2.0*rmax
       read(1,*,end=1)rp
 c
     1 do 2 i=1,nz+2
@@ -185,7 +185,7 @@
       alpw(i)=sqrt(cw(i)/c0)
       alpb(i)=sqrt(rhob(i)*cb(i)/c0)
     2 continue
-c
+      if(iattw.eq.1)call wattn(mz,nz,ci,eta,omega,k0,cw,ksqw)
       return
       end
 c
@@ -786,3 +786,35 @@
 c
       return
       end
+c
+c     UACPY: optional water-column attenuation block (dB/wavelength).
+c     Row 5 may carry a fifth number iattw; a stock four-number row reads
+c     as before (the five-item internal read fails and iattw stays 0).
+c     With iattw=1 every profile section carries one more zread block
+c     after the attenuation block, applied to the water wavenumber the
+c     way attn is applied to the bottom's (Collins 1989).
+c
+      subroutine uacpyh(c0,np,n3,x4)
+      character*256 line
+      common /uacpyw/ iattw,attw(20002)
+      read(1,'(a)')line
+      read(line,*,iostat=ios)c0,np,n3,x4,iattw
+      if(ios.ne.0)iattw=0
+      if(ios.ne.0)read(line,*)c0,np,n3,x4
+      return
+      end
+c
+      subroutine wattn(mz,nz,ci,eta,omega,k0,cw,ksqw)
+      complex ci,ksqw(mz)
+      real k0,cw(mz)
+      common /uacpyw/ iattw,attw(20002)
+      do 1 i=1,nz+2
+      ksqw(i)=((omega/cw(i))*(1.0+ci*eta*attw(i)))**2-k0**2
+    1 continue
+      return
+      end
+c
+      block data uacpyw0
+      common /uacpyw/ iattw,attw(20002)
+      data iattw/0/,attw/20002*0.0/
+      end
```

### Water-column attenuation block — `rams0.5.f`

The same block and header rule as `ramsurf1.5.f` above, on the elastic code
(`lamw` promoted to complex, see there).

```diff
@@ -40,8 +40,8 @@
 c     Research Centre. 
 c
       complex ci,lamb,mub,u,v,r1,r2,r3,r4,r5,r6,r7,s1,s2,s3,s4,s5,s6,
-     >   s7,t1,t2,t3,t4,t5,t6,t7,pd1,pd2,g0
-      real k0,lamw
+     >   s7,t1,t2,t3,t4,t5,t6,t7,pd1,pd2,g0,lamw
+      real k0
 c
 c     mr=bathymetry points, mz=depth grid, mp=pade terms.
 c
@@ -100,13 +100,13 @@
      >   t1(6,mp),t2(6,mp),t3(6,mp),t4(6,mp),t5(6,mp),t6(6,mp),
      >   t7(6,mp),pd1(mp),pd2(mp),nu
       real k0,rb(mr),zb(mr),cw(mz),cp(mz),cs(mz),rhob(mz),attnp(mz),
-     >   attns(mz),lamw(mz),tlg(mz)
-c
+     >   attns(mz),tlg(mz)
+      complex lamw(mz)
       read(1,*)
       read(1,*)freq,zs,zr
       read(1,*)rmax,dr,ndr
       read(1,*)zmax,dz,ndz,zmplt
-      read(1,*)c0,np,irot,theta
+      call uacpyh(c0,np,irot,theta)
 c
       i=1
     1 read(1,*)rb(i),zb(i)
@@ -185,16 +185,16 @@
 c
       subroutine profl(mz,nz,ci,dz,eta,omega,rmax,rp,cw,cp,cs,rhob,
      >   attnp,attns,lamw,lamb,mub)
-      complex ci,mub(mz),lamb(mz)
-      real cw(mz),cp(mz),cs(mz),rhob(mz),attnp(mz),attns(mz),lamw(mz)
-c
+      complex ci,mub(mz),lamb(mz),lamw(mz)
+      real cw(mz),cp(mz),cs(mz),rhob(mz),attnp(mz),attns(mz)
+      common /uacpyw/ iattw,attw(40004)
       call zread(mz,nz,dz,cw)
       call zread(mz,nz,dz,cp)
       call zread(mz,nz,dz,cs)
       call zread(mz,nz,dz,rhob)
       call zread(mz,nz,dz,attnp)
       call zread(mz,nz,dz,attns)
-      rp=2.0*rmax
+      if(iattw.eq.1)call zread(mz,nz,dz,attw); rp=2.0*rmax
       read(1,*,end=1)rp
 c
     1 do 2 i=1,nz+2
@@ -203,7 +203,7 @@
      >   2.0*(cs(i)/(1.0+ci*eta*attns(i)))**2)
       mub(i)=rhob(i)*(cs(i)/(1.0+ci*eta*attns(i)))**2
     2 continue
-c
+      if(iattw.eq.1)call wattn(mz,nz,ci,eta,cw,lamw)
       return
       end
 c
@@ -296,8 +296,8 @@
      >   t2(6,mp),t3(6,mp),t4(6,mp),t5(6,mp),t6(6,mp),t7(6,mp),pd1(mp),
      >   pd2(mp)
       real k0,rb(mr),zb(mr),cw(mz),cp(mz),cs(mz),rhob(mz),attnp(mz),
-     >   attns(mz),lamw(mz)
-c
+     >   attns(mz)
+      complex lamw(mz)
 c     Varying bathymetry.
 c
       jz=iz
@@ -350,8 +350,8 @@
      >   s2(mz,mp),s3(mz,mp),s4(mz,mp),s5(mz,mp),s6(mz,mp),s7(mz,mp),
      >   t1(6,mp),t2(6,mp),t3(6,mp),t4(6,mp),t5(6,mp),t6(6,mp),
      >   t7(6,mp),pd1(mp),pd2(mp),nu
-      real k0,rhob(mz),lamw(mz)
-c
+      real k0,rhob(mz)
+      complex lamw(mz)
 c     Conditions for the delta function.
 c
       si=1.0+zs/dz
@@ -396,8 +396,8 @@
      >   s1(mz,mp),s2(mz,mp),s3(mz,mp),s4(mz,mp),s5(mz,mp),s6(mz,mp),
      >   s7(mz,mp),t1(6,mp),t2(6,mp),t3(6,mp),t4(6,mp),t5(6,mp),
      >   t6(6,mp),t7(6,mp),pd1(mp),pd2(mp)
-      real k0,rhob(mz),lamw(mz)
-c
+      real k0,rhob(mz)
+      complex lamw(mz)
 c     New matrices when iz.eq.jz.
 c
       if(iz.eq.jz)then
@@ -1231,3 +1231,35 @@
 c
       return
       end
+c
+c     UACPY: optional water-column attenuation block (dB/wavelength).
+c     Row 5 may carry a fifth number iattw; a stock four-number row reads
+c     as before (the five-item internal read fails and iattw stays 0).
+c     With iattw=1 every profile section carries one more zread block
+c     after the attenuation block, applied to the water wavenumber the
+c     way attn is applied to the bottom's (Collins 1989).
+c
+      subroutine uacpyh(c0,np,n3,x4)
+      character*256 line
+      common /uacpyw/ iattw,attw(40004)
+      read(1,'(a)')line
+      read(line,*,iostat=ios)c0,np,n3,x4,iattw
+      if(ios.ne.0)iattw=0
+      if(ios.ne.0)read(line,*)c0,np,n3,x4
+      return
+      end
+c
+      subroutine wattn(mz,nz,ci,eta,cw,lamw)
+      complex ci,lamw(mz)
+      real cw(mz)
+      common /uacpyw/ iattw,attw(40004)
+      do 1 i=1,nz+2
+      lamw(i)=(cw(i)/(1.0+ci*eta*attw(i)))**2
+    1 continue
+      return
+      end
+c
+      block data uacpyw0
+      common /uacpyw/ iattw,attw(40004)
+      data iattw/0/,attw/40004*0.0/
+      end
```

### Build system

uacpy supplies a minimal `Makefile` (`gfortran -O2 -std=legacy -w`) that
builds only the two binaries uacpy dispatches to (`rams0.5`,
`ramsurf1.5`). This replaces upstream's autotools setup (`configure.ac` /
`Makefile.am`) which targets a wider set of executables uacpy doesn't use.

`install.sh` passes its own `FFLAGS` on the make command line: the
Makefile's options, its architecture flags (the build host's unless
`UACPY_FORTRAN_ARCH_FLAGS` is set) and `-ffp-contract=off`. The last keeps
gfortran from fusing a multiply and an add into one FMA instruction where
the build host's CPU has it; the fused operation rounds once where the two
round twice, so the field would depend on the machine that compiled the
binary. A `make` run by hand uses the Makefile's defaults, which do not
carry it.

### Dispatcher

The RAM dispatcher (`uacpy.models.ram`) selects whichever binary matches
the environment: elastic bottom → rams0.5; altimetry → ramsurf1.5;
default fluid + flat surface → mpiramS for in-process Fortran broadband.
Collins backends loop in Python (one subprocess per frequency).

---

## ramgeo (RAMGEO — range-dependent layered fluid PE)

Vendored at `third_party/ramgeo/` as a single source, `ramgeo1.5.f`
(Collins' RAMGEO, version 1.5g). Sourced from the **Acoustics Toolbox** `RAM/`
bundle (Porter's AT, mirroring `oalib.hlsresearch.com/Modes/AcousticsToolbox/`);
the vendored file is byte-for-byte that copy plus the three patches below.

- **Licence:** **public domain** — a U.S. Government work (Collins, NRL). No
  explicit licence accompanies the code (NRL/OALIB distribute it freely with no
  copyright or licence notice). Obtained from the Acoustics Toolbox `RAM/`
  bundle, which merely redistributes Collins' original; bundling does not
  relicense it.
- **What it is:** the split-step Padé PE [Collins, JASA 93, 1736 (1993)]
  with *"multiple sediment layers that parallel the bathymetry"* — i.e. a
  range-dependent **layered fluid** seabed. Reads `ramgeo.in`, writes
  `tl.line` (text) and `tl.grid` (unformatted), the same output family as
  `rams0.5` / `ramsurf1.5`. Built by a plain top-level `Makefile`
  (mirrors `ramsurf/`: `gfortran -O2 -std=legacy -w`, single source →
  `ramgeo` binary); `install.sh` builds it with the command-line `FFLAGS`
  it gives `ramsurf/` (`-ffp-contract=off` included, see that Build system
  note) and installs it to `uacpy/bin/ramgeo/`.
  `ramgeo.in` is the upstream sample, kept for a smoke test.

Two patches give it parity with the other Collins backends (dimensions as
`ramsurf1.5.f`'s stock ones, the `outpt` dump it carries), and a third
initialises a counter `ramsurf1.5.f` already initialises:

### Enlarged array dimensions

Stock RAMGEO dimensions `parameter (mr=100,mz=8000,mp=10)` are too small
for uacpy's fine Lytaev range/depth grids (a few-hundred-Hz run can need
>8000 depth points), causing a silent array overflow and an empty
`tl.grid`. Enlarged to `ramsurf1.5.f`'s stock (upstream) dimensions:

```diff
-      parameter (mr=100,mz=8000,mp=10)
+      parameter (mr=505,mz=20002,mp=10)
```

### `outpt` patch — complex-envelope dump

Stock `outpt` writes only real TL to `tl.grid`, discarding the phase a
broadband transfer function needs. Patched to also dump the complex PE
envelope `u·f3 / sqrt(r)` to a parallel `pcomplex.bin`, mirroring
`tl.grid`'s record geometry — **the identical envelope and convention as
`ramsurf1.5.f`** (carrier `exp(+i k0 r)` factored out; the Python wrapper
applies the same `'ramsurf'` correction in `psi_to_travelling_wave`). This
is what lets `RAM(backend='ramgeo')` return complex pressure for
`COHERENT_TL` and serve `BROADBAND` / `TIME_SERIES` — every mode reads
`pcomplex.bin`, so an unpatched binary fails all three.

```diff
       open(unit=3,status='unknown',file='tl.grid',form='unformatted')
+      open(unit=11,status='unknown',file='pcomplex.bin',
+     >  form='unformatted')
...
       write(3)lz
+      write(11)lz
...
       subroutine outpt(mz,mdr,ndr,ndz,iz,nzplt,lz,ir,dir,eps,r,f3,u,tlg)
-      complex ur,u(mz)
+      complex ur,u(mz),urg(mz)
...
       tlg(j)=-20.0*alog10(cabs(ur)+eps)+10.0*alog10(r+eps)
+      urg(j)=ur/sqrt(r+eps)
     1 continue
       write(3)(tlg(j),j=1,lz)
+      write(11)(urg(j),j=1,lz)
```

### `guerre` -- `jter` initialised

Collins' Laguerre solver counts iterations in `iter` and rotates the step by
90° every ninth one through `jter` (`ramgeo1.5.f:759-762`), but only `iter`
is set before the loop; `jter` starts from whatever the stack holds
(`ramsurf1.5.f:735-736` initialises both, `rams0.5.f` and the original
`ram1.5.f` neither). The value only decides which iterations get the
rotation, so a converged root is unchanged. The two counters are set on one
line so no address below moves (gfortran accepts `;` in fixed form):

```diff
-      iter=0
+      iter=0; jter=0
```

Measured on a 100 Hz, 2 km, `dz=0.5` layered deck, builds from the pre-patch
and post-patch sources with the same flags: `tl.line` moves by at most
4.1e-12 dB. Same patch, same measurement (3.5e-12 dB), in `rams0.5.f`
(`rams0.5.f:1181`, see the ramsurf section).

### Water-column attenuation block — `ramgeo1.5.f`

Collins' codes assume a lossless water column (RAM guide: *"In the water
column, the density is assigned the value 1 g/cc and the attenuation is assumed
to vanish"*), while the seabed's loss enters through the complex wavenumber
`k(1 + iηβ)`, β in dB/wavelength, `η = 1/(40π log10 e)` (Collins 1989). The
patch applies the same factor to the water wavenumber from one more profile
block per section — `z attw` in dB/wavelength, read right after the attenuation
block(s) — announced by a **fifth number** on the `c0 np ns rs` row
(`c0 np irot theta` on rams0.5). `uacpyh` reads that row as a string and tries
five items, falling back to four, so a stock four-number deck reads exactly as
before; a list-directed five-item read would have swallowed the next line.
`attw` lives in a `COMMON` block zeroed by a `BLOCK DATA` unit, so no argument
list moves; every edit above the new procedures replaces a line in place (a
blank `c` line or a declaration), so **no citation into the file shifts**.
`wattn` recomputes the water rows only when `iattw=1`; with no block the
original statement runs untouched, and a rebuilt binary given a stock deck
reproduces the pre-patch binary's `tl.grid` / `pcomplex.bin` / `tl.line`
**byte for byte** (measured on the upstream sample decks for all three codes).
A block of zeros reproduces them byte for byte on ramgeo and rams and to
1.6e-9 dB on ramsurf, where the complex square rounds differently from the
real one under FMA contraction. A 0.5 dB/wavelength water column (167
wavelengths over the ramgeo sample's 10 km) costs 61 dB at 10 km where the
plane wave predicts 83 — the remainder travels in the less lossy seabed; over
the first kilometre of the mpiramS sample, where the seabed has no such
shortcut, 25.2 dB against 25.0 predicted.

`ksqw` was real in every routine of RAMGEO; it is promoted to complex in place
(the main program, `setup`, `profl`, `matrc`, `updat`, `selfs`), which changes
no value — `matrc` copies it into the complex `ksq` either way.

```diff
@@ -46,8 +46,8 @@
 c     improvement was suggested by Ed McDonald of the SACLANT Undersea
 c     Research Centre. 
 c
-      complex ci,ksq,ksqb,u,v,r1,r2,r3,s1,s2,s3,pd1,pd2
-      real k0,ksqw
+      complex ci,ksq,ksqb,u,v,r1,r2,r3,s1,s2,s3,pd1,pd2,ksqw
+      real k0
 c
 c     mr=bathymetry points, mz=depth grid, mp=pade terms.
 c
@@ -99,13 +99,13 @@
       complex ci,u(mz),v(mz),ksq(mz),ksqb(mz),r1(mz,mp),r2(mz,mp),
      >   r3(mz,mp),s1(mz,mp),s2(mz,mp),s3(mz,mp),pd1(mp),pd2(mp)
       real k0,rb(mr),zb(mr),cw(mz),cb(mz),rhob(mz),attn(mz),alpw(mz),
-     >   alpb(mz),f1(mz),f2(mz),f3(mz),ksqw(mz),tlg(mz)
-c
+     >   alpb(mz),f1(mz),f2(mz),f3(mz),tlg(mz)
+      complex ksqw(mz)
       read(1,*)
       read(1,*)freq,zs,zr
       read(1,*)rmax,dr,ndr
       read(1,*)zmax,dz,ndz,zmplt
-      read(1,*)c0,np,ns,rs
+      call uacpyh(c0,np,ns,rs)
 c
       i=1
     1 read(1,*)rb(i),zb(i)
@@ -184,14 +184,14 @@
 c
       subroutine profl(mz,nz,ci,dz,eta,omega,rmax,c0,k0,rp,cw,cb,rhob,
      >   attn,alpw,alpb,ksqw,ksqb)
-      complex ci,ksqb(mz)
-      real k0,cw(mz),cb(mz),rhob(mz),attn(mz),alpw(mz),alpb(mz),ksqw(mz)
-c
+      complex ci,ksqb(mz),ksqw(mz)
+      real k0,cw(mz),cb(mz),rhob(mz),attn(mz),alpw(mz),alpb(mz)
+      common /uacpyw/ iattw,attw(20002)
       call zread(mz,nz,dz,cw)
       call zread(mz,nz,dz,cb)
       call zread(mz,nz,dz,rhob)
       call zread(mz,nz,dz,attn)
-      rp=2.0*rmax
+      if(iattw.eq.1)call zread(mz,nz,dz,attw); rp=2.0*rmax
       read(1,*,end=1)rp
 c
     1 do 2 i=1,nz+2
@@ -200,7 +200,7 @@
       alpw(i)=sqrt(cw(i)/c0)
       alpb(i)=sqrt(rhob(i)*cb(i)/c0)
     2 continue
-c
+      if(iattw.eq.1)call wattn(mz,nz,ci,eta,omega,k0,cw,ksqw)
       return
       end
 c
@@ -245,8 +245,8 @@
      >   ksqb,f1,f2,f3,r1,r2,r3,s1,s2,s3,pd1,pd2)
       complex d1,d2,d3,rfact,ksq(mz),ksqb(mz),r1(mz,mp),r2(mz,mp),
      >   r3(mz,mp),s1(mz,mp),s2(mz,mp),s3(mz,mp),pd1(mp),pd2(mp)
-      real k0,rhob(mz),f1(mz),f2(mz),f3(mz),alpw(mz),alpb(mz),ksqw(mz)
-c
+      real k0,rhob(mz),f1(mz),f2(mz),f3(mz),alpw(mz),alpb(mz)
+      complex ksqw(mz)
       a1=k0**2/6.0
       a2=2.0*k0**2/3.0
       a3=k0**2/6.0
@@ -339,8 +339,8 @@
      >   ci,r,rp,rs,rb,zb,cw,cb,rhob,attn,alpw,alpb,ksq,ksqw,ksqb,f1,f2,
      >   f3,r1,r2,r3,s1,s2,s3,pd1,pd2)
       complex ci,ksq(mz),ksqb(mz),r1(mz,mp),r2(mz,mp),r3(mz,mp),
-     >   s1(mz,mp),s2(mz,mp),s3(mz,mp),pd1(mp),pd2(mp)
-      real k0,rb(mr),zb(mr),attn(mz),cb(mz),rhob(mz),cw(mz),ksqw(mz),
+     >   s1(mz,mp),s2(mz,mp),s3(mz,mp),pd1(mp),pd2(mp),ksqw(mz)
+      real k0,rb(mr),zb(mr),attn(mz),cb(mz),rhob(mz),cw(mz),
      >   f1(mz),f2(mz),f3(mz),alpw(mz),alpb(mz)
 c
 c     Varying bathymetry.
@@ -382,8 +382,8 @@
      >   alpb,ksq,ksqw,ksqb,f1,f2,f3,u,v,r1,r2,r3,s1,s2,s3,pd1,pd2)
       complex u(mz),v(mz),ksq(mz),ksqb(mz),r1(mz,mp),r2(mz,mp),
      >   r3(mz,mp),s1(mz,mp),s2(mz,mp),s3(mz,mp),pd1(mp),pd2(mp)
-      real k0,rhob(mz),alpw(mz),alpb(mz),f1(mz),f2(mz),f3(mz),ksqw(mz)
-c
+      real k0,rhob(mz),alpw(mz),alpb(mz),f1(mz),f2(mz),f3(mz)
+      complex ksqw(mz)
 c     Conditions for the delta function.
 c
       si=1.0+zs/dz
@@ -775,3 +775,35 @@
 c
       return
       end
+c
+c     UACPY: optional water-column attenuation block (dB/wavelength).
+c     Row 5 may carry a fifth number iattw; a stock four-number row reads
+c     as before (the five-item internal read fails and iattw stays 0).
+c     With iattw=1 every profile section carries one more zread block
+c     after the attenuation block, applied to the water wavenumber the
+c     way attn is applied to the bottom's (Collins 1989).
+c
+      subroutine uacpyh(c0,np,n3,x4)
+      character*256 line
+      common /uacpyw/ iattw,attw(20002)
+      read(1,'(a)')line
+      read(line,*,iostat=ios)c0,np,n3,x4,iattw
+      if(ios.ne.0)iattw=0
+      if(ios.ne.0)read(line,*)c0,np,n3,x4
+      return
+      end
+c
+      subroutine wattn(mz,nz,ci,eta,omega,k0,cw,ksqw)
+      complex ci,ksqw(mz)
+      real k0,cw(mz)
+      common /uacpyw/ iattw,attw(20002)
+      do 1 i=1,nz+2
+      ksqw(i)=((omega/cw(i))*(1.0+ci*eta*attw(i)))**2-k0**2
+    1 continue
+      return
+      end
+c
+      block data uacpyw0
+      common /uacpyw/ iattw,attw(20002)
+      data iattw/0/,attw/20002*0.0/
+      end
```

---

## mpiramS (RAM parabolic-equation model)

### `Makefile` -- portability

Removes the hardcoded compiler path and Intel micro-architecture target so the
build works on any machine with gfortran installed.

```diff
@@ -8,7 +8,7 @@
 
 ###########################################
 # Gnu g77/gfortran options (64 bit)
-FC = /usr/bin/gfortran-13
+FC ?= gfortran
 
 #FFLAGS = -march=native -mtune=native -fopenmp -m64 -mfpmath=sse -I $(MODDIR) -Wall -finline-functions -ffast-math -fno-strength-reduce -falign-functions=2  -O3 -fomit-frame-pointer 
 #FFLAGS = -g -pg -march=native -fopenmp -m64 -mfpmath=sse -I $(MODDIR) -Wall 
@@ -19,8 +19,8 @@
 #LDFLAGS = -fopenmp -march=native -mtune=native
 #LDFLAGS = -g -pg -fopenmp -march=native -mtune=native 
 
-FFLAGS = -Ofast -march=icelake-client -fopenmp -I $(MODDIR) -Wall -fuse-linker-plugin
-LDFLAGS = -Ofast -fopenmp -march=icelake-client -flto
+# -march=native baked-in flag commented out by uacpy: produces CPU-specific
+# binaries that break wheel/sdist consumers and macOS/ARM cross-compiles.
+# install.sh sets FORTRAN_ARCH_FLAGS via FFLAGS=/LDFLAGS= on the command
+# line; users invoking `make` directly should pass FFLAGS=/LDFLAGS=
+# explicitly if they want CPU tuning.
+# FFLAGS  = -Ofast -march=native -fopenmp -I $(MODDIR) -Wall -fuse-linker-plugin
+# LDFLAGS = -Ofast -fopenmp -march=native -flto
+FFLAGS  ?= -Ofast -fopenmp -I $(MODDIR) -Wall -fuse-linker-plugin
+LDFLAGS ?= -Ofast -fopenmp -flto
```

`?=` is used (rather than `=`) so install.sh's command-line `FFLAGS=` /
`LDFLAGS=` injection always wins; users invoking `make` directly can set
their own via environment.

What install.sh injects, in both variables, is `-O2 -ffp-contract=off` in
place of the Makefile's `-Ofast`: no fast-math reassociation, and no fusing
of a multiply and an add into one FMA instruction — which rounds once where
the two round twice, and exists only on some build hosts — in a march that
accumulates phase over thousands of range steps.

### `src/kinds.f90` -- single to double precision

Every `real(kind=wp)` variable in mpiramS inherits from this parameter.  The PE
algorithm accumulates phase over thousands of range steps; at low frequencies
and long ranges single-precision arithmetic loses significance in the complex
exponential `exp(i k dr)`.  The original code already used double precision
(`wp2`) for selected critical operations, acknowledging the limitation.  The
Python reader (`io/mpirams_reader.py`) expects float64 output.

```diff
@@ -1,6 +1,6 @@
 module kinds
 
-integer,parameter :: wp = kind(1.0e0)
+integer,parameter :: wp = kind(1.0d0)
  integer,parameter :: wp2 = kind(1.0d0)
 
  end module kinds
```

### `src/matrc.f90` -- safe complex-zero initialization

Fortran `allocate` does not initialise memory.  Multiplying by zero does not
produce zero when the operand is NaN or Inf (`0 * NaN = NaN`).

```diff
@@ -28,8 +28,8 @@
   allocate(f1(nz+2),f2(nz+2))
 ! zero all the r and s arrays, otherwise they are filled with garbage
 ! f arrays are overwritten and are o.k.
-  r1=0.0_wp*r1; r2=0.0_wp*r2; r3=0.0_wp*r3
-  s1=0.0_wp*s1; s2=0.0_wp*s2; s3=0.0_wp*s3
+  r1=cmplx(0.0_wp,0.0_wp,wp); r2=cmplx(0.0_wp,0.0_wp,wp); r3=cmplx(0.0_wp,0.0_wp,wp)
+  s1=cmplx(0.0_wp,0.0_wp,wp); s2=cmplx(0.0_wp,0.0_wp,wp); s3=cmplx(0.0_wp,0.0_wp,wp)
 
 ! Defined in ram.f, since they dont have to be recalculated each step
 !  a1=k0*k0*sixth
@@ -75,7 +75,7 @@
   deallocate(f1,f2,ksq)
  
 ! The matrix decomposition.
-  allocate(rfact(no)) ; rfact=0.0_wp*rfact 
+  allocate(rfact(no)) ; rfact=cmplx(0.0_wp,0.0_wp,wp)
   do id=i1,iz
     rfact=cmplx(1.0_wp2/(r2(id,:)-r1(id,:)*r3(id-1,:)),kind=wp)
     r1(id,:)=r1(id,:)*rfact
```

### `src/solvetri.f90` -- safe complex-zero initialization

Same `0 * NaN` fix as `matrc.f90`.

```diff
@@ -16,7 +16,7 @@
   nz=size(r1,1)
   no=size(r1,2)    ! no is just np, the number of pade coefficients, i.e., 4. 
 
-  allocate(v(nz)); v=0.0_wp*v
+  allocate(v(nz)); v=cmplx(0.0_wp,0.0_wp,wp)
 
   nz=nz-2
   nz1=nz+1
```

### `src/epade.f90` -- safe zero initialization

Same `0 * NaN` hazard as `matrc.f90` / `solvetri.f90`, in the Padé work
arrays (allocated and deallocated on every `epade` call, so they land on
recycled heap). `bin` is fully rewritten by the explicit fills below it,
but `a`'s fills set only the odd column `2*ii-1` and the even columns
`2*jj (jj<=ii)` of each row — the remaining entries hold their initial
value, and `gauss`/`pivot` read the full active submatrix. With the
multiply form, NaN/Inf residue on the heap lands in the Padé
coefficients (measured: a NaN-poisoned heap turns all `pdu`/`pdl`
entries NaN with the multiply form, none with the assignment form).

```diff
 allocate(bin(n+1,n+1))
-bin=0.0_wp2*bin
+! zero by assignment: allocate does not initialise, and 0*NaN=NaN
+bin=0.0_wp2
```

```diff
-  ! zero a!
-  a=0.0_wp2*a
+  ! zero a by assignment (gauss reads the entries the fills below skip)
+  a=(0.0_wp2,0.0_wp2)
```

### `src/epade.f90` -- non-convergence stop in `guerre`

Collins' Laguerre solver stops the run when it reaches its iteration cap
without converging (`doc/RAM.ORIG/ram1.5.f:804-810`); the mpiramS port dropped
that test, so a root the search never reached was deflated out of the
polynomial (`epade.f90:205-210`) and turned into a Padé coefficient
(`pdu/pdl = -1/root`) with no message. `fndrt` calls `guerre` twice per
root: the search (`epade.f90:194`, `err=1e-12`, `nter=1000`) and a polish
(`:199`, `err=0`, `nter=5`) that always runs exactly `nter` steps and always
leaves the loop with `|dz|>0`, so a bare post-loop `iter>=nter` test would
stop every run. The stop is therefore keyed on `err>0`:

```diff
     if ((abs(dz)>err).and.(iter<nter)) then
       continue
     else
+      ! UACPY: a search call (err>0) leaving the loop with |dz|>err has hit
+      ! its iteration cap without converging; stop here, as Collins'
+      ! ram1.5.f does, rather than deflate a wrong root into the Pade
+      ! coefficients. The err=0 polish call runs exactly nter steps.
+      if ((abs(dz)>err).and.(err>0.0_wp2)) then
+        write(*,*) 'Laguerre method not converging. Try a different combination of dr and np.'
+        stop
+      end if
       exit
     end if
```

Verified: the shipped decks are byte-identical before and after (the guard
never fires on a converging search); a scratch build with the search cap
lowered from 1000 to 2 prints the message and writes no `psif.dat`, which
`RAM._run_binary` reports through its missing-output error together with the
binary's stdout. The insertion adds eight lines at `epade.f90:295-302`; every
address at or below the old `:295` moved down by eight.

### `src/mattri.f90` -- `dfact` computed in double

`dfact=0.0833333333333333` is a default-real literal, so the
`real(kind=wp2)` parameter held `8.3333335816860199E-02` instead of
`1/12 = 8.3333333333333329E-02` (3.0e-8 relative, on the `k²` mass terms of
every tridiagonal row). Collins computes it in the working precision
(`doc/RAM.ORIG/ram1.5.f:243`).

```diff
-real(kind=wp2), parameter :: dfact=0.0833333333333333  !  dfact=twelfth
+real(kind=wp2), parameter :: dfact=1.0_wp2/12.0_wp2  !  dfact=twelfth
```

### `src/splnlib.f90` -- per-call bisection start in `interv`

De Boor's PPPACK `interv` keeps its bracket start `ilo` in `SAVE` as a
warm-start hint from the previous call. The build is `-fopenmp` and
`splnlib.f90` carries no OpenMP directive, so under the `peramx.f90`
frequency loop (`!$OMP PARALLEL` … `call ram` → `profl` → `gorp2` →
`ppvalu` → `interv`) that single `ilo` is process-shared and written
concurrently by every thread. Between `ilo = ihi - istep` and the
`ilo = 1` clamp the shared value is transiently non-positive, so a
concurrent reader can index `xt(ilo)` out of bounds, and a concurrent
write inside the bisection loop can return the wrong interval with no
diagnostic — silently wrong interpolated sound speed on any
`OMP_NUM_THREADS > 1` run. The bracketing result never depended on the
hint (every path re-brackets from whatever `ilo` holds), so `ilo` is a
per-call local initialised to 1; the `interv` header comment describes
the per-call behaviour.

```diff
-  integer, save :: ilo = 1
+  integer ilo
   integer istep
 ...
   real ( kind = wp2 ) xt(lxt)
 
+  ilo = 1
   ihi = ilo + 1
```

Verified: single-thread output of the rebuilt binary is bit-identical to
a pre-fix build of the same sources on the same deck — the hint only
ever shortened the search, never changed the bracket. This was the only
`SAVE` variable in the built sources (the module state that *is* shared
by design sits under `!$OMP THREADPRIVATE` in `param.f90`,
`profiles.f90`, `fld.f90`, `mattri.f90`).

### `src/envdata.f90` -- data module for new sediment variables

Added module-level variables to support the extended sediment model:

- `nzs` -- number of sediment depth points (was implicitly 4).
- `isedrd` -- flag: 0 = range-independent, 1 = range-dependent sediment.
- `nrp_sed` -- number of range-dependent sediment profiles.
- `rp_sed(:)` -- range points for sediment profiles (metres).
- `cs`, `rho`, `attn` changed from 1-D `(4)` to 2-D `(nzs, nrp_sed)`.

```diff
@@ -8,12 +8,21 @@
 implicit none
 
 real(kind=wp) :: sedlayer
+integer :: nzs                                             ! number of sediment depth points
 real(kind=wp),dimension(:),allocatable :: zg               ! depth grid with deltaz spacing
 real(kind=wp),dimension(:),allocatable :: rb,zb            ! bathymetry
 real(kind=wp),dimension(:),allocatable :: rp,zw            ! range and depths of sound speeds
 real(kind=wp),dimension(:,:),allocatable ::  cw            ! sound speeds, etc.
-real(kind=wp),dimension(:), allocatable :: cs,rho,attn    
-                           ! bottom properties are simple and range independent - four values.
+
+! Bottom sediment properties.
+! When isedrd==0 (range-independent): cs(nzs,1), rho(nzs,1), attn(nzs,1) — single profile.
+! When isedrd==1 (range-dependent):   cs(nzs,nrp_sed), rho(nzs,nrp_sed), attn(nzs,nrp_sed)
+!   with rp_sed(nrp_sed) giving the range points (in metres).
+integer :: isedrd                                          ! 0=range-indep, 1=range-dep sediment
+integer :: nrp_sed                                         ! number of sediment range profiles
+real(kind=wp),dimension(:),   allocatable :: rp_sed        ! sediment range points (m)
+real(kind=wp),dimension(:,:), allocatable :: cs,rho,attn   ! bottom properties (nzs, nrp_sed)
 
  end module envdata
```

### `src/ram.f90` -- bug fixes and range-dependent sediment

#### Sub-bottom refresh on every bathymetry change (upslope staleness)

Upstream deferred rebuilding the sub-bottom arrays until the water depth had
moved more than 20 m, with an explicitly uncertain comment:

```fortran
if (abs(izll-iz)*deltaz > 20.0_wp) then
! The depth has changed by more than 20 m; update the bottom profiles
! This is mainly for attenuation and density.
! Don't need to call this for EVERY depth change! (I don't think...)
```

But `profl` fills `cw`/`cb`/`rhob`/`attn` at **absolute** depth indices and
`matrc.f90:50-55` reads them at the current `iz`
(`forall (id=(iz+1):(nz+2)) f1(id)=rhob(id)/alpb(id) … ksq(id)=ksqb(id)`), so
between rebuilds up to 20 m of seabed immediately below a **rising** seafloor
still carries **water** sound speed while being treated as bottom. Downslope is
unaffected: there the stale band lands *above* `iz`, where `matrc` uses the
water arrays anyway — which is why the defect is one-sided.

**Fix:** rebuild whenever `iz` changes, matching what the SSP branch twenty
lines below already does (`if (ir/=irl) … iflag=iflag+2`, no threshold).

```diff
 if (iz/=izl)  then
      upd=1
-     if (abs(izll-iz)*deltaz > 20.0_wp) then
-        iflag=iflag+1
-        izll=iz
-     end if
+     iflag=iflag+1
+     izll=iz
  end if
```

Measured on a 200 → 100 m wedge over 6 km, 100 Hz, `dr=10 dz=0.5 zmax=500`,
against ramgeo on the identical grid:

| | median | p90 | max |
|---|---|---|---|
| upslope, before | 4.38 dB | 13.58 | 29.59 |
| upslope, after | **0.17 dB** | 0.39 | 1.11 |
| downslope (control), after | 0.19 dB | 0.49 | 1.10 |

Upslope and downslope now agree to 0.02 dB median — the asymmetry that
identified the bug is gone. Cost is one extra `profl` call per range step where
the seafloor index moves.

#### NaN-safe initialisation and self-starter coefficient value fix

```diff
@@ -96,8 +104,8 @@
   ! Self starter
   if (size(zsrc)==1) then
     allocate(uu(nz+2))
-    ! zero uu
-    uu=0.0_wp*uu
+    ! zero uu (use assignment, not multiply — 0*NaN=NaN on uninitialized memory)
+    uu=cmplx(0.0_wp,0.0_wp,wp)
     ! Conditions for the delta function.
     zsc=1.0_wp+zsrc(1)/deltaz
     izs=floor(zsc)
@@ -106,8 +114,8 @@
     uu(izs+1)=      delzs* sqrt(2.0_wp*pi/k0)/(deltaz*alpw(izs))
 
     ! Divide the delta function by (1-X)**2 to get a smooth rhs.
-    allocate(pdu(np),pdl(np)); pdu=0.0_wp*pdu; pdl=0.0_wp*pdl
-    pdu(1)=cmplx(0.0_wp,wp); pdl(1)=cmplx(-1.0_wp,wp)
+    allocate(pdu(np),pdl(np)); pdu=cmplx(0.0_wp,0.0_wp,wp); pdl=cmplx(0.0_wp,0.0_wp,wp)
+    pdu(1)=cmplx(0.0_wp,0.0_wp,wp); pdl(1)=cmplx(-1.0_wp,0.0_wp,wp)
     call matrc
     call solvetri
     call solvetri
@@ -148,9 +156,9 @@
   if (size(zsrc)==size(zg)) uu=zsrc/f3
 
   if (.not.allocated(psi)) allocate(psi(nz+2,nr))
-    psi=0.0_wp*psi
+    psi=cmplx(0.0_wp,0.0_wp,wp)
   if (.not.allocated(rout)) allocate(rout(nr))
-    rout=0.0_wp*rout
+    rout=0.0_wp
```

The zeroing lines are the same `0 * NaN` hygiene as matrc/solvetri. The
`pdu(1)`/`pdl(1)` lines are a **value fix**, not hygiene: upstream's
two-argument `cmplx(-1.0_wp,wp)` passes the kind constant `wp = 8` as the
*imaginary part*, so the self-starter's `(1-X)**2` smoothing coefficients
were `(0, 8)` and `(-1, 8)` — a spurious `+8i` in the starter field. Collins'
original sets them purely real (`doc/RAM.ORIG/ram1.5.f:440-441`:
`pd1(1)=0.0`, `pd2(1)=-1.0`); the three-argument form restores those values
with `wp` back in the kind slot.

#### Variable declarations for range-dependent sediment

```diff
@@ -35,8 +35,8 @@
 real(kind=wp),dimension(:),intent(in) :: zsrc,rg 
 
 integer :: iflag
-integer :: ii,n,nz,nr,nb,ir,irl,izl,izll,irr,upd,izs
-integer :: ir0(1)
+integer :: ii,n,nz,nr,nb,ir,irl,izl,izll,irr,upd,izs,ir_sed,irl_sed
+integer :: ir0(1), ir0_sed(1)
 real(kind=wp) :: omega, dr, rend, rnow, rint, rsc
 real(kind=wp) :: delzs,zbc,zsc
 real(kind=wp) :: rint1(1),zbc1(1), maxrb1
```

#### `rnow` initialisation fix

The original set `rnow = rg(1)` (first output range), which skipped PE
self-starter propagation from range zero.  The modified version keeps
`rnow = 0` so the field is correctly marched from the source.

Side effect, recorded because nothing else states it: `rnow` is read four
lines later by `rsc = abs(rend - rnow) - rs` (`ram.f90:68`), so on a
multi-range output grid `rsc` becomes `rg(nr) - rs` where upstream it was
`rg(nr) - rg(1) - rs`. That makes the `ram.f90:251` stability-constraint
branch fire slightly earlier. It fires within the first output segment
either way — the branch compares the distance left to the *current* output
range rather than the absolute range marched, which is what makes
`stability_range` largely inert on a multi-range grid (upstream behaviour;
`ram._stability.warn_stability_range_inert_on_a_multi_range_grid` warns about it).

```diff
@@ -59,7 +59,6 @@
   nr=size(rg)
   rend=rg(nr)
   rnow=0.0_wp
-  if (nr>1) rnow=rg(1)
 
   dr=deltar    ! dr is deltar of peramx; 
             ! it may need to adjust to get to the range rend precisely
```

#### Range-dependent sediment index tracking in march loop

```diff
@@ -76,6 +75,15 @@
   ir=ir0(1)
   irl=ir
 
+  ! Initialize sediment range index
+  if (isedrd==1 .and. nrp_sed>1) then
+     ir0_sed=minloc(abs(rp_sed-(rnow+dr/2.0_wp)))
+     ir_sed=ir0_sed(1)
+  else
+     ir_sed=1
+  end if
+  irl_sed=ir_sed
+
   nb=size(rb)
   allocate(rb1(nb+1),zb1(nb+1))
```

```diff
@@ -194,10 +202,21 @@
       ! Varying profiles - using profile closest to present range.
       ir0=minloc(abs(rp-rint))
       irl=ir; ir=ir0(1)
-      if (ir/=irl) then 
+      if (ir/=irl) then
       ! sound speed has changed; update profiles and call matrc
            iflag=iflag+2
-           upd=1    
+           upd=1
+      end if
+
+      ! Varying sediment profiles (range-dependent bottom)
+      if (isedrd==1 .and. nrp_sed>1) then
+         ir0_sed=minloc(abs(rp_sed-rint))
+         irl_sed=ir_sed; ir_sed=ir0_sed(1)
+         if (ir_sed/=irl_sed) then
+            ! sediment profile has changed; need to update bottom
+            if (mod(iflag,2)==0) iflag=iflag+1  ! ensure iflag includes 1 (bottom update)
+            upd=1
+         end if
       end if
```

#### `profl` subroutine -- configurable nzs-point sediment with range selection

The original used a hardcoded 4-point sediment model (surface, seafloor,
sedlayer depth, domain bottom) with range-independent properties.  The modified
version accepts `nzs` depth points and selects the nearest sediment profile by
range when `isedrd == 1`.

```diff
@@ -246,12 +265,12 @@
 integer, intent(in) :: iflag  ! iflag=3 update all; iflag=1 update bathymetry; iflag=2 update sound speed
 real(kind=wp), intent(in) :: r, omega
 
-integer :: ir,ii
-integer :: ir0(1)
-real(kind=wp) :: depth
-real(kind=wp), dimension(:) :: rwork(1),zwork(4)
+integer :: ir,ii,ir_sed,iz
+integer :: ir0(1), ir0_sed(1)
+real(kind=wp) :: depth, dz_sed
+real(kind=wp), dimension(:) :: rwork(1)
 real(kind=wp), dimension(:,:) :: work(1,1)
-real(kind=wp), dimension(:), allocatable :: csg,attng
+real(kind=wp), dimension(:), allocatable :: csg,attng,zwork,cs_local,rho_local,attn_local
 
   n=size(zg)
   if (.not.allocated(rhob)) allocate(cwg(n),rhob(n),ksqw(n),alpw(n),alpb(n),ksqb(n))
@@ -265,25 +284,44 @@
 
 if (iflag==1.or.iflag==3) then    ! update sediment sound speed, density, attenuation
     allocate(csg(n),attng(n))
+    allocate(zwork(nzs),cs_local(nzs),rho_local(nzs),attn_local(nzs))
+
+!   Select sediment profile for this range
+    if (isedrd==1 .and. nrp_sed>1) then
+       ir0_sed=minloc(abs(rp_sed-r)); ir_sed=ir0_sed(1)
+    else
+       ir_sed=1
+    end if
+    cs_local   = cs(:,ir_sed)
+    rho_local  = rho(:,ir_sed)
+    attn_local = attn(:,ir_sed)
 
 !   First find the depth at this range
     rwork(1)=r
     work(:,1)=interp1(rb,zb,rwork,zb(size(zb)))
     depth=work(1,1)
-    ! The four values of depth that go with cs, rho, and attn
-    zwork(1)=0.0_wp; zwork(2)=depth
-    zwork(3)=depth+sedlayer; zwork(4)=max(zg(n),zwork(3)+1.0E-6)
-
-! Set up sediment sound speed to increase linearly below the sea floor, with
-! a sedlayer-m thick sediment layer. 
-    csg=gorp(zwork,cs,zg)
+
+!   Construct nzs depth points: surface, seafloor, nzs-3 interior sediment
+!   points evenly spaced, then domain bottom.
+    zwork(1)=0.0_wp
+    zwork(2)=depth
+    if (nzs > 3) then
+       dz_sed = sedlayer / real(nzs-3, wp)
+       do iz=3,nzs-1
+          zwork(iz) = depth + real(iz-2, wp) * dz_sed
+       end do
+    end if
+    zwork(nzs) = max(zg(n), zwork(nzs-1)+1.0E-6_wp)
+
+! Set up sediment sound speed profile (linearly interpolated over nzs points).
+    csg=gorp(zwork,cs_local,zg)
     csg=cwg+csg
 
 ! Set up the sediment density and attenuation profiles.
-! Attenuation and density follow the bottom.
-    rwork(1)=rho(1) 
-    rhob=gorp(zwork,rwork,zg)   ! send it only one value, so gorp does the easy thing; rhob a constant.
-    attng=gorp(zwork,attn,zg)
+    rhob=gorp(zwork,rho_local,zg)
+    attng=gorp(zwork,attn_local,zg)
+
+    deallocate(zwork,cs_local,rho_local,attn_local)
  end if
```

#### `gorp` function -- NaN-safe broadcast

```diff
@@ -323,7 +361,7 @@
   
   if (size(y)==1) then
     !forall(ii=1:n) gorp(ii)=y(1)
-    gorp=y(1)+0.0_wp*gorp
+    gorp=y(1)
     return
   end if
```

#### March step never restored after a partial step

`dr` is set once, outside the march loop (`dr=deltar` at `:63`, with the sign
flip at `:66`); the only other assignment is `dr=rend-rnow` inside the
output-range loop. That branch shrinks the step to the remainder needed to land
exactly on an output range — and nothing restores it. Every later output range
therefore marched at that leftover step.

Because uacpy writes **every receiver range** into `ranges.dat`, the cost of a
march grew with the *number of output ranges* rather than with range. Measured
on a 100 m Pekeris waveguide at 250 Hz over the same 10 km, `OMP_NUM_THREADS=1`:

| output ranges | before | after |
|---|---|---|
| 1 | 0.576 s | 0.576 s |
| 10 | 1.870 s (3.2x) | 0.669 s (1.2x) |
| 50 | 8.700 s (15.1x) | 1.067 s (1.9x) |

Left alone, this is a cost defect and not an accuracy one — the shrunken step
is *smaller*, so TL moved by only ~2e-4 dB. But it also meant the marched `dr`
was not the `dr` uacpy resolves and reports in the `Result` metadata.

> **Correction.** Two claims first recorded here were wrong, and both are
> measured below in *Remainder tested against the live step*.
>
> 1. "A cost defect, not an accuracy one" describes the *upstream* code. It
>    does not describe this patch: restoring the step is what made an
>    **overshoot** possible, because the test above it compared the remainder
>    against the live `dr` rather than against `deltar`. Upstream, `dr` only
>    ever shrinks, so the march can never pass its target at any grid. This
>    patch is what put the accuracy defect there; the entry below is what
>    closes it, and the two belong together.
> 2. "After the fix TL at a given range is bit-identical however many other
>    output ranges are requested" is false and stays false, though the
>    magnitude is now negligible. mpiramS lands on each requested range, so
>    the output grid decides how each leg is decomposed into Padé steps, and a
>    rational approximant of `exp` does not compose exactly. At the 61 ranges
>    common to a 25 m and a 50 m output grid over the same water — same
>    source, same `dr=40` — the two runs disagreed by **3.585 dB median /
>    20.755 dB max** with only this patch applied, and by **5.96e-6 dB median
>    / 3.83e-5 dB max** with both. Pinned by
>    `test_ram_backends.TestTlDoesNotDependOnTheOutputGrid`.

**Fix:** restore the full step when it has been shrunk, as the `else` of the
same test, reusing that branch's `upd=1` so `matrc` rebuilds the matrices for
the restored `dre`.

```diff
       if (abs(rend-rnow)<abs(dr)) then
         dr=rend-rnow
         dre=abs(dr)
         ip=1
         call epade
         upd=1
+      else if (abs(abs(dr)-abs(deltar))>tiny(deltar)) then
+        dr=sign(deltar,rend-rnow)
+        dre=abs(dr)
+        ip=1
+        call epade
+        upd=1
       end if
```

#### Remainder tested against the live step, so the march overshot its target

The shrink test above compares the remainder against `dr` — the loop's live,
possibly already-shrunk step — rather than against `deltar`. On its own that is
harmless, because upstream `dr` only ever shrinks and a remainder can never
exceed it. Paired with the step restore added above it is not: after a shrink,
an output range whose remainder is longer than that leftover step but shorter
than `deltar` fails the test, falls into the restore branch, and is marched a
full `deltar` **past** its own target. The next iteration shrinks to the
*negative* remainder and walks "backward" onto the range it missed.

Nothing conjugates the field for a backward step. `dre=abs(dr)` at `:189`,
`:201` and `:255` strips the sign, and `epade` builds its coefficients from
`dre`, so the backward step applies a **forward** propagator — the field is
marched further away from the source, not back toward it, and is then written
out under the label of a range it has already passed. That `epade` is sign-aware
is not an inference: the self-starter's own deliberate backward step at `:134`
writes `dre=-abs(dr)`. `grep -rn conjg src/` is empty.

The misplacement accumulates over the march, so "roughly twice as far" — the
step doubles — understates it badly. On uacpy's own 200 m / 25 Hz
pressure-release fixture (121 output ranges at 25 m, auto `deltar` = 305.8 m),
replaying this branch exactly: half the output ranges take a backward step, and
the field written at the last range, labelled **3300 m**, has been propagated
**37 020 m — 11.2x its own label**.

Measured with a step counter compiled into `ram.f90` (`OMP_NUM_THREADS=1`):

| fixture | backward steps | total steps | median &#124;ΔTL&#124; vs the closed-form modal sum |
|---|---|---|---|
| auto `deltar`=305.8, 121 ranges @ 25 m | 60 | 181 | 3.548 dB |
| …after the fix | **0** | **121** | **2.127 dB** |
| `dr`=40 pinned, 121 ranges @ 25 m | 120 | 248 | 3.868 dB |
| …after the fix | **0** | **128** | **1.691 dB** |

The correct march is also the cheaper one: an overshoot costs a forward *and* a
backward step per output range.

**Fix:** test the remainder against `deltar`. A remainder shorter than a full
step then shrinks onto its target, and a longer one is marched at the restored
`deltar`, so `rnow` can never pass `rend` — at any `deltar`, on any output grid.
No cap on `deltar` and no knowledge of the receiver grid is needed for that,
which is what let uacpy drop its Python-side `dr` cap (`_mpirams_dr_output_cap`,
whose own floor-less `min` over the output gaps sized a 5 000 000-step march
from a legal 2 mm receiver pair).

```diff
-      if (abs(rend-rnow)<abs(dr)) then
+      if (abs(rend-rnow)<abs(deltar)) then
         dr=rend-rnow
         dre=abs(dr)
         ip=1
         call epade
         upd=1
       else if (abs(abs(dr)-abs(deltar))>tiny(deltar)) then
```

The restore branch stays: without it, `dr` never returns to `deltar` and the
upstream cost defect above comes back.

#### Seabed extended from the last bathymetry depth beyond the table

`profl` interpolates the seafloor depth at the current range from the raw
bathymetry table, and beyond its last breakpoint `interp1` returns the value
passed as its fourth argument. Upstream passed the *first* depth, so past the
table the sediment was laid out from the range-0 seafloor while the march
itself (`ram.f90:92-94`, `rb1(nb+1)=2*rb(nb)+dr`, `zb1(nb+1)=zb(nb)`) kept the
*last* one — Collins uses a single extended array for both (`doc/RAM.ORIG/ram1.5.f:105-106`).

```diff
-    work(:,1)=interp1(rb,zb,rwork,zb(1))
+    work(:,1)=interp1(rb,zb,rwork,zb(size(zb)))
```

`zb(size(zb))`, not `zb(nb)`: `profl` is an internal procedure that
host-associates `nb`, and `nb=size(rb)` is assigned at `ram.f90:87`, after the
first `profl` call at `:72`.

Measured (75 Hz, single frequency, iso 1500 m/s, `dz=1 dr=10 np=4`, seafloor
100 → 200 m over 1.5 km, outputs at 1/2/3 km) against the same deck padded
to 4 km: before, `psif` differed by 0 / 31 % / 31 % of its peak at the three
ranges; after, by exactly 0. The padded deck itself is byte-identical before
and after. uacpy never reached the defect — `ram._mpirams.prepare_bathymetry` pads
every table to the last receiver range, which is why that padding is
load-bearing — and `tests/test_mpirams_bathymetry_extension.py` now drives
the binary on the unpadded deck directly.

#### Double-precision `eta` literal

`eta=0.018323389971986` is a default-real (single) literal assigned to a
`real(kind=wp)` parameter, so the double build carried
`1.8323389813303947E-02` against the intended `1.8323389971985696E-02`
(8.7e-9 relative, on every dB/λ attenuation). Same class as `dfact` in
`mattri.f90` (its entry below); the two together move `psif` by at most
5.5e-9 of its peak on the deck above.

```diff
-real(kind=wp), parameter :: eta=0.018323389971986   !  eta=1/(40*pi*log10(exp(1)));
+real(kind=wp), parameter :: eta=0.018323389971986_wp   !  eta=1/(40*pi*log10(exp(1)));
```

### `src/peramx.f90` -- I/O rewrite (largest change)

#### Sequential unformatted output for `psif.dat`

The original output used direct-access I/O with a single fixed record size
sized to the LARGEST record (typically the `rout` array of `nr` reals). Every
depth record (only `1 + 2*nf` reals of useful data) was zero-padded out to
`max(8, nf, nr, 1+2*nf) * wp` bytes. For typical use (e.g. `nr=500`,
`nzo=2000-5000`) the file ballooned to **multi-GB of mostly zeros**, hitting
tmpfs limits and OOM-killing the binary.

Switched to ``access='sequential', form='unformatted'``. Each record is now
self-sized; depth records take `(1 + 2*nf) * wp ≈ 56 bytes` instead of
`max(...) * wp ≈ 4000 bytes`. The output file shrinks ~500× (e.g. 6 GB → 12 MB
for typical example_26 settings). ``recl.dat`` is no longer needed and is
not written. The Python reader uses ``scipy.io.FortranFile`` to parse
gfortran's standard sequential-unformatted record markers.

```diff
-block
-  integer :: rl1
-  inquire(iolength=rl1) fc        ! iolength of one real(wp)
-  length = max(8, nf, nr, 1+2*nf) * rl1
-end block
-
-open(nunit, form='formatted',file='recl.dat')
-write(nunit,*) length
-close(nunit)
-
-open(nunit, access='direct',recl=length,file='psif.dat')
-write(nunit,rec=1) Nsam,real(nf,wp),real(nzo,wp),real(nr,wp),c0,cmin,fs,Q
-write(nunit,rec=2) frq
-write(nunit,rec=3) rout
-do ir=1,nr
-  do ii=1,nzo
-    write(nunit,rec=3+(ir-1)*nzo+ii) zg1(ii), &
-        ((real(psif(ii,jj,ir))),(aimag(psif(ii,jj,ir))),jj=1,nf)
-  end do
-end do
+open(nunit, access='sequential', form='unformatted', file='psif.dat')
+write(nunit) Nsam,real(nf,wp),real(nzo,wp),real(nr,wp),c0,cmin,fs,Q
+write(nunit) frq
+write(nunit) rout
+do ir=1,nr
+  do ii=1,nzo
+    write(nunit) zg1(ii), &
+        ((real(psif(ii,jj,ir))),(aimag(psif(ii,jj,ir))),jj=1,nf)
+  end do
+end do
```

#### User-pinned PE reference speed `c0`

Reads a positive `c0_user` (m/s) from a new line in `in.pe` between `dzm` and
the SSP filename. The value is the PE expansion speed
(``exp(ik0*x)`` carrier factored out of the Helmholtz solution), and lets
the caller pick the Lytaev (2023) Eq. 15 optimum that centres the spectrum
``[ξ_min, ξ_max]`` around 0 and minimises the Padé approximation error.
The binary stops with an error if the value is non-positive — the caller
is required to supply a sensible reference speed.

```diff
+real(kind=wp) :: c0_user      ! PE reference speed; required positive
 ...
 read (nunit,*) dzm                    ! output depth decimation (integer)
+read (nunit,*) c0_user                ! PE reference speed (m/s); must be positive
 read (nunit,'(a)') name1              ! sound speed filename
 ...
-! mean sound speed
-n=size(cw)
-c0=sum(cw)/n
+if (c0_user <= 0.0_wp) then
+   print *, 'ERROR: c0_user must be positive in in.pe (got ', c0_user, ')'
+   stop 1
+end if
+c0=c0_user
 ic0=1.0_wp/c0
 cmin=minval(cw)
```

#### Free-format input parsing and longer filename buffers

The original fixed-format reads (`read(2,'(f4.0)')`) required values to fit in
exact column widths.  Free-format `read(nunit,*)` is standard practice for
program-controlled input files.  Filename buffers increased from 20 to 256
characters to accommodate full paths.

```diff
@@ -22,19 +22,19 @@
 
 real(kind=wp),dimension(:),allocatable :: zg1
 complex(kind=wp),dimension(:),allocatable :: psi1
-complex(kind=wp),dimension(:,:),allocatable :: psif
+complex(kind=wp),dimension(:,:,:),allocatable :: psif  ! (nzo, nf, nr)
 
 ! input parameters - c.f., file "in.pe"
 integer :: dzm, iflat, ihorz, ibot
 real(kind=wp) :: fc,Q,T,dum
 real(kind=wp),dimension(:),allocatable :: zsrc,rmax
-character(len=20) :: name1,name2     ! sound speed and bathymetry filenames
+character(len=256) :: name1,name2,name3,name4  ! ssp, bathymetry, ranges, sediment filenames
 real(kind=wp),dimension(:),allocatable :: eps
 real(kind=wp),dimension(:,:),allocatable :: cq
 
 integer :: nss
 
-integer :: nb,nzp,nrp,nrp0,n,nf1,nf
+integer :: nb,nzp,nrp,nrp0,nf1,nf,nr
 real(kind=wp) :: bw, fs, Nsam, df, tmp
 real(kind=wp),dimension(:),allocatable :: frq
 
@@ -44,10 +44,10 @@
 real(kind=wp) :: rate
 integer :: t1,t2,cr,cm
 
-integer :: ii,jj,iff,length
+integer :: ii,jj,iff,ir
 
 integer, parameter :: nunit=2
-complex(kind=wp), parameter :: j=cmplx(0.0_wp,1.0_wp)
+complex(kind=wp), parameter :: j=cmplx(0.0_wp,1.0_wp,wp)
 complex(kind=wp) :: scl
```

```diff
-allocate(zsrc(1),rmax(1))
+allocate(zsrc(1))
 
 open(nunit,file='in.pe',status='old')
-read (2,'(f4.0)')  fc                ! skip the first line - read a dummy
-read (2,'(f4.0,1x,f2.0)') fc,Q       ! center frequency and Q
-read (2,'(f4.1)') T              ! time window width
-read (2,'(f6.1)') zsrc(1)        ! source depth
-read (2,'(f12.3)') rmax(1)       ! receiver range
-read (2,'(f5.2)') deltaz         ! depth accuracy parameter
-read (2,'(f6.2)') deltar         ! range accuracy parameter
-read (2,'(i1,1x,i1)') np,nss     ! np -# pade coefficients
-                                 ! ns -# stability terms
-read (2,'(f7.1)') rs             ! stability range
-read (2,'(i2)') dzm              ! dzm - depth decimation
-read (2,'(a20)') name1           ! sound speed filename; "munk" will just use canonical
-name1=trim(name1) ! remove trailing blanks
-read (2,'(i1)') iflat            ! 0=no flat earth transform, 1=yes
-read (2,'(i1)') ihorz            ! 0=no horizontal linear interpolation, 1=yes
-read (2,'(i1)') ibot             ! 0=no bottom, 1=bottom and read a file
-read (2,'(a20)') name2           ! bathymetry filename; ignored if ibot=0
-name2=trim(name2) ! remove trailing blanks
+read (nunit,*) dum                    ! skip the first line (comment/title)
+read (nunit,*) fc, Q                  ! center frequency (Hz) and Q value
+read (nunit,*) T                      ! time window width (s)
+read (nunit,*) zsrc(1)                ! source depth (m)
+read (nunit,*) deltaz                 ! depth accuracy parameter (m)
+read (nunit,*) deltar                 ! range accuracy parameter (m)
+read (nunit,*) np, nss                ! np-# pade coefficients, ns-# stability terms
+read (nunit,*) rs                     ! stability range (m)
+read (nunit,*) dzm                    ! output depth decimation (integer)
+read (nunit,*) c0_user                ! PE reference speed (m/s); must be positive
+read (nunit,'(a)') name1              ! sound speed filename
+name1=trim(adjustl(name1))
+read (nunit,*) iflat                  ! 0=no flat earth transform, 1=yes
+read (nunit,*) ihorz                  ! 0=no horizontal linear interpolation, 1=yes
+read (nunit,*) ibot                   ! 0=no bottom, 1=bottom and read a file
+read (nunit,'(a)') name2              ! bathymetry filename
+name2=trim(adjustl(name2))
+read (nunit,'(a)') name3              ! output ranges filename
+name3=trim(adjustl(name3))
```

#### Configurable sediment properties (read from `in.pe` instead of hardcoded)

Note: the original `rmax` line (`read (2,'(f12.3)') rmax(1)`) is removed from
the input parsing block above -- it is replaced by the external ranges file
(see "Multiple output ranges" below).

`sedlayer`, `nzs`, `cs`, `rho`, `attn` and the range-dependent sediment flag
`isedrd` are now read from `in.pe`.  Supports an optional external sediment
profile file when `isedrd == 1`.  `nzs` is validated as it is read: values
below 4 stop the run with an error naming the minimum (the same loud-stop
pattern as `c0_user`), since `profl`'s layout needs at least [surface,
seafloor, one interior point, domain floor] and `nzs = 1` would write
`zwork(2)` past the end of a 1-element allocation.
`uacpy.io.mpirams_writer.write_mpirams_inpe` enforces the same bound before a deck
is written.

```diff
+! Read bottom properties (sedlayer, nzs, cs, rho, attn)
+read (nunit,*) sedlayer
+read (nunit,*) nzs
+! profl lays the sediment control points out as [surface, seafloor,
+! nzs-3 interior, domain floor] and stores zwork(2) unconditionally
+! (ram.f90:334-342), so nzs below 4 cannot express the layout and
+! nzs=1 would write past the end of a 1-element array.
+if (nzs < 4) then
+   print *, 'ERROR: nzs must be at least 4 in in.pe (got ', nzs, ')'
+   stop 1
+end if
+read (nunit,*) isedrd
+
+if (isedrd==1) then
+   ! Range-dependent sediment: read filename and load profiles
+   read (nunit,'(a)') name4
+   name4=trim(adjustl(name4))
+
+   ! Temporary defaults (overridden by file)
+   nrp_sed=1
+   allocate(cs(nzs,1),rho(nzs,1),attn(nzs,1))
+   cs(:,1)  = 0.0_wp
+   rho(:,1) = 1.2_wp
+   attn(:,1)= 0.5_wp
+
+   close(nunit)
+
+   ! Read sediment profile file (same format as SSP: "-1 range_km" headers)
+   print *,'Reading sediment file: ', trim(name4)
+   open(nunit,file=name4,status='old')
+
+   ! First pass: count profiles
+   deallocate(cs,rho,attn)
+   nrp_sed=0
+   do
+      read(nunit,*,end=4) dum
+      if (dum<0) nrp_sed=nrp_sed+1
+   end do
+4  print *,'Found ',nrp_sed,' sediment profiles.'
+   rewind(nunit)
+
+   allocate(rp_sed(nrp_sed), cs(nzs,nrp_sed), rho(nzs,nrp_sed), attn(nzs,nrp_sed))
+
+   ! Second pass: read profiles (nzs values per line)
+   do ii=1,nrp_sed
+      read(nunit,*) dum, rp_sed(ii)
+      rp_sed(ii) = rp_sed(ii)*1000.0_wp   ! convert km to m
+      read(nunit,*) (cs(jj,ii), jj=1,nzs)
+      read(nunit,*) (rho(jj,ii), jj=1,nzs)
+      read(nunit,*) (attn(jj,ii), jj=1,nzs)
+   end do
+   close(nunit)
+
+else
+   ! Range-independent sediment: read nzs-element arrays from in.pe
+   nrp_sed=1
+   allocate(cs(nzs,1),rho(nzs,1),attn(nzs,1))
+   read (nunit,*) (cs(jj,1), jj=1,nzs)
+   read (nunit,*) (rho(jj,1), jj=1,nzs)
+   read (nunit,*) (attn(jj,1), jj=1,nzs)
+   close(nunit)
+end if
```

Replaces the original hardcoded bottom properties block:

```diff
-! Sediment layer thickness - meters
-sedlayer=300.0_wp
-
-! Sediment sound speed - this will be speed relative to the water sound speed.
-! Four values are given:  at the surface, at the bottom, sedlayer-m below the bottom,
-! and at the center of the earth...
-allocate(cs(4))
-cs(1)=0.0_wp   
-cs(2)=0.0_wp
-cs(3)=200.0_wp 
-cs(4)=200.0_wp
-
-allocate(rho(4))
-rho(1)=1.2_wp 
-rho(2)=1.2_wp
-rho(3)=1.2_wp 
-rho(4)=1.2_wp
-
-allocate(attn(4))
-attn(1)=0.5_wp  
-attn(2)=0.5_wp
-attn(3)=5.0_wp  
-attn(4)=5.0_wp
+! Bottom properties (sedlayer, nzs, cs, rho, attn) were read from in.pe above.
+! cs is sediment speed relative to the water sound speed (nzs values:
+!   at surface, at seafloor, evenly spaced through sediment, at domain bottom).
+! rho is sediment density (g/cm^3), nzs values.
+! attn is sediment attenuation (dB/wavelength), nzs values.
```

#### Multiple output ranges from external file

The original computed the field at a single range.  The modified version reads
an arbitrary list of output ranges from an external file and stores the field
at each one.  `psif` is now 3-D `(nzo, nf, nr)`.

```diff
+! Read output ranges from file
+print *,'Reading output ranges file: ', trim(name3)
+open(nunit,file=name3,status='old')
+nr=0
+do
+   read(nunit,*,end=6) dum
+   nr=nr+1
+end do
+6 print *,'Found ',nr,' output ranges.'
+rewind(nunit)
+allocate(rmax(nr))
+do ii=1,nr
+   read(nunit,*) rmax(ii)
+end do
+close(nunit)
```

#### Updated diagnostic print statements

Format widths adjusted for new parameter ranges, multi-range output info added,
sediment properties echoed.  Debug print for `c0`/`cmin` added.

```diff
@@ -67 (continued: print block)
 print '(a)','INPUT PARAMETERS:'
 print '(a,f10.2)','Center frequency (Hz): ', fc
-print '(a,f2.0)','Q: ', Q
+print '(a,f4.1)','Q: ', Q
 print '(a,f5.2)','Bandwidth (f0/Q - Hz): ', fc/Q
-print '(a,f4.1)','Time window width (s): ', T
-print '(a,f6.1)','Source depth (m): ', zsrc(1)
-print '(a,f12.3)','Range (m): ', rmax(1)
+print '(a,f6.1)','Time window width (s): ', T
+print '(a,f8.1)','Source depth (m): ', zsrc(1)
+print '(a,i6)','Number of output ranges: ', nr
+print '(a,f12.1)','First range (m): ', rmax(1)
+print '(a,f12.1)','Last range (m): ', rmax(nr)
 ...
-print '(a,i2)','Output depth decimation: ', dzm
-print '(a,a)','Sound speed filename: ', name1
+print '(a,i4)','Output depth decimation: ', dzm
+print '(a,a)','Sound speed filename: ', trim(name1)
 ...
-print '(a,a)','Ocean bottom filename: ', name2
+print '(a,a)','Ocean bottom filename: ', trim(name2)
+print '(a,a)','Ranges filename: ', trim(name3)
+print '(a,f8.1)','Sediment layer (m): ', sedlayer
+print '(a,i4)','Sediment depth points (nzs): ', nzs
+if (isedrd==1) then
+   print '(a,i4,a)','Sediment: range-dependent (',nrp_sed,' profiles)'
+else
+   print '(a,*(f8.2))','Sediment speed (cs): ', cs(:,1)
+   print '(a,*(f8.3))','Sediment density (rho): ', rho(:,1)
+   print '(a,*(f8.3))','Sediment attenuation: ', attn(:,1)
+end if
```

```diff
@@ (peramx.f90:293-296)
 c0=c0_user
 ic0=1.0_wp/c0
 cmin=minval(cw)     ! minimum sound speed for calculating tdelay
+print '(a,f10.2,a,f10.2)', 'c0=',c0,' cmin=',cmin
```

#### Horizontal interpolation range fix

The original used `rmax(1)` (single range) for the SSP horizontal
interpolation grid.  Now uses `maxval(rmax)` to span all output ranges.

```diff
@@ -159,8 +240,8 @@
    
    if (ihorz==1) then
    ! Horizontal
-     nrp=nint(rmax(1)/10000.0_wp)
-     call linspace(rp, rp0(1),rmax(1),nrp)
+     nrp=nint(maxval(rmax)/10000.0_wp)
+     call linspace(rp, rp0(1),maxval(rmax),nrp)
      allocate(cw(nzp,nrp))
      do jj=1,nzp
         cw(jj,:)=interp1(rp0,cq(jj,:),rp,cq(jj,1))
```

#### OpenMP race condition fix and multi-range parallel loop

`zg` (the depth grid) is pre-allocated before the `!$OMP PARALLEL` region.
Without this, multiple threads entering `ram()` could simultaneously find `zg`
unallocated and race on allocation.  The inner loop now iterates over output
ranges.

```diff
-allocate(psif(nzo,nf))
+allocate(psif(nzo,nf,nr))
+
+! Pre-allocate zg before the parallel region to avoid an OpenMP race
+! condition: without this, multiple threads entering ram() could
+! simultaneously see zg as unallocated and both try to allocate it.
+call linspace(zg, 0.0_wp, zmax, icount)
 
  call system_clock(count_rate=cr)
  call system_clock(count_max=cm)
  rate=real(cr)
 
-print *,nf,' total frequencies'
+print *,nf,' total frequencies, ',nr,' output ranges'
```

```diff
-!$OMP PARALLEL PRIVATE (psi1,omega,scl,t1,t2,cr,rate) 
+!$OMP PARALLEL PRIVATE (psi1,omega,scl,t1,t2,cr,rate,ir)
 allocate(psi1(nzo))
 !$OMP DO SCHEDULE(STATIC,1)
   do iff=1,nf
@@ -345,16 +397,13 @@
 
     call ram(zsrc,rmax)
 
-! The miracle of fortran95!
-    psi1=psi(1:icount:dzm,1)
-
-    omega=2.0_wp*pi*frqq 
-    ! 3-D
-    scl=exp(j*(omega/c0*rout(1) + pi/4.0_wp))/4.0_wp/pi
-    ! 2-D
-    ! k0=omega/c0
-    !scl=j*exp(j*omega/c0*rout)/sqrt(8.0_wp*pi*k0)
-    psif(:,iff)=scl*psi1
+    omega=2.0_wp*pi*frqq
+    do ir=1,nr
+      psi1=psi(1:icount:dzm,ir)
+      ! 3-D scaling
+      scl=exp(j*(omega/c0*rout(ir) + pi/4.0_wp))/4.0_wp/pi
+      psif(:,iff,ir)=scl*psi1
+    end do
```

#### Flat-earth inverse-transform guard

The original applied the inverse flat-earth depth correction unconditionally at
output time, even when `iflat=0` (no forward transform was applied).  The
modified version wraps it in `if (iflat==1)`.

```diff
-! Remove the flat-earth transform (or most of it, anyways)
-allocate(eps(nzo))
-eps=zg1*invRe
-zg1=zg1/(1.0_wp+(1.0_wp/2.0_wp)*eps+(1.0_wp/3.0_wp)*eps*eps)
-deallocate(eps)
+!  Remove the flat-earth transform (or most of it, anyways)
+  if (iflat==1) then
+    allocate(eps(nzo))
+    eps=zg1*invRe
+    zg1=zg1/(1.0_wp+(1.0_wp/2.0_wp)*eps+(1.0_wp/3.0_wp)*eps*eps)
+    deallocate(eps)
+  end if
```

#### Sub-bin bandwidth marches one frequency (2026-09-03)

`nf1 = int((bw-df)/df) + 1` sizes the marched band; Fortran's `int()`
truncates toward zero, so a bandwidth narrower than one bin (`bw < df`, the
`Q=1e6, T=1` COHERENT_TL deck) gave `nf1=1`, `nf=3` and marched `fc-df`, `fc`,
`fc+df` — 2.4× the wall time of a single march (0.0658 s against 0.0275 s
single-threaded on a 100 m Pekeris deck), of which uacpy kept the centre bin.
Now `nf1=0` when `bw < df`: one marched frequency, `nf=1` in the `psif.dat`
header. `models/ram/_band.py`'s `broadband_frequencies` applies the same rule so the
Collins loop marches the same vector. `peramx_mpi.f90` is unpatched (see
below) and still marches three.

```diff
 tmp=(bw-df)/df
 nf1=int(tmp) + 1  ! (37.5-0.5)/0.5 + 1 = 75 frequencies, one half
+! UACPY: a bandwidth narrower than one bin marches ONE frequency, not three.
+! int() truncates toward zero, so for bw < df the negative tmp gives
+! int(tmp)=0 and nf1=1 -> nf=3: with Q=1e6, T=1 at fc=800 Hz (bw=8e-4 Hz,
+! df=1 Hz) the loop at :417 marched fc-1, fc and fc+1 Hz and psif.dat
+! recorded nf=3. uacpy keeps only the centre bin, so no reported number was
+! wrong — it cost 2.4x the wall time of the default fluid backend (measured
+! 0.0658 s against 0.0275 s single-threaded on a 100 m Pekeris deck). There is
+! no side bin to place when the band does not reach the first one.
+if (bw < df) nf1 = 0
 nf=2*nf1+1          ! including 0, 151 frequencies altogether.
```

### `src/peramx_mpi.f90` and `Makefile.mpi` -- unbuilt, kept verbatim-upstream

`install.sh` builds only the single-processor target (`make` →
`s_mpiram`); nothing builds or ships the MPI variant. `peramx_mpi.f90` is
kept byte-for-byte at its upstream state, and it no longer compiles
against the patched modules: `envdata.f90` declares `cs`/`rho`/`attn`
rank-2 (`(nzs, nrp_sed)`), while `peramx_mpi.f90` still carries
upstream's hardcoded rank-1 4-point bottom block (`allocate(cs(4))` at
`:372`, `rho(4)` at `:382`, `attn(4)` at `:391`), so
`make -f Makefile.mpi` stops with rank-mismatch compile errors. It also
still reads the upstream fixed-format `in.pe` (single receiver range,
node-weighting lines) that the I/O rewrite above replaced. It is
retained as an upstream reference only; making it buildable would mean
porting the whole I/O rewrite onto a code path uacpy never invokes.

### Water-column attenuation table — `src/envdata.f90`

mpiramS marches every bin of the `(fc, Q, T)` sweep from one deck, so its
water attenuation is a **depth × frequency table** rather than a profile:
`in.pe` may end with one more line naming the file (a deck that ends with the
sediment block reads as before — the extra read hits end-of-file), laid out as
`nzaw nfaw`, a row of the bin frequencies, then `z attw(z, f1) … attw(z, fnf)`
per depth in dB/wavelength (`uacpy.io.mpirams_writer.write_water_attenuation_file`).
`read_wattn` replaces the two `close(nunit)` calls that ended the sediment
section (in place), reads the optional line, and loads the table into
`envdata`; `wksqw` (end of `ram.f90`), called from the blank line after
`profl`'s two update blocks, picks the column whose frequency matches the
marched bin (stopping if none is within 1e-7), interpolates it linearly onto
the depth grid, and recomputes `ksqw` as `((ω/cw)(1 + iηβ))² − k0²` — the
seabed's form at `ram.f90:361`. `ksqw` moves from the real to the complex
declaration in `profiles.f90`; `matrc.f90:47` copies it into the complex `ksq`
either way. With no table the original real statement runs and the field
moves by at most 1.1e-16 (2e-14 of the field maximum on the sample deck) —
the compiler's code path through the now-complex array, not the physics; a
table of zeros lands within the same 1e-16. A 0.5 dB/wavelength table costs
25.2 dB over the sample's first kilometre against 25.0 predicted.

The bin frequencies the wrapper writes come from the same formula the driver
uses (`peramx.f90:353-379`, reproduced by `ram._band.broadband_frequencies`), so a
mismatch is a wrapper bug and the binary says so rather than picking a
neighbour.

```diff
@@ -23,6 +23,14 @@
 real(kind=wp),dimension(:),   allocatable :: rp_sed        ! sediment range points (m)
 real(kind=wp),dimension(:,:), allocatable :: cs,rho,attn   ! bottom properties (nzs, nrp_sed)
 
+! UACPY: optional water-column attenuation table, attw(nzaw,nfaw) in
+! dB/wavelength at depths zaw(nzaw) and bin frequencies faw(nfaw);
+! iattw=0 (no table read) leaves the water column lossless as stock.
+integer :: iattw = 0
+integer :: nzaw, nfaw
+real(kind=wp),dimension(:),  allocatable :: zaw, faw
+real(kind=wp),dimension(:,:),allocatable :: attw
+
 end module envdata
 
 
```

### Water-column attenuation table — `src/profiles.f90`

`ksqw` moves to the complex declaration (see `src/envdata.f90` above).

```diff
@@ -2,8 +2,8 @@
 
    use kinds
 
-   real(kind=wp),dimension(:),allocatable :: cwg, rhob, alpw, alpb, ksqw
-   complex(kind=wp),dimension(:),allocatable :: ksqb, pdu, pdl
+   real(kind=wp),dimension(:),allocatable :: cwg, rhob, alpw, alpb
+   complex(kind=wp),dimension(:),allocatable :: ksqb, pdu, pdl, ksqw
 
 !$OMP THREADPRIVATE (pdu,pdl,cwg,rhob,alpw,alpb,ksqw,ksqb)
 
```

### Water-column attenuation table — `src/peramx.f90`

`read_wattn` replaces the two `close(nunit)` that ended the sediment section
and is appended after `end program` (see `src/envdata.f90` above).

```diff
@@ -116,7 +116,7 @@
    rho(:,1) = 1.2_wp
    attn(:,1)= 0.5_wp
 
-   close(nunit)
+   call read_wattn(nunit)
 
    ! Read sediment profile file (same format as SSP: "-1 range_km" headers)
    print *,'Reading sediment file: ', trim(name4)
@@ -151,7 +151,7 @@
    read (nunit,*) (cs(jj,1), jj=1,nzs)
    read (nunit,*) (rho(jj,1), jj=1,nzs)
    read (nunit,*) (attn(jj,1), jj=1,nzs)
-   close(nunit)
+   call read_wattn(nunit)
 end if
 
 ! Read output ranges from file
@@ -541,3 +541,49 @@
 
 end program peramx
 
+
+!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
+! UACPY: the optional water-column attenuation table. in.pe may carry one
+! more line after the sediment block naming a file; a deck that ends with
+! the sediment block reads as before (the read hits end-of-file and the
+! water column stays lossless). File layout, list-directed:
+!   nzaw nfaw
+!   faw(1) ... faw(nfaw)                  bin frequencies (Hz)
+!   zaw(i) attw(i,1) ... attw(i,nfaw)     one row per depth, dB/wavelength
+! The frequencies are checked against the marched bin in wksqw (ram.f90).
+
+subroutine read_wattn(nunit)
+
+use kinds
+use envdata
+
+implicit none
+
+integer, intent(in) :: nunit
+integer :: ios, ii, jj
+character(len=256) :: name5
+
+iattw=0
+read(nunit,'(a)',iostat=ios) name5
+close(nunit)
+if (ios/=0) return
+name5=trim(adjustl(name5))
+if (len_trim(name5)==0) return
+
+open(nunit,file=name5,status='old')
+read(nunit,*) nzaw, nfaw
+if (nzaw<1 .or. nfaw<1) then
+   print *,'ERROR: water attenuation table needs nzaw>=1 and nfaw>=1; got ', nzaw, nfaw
+   stop 1
+end if
+allocate(zaw(nzaw), faw(nfaw), attw(nzaw,nfaw))
+read(nunit,*) (faw(jj), jj=1,nfaw)
+do ii=1,nzaw
+   read(nunit,*) zaw(ii), (attw(ii,jj), jj=1,nfaw)
+end do
+close(nunit)
+iattw=1
+print '(a,a,a,i5,a,i5,a)','Water attenuation table: ', trim(name5), &
+      ' (', nzaw, ' depths x ', nfaw, ' frequencies)'
+
+end subroutine read_wattn
```

### Water-column attenuation table — `src/ram.f90`

`wksqw`, called from the blank line after `profl`'s update blocks (see
`src/envdata.f90` above).

```diff
@@ -362,7 +362,7 @@
     forall(ii=1:n) alpb(ii)=sqrt(rhob(ii)*csg(ii)*ic0)
     deallocate(csg,attng)
   end if
-
+  if (iattw==1 .and. (iflag==2.or.iflag==3)) call wksqw(omega)
   !csg=cwg.*sqrt(1+(eta*attng).^2)./(1+ci*eta*attng);
   !ksqb=((omega./csg)).^2-(omega/c0)^2;
   !alpb=sqrt(rhob.*abs(csg)/c0);
@@ -475,3 +475,56 @@
 end function gorp2
 
 end subroutine ram
+
+!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
+! UACPY: water wavenumber with the volume attenuation of the marched bin,
+! ksqw = ((omega/cw)(1 + i*eta*attw))^2 - k0^2 -- the sediment's form
+! (profl above) applied to the water column. attw is the table column
+! whose frequency matches omega, interpolated linearly onto the depth grid
+! and held constant beyond the table's ends.
+
+subroutine wksqw(omega)
+
+use kinds
+use envdata
+use param
+use profiles
+
+implicit none
+
+real(kind=wp), intent(in) :: omega
+real(kind=wp), parameter :: eta=0.018323389971986_wp
+complex(kind=wp), parameter :: ci=cmplx(0.0_wp, 1.0_wp, wp)
+integer :: ib0(1), ib, ii, jj, n
+real(kind=wp) :: f, w
+real(kind=wp), dimension(:), allocatable :: attwg
+
+f=omega/(2.0_wp*pi)
+ib0=minloc(abs(faw-f)); ib=ib0(1)
+if (abs(faw(ib)-f) > 1.0e-7_wp*f) then
+   print *,'ERROR: water attenuation table has no column at ', f, &
+           ' Hz; nearest is ', faw(ib), ' Hz'
+   stop 1
+end if
+
+n=size(zg)
+allocate(attwg(n))
+do ii=1,n
+   if (zg(ii)<=zaw(1)) then
+      attwg(ii)=attw(1,ib)
+   else if (zg(ii)>=zaw(nzaw)) then
+      attwg(ii)=attw(nzaw,ib)
+   else
+      jj=1
+      do while (zaw(jj+1)<zg(ii))
+         jj=jj+1
+      end do
+      w=(zg(ii)-zaw(jj))/(zaw(jj+1)-zaw(jj))
+      attwg(ii)=attw(jj,ib)+w*(attw(jj+1,ib)-attw(jj,ib))
+   end if
+end do
+forall(ii=1:n) ksqw(ii)=((omega/cwg(ii))*(1.0_wp+ci*eta*attwg(ii)))**2 &
+                        -(omega*ic0)**2
+deallocate(attwg)
+
+end subroutine wksqw
```

### `mfiles/` -- not redistributed

Upstream's `mfiles/` folder (nine MATLAB helper scripts and one figure) is
left out of this copy. Its `sinc.m` carries a MathWorks copyright notice,
which the CC BY 4.0 licence of the Zenodo record cannot cover, and uacpy
builds, reads and cites nothing in the folder. The upstream archive holds it.

### `in.pe` / `ranges.dat` -- sample deck in the current input format

The vendored sample deck is written in the format the rewritten
`peramx.f90` reader consumes: free-format values, the `c0_user` line,
an output-ranges file (`ranges.dat`), and the sediment block. (Upstream's
sample targeted the MPI driver's fixed-format reads and dies on the
current reader's first `read (nunit,*)`.) The deck drives upstream's own
`test.ssp` / `test.bth` (kept verbatim) with the 4-point bottom model
upstream hardcoded — `cs = 0/0/200/200`, `rho = 1.2`, `attn =
0.5/0.5/5/5`, `sedlayer = 300` m — three output ranges, and a
3-frequency band (`fc = 75` Hz, `Q = 75`, `T = 1` s), sized to run in
under a second. Verified: the installed `s_mpiram` runs it to completion
and its `psif.dat` is bit-identical to the same deck written by
`uacpy.io.mpirams_writer.write_mpirams_inpe`. Filename lines carry no trailing
comment — `read (nunit,'(a)')` takes the whole record as the filename.
