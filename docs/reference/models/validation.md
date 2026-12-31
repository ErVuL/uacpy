# Validation — measured agreement with benchmarks

uacpy's engines are measured against references that do not come from the
engine itself: closed-form solutions, a two-way coupled-mode solution written
in the test suite, and tables for the standard cases of the literature — the
range-dependent ones computed by COUPLE07, a code uacpy does not wrap, and
Bucker's range-independent waveguide by Scooter through uacpy, checked against
OAST. One case, the four-layer wedge, has no such reference and is a
cross-check of three engines. This page lists every one of
those benchmarks: the case, its reference, what each engine measured against
it, the bound the test holds it to, and where an engine does not reach the
reference.

Each number on this page is the one its test states. The test is named next to
the number (`test_benchmarks_<name>.py::test_…`), and
`uacpy/tests/test_validation_page.py` fails when the named test, reference
table or section does not state a quoted number, or when a benchmark test
has no entry here. *Measured* is the agreement the test recorded when its
bound was set; *bound* is what the test asserts. `|dTL|` is the absolute TL
difference from the reference over the test's cells, summarised by its
median, 90th percentile (p90) or maximum. A **null control** is the same
engine run with the feature under test removed (the slope, the step, the
lossy bottom); it must land outside the bound, or the bound would only show
that the engine produces a plausible waveguide field.

The models' own pages say when to reach for each one
([model index](index.md)); this page says how close each gets. The plot
under a benchmark's table draws its engines over the reference, from these
tests' own cases (`docs/figure_scripts/validation.py`).

---

## 1. Closed forms

Module `uacpy/tests/test_benchmarks_analytic.py` and its siblings compare the
engines with analytic solutions evaluated in the test file.

### 1.1 Pekeris waveguide

The isovelocity waveguide over a fluid half-space, summed over its trapped
modes: Porter, *The KRAKEN Normal Mode Program* (SACLANT Undersea Research Centre, 2001),
eq. 2.19 (`test_benchmarks_analytic.py::test_kraken_tl_matches_pekeris_modal_sum`).
A 100 m guide at 50 Hz, absolute TL in dB re 1 m.

| Engine | Measured | Bound | Test |
|---|---|---|---|
| `Modes.modal_pressure_field` | absolute level, prefactor and density convention | median < 0.1 dB, max < 0.4 dB | `test_benchmarks_analytic.py::test_modal_pressure_field_matches_pekeris_modal_sum` |
| Kraken eigenvalues | `k_m` against the characteristic equation | `atol=1e-5` | `test_benchmarks_analytic.py::test_kraken_modes_match_pekeris_analytic` |
| Kraken TL | 0.015 dB median, 0.051 dB max | median < 0.1, max < 0.4 dB | `test_benchmarks_analytic.py::test_kraken_tl_matches_pekeris_modal_sum` |
| Scooter TL | 0.017 dB median, 0.043 dB p90 | median < 0.2, p90 < 0.6 dB | `test_benchmarks_analytic.py::test_scooter_tl_matches_pekeris_modal_sum` |
| OAST TL (strong-field cells) | 0.02 dB median | median < 0.3, p90 < 1.0 dB | `test_benchmarks_analytic.py::test_oast_tl_matches_pekeris_modal_sum` |
| OASP, broadband bin at 49.922 Hz | 0.0068 dB median, 0.023 dB p90 | median < 0.1, p90 < 0.3 dB | `test_benchmarks_oases.py::test_oasp_broadband_bin_matches_pekeris_modal_sum_at_the_bin_frequency` |
| MultimodalPE TL | 0.0119 dB median, 0.0581 dB p90 | median < 0.1, max < 0.6 dB | `test_benchmarks_analytic.py::test_multimodal_pe_tl_matches_pekeris_modal_sum` |
| STAR TL | 0.0007 dB median, 0.0095 dB p90 | median < 0.01, max < 0.06 dB | `test_benchmarks_analytic.py::test_star_tl_matches_pekeris_modal_sum` |
| RAM TL | 0.52 dB median | median < 1.5 dB | `test_benchmarks_analytic.py::test_ram_tl_matches_pekeris_modal_sum` |
| Kraken complex pressure against `Modes.modal_pressure_field` | one sign and phase: `field.exe`'s prefactor is the negative of the modal sum's, and the reader removes it | misfit < 1e-3 of the grid's peak | `test_benchmarks_analytic.py::test_a_kraken_pressure_field_equals_the_modal_sum_in_phase` |
| RAM TL every 25 m over 1–10 km | 0.48 dB median, 1.88 dB p90; window medians 0.24 / 0.59 / 0.80 dB over 1–4 / 4–7 / 7–10 km — the error grows with range ([RAM](ram.md#pitfalls)) | median < 1.0, p90 < 2.5 dB | `test_benchmarks_analytic.py::test_ram_tl_on_a_dense_range_axis_matches_pekeris_modal_sum` |

![Kraken, Scooter, OAST, RAM, MultimodalPE and STAR over the Pekeris modal sum](../../models/figures/validation_pekeris.png)

RAM's level and field shape are pinned per backend in
`test_benchmarks_ram_level.py`, against the same modal sum:

| Check | Measured | Bound | Test |
|---|---|---|---|
| Shape (50 Hz, 100 m): `RAM − modal sum` about its own median | mpiramS 0.45 / 1.12 dB, ramgeo 0.47 / 1.15, ramsurf 0.47 / 1.15, rams 0.04 / 0.14 (median / p90) | median < 1.0, p90 < 2.0 dB | `test_benchmarks_ram_level.py::test_ram_field_shape_follows_the_modal_sum_up_to_a_common_offset` |
| Absolute level at 100 Hz in 100 m | mpiramS 0.26 / 0.76 dB, ramgeo 0.24 / 0.87, ramsurf 0.24 / 0.87 | median < 0.8, p90 < 1.5 dB | `test_benchmarks_ram_level.py::test_ram_absolute_level_matches_the_modal_sum_on_a_well_resolved_case` |
| rams over a 50 m/s shear seabed | 0.04 dB median, 0.14 dB p90, 0.53 dB max | median < 0.3, p90 < 0.6 dB | `test_benchmarks_ram_level.py::test_rams_absolute_level_matches_the_modal_sum_on_a_near_fluid_seabed` |

### 1.2 Ideal (Dirichlet) waveguide

Pressure-release surface and bottom: the modes are elementary sines and the
modal sum is closed-form.

| Engine | Measured | Bound | Test |
|---|---|---|---|
| Kraken over a `'vacuum'` bottom | 0.014 dB median, 0.091 dB max | median < 0.1, max < 0.4 dB | `test_benchmarks_analytic.py::test_kraken_vacuum_waveguide_matches_dirichlet_modal_sum` |
| RAM (`dr=5, dz=0.25, n_pade=6`) over a near-massless bottom | 0.0085 dB median, 0.028 dB p90 | median < 0.15, p90 < 0.5 dB | `test_benchmarks_analytic.py::test_ram_pressure_release_waveguide_matches_dirichlet_modal_sum` |
| The reference at an exact mode cutoff | 1.4e-6 dB from a guide a hair shallower | < 1e-4 dB | `test_benchmarks_analytic.py::test_a_waveguide_exactly_at_a_cutoff_does_not_generate_the_cutoff_mode` |
| The exact (Hankel) modal sum against the far-field form | meet far from the source, also for complex (lossy) mode shapes, and part near it; an unknown form is refused | relative 1e-3 far, 1e-2 near | `test_benchmarks_analytic.py::TestTheExactModalSumIsTheAsymptoticOnesLimit::test_the_forms_meet_far_from_the_source`, `test_benchmarks_analytic.py::TestTheExactModalSumIsTheAsymptoticOnesLimit::test_the_forms_meet_for_complex_mode_shapes`, `test_benchmarks_analytic.py::TestTheExactModalSumIsTheAsymptoticOnesLimit::test_the_forms_part_near_the_source`, `test_benchmarks_analytic.py::TestTheExactModalSumIsTheAsymptoticOnesLimit::test_an_unknown_form_is_refused` |

![Kraken and RAM over the pressure-release modal sum](../../models/figures/validation_ideal_waveguide.png)

### 1.3 Rigid-bottom waveguide (SPARC)

SPARC runs only vacuum or rigid bottoms, so its reference is the isovelocity
guide with a pressure-release surface and a rigid bottom, whose modes are
also elementary (`test_benchmarks_sparc.py`).

| Check | Measured | Bound | Test |
|---|---|---|---|
| Snapshot field, Fourier-transformed and divided by the source spectrum, against the modal sum (30 cells) | common gain +0.02 dB; 0.16 dB median, 0.33 dB p90, 0.70 dB max | gain within 0.5 dB; median < 0.5, p90 < 0.8 dB | `test_benchmarks_sparc.py::test_sparc_deconvolved_spectrum_matches_the_rigid_guide_modal_sum` |
| `p(t)` against the image sum of a unit point source, output modes R, D, S | gain 0.9948 (-0.05 dB), correlation 0.9981 | gain within 0.3 dB, correlation > 0.99 | `test_benchmarks_sparc.py::test_sparc_p_of_t_is_the_unit_source_image_sum` |

![SPARC's deconvolved spectrum over the rigid-bottom modal sum](../../models/figures/validation_rigid_waveguide.png)

### 1.4 Ideal wedge (ASA benchmark Problem I)

Buckingham & Tolstoy, JASA 87, 1511-1513 (1990): a 2.86° up-slope wedge with
pressure-release surface and bottom, 25 Hz. Their series is the field of a
line source parallel to the apex, so the published test runs Bellhop with a
line source (its plane geometry) and scores it against the series itself,
with no 2-D to 3-D conversion. A rigid-bottom series is written in the test
as well. A one-way PE cannot be scored here: at a receiver
between the source and the apex the exact field is a standing wave, and RAM
reproduces only its outgoing half (5.03 dB from the exact solution, 0.94 dB
from the one-way series; `test_benchmarks_analytic.py::test_bellhop_ideal_wedge_matches_analytic`).

| Engine | Measured | Bound | Test |
|---|---|---|---|
| Bellhop, 6 receivers | shape to about 0.4 dB | median < 1.5, max < 2.5 dB, std < 0.7 dB | `test_benchmarks_analytic.py::test_bellhop_ideal_wedge_matches_analytic` |
| Bellhop line source, 4000 beams, pressure-release bottom | 0.47 / 1.683 dB at 30 m, 0.384 / 1.62 dB at 150 m (median / p90) | (0.9, 2.5) and (0.8, 2.4) | `test_benchmarks_published.py::test_bellhop_follows_the_ideal_wedge_at_both_published_receivers` |
| Bellhop line source, 4000 beams, rigid bottom | 0.504 / 1.648 dB at 30 m, 1.119 / 3.143 dB at 150 m | (0.9, 2.5) and (1.6, 4.0) | `test_benchmarks_published.py::test_bellhop_follows_the_ideal_wedge_at_both_published_receivers` |

![Bellhop line source over the ideal-wedge series](../../models/figures/validation_ideal_wedge.png)

Over a rigid bottom Bellhop sits 0.504 dB from the rigid series and 4.0 dB
from the pressure-release one, and the two series are 3.85 dB apart, so the
rigid series is checked by an independent method. Null control: the flat
200 m guide, 4.43-6.95 dB median from the wedge
(`test_benchmarks_published.py::test_bellhop_follows_the_ideal_wedge_at_both_published_receivers`).

### 1.5 Lloyd mirror, phase and source conventions

A deep, impedance-matched bottom leaves the direct path and its
pressure-release surface image.

| Check | Measured | Bound | Test |
|---|---|---|---|
| Bellhop coherent TL, hat beams | two-path sum | max < 0.05 dB (Gaussian beams max < 3.0 dB) | `test_benchmarks_analytic.py::test_bellhop_lloyd_mirror` |
| Bellhop SEMICOHERENT_TL is the Lloyd-shaded incoherent sum | coherent floor 0.05 dB | max < 0.5 dB | `test_benchmarks_analytic.py::test_semicoherent_is_the_lloyd_shaded_incoherent_sum` |
| Complex pressure phase, Bellhop and Scooter | sign convention of the `.shd` field | mean phase within 20°, mean magnitude ratio within 0.1 of 1 | `test_benchmarks_analytic.py::test_complex_field_phase_matches_lloyd_mirror` |
| Line source carries the 2-D π/4 | point and line sources land on the same residual | 10° | `test_benchmarks_analytic.py::test_bellhop_line_source_carries_the_2d_quarter_wave_phase` |
| Line source level at 1 m | mean level against `√(8πk)·(i/4)[H0(kR1) − H0(kR2)]` | within 1.0 dB | `test_benchmarks_analytic.py::test_bellhop_line_source_level_is_unit_amplitude_at_one_metre` |
| `source_type='scaled'` removes `10·log10(r)` exactly | through the model | `atol=0.01` dB | `test_benchmarks_analytic.py::test_scaled_cylindrical_removes_exactly_the_spreading_term` |

Receivers 500 m from a 100 Hz source 100 m deep, placed by the angle of the
direct path (after He & Guo, *Proc. R. Soc. A* 482, 20251036, 2026, Fig. 16),
show how steep a path each engine carries. Nothing changes with range here, so
MultimodalPE takes no range step, as in every flat case of this page; its
second row forces the march with a sound speed that grows by 1 mm/s:

| Engine | Measured | Bound | Test |
|---|---|---|---|
| MultimodalPE, 10° above the source to 70° below | 0.0005 dB median, 0.0025 dB p90 | median < 0.01, p90 < 0.05 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| MultimodalPE marching (`dr` 44 m), same span | 0.0007 dB median, 0.0317 dB p90 | median < 0.01, p90 < 0.1 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| STAR, same span | 0.0005 dB median, 0.0026 dB p90 | median < 0.003, p90 < 0.015 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| Bellhop, same span | 0.0029 dB median, 0.0223 dB p90 | median < 0.03, p90 < 0.1 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| Scooter, same span | 0.0315 dB median, 0.1058 dB p90 | median < 0.1, p90 < 0.3 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| OAST, same span | 0.0403 dB median, 0.1805 dB p90 | median < 0.12, p90 < 0.5 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| RAM (`dr=2, dz=0.25`), same span | 0.0693 dB median, 0.4251 dB p90 | median < 0.2, p90 < 1.0 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |
| RAM at its defaults, to 20° below | 0.251 dB median, 1.613 dB p90 | median < 0.6, p90 < 3.0 dB | `test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles` |

![MultimodalPE, STAR, Bellhop, Scooter, OAST and RAM over the Lloyd mirror](../../models/figures/validation_lloyd_mirror.png)

RAM's automatic grid carries about 20°: over 20-40° it is 1.83 dB median off.
MultimodalPE's march is chosen to 60° (`angle_max_deg`): over 60-70° it is
0.12 dB median off.
Null control: the source without its surface image, 4.35 dB median
(`test_benchmarks_analytic.py::test_engines_follow_the_lloyd_mirror_to_steep_angles`).

### 1.6 Plane-wave reflection

The Rayleigh coefficient of a fluid half-space (Brekhovskikh & Lysanov).

| Engine | Measured | Bound | Test |
|---|---|---|---|
| Bounce reflection magnitude, critical angle and plateau | residual 3.3e-16 | `atol=1e-9`; critical angle within 3° | `test_benchmarks_analytic.py::test_bounce_reflection_matches_rayleigh` |
| OASR reflection magnitude | about 1e-6 | `atol=1e-3` | `test_benchmarks_analytic.py::test_oasr_reflection_matches_rayleigh` |
| Bounce reflects the seabed, not the water above it | water depth leaves `R` unchanged | 0.02 in magnitude, 5° in phase | `test_benchmarks_analytic.py::TestBounceReflectsTheSeabedNotTheOcean::test_reflection_coefficient_is_independent_of_water_depth` |
| Bounce at a water speed other than 1500 m/s | Rayleigh | median magnitude error < 0.03, phase < 10° | `test_benchmarks_analytic.py::TestBounceReflectsTheSeabedNotTheOcean::test_matches_rayleigh_at_a_water_speed_other_than_1500` |

![Bounce and OASR reflection over the Rayleigh coefficient](../../models/figures/validation_rayleigh.png)

### 1.7 Ocean-physics formulas

No binary needed (`test_benchmarks_physics.py`).

| Check | Reference | Bound | Test |
|---|---|---|---|
| `sound_speed_mackenzie` | Mackenzie, JASA 70, 807-812 (1981): 1550.744 m/s at 25 °C, 35 ppt, 1000 m | 1e-3 m/s | `test_benchmarks_physics.py::test_mackenzie_published_check_value` |
| `sound_speed_mackenzie` over a (T, S, D) table | the nine-term equation | 1e-6 m/s | `test_benchmarks_physics.py::test_sound_speed_mackenzie_matches_the_equation_table` |
| `sound_speed_unesco` and `sound_speed_delgrosso` at 15 °C, 35 PSU, surface | 1506.675 and 1506.678 m/s | 1e-3 m/s | `test_benchmarks_physics.py::test_unesco_and_delgrosso_documented_pair_at_15c_35psu_surface` |
| `ConstantAbsorption` in Kraken and Scooter | loss of `(r/λ)·value` | 0.9-1.4 × the prediction | `test_benchmarks_physics.py::test_constant_absorption_adds_the_expected_loss` |

### 1.8 OASES products

`test_benchmarks_oases.py` checks the OASES programs other than OAST against
closed forms: the half-space surface-noise field (Cron & Sherman, JASA 34,
1962) and the first-order perturbation scattering of a pressure-release rough
interface (Thorsos & Jackson, JASA 86, 1989).

| Check | Measured | Bound | Test |
|---|---|---|---|
| OASN level in an infinitely deep ocean is `SSLEV` | −0.019 .. −0.021 dB over 81 sensors | within 0.2 dB | `test_benchmarks_oases.py::test_oasn_surface_noise_level_in_an_infinitely_deep_ocean_is_the_source_level` |
| OASN vertical coherence against the dipole-sheet closed form | difference 0.0042 median, 0.0065 p90, 0.0079 max | median < 0.02, max < 0.05 | `test_benchmarks_oases.py::test_oasn_vertical_coherence_matches_the_dipole_sheet_closed_form` |
| OASS reverberation loss against the perturbation integral, to 1.5 km | 0.063 dB median, 0.136 dB max | median < 0.25, max < 0.5 dB | `test_benchmarks_oases.py::test_oass_reverberation_loss_matches_the_first_order_perturbation_integral` |
| OASS: doubling the rms roughness | −6.02 dB at all 78 cells | within 0.05 dB of `20·log10(2)` | `test_benchmarks_oases.py::test_oass_scattered_intensity_scales_with_the_square_of_the_rms_roughness` |
| OASSP: doubling the rms roughness of one realisation | ratio 2.000000 | 1e-3 on the ratio | `test_benchmarks_oases.py::test_oassp_realisation_is_linear_in_the_rms_roughness` |
| OASSP ensemble range law | slope −41.9 dB/decade against −43.0; level −5.3 dB from the integral | slope within 3 dB/decade; level −5.3 ± 3.0 dB (a regression pin, not a physics claim) | `test_benchmarks_oases.py::test_oassp_ensemble_intensity_follows_the_perturbation_integral_range_law` |

---

## 2. Stepped waveguide: two-way coupled modes

`test_benchmarks_coupled_mode.py` solves a single depth step in a Dirichlet
waveguide by two-way mode matching (Jensen, Kuperman, Porter & Schmidt,
*Computational Ocean Acoustics*, Sect. 5.11.1, after Evans, JASA 74, 1983),
200 m deepening to 204 m, 25 Hz, receivers 30 and 77 m beyond the step.

The reference is checked before any engine is measured against it:

| Property | Measured | Bound | Test |
|---|---|---|---|
| No step: the flat modal sum | 5.7e-13 dB | < 1e-10 dB | `test_benchmarks_coupled_mode.py::test_a_stepless_coupled_mode_solution_is_the_flat_dirichlet_modal_sum` |
| Overlap integrals against quadrature | 1e-12 | < 1e-9 | `test_benchmarks_coupled_mode.py::test_the_mode_matching_overlap_integrals_match_numerical_quadrature` |
| Step face is pressure-release | face/overlap pressure falls 1.64e-2 → 2.38e-3 with mode reach | converging | `test_benchmarks_coupled_mode.py::test_the_matched_field_leaves_the_step_face_pressure_release` |
| Power flux conserved | residual of `1 − R − T` ≤ 6.7e-16; `S` unitary to 4.4e-15 | < 1e-12, < 1e-11 | `test_benchmarks_coupled_mode.py::test_step_scattering_conserves_modal_power_flux` |
| Reciprocity | `S` symmetric to 4.3e-15; exchange across the step 3.5e-15 | < 1e-11 | `test_benchmarks_coupled_mode.py::test_step_scattering_is_reciprocal` |
| Truncation converged | 1.3e-3 dB from the deepest truncation | < 1e-2 dB | `test_benchmarks_coupled_mode.py::test_the_reference_field_has_stopped_moving_at_the_retained_mode_count` |
| Axis refocusing against exact Hankel functions | 0.0088 dB median at D2 = 178 m (1.0127 dB without it) | < 0.05 dB | `test_benchmarks_coupled_mode.py::test_the_reference_refocuses_the_step_reflection_at_the_range_axis` |
| The 2 % step is weakly coupled | reflected power 2.27e-4; the 11 % step 0.1246 | < 1e-3 and > 0.05 | `test_benchmarks_coupled_mode.py::test_a_two_percent_step_is_weakly_coupled_and_a_ten_percent_step_is_not` |
| The step is visible | 2.69 dB median, 10.16 dB p90 from the stepless field | > 1.5 and > 5.0 dB | `test_benchmarks_coupled_mode.py::test_the_step_moves_the_reference_field_far_more_than_any_engine_bound` |

| Engine | Measured | Bound | Null control | Test |
|---|---|---|---|---|
| RAM mpiramS | 0.069 dB median, 0.197 dB p90 | median < 0.35, p90 < 0.9 dB | 2.702 / 10.135 dB | `test_benchmarks_coupled_mode.py::test_ram_stepped_waveguide_matches_coupled_mode_reference` |
| RAM ramgeo | 0.078 dB median, 0.255 dB p90 | median < 0.4, p90 < 1.0 dB | 2.696 / 10.141 dB | `test_benchmarks_coupled_mode.py::test_ramgeo_stepped_waveguide_matches_coupled_mode_reference` |
| Bellhop, vacuum bottom | 1.233 dB median, 3.098 dB p90 | median < 1.45, p90 < 3.9 dB | 2.607-2.773 / 9.981-10.122 dB | `test_benchmarks_coupled_mode.py::test_bellhop_stepped_waveguide_matches_coupled_mode_reference` |
| STAR, vacuum bottom, echo leaving / through the axis | 0.0036 / 0.0035 dB median, 0.0099 / 0.0119 dB p90 | median < 0.02, p90 < 0.07 dB | 2.661 / 2.689 dB median | `test_benchmarks_coupled_mode.py::test_star_keeps_the_stepped_field_where_the_step_reflects` |
| STAR, 11 % up-step, echo leaving / through the axis | 0.0494 / 0.0531 dB median, 0.1242 / 0.2435 dB p90 | median < 0.2, p90 < 0.8 dB | 4.028 / 4.430 dB median | `test_benchmarks_coupled_mode.py::test_star_keeps_the_stepped_field_where_the_step_reflects` |

Where the step reflects, a one-way PE loses the field: at the 11 % up-step
RAM sits 1.131 dB median / 2.986 dB p90 from the two-way reference on the
same grid that gave 0.069 dB at the 2 % step
(`test_benchmarks_coupled_mode.py::test_a_one_way_pe_loses_the_stepped_field_once_the_step_reflects`).

---

## 3. Published range-dependent benchmarks

`test_benchmarks_published.py` scores the engines on the cases the field uses
to judge a propagation model. The range-dependent references were computed by
COUPLE07, a code uacpy does not wrap; Bucker's waveguide and Problem XI of the
Reverberation Modeling Workshop (below) are range-independent, and their
references are uacpy's own Scooter runs, which wavenumber integration makes
exact for those environments (*Computational Ocean Acoustics*, Sect. 4.10.2),
checked against OAST, whose deck writer is separate from the one Kraken and
Scooter share. The references ship as tables under
`uacpy/tests/data/benchmarks/`, each with a header naming the problem, the run
settings and the source. COUPLE07
(R. B. Evans, December 2007, OALIB `Modes/couple/couple07.zip`) is the
stepwise coupled-mode code behind the ASA benchmark curves (Jensen & Ferla,
JASA 87, 1499-1510, 1990); it carries no licence, so only its generated
tables are shipped. Each table is checked on its own before an engine meets it
(the `test_the_…_reference_table_…` tests below). Every reference was computed
with water of unit density (g/cm³), so every environment of these tests is
built with `water_density=1.0` rather than uacpy's default sea water
(`water_density=1.027`): the engines solve the problem the reference solved.
`test_benchmarks_published.py::test_every_benchmark_environment_holds_the_references_water`
holds every builder to it.

### 3.1 ASA upslope wedge, 25 Hz

Isovelocity water 200 m deep shoaling to 0.1 m at 4 km (the apex itself is a
zero-depth column, which `Bathymetry` refuses) over a 1700 m/s,
density 1.5 bottom with 0.5 dB/wavelength; source 100 m, receivers 30 and
150 m. Reference: COUPLE07 Test Case 2, `benchmarks/asa_wedge_25hz_couple07.txt`;
the same wedge is Fig. 6.8 of *Computational Ocean Acoustics*. The table's
two deep nulls at 30 m sit at 1.16 and 1.87 km
(`test_benchmarks_published.py::test_the_asa_wedge_reference_table_places_the_published_nulls`).
`compare_models(..., seabed='line')` draws each seafloor as a line, to see the
beams leaving the wedge.

| Engine | RMS 30 m / 150 m | Bound | Null control | Test |
|---|---|---|---|---|
| RAM mpirams (dr 5 m, dz 0.25 m, Padé 6) | 0.110 / 0.133 dB, nulls on the reference sample | 0.3 dB | 6.114 / 5.765 dB | `test_benchmarks_published.py::test_ram_matches_the_coupled_mode_reference_in_the_asa_wedge` |
| RAM ramgeo (same grid) | 0.106 / 0.134 dB | 0.3 dB | 6.114 / 5.765 dB | `test_benchmarks_published.py::test_ram_matches_the_coupled_mode_reference_in_the_asa_wedge` |
| MultimodalPE at its defaults | 0.197 / 0.130 dB, nulls on the reference sample | 0.4 dB | 6.095 / 5.757 dB | `test_benchmarks_published.py::test_the_multimodal_pe_matches_the_coupled_mode_reference_in_the_asa_wedge` |
| STAR at its defaults | 0.030 / 0.038 dB, nulls on the reference sample | 0.1 dB | 6.10 / 5.75 dB | `test_benchmarks_published.py::test_star_matches_the_coupled_mode_reference_in_the_asa_wedge` |
| Kraken coupled (15 profiles) | 2.756 / 2.392 dB, nulls 1.18 / 1.88 km | 3.5 dB | 5.742 dB or more | `test_benchmarks_published.py::test_kraken_mode_sums_follow_the_asa_wedge_within_their_method_error` |
| Kraken adiabatic | 2.221 / 2.502 dB, nulls 1.16 / 1.89 km | 3.3 dB | 5.742 dB or more | `test_benchmarks_published.py::test_kraken_mode_sums_follow_the_asa_wedge_within_their_method_error` |
| Bellhop, default fan | 1.834 / 2.141 dB, nulls 1.14 / 1.86 km plus a spurious one at 1.56 km | 2.6 dB | 5.473 / 5.726 dB | `test_benchmarks_published.py::test_bellhop_follows_the_asa_wedge_within_a_ray_models_error_at_25_hz` |

![RAM, MultimodalPE, STAR, Bellhop and Kraken over COUPLE07 in the ASA wedge](../../models/figures/validation_asa_wedge.png)

RAM on its automatic grid lands at 0.298 / 0.674 dB in 8.9 s instead of 2.6 s,
so the test pins the grid
(`test_benchmarks_published.py::test_ram_matches_the_coupled_mode_reference_in_the_asa_wedge`).

### 3.2 NORDA PE Workshop I, Test Case 3b, 250 Hz

A range-independent guide, 100 m of water over a 1590 m/s, density 1.2 bottom;
source and receiver both 99.5 m deep, 0.5 m above the seafloor. Reference:
COUPLE07 Test Case 1, `benchmarks/pe_workshop_3b_250hz_couple07.txt`
(Davis, White & Cavanagh, NORDA Technical Note 143, 1982; shown in
*Computational Ocean Acoustics*, Sect. 6.2.4, Fig. 6.2). The table holds
seven deep nulls over a 63-113 dB field
(`test_benchmarks_published.py::test_the_pe_workshop_3b_reference_table_places_its_nulls`).

| Engine (defaults) | Median / p90 TL difference | Bound | Test |
|---|---|---|---|
| RAM | 0.160 / 0.763 dB | 0.35 / 1.3 dB | `test_benchmarks_published.py::test_wave_engines_match_the_pe_workshop_3b_reference` |
| Kraken | 0.067 / 0.555 dB | 0.2 / 1.1 dB | `test_benchmarks_published.py::test_wave_engines_match_the_pe_workshop_3b_reference` |
| Scooter | 0.192 / 1.12 dB | 0.4 / 1.8 dB | `test_benchmarks_published.py::test_wave_engines_match_the_pe_workshop_3b_reference` |
| MultimodalPE | 0.153 / 1.206 dB | 0.35 / 1.8 dB | `test_benchmarks_published.py::test_the_multimodal_pe_matches_the_pe_workshop_3b_reference` |
| STAR | 0.149 / 1.19 dB | 0.35 / 1.8 dB | `test_benchmarks_published.py::test_star_matches_the_pe_workshop_3b_reference` |
| Bellhop | 4.41 dB median, -0.77 dB mean | pinned between 3.0 and 7.0 dB; mid-column within 1.0 dB of Kraken | `test_benchmarks_published.py::test_bellhop_loses_the_near_bed_field_of_pe_workshop_3b` |

![Kraken, RAM, MultimodalPE, STAR, Scooter and Bellhop over COUPLE07 in Test Case 3b](../../models/figures/validation_pe_workshop_3b.png)

RAM and Kraken put six of the table's seven deep nulls on its sample and the
6.95 km one 10 m short; Scooter's 6.95 km null lands 50 m short and moves with
the edges of its wavenumber window. Bellhop's error is in the interference
pattern rather than the mean level, and its mean moves with the beam type.
Null control: a lossless bottom,
11.46-11.54 dB median from the reference
(`test_benchmarks_published.py::test_wave_engines_match_the_pe_workshop_3b_reference`).

### 3.3 Square-wave corrugated seafloor, 25 Hz

100 m of water over a 1704.5 m/s, density 2.5 bottom, with a 10 m × 100 m
square-wave corrugation from 5 to 10 km; source 18 m, receiver 50 m.
Reference: COUPLE07 Test Case 3, the fully two-way solution,
`benchmarks/corrugated_seafloor_25hz_couple07.txt` (Evans & Gilbert, JASA 77,
983-988, 1985); a density-1.5 run of the same input is
`benchmarks/corrugated_seafloor_rho15_25hz_couple07.txt`
(`test_benchmarks_published.py::test_the_corrugated_seafloor_reference_table_is_the_published_run`,
`test_benchmarks_published.py::test_the_density_1p5_corrugation_table_is_the_published_run_with_one_change`).

The measure is the mean TL offset from the two-way reference over
10-18.09 km, pinned on both sides: a change either way is news
(`test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference`).

| Engine | Mean offset | Pinned within | Null control (flat guide) | Test |
|---|---|---|---|---|
| RAM mpirams, density 2.5 | +4.70 dB | (3.4, 6.0) | -1.94 dB | `test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference` |
| RAM ramgeo, density 2.5 | +5.82 dB | (4.4, 7.4) | -1.94 dB | `test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference` |
| Kraken coupled, density 2.5 | +2.83 dB | (1.7, 4.0) | -1.96 dB | `test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference` |
| MultimodalPE, density 2.5 | +1.65 dB | (0.5, 2.5) | -1.97 dB | `test_benchmarks_published.py::test_the_multimodal_pe_offset_beyond_the_corrugation` |
| STAR (two-way), density 2.5 | -0.09 dB | ±0.05 dB | -1.96 dB | `test_benchmarks_published.py::test_a_two_way_engine_keeps_the_level_beyond_the_corrugation` |
| RAM mpirams, density 1.5 | +0.69 dB | (-0.1, 1.5) | -0.99 dB | `test_benchmarks_published.py::test_the_pe_offset_beyond_the_corrugation_grows_with_the_bottom_density` |
| STAR (two-way), density 1.5 | -0.04 dB | ±0.05 dB | -1.00 dB | `test_benchmarks_published.py::test_a_two_way_engine_keeps_the_level_beyond_the_corrugation` |

![Kraken coupled, MultimodalPE, STAR and two RAM backends over the two-way COUPLE07 field](../../models/figures/validation_corrugated_seafloor.png)

Why the one-way engines differ is in §5.
COUPLE07 backs its source with an absorber here, as STAR does at its defaults;
with `behind_source='axis'`, where the echo travels out again, STAR sits at
-0.39 and -0.26 dB
(`test_benchmarks_published.py::test_a_two_way_engine_keeps_the_level_beyond_the_corrugation`).

### 3.4 Bucker fluid waveguide, 100 Hz

Water 240 m deep with a weak sound-speed minimum (1500, 1498, 1500 m/s at 0,
120, 240 m) over a 1505 m/s, density 2.1 lossless half-space; source 30 m,
receiver 90 m (*Computational Ocean Acoustics*, Sect. 4.10.2,
Figs. 4.17-4.18). The weak speed contrast traps few modes while the density
contrast puts much of the field in the continuous spectrum. Reference:
Scooter with `c_high=1e9` through uacpy on water of density 1.0,
`benchmarks/bucker_waveguide_100hz_scooter.txt`, checked against OAST
(`test_benchmarks_published.py::test_the_bucker_reference_table_spans_the_published_ranges`).

| Engine | Median / p90 TL difference over 2-20 km | Bound | Test |
|---|---|---|---|
| OAST at its defaults | 0.0145 / 0.048 dB | 0.05 / 0.25 dB | `test_benchmarks_published.py::test_two_wavenumber_integration_codes_agree_on_the_bucker_waveguide` |
| Kraken `leaky_modes=True` | 0.0198 / 0.07 dB | 0.05 / 0.3 dB | `test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide` |
| Kraken at its defaults | 0.1235 / 1.755 dB | 0.3 / 2.3 dB | `test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide` |
| RAM `zmax=2000` | 0.0776 / 0.594 dB | 0.3 / 1.2 dB | `test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide` |
| RAM at its defaults (automatic domain, zmax 1688.9 m) | 0.1188 dB median | < 0.3 dB | `test_benchmarks_published.py::test_ram_default_domain_reaches_the_bucker_continuous_spectrum` |
| MultimodalPE at its defaults | 0.0087 / 0.0332 dB | 0.03 / 0.12 dB | `test_benchmarks_published.py::test_the_multimodal_pe_reproduces_the_bucker_waveguide` |
| STAR at its defaults | 0.0081 / 0.0293 dB | 0.03 / 0.12 dB | `test_benchmarks_published.py::test_star_reproduces_the_bucker_waveguide` |
| Kraken trapped modes only (`c_high` at 1505 m/s) | 1.574 / 8.667 dB | pinned between 0.8 and 2.5 dB median, p90 > 4.0 | `test_benchmarks_published.py::test_a_trapped_mode_sum_misses_the_bucker_continuous_spectrum` |

![OAST, Kraken, RAM, MultimodalPE and STAR over the Bucker wavenumber-integration table](../../models/figures/validation_bucker_waveguide.png)

Scooter at its defaults is not scored: its default `c_high` is unbounded, so
it is the run that generated the table
(`test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide`).
Null control: a density-1.0 half-space, the water's own density, 2.44-2.60 dB
median from the reference
(`test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide`).

### 3.5 NORDA PE Workshop I, Test Case 4c, 25 Hz

3410 m of deep water to 150 km, an upslope to 200 m by 200 km and a 200 m
shelf to 250 km, over a 454 m sediment that follows the seafloor; source
600 m, receivers 150 and 700 m. Reference: COUPLE07 Test Case 4,
`benchmarks/pe_workshop_4c_25hz_couple07.txt`
(`test_benchmarks_published.py::test_the_pe_workshop_4c_reference_table_spans_the_published_ranges`).
COUPLE makes `1/c²` linear between the listed points, and Kraken fed the same
points `c`-linear sat 3.81 / 3.72 dB median off at 150 / 700 m where
`1/c²`-linear gives 0.101 / 0.153 dB
(`benchmarks/pe_workshop_4c_25hz_couple07.txt`). The engine tests here are marked `slow`.

The reference solves its distributed input, which departs from the stated
problem at two points; the engines below solve the stated problem. COUPLE07's
Test Case 4 deck (`test4.dat`) gives the sediment top at 159.502 km as
1496.89 m/s, where the stated rule (0.975 × the 1514.76 m/s seafloor water
speed, COUPLE07's own Test Case 4 description) gives 1476.89 m/s (its base,
1927.34 m/s, follows the rule), and the sediment base and the half-space
below it at 168.847 km as 1915.53 m/s where the rule gives 1914.53 m/s. The table is COUPLE07's output on
that deck, as distributed (`benchmarks/pe_workshop_4c_25hz_couple07.txt`,
whose header states both points and the measurement). Measured with RAM's
automatic grid at 150 m:
building the 159.502 km column with the deck's speeds moves the 5 km averages
0.46 dB RMS over the slope and 0.79 dB RMS over the shelf (mean −0.78 dB), and
against the table the slope / shelf RMS read 0.640 / 0.332 dB instead of
0.457 / 0.547 dB; the 168.847 km base moves them under 0.01 dB.

| Engine | Flat 5-150 km, median / p90 at 150 m and 700 m | Slope / shelf RMS at 150 m | Bounds (flat median, flat p90, slope, shelf) | Test |
|---|---|---|---|---|
| RAM (automatic grid) | 0.282 / 1.173 and 0.412 / 1.832 dB | 0.456 / 0.547 dB | 0.7, 2.5, 0.9, 1.0 | `test_benchmarks_published.py::test_engines_follow_pe_workshop_4c_up_the_slope_and_onto_the_shelf` |
| Kraken adiabatic | 0.101 / 0.425 and 0.153 / 0.584 dB | 1.253 / 1.409 dB | 0.4, 1.0, 1.8, 2.0 | `test_benchmarks_published.py::test_engines_follow_pe_workshop_4c_up_the_slope_and_onto_the_shelf` |
| STAR at its defaults | 0.061 / 0.268 and 0.110 / 0.402 dB | 0.465 / 0.298 dB | 0.2, 0.7, 0.9, 0.7 | `test_benchmarks_published.py::test_engines_follow_pe_workshop_4c_up_the_slope_and_onto_the_shelf` |
| Kraken coupled (automatic decomposition) | — | shelf 22.069 dB RMS, mean -21.761 dB | expected failure (strict) | `test_benchmarks_published.py::test_kraken_coupled_modes_keep_the_pe_workshop_4c_shelf_level` |

![Kraken, RAM and STAR over COUPLE07 in Test Case 4c](../../models/figures/validation_pe_workshop_4c.png)

Null control: the slope removed, 4.422-4.456 dB RMS over the slope and
3.154-3.172 dB over the shelf
(`test_benchmarks_published.py::test_engines_follow_pe_workshop_4c_up_the_slope_and_onto_the_shelf`).

### 3.6 Reverberation Modeling Workshop Problem XI, 250 Hz – 3.5 kHz

100 m of 1500 m/s water over a fine-sand half-space (1700 m/s, density ratio
2, 0.5 dB/λ); source 30 m, receiver 50 m (Ainslie, *Principles of Sonar
Performance Modelling*, Sect. 9.4.1.2, Table 9.4 and Fig. 9.26), at the
workshop's 250 Hz, 1 kHz and 3.5 kHz (Etter, *Underwater Acoustic Modeling and
Simulation*, Sect. 12.2). The water spans 17, 67 and 233 wavelengths, the
regime a ray model is built for, which no other case on this page reaches.
The workshop asks for reverberation; these tables are the transmission loss
of its environment, with lossless water. Reference: Scooter with
`c_high=1e9` through uacpy on water of density 1.0, one table per frequency,
`benchmarks/rmw_problem_xi_250hz_scooter.txt`,
`benchmarks/rmw_problem_xi_1000hz_scooter.txt` and
`benchmarks/rmw_problem_xi_3500hz_scooter.txt`, checked against OAST
(`test_benchmarks_published.py::test_the_problem_xi_reference_tables_cover_0p1_to_10_km`).

| Engine | Median / p90 TL difference over the table, at 250, 1000 and 3500 Hz | Bounds | Test |
|---|---|---|---|
| OAST (at 3500 Hz with `n_wavenumbers=65536`, the most OASES holds) | 0.0272 / 0.1174, 0.0277 / 0.1199, 0.0381 / 0.1782 dB | 0.08 / 0.3, 0.08 / 0.3, 0.1 / 0.4 dB | `test_benchmarks_published.py::test_two_wavenumber_integration_codes_agree_on_problem_xi` |
| Bellhop at its defaults | 0.401 / 1.5743, 0.1027 / 0.3393, 0.0302 / 0.1043 dB | 0.7 / 2.1, 0.25 / 0.7, 0.1 / 0.35 dB | `test_benchmarks_published.py::test_bellhop_follows_problem_xi_where_the_water_spans_many_wavelengths` |
| MultimodalPE at its defaults, 250 Hz only | 0.0156 / 0.0638 dB | 0.06 / 0.25 dB | `test_benchmarks_published.py::test_the_multimodal_pe_follows_problem_xi_at_250_hz` |
| STAR at its defaults, 250 Hz only | 0.0205 / 0.0906 dB | 0.06 / 0.25 dB | `test_benchmarks_published.py::test_star_follows_problem_xi_at_250_hz` |

![Bellhop over the wavenumber-integration table in Problem XI at 3500 Hz](../../models/figures/validation_problem_xi.png)

Bellhop's error falls as the frequency rises, and neither 5000 beams nor
Gaussian beams move a median by 0.001 dB
(`test_benchmarks_published.py::test_bellhop_follows_problem_xi_where_the_water_spans_many_wavelengths`).
Null control: lossless sand, 2.2385-2.3401 dB median for Bellhop and
2.18-2.48 dB for OAST
(`test_benchmarks_published.py::test_bellhop_follows_problem_xi_where_the_water_spans_many_wavelengths`,
`test_benchmarks_published.py::test_two_wavenumber_integration_codes_agree_on_problem_xi`).

### 3.7 Four-layer wedge, 100 Hz

The ASA wedge over two sediment layers (1700 m/s; 2000 m/s growing with
range) and 3000 m/s rock; source 100 m, receiver 30 m (He & Guo,
*Proc. R. Soc. A* 482, 2026, Sect. 3(d)). No independent solution is shipped,
so this is a cross-check of three engines: two one-way equations that solve
depth differently but share the split-step Padé march, and STAR, which shares
nothing with them. The paper
compares its own with a finite-element solution, published only as a figure.

| Engines | Median / p90 TL difference | Bound | Null control (no layers) | Test |
|---|---|---|---|---|
| MultimodalPE at its defaults against RAM (dr 3 m, dz 0.1 m) | 0.141 / 0.329 dB | 0.3 / 0.8 dB | 0.602 / 2.695 dB | `test_benchmarks_published.py::test_the_two_parabolic_equations_agree_in_the_four_layer_wedge` |
| STAR at its defaults against the same RAM run | 0.093 / 0.331 dB | median < 0.2, p90 < 0.6 dB | 0.529 / 2.688 dB | `test_benchmarks_published.py::test_star_agrees_with_a_fine_pe_in_the_four_layer_wedge` |

![MultimodalPE and STAR over RAM in the four-layer wedge](../../models/figures/validation_layered_wedge.png)

---

## 4. What is not benchmarked

No reference was available to ship for the elastic wedges (Jensen, Nielsen,
Zampolli, Collins & Siegmann, 2007; the finite-element reference exists only
as figures), for the reverberation workshops' reverberation (Problem XI's
waveguide is benchmarked above for transmission loss only), SWAM'99 and the 2024 soundscape
benchmark (inter-model comparisons with no reference solution, or a capability
uacpy lacks), or for any 3-D case (uacpy has no 3-D propagation route). An
elastic range-dependent seabed is therefore not covered by this page.

---

## 5. Known limits

Each limit below is measured by a test that pins it on both sides, so a fix
shows up as a failing test rather than a silently better number.

- **Bellhop at low `D/λ`.** A ray model needs many wavelengths of water
  ([Bellhop](bellhop.md#theory)). On the ASA
  wedge at 25 Hz the water is 3.3 wavelengths deep and Bellhop sits at
  1.834 dB RMS, with a null the reference does not have, whatever the beam
  count
  (`test_benchmarks_published.py::test_bellhop_follows_the_asa_wedge_within_a_ray_models_error_at_25_hz`).
  Half a metre above the seafloor in Test Case 3b it is 4.41 dB median off,
  and against Kraken the gap closes to 0.48 dB as source and receiver rise to
  50 m (`test_benchmarks_published.py::test_bellhop_loses_the_near_bed_field_of_pe_workshop_3b`).
  On the stepped waveguide at 25 Hz its 1.233 dB median is the method's error
  (`test_benchmarks_coupled_mode.py::test_bellhop_stepped_waveguide_matches_coupled_mode_reference`).
  Where the water spans 67 and 233 wavelengths, in Problem XI at 1 and
  3.5 kHz, it sits 0.1027 and 0.0302 dB median from the wavenumber integral
  (`test_benchmarks_published.py::test_bellhop_follows_problem_xi_where_the_water_spans_many_wavelengths`).
- **The PE codes on a dense stair-step.** Over the square-wave corrugated
  seafloor above, RAM marches `p/α`, so `p/α` is continuous across the
  vertical step faces (the small-angle energy-conservation condition,
  Collins & Siegmann, *Parabolic Wave Equations with Applications*,
  Sect. 2.6.2, Eq. 2.56), and the measured offset grows with the bottom
  density; no source attributes it to a cause: mpirams is +4.70 dB at density
  2.5, +0.69 at 1.5 and -0.03 at 1.0; ramgeo is +5.82 at 2.5, and rams, the
  elastic PE with its own approximate energy-flux correction, +5.81 over a 50 m/s
  shear bottom; over 36 grids — dr 1, 2, 5 and 10 m × dz 0.1, 0.25 and
  0.5 m × Padé 4, 6 and 8, 1 m step faces — mpirams lands at +4.41 to
  +5.31 dB, under a decibel of spread
  (`test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference`,
  `test_benchmarks_published.py::test_the_pe_offset_beyond_the_corrugation_grows_with_the_bottom_density`;
  [RAM](ram.md)).
- **Kraken coupled modes on Test Case 4c.** At its automatic decomposition
  `Kraken(mode_coupling='coupled')` puts the shelf 22.069 dB RMS from the
  reference, the field gaining energy; the test is a strict expected failure
  (`test_benchmarks_published.py::test_kraken_coupled_modes_keep_the_pe_workshop_4c_shelf_level`).
  `field.exe`'s projection amplifies modes at and above the half-space speed;
  a run with `mode_coupling='adiabatic'` on the same track, and a RAM run,
  show it
  ([Kraken](kraken.md#pitfalls)).
- **The coupled method's own error.** Where the projection behaves, what is
  left is pressure matching itself: COUPLE07 run with the same one-way
  pressure matching sits 4.1 dB below its single-scatter reference on the 4c
  shelf at 150 m (`benchmarks/pe_workshop_4c_25hz_couple07.txt`),
  and on the corrugation it is 1.13 dB above its two-way solution, where
  Kraken's coupled run lands at +2.83 dB at its automatic decomposition and
  +4.02 dB with the 209 profiles the quarter-wavelength criterion asks for
  (`test_benchmarks_published.py::test_one_way_engines_lose_more_to_the_corrugation_than_the_two_way_reference`).
  On the ASA wedge the coupled answer moves with the segment count rather
  than converging: 2.756, 2.914 and 3.52 dB at 30 m for 15, 51 and 200
  profiles
  (`test_benchmarks_published.py::test_kraken_mode_sums_follow_the_asa_wedge_within_their_method_error`).
- **Kraken's trapped modes on Bucker's waveguide.** A sum over the trapped
  modes misses the continuous spectrum a dense bottom feeds: 1.574 dB median,
  8.667 dB p90, against 0.0198 / 0.07 dB with `leaky_modes=True`; the defaults
  sit between, at 0.1235 / 1.755 dB
  (`test_benchmarks_published.py::test_a_trapped_mode_sum_misses_the_bucker_continuous_spectrum`,
  `test_benchmarks_published.py::test_engines_reproduce_the_bucker_waveguide`;
  [Kraken](kraken.md#pitfalls)).

---

## 6. Running them

Every benchmark carries the `benchmark` marker; those that run an engine also
carry `requires_binary` (the OASES ones `requires_oases` too), and the
Test Case 4c group and the density sweep are `slow`.

```bash
# every benchmark
uacpy_venv/bin/python -m pytest uacpy/tests -m benchmark

# without the slow ones (Test Case 4c, the density sweep)
uacpy_venv/bin/python -m pytest uacpy/tests -m "benchmark and not slow"

# the ones that need no native binary: formulas, reference self-checks, tables
uacpy_venv/bin/python -m pytest uacpy/tests -m "benchmark and not requires_binary"

# this page's gate
uacpy_venv/bin/python -m pytest uacpy/tests/test_validation_page.py
```

A binary that is not built turns its tests into skips; pass `-rs` to see
them. The benchmark modules are `uacpy/tests/test_benchmarks_*.py`, and the
reference tables `uacpy/tests/data/benchmarks/*.txt`.
