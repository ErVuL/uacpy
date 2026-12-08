"""``SoundSpeedProfile`` and the sea-surface generator beside it in
``uacpy.core.ssp``.

Nearest versus interpolated reads, depth-only slices of a range-dependent
profile, ``extend_to``, the formula a copy keeps, the channel diagnostics of
a profile column (``ssp_diagnostics``: the axis, the sonic layer and its duct
cutoff, the critical depth, the depth excess and the convergence-zone range,
against closed forms and the worked profiles of the texts) and of a profile
at a range, and ``generate_sea_surface``'s synthesis and its sampling
warning.
"""

import dataclasses
import numpy as np
import pytest
import uacpy
import warnings
from scipy.special import lambertw
from uacpy.acoustics import SSPDiagnostics, ssp_diagnostics
from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.ssp import SoundSpeedProfile
from uacpy.tests.conftest import recorded_warnings


def test_a_one_dimensional_profile_collapses_to_a_copy():
    """Every collapse returns a new profile, a 1-D one too, so writing to
    the result never writes to the source (Bottom's contract)."""
    ssp = SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1490.0)])
    out = ssp.collapse_range('median')
    assert out is not ssp
    out.sound_speed[0, 0] = 1.0
    assert ssp.sound_speed[0, 0] == 1500.0


@pytest.mark.parametrize('call', ['at', 'eval'])
def test_a_selection_of_nothing_is_a_copy_too(call):
    """``at()`` / ``eval()`` with neither depth nor range return the whole
    profile as a copy, as every other selection and ``collapse_range`` do."""
    ssp = SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1490.0)])
    out = getattr(ssp, call)()
    assert out is not ssp
    out.sound_speed[0, 0] = 1.0
    assert ssp.sound_speed[0, 0] == 1500.0


@pytest.mark.parametrize('kind', ['analytic', 'n2linear'])
def test_an_interpolation_scheme_is_refused_as_a_kind_naming_interp_ssp(kind):
    """``interp_ssp=`` takes these words and changes the deck; as a ``kind``
    they would describe nothing and change nothing."""
    pairs = np.array([[0.0, 1500.0], [100.0, 1490.0]])
    with pytest.raises(ConfigurationError, match='interp_ssp=') as err:
        SoundSpeedProfile.from_pairs(pairs, kind=kind)
    assert 'names an interpolation scheme' in str(err.value)
    for kept in ('measured', 'munk'):
        assert SoundSpeedProfile.from_pairs(pairs, kind=kept).kind == kept


class TestGenerateSeaSurfaceSynthesis:
    """The realisation is the inverse DFT of the Pierson-Moskowitz
    random-phase spectrum, so it must equal the direct cosine sum it is
    defined by and stay seed-reproducible."""

    def test_matches_the_direct_cosine_sum(self):
        from uacpy.core.altimetry import generate_sea_surface
        from uacpy.core.units import mps_to_knots
        n, max_range, wind, seed = 257, 4000.0, 10.0, 12345     # wind in m/s
        out = generate_sea_surface(max_range, mps_to_knots(wind), n,
                                   rng=np.random.default_rng(seed))
        ranges, surface = out[:, 0], out[:, 1]
        dx = ranges[1] - ranges[0]
        dk = 1.0 / (n * dx)
        k = np.arange(1, n // 2 + 1) * dk
        from uacpy.core.constants import STANDARD_GRAVITY
        g = STANDARD_GRAVITY
        omega = np.sqrt(g * 2 * np.pi * k)
        omega_p = g / wind
        S_omega = (8.1e-3 * g ** 2 / omega ** 5) * np.exp(
            -0.74 * (omega_p / omega) ** 4)
        S_k = S_omega * (np.pi * g / omega)
        amplitude = np.sqrt(2 * S_k * dk)
        phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(k))
        direct = (amplitude[None, :]
                  * np.cos(2 * np.pi * ranges[:, None] * k[None, :]
                           + phase[None, :])).sum(axis=1)
        assert float(np.max(np.abs(surface - direct))) < 1e-9

    def test_the_sampling_warning_names_the_spectrums_own_hs(self):
        """The fully developed Hs the under-sampling warning quotes is
        4·sqrt(alpha/beta)·U²/(2g) of the same spectrum: 2.26 m at 20 kn."""
        from uacpy.core.altimetry import generate_sea_surface
        from uacpy.core.constants import STANDARD_GRAVITY
        from uacpy.core.exceptions import NumericsWarning
        u = 20.0 * 1852.0 / 3600.0
        hs = 4.0 * np.sqrt(8.1e-3 / 0.74) * u ** 2 / (2.0 * STANDARD_GRAVITY)
        with pytest.warns(NumericsWarning) as record:
            generate_sea_surface(5000.0, 20.0, 64,
                                 rng=np.random.default_rng(0))
        assert f"the fully developed {hs:.2f} m." in str(record[0].message)
        assert f"{hs:.2f}" == '2.26'

    def test_from_sea_state_carries_the_generated_samples(self):
        """``Altimetry.from_sea_state`` is the carrier form of
        ``generate_sea_surface``: every argument reaches the generator, and
        the carrier holds its samples bit for bit."""
        from uacpy.core.altimetry import Altimetry, generate_sea_surface
        pairs = generate_sea_surface(3000.0, 12.0, 300,
                                     rng=np.random.default_rng(5))
        alt = Altimetry.from_sea_state(3000.0, 12.0, 300,
                                       rng=np.random.default_rng(5))
        assert isinstance(alt, Altimetry)
        assert np.array_equal(alt.ranges, pairs[:, 0])
        assert np.array_equal(alt.heights, pairs[:, 1])

    def test_seeded_runs_are_reproducible(self):
        from uacpy.core.altimetry import generate_sea_surface
        a = generate_sea_surface(2000.0, 10.0, 128,
                                 rng=np.random.default_rng(7))
        b = generate_sea_surface(2000.0, 10.0, 128,
                                 rng=np.random.default_rng(7))
        assert np.array_equal(a, b)

    def test_the_draw_comes_from_the_generator_passed(self):
        """``rng=`` is a Generator, like every other drawing function; an
        int is refused rather than read as a seed, and the positional
        fourth argument the seed used to occupy is gone."""
        from uacpy.core.altimetry import generate_sea_surface
        rng = np.random.default_rng(7)
        first = generate_sea_surface(2000.0, 10.0, 128, rng=rng)
        second = generate_sea_surface(2000.0, 10.0, 128, rng=rng)
        assert not np.array_equal(first, second)
        with pytest.raises(ConfigurationError, match='default_rng'):
            generate_sea_surface(2000.0, 10.0, 128, rng=7)
        with pytest.raises(TypeError,
                           match='positional arguments but 4 were given'):
            generate_sea_surface(2000.0, 10.0, 128, 7)


class TestSoundSpeedProfileNearestVsInterp:
    """``SoundSpeedProfile.at(...)`` is **nearest** (never fabricates),
    ``.eval(...)`` is **linear**, ``.isel(...)`` is **positional** — the
    grid-library invariant shared with ``Field`` et al."""

    def _ssp(self):
        from uacpy.core.environment import SoundSpeedProfile
        return SoundSpeedProfile(
            depths=np.array([0.0, 100.0, 200.0]),
            sound_speed=np.array([[1500.0], [1490.0], [1480.0]])
        )

    def test_at_picks_nearest_depth(self):
        ssp = self._ssp()
        # depth=51 is closer to 100 than to 0 → returns the 100m sample
        sliced = ssp.at(depth=51.0)
        assert sliced.depths[0] == 100.0
        assert sliced.value == 1490.0

    def test_eval_interpolates_linear(self):
        ssp = self._ssp()
        # depth=50 is halfway between (0, 1500) and (100, 1490) → 1495
        sliced = ssp.eval(depth=50.0)
        assert sliced.depths[0] == 50.0
        assert sliced.value == pytest.approx(1495.0)

    def test_isel_positional_depth(self):
        ssp = self._ssp()
        sliced = ssp.isel(depth=1)
        assert sliced.depths[0] == 100.0 and sliced.value == 1490.0
        with pytest.raises(IndexError, match='depth index 9 out of range'):
            ssp.isel(depth=9)


class TestSoundSpeedProfileDepthOnlySliceOf2D:
    """A depth-only slice of a range-dependent profile is ambiguous.

    Silently returning the r = 0 column is wrong physics on exactly the
    profiles the 2-D carrier exists for, so ``at`` / ``eval`` / ``isel``
    require the range to be pinned (or the range axis collapsed first).
    """

    def _ssp2d(self):
        from uacpy.core.environment import SoundSpeedProfile
        return SoundSpeedProfile.from_2d(
            depths=[0.0, 100.0], ranges=[0.0, 5000.0],
            matrix=[[1500.0, 1400.0], [1490.0, 1390.0]])

    @pytest.mark.parametrize('call', [
        lambda s: s.at(depth=50.0),
        lambda s: s.eval(depth=50.0),
        lambda s: s.isel(depth=0),
    ])
    def test_depth_only_slice_raises(self, call):
        with pytest.raises(ConfigurationError,
                           match='range-dependent') as excinfo:
            call(self._ssp2d())
        assert excinfo.value.code == 'ssp.range_not_pinned'
        assert excinfo.value.parameter == 'range'

    def test_pinning_the_range_works(self):
        s = self._ssp2d()
        assert s.at(depth=0.0, range=5000.0).value == pytest.approx(1400.0)
        assert s.eval(depth=0.0, range=2500.0).value == pytest.approx(1450.0)
        assert s.isel(depth=0, range=1).value == pytest.approx(1400.0)

    def test_collapsing_the_range_axis_works(self):
        assert self._ssp2d().collapse_range('mean').at(depth=0.0).value == \
            pytest.approx(1450.0)

    def test_the_default_collapse_is_the_one_the_engines_apply(self):
        """Unset, the method is the engines' default SSP reduction (the
        track mean), so the carrier and a run answer the same call alike."""
        from uacpy.models._projection import DEFAULT_COLLAPSE
        s = self._ssp2d()
        expected = s.collapse_range(DEFAULT_COLLAPSE['ssp'])
        assert s.collapse_range().at(depth=0.0).value == pytest.approx(
            expected.at(depth=0.0).value)
        assert s.collapse_range().at(depth=0.0).value == pytest.approx(1450.0)

    def test_range_only_and_1d_paths_unaffected(self):
        from uacpy.core.environment import SoundSpeedProfile
        assert self._ssp2d().eval(range=5000.0).sound_speed.shape == (2, 1)
        flat = SoundSpeedProfile.from_isovelocity(100.0, 1500.0)
        assert flat.at(depth=50.0).value == pytest.approx(1500.0)

    @pytest.mark.parametrize('call', [
        lambda s: s.eval(range=0.0, method='bogus'),
        lambda s: s.eval(depth=50.0, method='bogus'),
    ])
    def test_interp_method_validated_on_every_path(self, call):
        """The membership check runs on entry, so the range-independent
        shortcut cannot swallow a bad method name."""
        from uacpy.core.environment import SoundSpeedProfile
        flat = SoundSpeedProfile.from_isovelocity(100.0, 1500.0)
        with pytest.raises(ConfigurationError, match='interpolation method'):
            call(flat)


class TestSoundSpeedProfileExtendTo:
    """``SoundSpeedProfile.extend_to(z_max)`` is the canonical alignment
    hook used by every env writer. Must extend OR truncate so that
    ``ssp.depths[-1] == z_max`` exactly."""

    def _profile(self, depths, speeds):
        from uacpy.core.environment import SoundSpeedProfile
        return SoundSpeedProfile(
            depths=np.asarray(depths, dtype=float),
            sound_speed=np.asarray(speeds, dtype=float).reshape(-1, 1)
        )

    def test_noop_when_depth_max_equals_deepest(self):
        ssp = self._profile([0, 100, 200], [1500, 1490, 1485])
        assert ssp.extend_to(200.0) is ssp

    def test_extend_with_constant_extrapolation(self):
        out = self._profile([0, 100], [1500, 1490]).extend_to(300.0)
        assert out.depths[-1] == 300.0
        assert out.sound_speed[-1, 0] == 1490.0

    def test_truncate_with_linear_interpolation(self):
        out = self._profile([0, 100, 200], [1500, 1490, 1480]).extend_to(150.0)
        assert out.depths[-1] == 150.0
        assert out.sound_speed[-1, 0] == pytest.approx(1485.0)
        assert (out.depths <= 150.0).all()

    def test_truncate_then_extend_round_trip(self):
        ssp = self._profile([0, 100, 200], [1500, 1490, 1480])
        out = ssp.extend_to(150.0).extend_to(150.0)
        assert out.depths[-1] == 150.0
        assert out.sound_speed[-1, 0] == pytest.approx(1485.0)

    def test_noop_under_floating_point_drift(self):
        """``extend_to`` is a no-op when the requested depth matches the
        deepest sample to within a small relative tolerance — a 1-ulp
        drift (from e.g. a round trip through I/O) must not rewrite the
        bottom sample."""
        ssp = self._profile([0, 100, 200], [1500, 1490, 1485])
        # Smallest perturbation that survives a few arithmetic ops:
        perturbed = 200.0 + 1e-12
        out = ssp.extend_to(perturbed)
        assert out is ssp

    def test_truncation_snaps_a_sample_inside_the_readers_last_point_window(self):
        """``misc/sspMod.f90:353`` ends a medium's SSP block at the first
        sample within ``AT_LAST_SSP_POINT_EPS`` (1.19e-5 m) of the declared
        medium depth. Truncating beside such a sample emits two rows metres
        apart in index and microns apart in depth; the reader takes the first
        as the end of the block and consumes the second as the bottom-option
        record. The sample has to *move* onto the target instead — the same
        rule the near-miss branch applies when no truncation is needed."""
        ssp = self._profile([0, 50, 99.999995, 150, 200],
                            [1500, 1495, 1490, 1485, 1480])
        out = ssp.extend_to(100.0)
        assert out.depths.tolist() == [0.0, 50.0, 100.0]
        assert out.sound_speed[-1, 0] == pytest.approx(1490.0)
        assert float(np.min(np.diff(out.depths))) > 1.1920929e-05

    def test_the_written_deck_ends_the_block_once(self):
        """The consequence the snap exists for, read off the deck the AT
        writer produces: one last SSP row at the medium depth, not two."""
        import io
        from uacpy.io.oalib_writer import write_ssp_section
        ssp = self._profile([0, 50, 99.999995, 150, 200],
                            [1500, 1495, 1490, 1485, 1480])
        env = uacpy.Environment(name='snap', bathymetry=100.0, ssp=ssp,
                                bottom=1800.0)
        buf = io.StringIO()
        write_ssp_section(buf, env, 100.0, ssp_topopt='C')
        depths = [float(line.split()[0]) for line in
                  buf.getvalue().splitlines()[1:] if line.strip()]
        assert depths == [0.0, 50.0, 100.0]

    def test_an_ordinary_truncation_interpolates_a_new_sample(self):
        """The discriminating half: when the deepest surviving sample is a
        real distance above the target, the final row is still interpolated
        rather than dragged down onto it."""
        out = self._profile([0, 100, 200], [1500, 1490, 1480]).extend_to(150.0)
        assert out.depths.tolist() == [0.0, 100.0, 150.0]
        assert out.sound_speed[-1, 0] == pytest.approx(1485.0)

    def test_the_source_profile_is_untouched(self):
        ssp = self._profile([0, 50, 99.999995, 150, 200],
                            [1500, 1495, 1490, 1485, 1480])
        ssp.extend_to(100.0)
        assert ssp.depths[2] == pytest.approx(99.999995)
        assert ssp.depths.size == 5

    def test_a_range_dependent_profile_snaps_every_column(self):
        from uacpy.core.environment import SoundSpeedProfile
        ssp = SoundSpeedProfile(
            depths=np.array([0.0, 50.0, 99.999995, 150.0]),
            sound_speed=np.array([[1500.0, 1502.0], [1495.0, 1497.0],
                           [1490.0, 1492.0], [1485.0, 1487.0]]),
            ranges=np.array([0.0, 5000.0]))
        out = ssp.extend_to(100.0)
        assert out.depths.tolist() == [0.0, 50.0, 100.0]
        assert out.sound_speed[-1].tolist() == [1490.0, 1492.0]
        assert out.ranges.tolist() == [0.0, 5000.0]


class TestSoundSpeedProfileCopiesKeepTheFormula:
    """``formula`` records which seawater equation built ``data``; the deep
    extension in ``uacpy.data.sound_speed`` reads it to continue the column
    under the same equation. Every copy a slicer returns carries it, as
    ``collapse`` and ``extend_to`` do."""

    @staticmethod
    def _profile(range_dependent):
        if range_dependent:
            return SoundSpeedProfile(
                depths=[0.0, 50.0, 100.0], ranges=[0.0, 1000.0],
                sound_speed=[[1500.0, 1510.0], [1495.0, 1505.0], [1490.0, 1500.0]],
                formula='delgrosso')
        return SoundSpeedProfile(
            depths=[0.0, 50.0, 100.0], sound_speed=[1500.0, 1495.0, 1490.0],
            formula='delgrosso')

    @pytest.mark.parametrize('slicer', [
        lambda p: p.at(depth=10.0),
        lambda p: p.eval(depth=10.0),
        lambda p: p.isel(depth=1),
        lambda p: p.at(range=0.0),
        lambda p: p.extend_to(200.0),
    ], ids=['at-depth', 'eval-depth', 'isel-depth', 'at-range', 'extend_to'])
    def test_a_one_dimensional_copy_carries_the_formula(self, slicer):
        assert slicer(self._profile(False)).formula == 'delgrosso'

    @pytest.mark.parametrize('slicer', [
        lambda p: p.at(range=0.0),
        lambda p: p.eval(range=500.0),
        lambda p: p.isel(range=1),
        lambda p: p.at(depth=10.0, range=0.0),
        lambda p: p.eval(depth=10.0, range=500.0),
        lambda p: p.isel(depth=1, range=0),
        lambda p: p.collapse_range(),
        lambda p: p.extend_to(200.0),
    ], ids=['at-range', 'eval-range', 'isel-range', 'at-both', 'eval-both',
            'isel-both', 'collapse', 'extend_to'])
    def test_a_two_dimensional_copy_carries_the_formula(self, slicer):
        assert slicer(self._profile(True)).formula == 'delgrosso'

    def test_a_literal_profile_stays_literal(self):
        ssp = SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1490.0])
        assert ssp.at(depth=10.0).formula is None


class TestSingleNodeRangesTravelsThroughSspSlicing:
    """A single-node ``ranges`` is a coordinate at that range —
    ``env.max_range`` reads it — so every SSP slice of a single-column
    profile carries it, the rule ``Bottom.collapse_range`` states for the
    same case."""

    def _ssp(self):
        return SoundSpeedProfile(depths=[0.0, 50.0, 100.0],
                                 sound_speed=[[1500.0], [1490.0], [1495.0]],
                                 ranges=[5000.0])

    def test_a_depth_only_slice_keeps_env_max_range(self):
        env = Environment(ssp=self._ssp().at(depth=50.0), bathymetry=100.0)
        assert env.range_max == pytest.approx(5000.0, rel=1e-12)

    @pytest.mark.parametrize('slicer', [
        lambda s: s.at(depth=50.0),
        lambda s: s.at(range=5000.0),
        lambda s: s.eval(depth=25.0),
        lambda s: s.isel(depth=0),
        lambda s: s.isel(range=0),
    ], ids=['at_depth', 'at_range', 'eval_depth', 'isel_depth',
            'isel_range'])
    def test_each_slice_keeps_the_single_node_ranges(self, slicer):
        out = slicer(self._ssp())
        assert out.ranges is not None
        assert float(out.ranges[0]) == pytest.approx(5000.0, rel=1e-12)

    def test_collapsing_a_range_dependent_profile_drops_ranges(self):
        """Pinning the range axis of a multi-column profile collapses it, so
        the result carries no ranges — the ``Bottom.collapse_range('r0')``
        counterpart."""
        rd = SoundSpeedProfile(depths=[0.0, 100.0],
                               sound_speed=[[1500.0, 1510.0], [1490.0, 1505.0]],
                               ranges=[0.0, 5000.0])
        assert rd.at(range=5000.0).ranges is None
        assert rd.isel(range=1).ranges is None


class TestTheSeaSurfaceUndersamplingWarningNamesTheNominalPeak:
    """``generate_sea_surface`` compares the grid's Nyquist wavenumber against
    ``2 * k0``, with ``k0`` built from M&C's nominal ``omega_p = g/W``
    (13.1.11). The code comment says "nominal"; the warning text dropped the
    word and called ``k0`` "the Pierson-Moskowitz peak", which it is not — the
    spectrum ``S ~ omega^-5 exp(-beta (omega_p/omega)^4)`` peaks below it, so
    the guard's margin is wider than the sentence implied. The threshold is a
    calibration and is unchanged; only the sentence is."""

    BETA = 0.74

    def test_the_true_spectral_peak_sits_below_the_nominal_one(self):
        # Stationary point of omega^-5 exp(-beta (w0/w)^4): w^4 = 4*beta/5*w0^4.
        ratio = (4.0 * self.BETA / 5.0) ** 0.25
        assert ratio == pytest.approx(0.8772, abs=5e-5)
        # omega -> k goes as omega^2 under the deep-water dispersion.
        assert ratio ** 2 == pytest.approx(0.7694, abs=5e-5)

    def test_the_two_times_factor_is_really_two_point_six_true_peaks(self):
        # The size of the overstatement, which is why the word matters.
        assert 2.0 / (4.0 * self.BETA / 5.0) ** 0.5 == pytest.approx(2.599,
                                                                     abs=5e-4)

    def test_the_true_peak_is_a_maximum_of_the_spectrum(self):
        # Not merely a stationary point: the discriminating check that the
        # ratio above is the peak and the nominal omega_p is not.
        w0 = 1.0

        def S(w):
            return w ** -5 * np.exp(-self.BETA * (w0 / w) ** 4)

        w_true = (4.0 * self.BETA / 5.0) ** 0.25 * w0
        assert S(w_true) > S(w0)
        assert S(w_true) > S(w_true * 1.01)
        assert S(w_true) > S(w_true * 0.99)

    def test_the_warning_calls_the_threshold_quantity_nominal(self):
        from uacpy.core.altimetry import generate_sea_surface
        # 32 samples over 4 km is a 129 m step against the 18 m that 8
        # samples per 144 m nominal peak wavelength (15 m/s) want.
        with pytest.warns(UserWarning, match='nominal') as rec:
            generate_sea_surface(4000.0, wind_speed_19_5m_kn=30.0, n_points=32,
                                 rng=np.random.default_rng(1))
        message = str(rec[0].message)
        assert 'omega_p = g/W' in message
        assert 'the *nominal* Pierson-Moskowitz peak' in message

    def test_a_grid_that_resolves_the_peak_stays_silent(self):
        # The far side of the threshold: 8 samples per 64 m peak wavelength
        # over 4 km is 501 points at 10 m/s.
        from uacpy.core.altimetry import generate_sea_surface
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            generate_sea_surface(4000.0, wind_speed_19_5m_kn=20.0, n_points=501,
                                 rng=np.random.default_rng(1))


class TestAMackenzieProfileIsExtendedUnderMackenzie:
    """``SoundSpeedProfile.from_temperature_salinity`` stamps ``formula='mackenzie'`` and
    ``uacpy.data.extend_ssp_below_data`` reads that stamp, so the deep
    extension continues the column under the equation that built it. Before
    the stamp the column was continued under TEOS-10 (the ``None`` default),
    which sits 0.35 m/s below Mackenzie at 8.8 km from a 5.5 km column."""

    _Z = np.linspace(0.0, 5500.0, 56)
    _T = np.where(_Z < 1000.0, 15.0 - 0.013 * _Z, 2.0)
    _S = np.full(_Z.shape, 35.0)

    def _mackenzie_profile(self):
        # formula= is explicit now: the constructor no longer pins one
        # equation in its name, so the default is the package default
        # (TEOS-10) and Mackenzie is asked for.
        return SoundSpeedProfile.from_temperature_salinity(
            self._Z, self._T, self._S, formula='mackenzie')

    def test_the_constructor_stamps_the_formula_it_was_given(self):
        assert self._mackenzie_profile().formula == 'mackenzie'

    def test_the_extension_matches_mackenzie_at_the_seafloor(self):
        from uacpy.core.acoustics import sound_speed_mackenzie
        from uacpy.data import extend_ssp_below_data
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            extended = extend_ssp_below_data(self._mackenzie_profile(), 8800.0)
        # The extension inverts an effective temperature from the deepest
        # sample at S = 35, which is exactly this column's 2 °C, so the
        # continued value is Mackenzie at (2 °C, 35, 8800 m) itself.
        reference = float(sound_speed_mackenzie(temperature=2.0, salinity=35.0,
                                     depth=8800.0))
        assert abs(float(extended.sound_speed[-1, 0]) - reference) < 0.05

    def test_the_same_numbers_without_the_stamp_continue_under_teos10(self):
        from uacpy.core.acoustics import sound_speed_mackenzie
        from uacpy.data import extend_ssp_below_data
        stamped = self._mackenzie_profile()
        literal = SoundSpeedProfile(depths=stamped.depths,
                                    sound_speed=stamped.sound_speed.copy())
        assert literal.formula is None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            extended = extend_ssp_below_data(literal, 8800.0)
        reference = float(sound_speed_mackenzie(temperature=2.0, salinity=35.0,
                                     depth=8800.0))
        assert abs(float(extended.sound_speed[-1, 0]) - reference) > 0.2


class TestTheSeaSurfaceResolutionRuleIsTheWarningsBoundary:
    """``generate_sea_surface`` sizes and warns by one rule,
    ``sea_surface_n_points``: 8 samples per nominal peak wavelength
    ``2*pi*U**2/g``, at least 500, at most 200 000 (capped with a warning),
    and 500 without a warning for a calm sea (U <= 0.5 m/s), ``g`` the
    standard gravity. At 10 km and 10 m/s that is 1250 points: 1250 is
    quiet, 1249 warns. The winds below
    are the formula's m/s, passed converted to the knots the call takes."""

    @staticmethod
    def _messages(rmax, wind, n_points=None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            surf = uacpy.generate_sea_surface(
                rmax, wind_speed_19_5m_kn=uacpy.units.mps_to_knots(wind), n_points=n_points,
                rng=np.random.default_rng(0))
        return surf, ' '.join(str(w.message) for w in caught)

    def _warns(self, n_points):
        return 'aliases' in self._messages(10_000.0, 10.0, n_points)[1]

    @staticmethod
    def _rule(rmax, wind):
        """ceil(8 * R / lambda_p) + 1, lambda_p = 2*pi*U**2/g."""
        from uacpy.core.constants import STANDARD_GRAVITY
        lambda_p = 2 * np.pi * wind ** 2 / STANDARD_GRAVITY
        return int(np.ceil(8 * rmax / lambda_p)) + 1

    def test_the_documented_rule_is_the_boundary(self):
        n = self._rule(10_000.0, 10.0)
        assert n == 1250
        assert not self._warns(n)
        assert self._warns(n - 1)

    def test_the_default_grid_is_the_rule_and_at_least_500(self):
        surf, text = self._messages(10_000.0, 10.0)
        assert surf.shape[0] == self._rule(10_000.0, 10.0)
        assert 'aliases' not in text
        assert uacpy.generate_sea_surface(
            1000.0, rng=np.random.default_rng(0)).shape[0] == 500

    def test_the_default_grid_is_capped_at_200000_with_a_warning(self):
        from uacpy.core.altimetry import SEA_SURFACE_MAX_POINTS
        from uacpy.core.constants import STANDARD_GRAVITY
        lambda_p = 2 * np.pi * 10.0 ** 2 / STANDARD_GRAVITY
        under, text = self._messages(199_998.5 * lambda_p / 8, 10.0)
        assert under.shape[0] == SEA_SURFACE_MAX_POINTS and 'cap' not in text
        over, text = self._messages(200_000.5 * lambda_p / 8, 10.0)
        assert over.shape[0] == SEA_SURFACE_MAX_POINTS
        assert 'cap' in text and 'aliases' in text

    def test_a_calm_sea_keeps_500_points_silently(self):
        calm, text = self._messages(10_000.0, 0.5)
        assert calm.shape[0] == 500 and text == ''
        breeze, text = self._messages(10_000.0, 0.51)
        assert breeze.shape[0] == 200_000 and 'cap' in text


class TestTheProfileAnswersItsSoundSpeedAtADepth:
    """``SoundSpeedProfile.sound_speed_at``: the column at ``range`` of a
    range-dependent profile, interpolated in depth by ``method``."""

    @staticmethod
    def _profile():
        return SoundSpeedProfile(depths=[0.0, 100.0],
                                 sound_speed=[[1500.0, 1520.0],
                                              [1480.0, 1500.0]],
                                 ranges=[0.0, 1000.0])

    def test_linear_in_range_and_depth(self):
        c = self._profile().sound_speed_at([50.0], range=500.0)
        assert c.tolist() == [1500.0]

    def test_nearest_picks_the_stored_samples(self):
        c = self._profile().sound_speed_at([60.0], range=900.0,
                                           method='nearest')
        assert c.tolist() == [1500.0]

    def test_a_range_independent_profile_ignores_the_range(self):
        p = SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1480.0)])
        assert p.sound_speed_at([0.0, 100.0], range=1e6).tolist() == [
            1500.0, 1480.0]


#: The linearised North Atlantic profile, depths (m) and speeds (m/s), of
#: Jensen et al., Computational Ocean Acoustics, Table 1.1, p.42.
NORTH_ATLANTIC = ([0.0, 300.0, 1200.0, 2000.0, 5000.0],
                  [1522.0, 1501.0, 1514.0, 1496.0, 1545.0])


def _munk():
    ssp = SoundSpeedProfile.from_munk(5000.0)
    return ssp.depths, ssp.sound_speed[:, 0]


def _values(record):
    return dataclasses.astuple(record)


class TestTheDiagnosticsOfAProfileColumn:
    """``ssp_diagnostics`` on plain arrays, against closed forms and the
    worked profiles of the texts."""

    def test_the_munk_axis_and_layer(self):
        z, c = _munk()
        d = ssp_diagnostics(z, c, seafloor_depth=5000.0)
        assert d.axis_depth == pytest.approx(1300.0, abs=1e-9)
        assert d.axis_sound_speed == pytest.approx(1500.0, abs=1e-9)
        assert d.sonic_layer_depth == pytest.approx(0.0, abs=1e-9)
        assert d.layer_sound_speed == pytest.approx(
            1500.0 * (1.0 + 0.00737 * (np.e ** 2 - 3.0)), rel=1e-12)
        assert d.surface_duct_cutoff is None

    def test_the_munk_critical_depth_is_its_lambert_w_root(self):
        z, c = _munk()
        d = ssp_diagnostics(z, c, seafloor_depth=5000.0)
        a = np.e ** 2 - 2.0
        z_c = 1300.0 + 650.0 * (a + lambertw(-np.exp(-a)).real)
        assert d.critical_depth == pytest.approx(z_c, abs=0.01)
        assert d.depth_excess == pytest.approx(5000.0 - d.critical_depth)

    def test_the_north_atlantic_cz_range_is_jensens(self):
        d = ssp_diagnostics(*NORTH_ATLANTIC, seafloor_depth=5000.0)
        # JKPS Eq. 1.34 per segment from the layer (1522 m/s at the surface)
        # to the critical depth.
        c_v = 1522.0
        speeds = [1522.0, 1501.0, 1514.0, 1496.0]
        depths = [0.0, 300.0, 1200.0, 2000.0]
        s = [np.sqrt(1.0 - (v / c_v) ** 2) for v in speeds]
        total = 0.0
        for k in range(3):
            g = (speeds[k + 1] - speeds[k]) / (depths[k + 1] - depths[k])
            total += c_v / abs(g) * abs(s[k] - s[k + 1])
        g_last = 49.0 / 3000.0
        total += c_v / g_last * abs(s[3] - 0.0)
        assert d.convergence_zone_range == pytest.approx(2.0 * total,
                                                         rel=1e-9)
        assert abs(d.convergence_zone_range - 65.9e3) <= 100.0
        assert d.critical_depth == pytest.approx(2000.0 + 26.0 / (49.0 / 3000.0),
                                                 rel=1e-12)

    def test_the_mediterranean_cz_range_is_jensens(self):
        d = ssp_diagnostics([0.0, 100.0, 2500.0], [1540.0, 1510.0, 1550.0])
        s1 = np.sqrt(1.0 - (1510.0 / 1540.0) ** 2)
        assert d.convergence_zone_range == pytest.approx(
            2.0 * 1540.0 * s1 * (1.0 / 0.3 + 2400.0 / 40.0), rel=1e-9)
        assert abs(d.convergence_zone_range - 38.2e3) <= 200.0

    def test_a_linear_duct_cutoff_is_ainslies_closed_form(self):
        d = ssp_diagnostics([0.0, 60.0, 300.0], [1500.0, 1500.96, 1490.0])
        expected = (9 * 1500.0 / 8) * np.sqrt(1500.0 / 0.016) / 120.0 ** 1.5
        assert d.surface_duct_cutoff == pytest.approx(expected, rel=1e-3)
        assert d.sonic_layer_depth == 60.0

    def test_etters_thirty_metre_layer(self):
        d = ssp_diagnostics([0.0, 30.0, 200.0],
                            [1500.0, 1500.0 + 0.0172 * 30.0, 1490.0])
        assert d.surface_duct_cutoff == pytest.approx(1070.0, rel=0.01)

    def test_a_flat_mixed_layer_has_no_duct(self):
        d = ssp_diagnostics([0.0, 25.0, 60.0, 200.0],
                            [1525.0, 1525.0, 1490.0, 1490.0],
                            seafloor_depth=200.0)
        assert d.sonic_layer_depth == 25.0
        assert d.layer_sound_speed == 1525.0
        assert (d.axis_depth, d.axis_sound_speed) == (60.0, 1490.0)
        assert d.surface_duct_cutoff is None
        assert d.critical_depth is None
        assert d.depth_excess is None
        assert d.convergence_zone_range is None

    def test_an_isovelocity_profile_has_no_channel(self):
        d = ssp_diagnostics([0.0, 100.0], [1500.0, 1500.0])
        assert (d.axis_depth, d.sonic_layer_depth) == (0.0, 0.0)
        assert d.surface_duct_cutoff is None
        assert d.critical_depth is None
        assert d.depth_excess is None
        assert d.convergence_zone_range is None
        assert d.seafloor_depth is None

    def test_an_axis_at_the_surface_has_no_critical_depth(self):
        d = ssp_diagnostics([0.0, 500.0, 3000.0], [1450.0, 1460.0, 1500.0])
        assert d.axis_depth == 0.0
        assert d.critical_depth is None
        assert d.convergence_zone_range is None

    def test_a_seafloor_above_the_critical_depth_gives_no_cz(self):
        d = ssp_diagnostics(*NORTH_ATLANTIC, seafloor_depth=3000.0)
        assert d.critical_depth is None
        assert d.depth_excess is None
        assert d.convergence_zone_range is None

    def test_a_seafloor_above_the_axis_reads_only_the_water_above_it(self):
        z, c = _munk()
        d = ssp_diagnostics(z, c, seafloor_depth=1000.0)
        assert d.axis_depth == 1000.0
        assert d.critical_depth is None
        assert d.seafloor_depth == 1000.0

    def test_a_profile_starting_below_the_surface_reads_as_held_to_zero(self):
        below = ssp_diagnostics([10.0, 500.0, 3000.0],
                                [1520.0, 1490.0, 1540.0])
        held = ssp_diagnostics([0.0, 10.0, 500.0, 3000.0],
                               [1520.0, 1520.0, 1490.0, 1540.0])
        assert _values(below) == _values(held)

    def test_a_profile_starting_above_the_surface_reads_from_zero(self):
        above = ssp_diagnostics([-10.0, 40.0, 3000.0],
                                [1510.0, 1500.0, 1540.0])
        from_zero = ssp_diagnostics([0.0, 40.0, 3000.0],
                                    [1508.0, 1500.0, 1540.0])
        assert _values(above) == pytest.approx(_values(from_zero))

    def test_a_critical_depth_on_a_node_is_that_node(self):
        d = ssp_diagnostics([0.0, 500.0, 1500.0, 3000.0],
                            [1520.0, 1490.0, 1520.0, 1550.0])
        assert d.critical_depth == 1500.0

    def test_one_sample_is_a_record_with_nothing_derived(self):
        d = ssp_diagnostics([0.0], [1500.0])
        assert (d.axis_depth, d.axis_sound_speed) == (0.0, 1500.0)
        assert (d.sonic_layer_depth, d.layer_sound_speed) == (0.0, 1500.0)
        assert d.surface_duct_cutoff is None
        assert d.critical_depth is None
        assert d.depth_excess is None
        assert d.convergence_zone_range is None

    @pytest.mark.parametrize('z, c, code, parameter', [
        ([0, 10], [1500, 1500, 1500], 'ssp.shape_mismatch', 'sound_speed'),
        ([[0, 10], [20, 30]], [[1500, 1500], [1500, 1500]],
         'ssp.shape_mismatch', 'depths'),
        ([0, 'x'], [1500, 1500], 'value.not_a_number', 'depths'),
        ([0, 10], [1500, 1500 + 1j], 'value.complex', 'sound_speed'),
        ([0, 10], [1500, -1], 'value.not_positive', 'sound_speed'),
        ([0, 10], [1500, np.nan], 'value.not_finite', 'sound_speed'),
        ([0, 100, np.inf], [1500, 1490, 1500], 'value.not_finite', 'depths'),
        ([0, np.nan, 100], [1500, 1490, 1500], 'value.not_finite', 'depths'),
    ])
    def test_malformed_arrays_are_refused_naming_the_array(self, z, c, code,
                                                           parameter):
        with pytest.raises(ConfigurationError) as excinfo:
            ssp_diagnostics(z, c)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter

    @pytest.mark.parametrize('z, code', [([0, 10, 5], 'axis.not_increasing'),
                                         ([], 'axis.empty')])
    def test_depths_that_are_no_axis_are_refused(self, z, code):
        with pytest.raises(ConfigurationError) as excinfo:
            ssp_diagnostics(z, [1500] * len(z))
        assert excinfo.value.code == code
        assert excinfo.value.parameter == 'depths'

    @pytest.mark.parametrize('step', [np.nextafter(1500.0, 2000.0) - 1500.0,
                                      1e-12])
    def test_a_near_flat_segment_is_as_exact_as_a_flat_one(self, step):
        def read(step):
            cutoff = ssp_diagnostics(
                [0.0, 20.0, 50.0, 300.0],
                [1500.0, 1500.0 + step, 1500.5, 1490.0]).surface_duct_cutoff
            z, c = NORTH_ATLANTIC
            cz = ssp_diagnostics(
                sorted([*z, 600.0]), [*c[:2], 1501.0 + step, *c[2:]],
                seafloor_depth=5000.0).convergence_zone_range
            return cutoff, cz

        assert read(step) == pytest.approx(read(0.0), rel=1e-9)

    def test_a_non_positive_seafloor_is_refused(self):
        with pytest.raises(ConfigurationError) as excinfo:
            ssp_diagnostics([0.0, 100.0], [1500.0, 1490.0],
                            seafloor_depth=0.0)
        assert excinfo.value.code == 'value.not_positive'

    def test_the_record_round_trips_through_to_dict(self):
        z, c = _munk()
        d = ssp_diagnostics(z, c, seafloor_depth=5000.0)
        again = SSPDiagnostics.from_dict(d.to_dict())
        assert isinstance(again, SSPDiagnostics)
        assert _values(again) == _values(d)


class TestTheProfileAnswersItsDiagnosticsAtARange:
    """``SoundSpeedProfile.diagnostics``: the record of the column at
    ``range`` of a range-dependent profile."""

    @staticmethod
    def _two_casts():
        z, a = (np.array(values) for values in NORTH_ATLANTIC)
        return SoundSpeedProfile(depths=z,
                                 sound_speed=np.column_stack([a, a + 4.0]),
                                 ranges=np.array([0.0, 10e3]))

    def test_a_range_dependent_profile_needs_a_range(self):
        with pytest.raises(ConfigurationError) as excinfo:
            self._two_casts().diagnostics()
        assert excinfo.value.code == 'ssp.range_not_pinned'
        assert excinfo.value.parameter == 'range'

    @pytest.mark.parametrize('range_dependent', [True, False])
    @pytest.mark.parametrize('range_, code', [
        (np.nan, 'value.not_finite'), (np.inf, 'value.not_finite'),
        ('x', 'value.not_a_number'), (True, 'value.not_a_number')])
    def test_a_range_that_is_not_one_finite_number_is_refused(
            self, range_dependent, range_, code):
        p = (self._two_casts() if range_dependent
             else SoundSpeedProfile.from_munk(5000.0))
        with pytest.raises(ConfigurationError) as excinfo:
            p.diagnostics(range=range_)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == 'range'
        assert str(excinfo.value).startswith('SoundSpeedProfile.diagnostics:')

    def test_the_column_read_between_casts_is_the_interpolated_one(self):
        p = self._two_casts()
        column = p.eval(range=5e3)
        expected = ssp_diagnostics(column.depths, column.sound_speed[:, 0])
        assert (dataclasses.astuple(p.diagnostics(range=5e3))
                == dataclasses.astuple(expected))

    def test_a_range_independent_profile_ignores_the_range(self):
        p = SoundSpeedProfile.from_munk(5000.0)
        assert (p.diagnostics(range=1e6).critical_depth
                == p.diagnostics().critical_depth)


class TestFromTemperatureSalinityTakesTheWaterRule:
    """``from_temperature_salinity`` takes each property as a single value,
    an array of exactly the shape of ``depths``, or ``(depth, value)`` pairs
    of shape ``(M, 2)``; with no ``depths`` it builds on the union of the
    pairs' depths. Any other array is refused."""

    T = [(0.0, 22.0), (60.0, 12.0), (200.0, 10.0)]
    S = [(0.0, 35.5), (300.0, 34.6)]

    def test_pairs_build_on_the_union_of_their_depths(self):
        ssp = SoundSpeedProfile.from_temperature_salinity(
            None, self.T, self.S, formula='mackenzie')
        z = np.array([0.0, 60.0, 200.0, 300.0])
        np.testing.assert_array_equal(ssp.depths, z)
        from uacpy.acoustics import sound_speed_mackenzie
        want = sound_speed_mackenzie(np.interp(z, *np.array(self.T).T),
                                     np.interp(z, *np.array(self.S).T),
                                     depth=z)
        np.testing.assert_array_equal(ssp.sound_speed[:, 0], want)

    @pytest.mark.parametrize('formula', ['teos10', 'unesco'])
    def test_a_temperature_in_kelvin_is_refused_naming_the_unit(self,
                                                               formula):
        """A temperature in kelvin drives these equations to a negative
        speed, which no profile holds: the refusal names the equation and
        the unit to give, not only that the speeds are not positive."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ConfigurationError,
                               match=rf"from_temperature_salinity: "
                                     rf"formula='{formula}' gives a sound "
                                     rf"speed of -\d") as info:
                SoundSpeedProfile.from_temperature_salinity(
                    [0.0, 50.0], [288.0, 285.0], 35.0, formula=formula)
        assert 'temperature in °C' in info.value.remediation

    def test_a_profile_record_builds_like_its_pairs(self):
        """The record a law hands back (``law.temperature``) is read as the
        pairs it holds."""
        from uacpy.core._water import WaterProfile
        record = SoundSpeedProfile.from_temperature_salinity(
            None, WaterProfile(*np.array(self.T).T), self.S,
            formula='mackenzie')
        pairs = SoundSpeedProfile.from_temperature_salinity(
            None, self.T, self.S, formula='mackenzie')
        np.testing.assert_array_equal(record.depths, pairs.depths)
        np.testing.assert_array_equal(record.sound_speed, pairs.sound_speed)

    def test_the_three_forms_mix_on_given_depths(self):
        z = np.array([0.0, 30.0, 100.0])
        mixed = SoundSpeedProfile.from_temperature_salinity(
            z, self.T, 35.0, formula='mackenzie')
        arrays = SoundSpeedProfile.from_temperature_salinity(
            z, np.interp(z, *np.array(self.T).T), np.full(3, 35.0),
            formula='mackenzie')
        np.testing.assert_array_equal(mixed.sound_speed, arrays.sound_speed)

    def test_no_depths_and_no_pairs_is_refused(self):
        with pytest.raises(ConfigurationError,
                           match='no property is given as .depth, value. '
                                 'pairs'):
            SoundSpeedProfile.from_temperature_salinity(None, 10.0, 35.0)

    def test_an_unused_latitude_is_announced_in_this_calls_name(self):
        """Mackenzie is stated in depth: a latitude= is announced as not
        used, naming the call the user made, once."""
        with recorded_warnings() as rec:
            SoundSpeedProfile.from_temperature_salinity(
                [0.0, 100.0], 12.0, 35.0, formula='mackenzie', latitude=46.0)
        said = [str(w.message) for w in rec]
        assert len(said) == 1
        assert said[0].startswith('SoundSpeedProfile.from_temperature_'
                                  'salinity: latitude=46.0 is not used')

    def test_a_z_up_depth_axis_is_refused_in_either_order(self):
        """Depths are metres, positive down: a z-up cast is refused naming
        this call, whether listed from the surface (0 … -200) or from the
        bottom (-200 … 0, which is increasing); a cast from 0 m down is
        built."""
        z = np.linspace(0.0, 200.0, 11)
        for depths in (-z, -z[::-1], [0.0, -1e-9]):
            with pytest.raises(ConfigurationError,
                               match=r'from_temperature_salinity: depths '
                                     r'must be non-negative'):
                SoundSpeedProfile.from_temperature_salinity(
                    depths, 12.0, 35.0)
        assert SoundSpeedProfile.from_temperature_salinity(
            z, 12.0, 35.0).depths[0] == 0.0

    @pytest.mark.parametrize('temperature', [
        [10.0, 9.0, 8.0], [10.0], [[10.0], [9.0]], [[10.0, 9.0, 8.0]]],
        ids=['one long', 'one element', 'a column', 'three columns'])
    def test_an_array_neither_values_nor_pairs_is_refused(self, temperature):
        with pytest.raises(ConfigurationError,
                           match=r'temperature has shape .*, and the depth it '
                                 r'is evaluated at has shape \(2,\)') as e:
            SoundSpeedProfile.from_temperature_salinity(
                [0.0, 50.0], temperature, 35.0)
        assert '(depth, value) pairs of shape (M, 2)' in str(e.value)

    def test_malformed_pairs_are_refused(self):
        with pytest.raises(ConfigurationError,
                           match='the depths of the temperature pairs must be '
                                 'non-negative'):
            SoundSpeedProfile.from_temperature_salinity(
                None, [(-5.0, 22.0), (60.0, 12.0)], 35.0)
        with pytest.raises(ConfigurationError, match='strictly increasing'):
            SoundSpeedProfile.from_temperature_salinity(
                [0.0, 50.0], [(60.0, 22.0), (0.0, 12.0)], 35.0)

    def test_an_array_of_the_depths_shape_is_one_value_per_depth(self):
        from uacpy.acoustics import sound_speed_mackenzie
        ssp = SoundSpeedProfile.from_temperature_salinity(
            [0.0, 50.0], [10.0, 9.0], [35.0, 34.0], formula='mackenzie')
        np.testing.assert_array_equal(
            ssp.sound_speed[:, 0],
            [sound_speed_mackenzie(10.0, 35.0, depth=0.0),
             sound_speed_mackenzie(9.0, 34.0, depth=50.0)])


# ── SoundSpeedProfile axes, queries and extension; the sea surface generator ──

def test_ssp_depth_must_be_strictly_increasing():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        SoundSpeedProfile.from_pairs([(0, 1500), (10, 1490), (5, 1495)])


def test_ssp_ranges_must_be_strictly_increasing():
    depths = np.array([0.0, 100.0])
    data = np.array([[1500.0, 1490.0, 1500.0], [1480.0, 1470.0, 1480.0]])
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        SoundSpeedProfile(
            depths=depths, sound_speed=data,
            ranges=np.array([0.0, 5000.0, 3000.0]),
        )


def test_ssp_duplicate_depths_rejected():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        SoundSpeedProfile.from_pairs([(0, 1500), (10, 1490), (10, 1480)])


def test_a_z_up_depth_axis_is_refused_naming_positive_down():
    """Depths are metres, positive down: samples all at or above 0 m, some
    above it — a z-up cast listed from the surface (0 … -200) or from the
    bottom (-200 … 0) — are refused naming the convention. A profile that
    starts above 0 m and runs below it is kept as given (an Acoustics
    Toolbox deck's first depth is its top boundary, misc/sspMod.f90:355),
    and so is one from 0 m down: the boundary is pinned on both sides."""
    z = np.linspace(0.0, 200.0, 11)
    c = 1500.0 + 0.05 * z
    for depths, speeds in ((-z, c), (-z[::-1], c[::-1]),
                           ([-1.0, 0.0], [1500.0, 1500.0])):
        with pytest.raises(ConfigurationError,
                           match=r'every sample is at or above the sea '
                                 r'surface \(-\S+ to 0 m\); depths are '
                                 r'metres, positive down'):
            SoundSpeedProfile(depths=depths, sound_speed=speeds)
    for depths in ([-1.0, 1e-6], [-200.0, 200.0], [0.0, 1.0], [0.0]):
        ssp = SoundSpeedProfile(depths=depths,
                                sound_speed=np.full(len(depths), 1500.0))
        np.testing.assert_array_equal(ssp.depths, depths)


def test_ssp_eval_interpolates_off_grid_range():
    ssp = SoundSpeedProfile.from_2d(
        depths=np.array([0.0, 100.0]),
        ranges=np.array([0.0, 4_000.0, 10_000.0]),
        matrix=np.array([[1500.0, 1490.0, 1480.0],
                         [1480.0, 1470.0, 1460.0]])
    )
    sliced = ssp.eval(range=2_000.0)
    assert sliced.sound_speed[0, 0] == pytest.approx(1495.0)
    assert sliced.sound_speed[1, 0] == pytest.approx(1475.0)


def test_ssp_eval_clamps_beyond_last_range():
    ssp = SoundSpeedProfile.from_2d(
        depths=np.array([0.0, 100.0]),
        ranges=np.array([0.0, 4_000.0]),
        matrix=np.array([[1500.0, 1490.0], [1480.0, 1470.0]])
    )
    sliced = ssp.eval(range=10_000.0)
    assert sliced.sound_speed[0, 0] == pytest.approx(1490.0)
    assert sliced.sound_speed[1, 0] == pytest.approx(1470.0)


def test_generate_sea_surface_rejects_nonpositive_range():
    from uacpy import generate_sea_surface
    for bad in (0.0, -100.0):
        with pytest.raises(ConfigurationError, match="rmax"):
            generate_sea_surface(bad)


@pytest.mark.parametrize('n_points, rows', [(600.9, None), (True, None),
                                            (600.0, 600), (600, 600)])
def test_generate_sea_surface_takes_a_whole_point_count_as_given(n_points,
                                                                 rows):
    # A count is used as given: 600.9 is refused, not truncated to 600 rows.
    from uacpy import generate_sea_surface
    if rows is None:
        with pytest.raises(ConfigurationError) as excinfo:
            generate_sea_surface(1000.0, 20.0, n_points=n_points)
        assert excinfo.value.code == 'count.not_whole'
    else:
        assert generate_sea_surface(1000.0, 20.0,
                                    n_points=n_points).shape == (rows, 2)


def test_sound_speed_at_warns_on_extrapolation():
    """Depths outside the (bathymetry-extended) SSP are constant-extrapolated
    with a UserWarning, not silently."""
    ssp = SoundSpeedProfile(depths=[0, 50, 100], sound_speed=[1500, 1490, 1480])
    env = Environment(ssp=ssp, bathymetry=200.0)  # SSP extended to 200 m
    with pytest.warns(UserWarning, match="constant-extrapolated"):
        assert float(env.ssp.sound_speed_at(250)[0]) == 1480.0
    with pytest.warns(UserWarning, match="constant-extrapolated"):
        assert float(env.ssp.sound_speed_at(-10)[0]) == 1500.0
    # in-range query must not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        env.ssp.sound_speed_at(75)


class TestExtendToUsesTheReadersOwnEpsilon:
    """``misc/sspMod.f90:353`` ends a medium's SSP block at the first sample
    within ``100*EPSILON(1.0e0)`` = 1.1920929e-05 m of the declared medium depth.
    ``extend_to``'s own tolerance was ``rtol=atol=1e-9`` — 277× tighter at 42 m —
    so for any target in between it *appended* a second terminal row that the
    reader never reads as SSP: the next READ takes it as the bottom-option
    record, so ``BotOpt(1:1)`` became ``'4'`` and sigma became 1500 m. Kraken,
    Bellhop and Scooter all aborted, naming the boundary condition."""

    @staticmethod
    def _profile(last):
        return uacpy.core.SoundSpeedProfile.from_pairs(
            np.array([[0.0, 1500.0], [last, 1500.0]]))

    @pytest.mark.parametrize('delta', [5.1e-7, 1e-6, 5e-6, 1.1e-5])
    def test_a_target_inside_the_epsilon_never_appends(self, delta):
        """The defect was the *appended* row, so this is the assertion that
        matters at every delta inside the reader's window."""
        base = 42.299996
        out = self._profile(base).extend_to(base + delta)
        assert np.asarray(out.depths).size == 2, (
            f"appended a row {delta:g} m from the last sample — inside the "
            f"reader's 1.1920929e-05 m window, so it is never read as SSP and "
            f"the next READ takes it as the bottom-option record")

    @pytest.mark.parametrize('delta', [5.1e-7, 1e-6, 5e-6, 1.1e-5])
    def test_a_real_target_inside_the_window_moves_the_sample(self, delta):
        """Anything past float round-trip noise and inside the reader's window is
        a real request, so the last sample is moved onto it rather than left
        beside it — leaving it beside it is the defect."""
        base = 42.299996
        out = self._profile(base).extend_to(base + delta)
        assert float(np.asarray(out.depths)[-1]) == pytest.approx(
            base + delta, abs=1e-12)

    @pytest.mark.parametrize('delta', [0.0, 1e-12, 1e-9])
    def test_float_round_trip_noise_is_the_same_object(self, delta):
        """``env.depth`` round-tripped through I/O can be a few ulps off; that is
        the same request, not a re-alignment."""
        base = 42.299996
        ssp = self._profile(base)
        assert ssp.extend_to(base + delta) is ssp

    @pytest.mark.parametrize('delta', [2e-5, 1e-3, 6e-2])
    def test_a_target_outside_the_epsilon_appends(self, delta):
        base = 42.299996
        out = self._profile(base).extend_to(base + delta)
        assert np.asarray(out.depths).size == 3
        assert float(np.asarray(out.depths)[-1]) == pytest.approx(base + delta)

    def test_the_epsilon_is_the_fortran_one(self):
        from uacpy.core.deck_limits import AT_LAST_SSP_POINT_EPS
        assert AT_LAST_SSP_POINT_EPS == pytest.approx(1.1920929e-05, rel=1e-9)

    def test_a_snap_that_would_cross_the_previous_sample_raises(self):
        """The reader's window (1.19e-5 m) is wider than the legal minimum
        depth step (1e-6 m), so a downward snap can land the moved sample at
        or below ``depths[-2]``. The rebuilt profile goes through axis
        validation, so that case is a typed error — never a silently
        non-increasing depth axis."""
        ssp = uacpy.core.SoundSpeedProfile.from_pairs(
            np.array([[0.0, 1500.0], [10.0, 1500.0], [10.000002, 1500.0]]))
        with pytest.raises(ConfigurationError, match='strictly increasing'):
            ssp.extend_to(9.999999)

    def test_a_snap_inside_the_window_returns_a_valid_profile(self):
        ssp = uacpy.core.SoundSpeedProfile.from_pairs(
            np.array([[0.0, 1500.0], [10.0, 1500.0], [10.000002, 1500.0]]))
        out = ssp.extend_to(10.00001)
        assert np.all(np.diff(out.depths) > 0)
        assert float(out.depths[-1]) == pytest.approx(10.00001, abs=1e-12)
        assert out.n_depths == 3

    def test_an_exact_match_is_a_no_op(self):
        base = 42.299996
        out = self._profile(base).extend_to(base)
        assert np.asarray(out.depths).size == 2
        assert float(np.asarray(out.depths)[-1]) == pytest.approx(base)

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('depth', [87.499995, 1234.599995, 42.299996])
    def test_depths_inside_the_readers_window_run_end_to_end(self, depth):
        """These arrive naturally from a fetched bathymetry — about 1 in 8400
        arbitrary depths lands in the window."""
        from uacpy.models import Kraken, Scooter
        env = uacpy.core.Environment(
            name='eps', bathymetry=depth, ssp=1500.0,
            bottom=uacpy.core.BoundaryProperties(sound_speed=1800.0,
                                                 density=2.0, attenuation=0.5))
        src = uacpy.core.Source(depths=0.25 * depth, frequencies=200.0)
        rcv = uacpy.core.Receiver(depths=0.5 * depth, ranges=[1000.0, 2000.0])
        for model in (Kraken(verbose=False), Scooter(verbose=False)):
            tl = np.asarray(model.run(env, src, rcv).dB)
            assert np.isfinite(tl).all(), f"{model.model_name} returned {tl}"
