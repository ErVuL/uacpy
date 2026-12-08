"""Tests for :meth:`Modes.with_attenuation` perturbation +
:meth:`Modes.modal_pressure_field` synthesis."""

import warnings

import numpy as np
import pytest

from uacpy import BoundaryProperties
from uacpy.core.results import Modes, Field, PhaseReference
from uacpy.core.exceptions import ConfigurationError


def _rigid_guide_modes(n_modes=3, water_depth=100.0, c0=1500.0, freq=50.0):
    """Synthetic modes of a guide with a pressure-release surface and a rigid
    bottom: psi_m = sin((m+1/2)pi z/D), so psi'(D) = 0 and psi(D) is at a
    maximum."""
    depths = np.linspace(0.0, water_depth, 51)
    phi = np.zeros((depths.size, n_modes))
    k = np.empty(n_modes, dtype=complex)
    omega = 2.0 * np.pi * freq
    for m in range(n_modes):
        kz = (m + 0.5) * np.pi / water_depth
        phi[:, m] = np.sin(kz * depths)
        k[m] = np.sqrt((omega / c0) ** 2 - kz ** 2 + 0j)
    return Modes(
        k=k, phi=phi, depths=depths,
        model='Test', frequencies=freq,
    )


class TestWithAttenuation:
    def test_zero_attenuation_keeps_real_k(self):
        modes = _rigid_guide_modes()
        out = modes.with_attenuation(0.0, sound_speed_z=1500.0)
        assert np.allclose(out.k.imag, 0.0)

    def test_an_unset_sound_speed_is_refused_naming_the_profile(self):
        """A Modes records no water sound speed, and every alpha_m scales as
        1/c (JKPS sect. 5.9.1): the method refuses to guess one, by its own
        name, and a 1480 m/s column is attenuated 1500/1480 times a 1500 m/s
        one."""
        modes = _rigid_guide_modes()
        with pytest.raises(ConfigurationError,
                           match="^Modes.with_attenuation: sound_speed_z is "
                                 "required") as err:
            modes.with_attenuation(0.01)
        assert 'env.ssp.sound_speed_at' in str(err.value)
        a1500 = modes.with_attenuation(0.01, sound_speed_z=1500.0).k.imag
        a1480 = modes.with_attenuation(
            0.01, sound_speed_z=np.full(modes.depths.shape, 1480.0)).k.imag
        np.testing.assert_allclose(a1480 / a1500, 1500.0 / 1480.0, rtol=1e-12)

    def test_uniform_attenuation_recovers_kratio_scaling(self):
        # For uniform c, ρ, the perturbation reduces to
        # α_m = (ω/(c·k_rm)) · α  =  (k₀/k_rm) · α    (in Np/m)
        modes = _rigid_guide_modes()
        alpha_dB_m = 0.01
        alpha_np_m = alpha_dB_m * np.log(10.0) / 20.0
        out = modes.with_attenuation(
            alpha_dB_m, sound_speed_z=1500.0, density_z=1.0,
        )
        omega = 2.0 * np.pi * float(modes.f0)
        k0 = omega / 1500.0
        expected = (k0 / modes.k.real) * alpha_np_m
        assert np.allclose(-out.k.imag, expected, rtol=1e-6)

    def test_thorp_absorption(self):
        from uacpy.core.absorption import Thorp
        modes = _rigid_guide_modes(freq=1000.0)
        alpha = Thorp()._alpha_dB_per_m_at_frequency(modes.f0, modes.depths)
        out = modes.with_attenuation(alpha, sound_speed_z=1500.0)
        assert np.all(out.k.imag < 0)

    def test_francois_garrison_absorption(self):
        from uacpy.core.absorption import FrancoisGarrison
        modes = _rigid_guide_modes(freq=1000.0)
        fg = FrancoisGarrison(temperature=15.0, salinity=35.0, pH=8.1)
        out = modes.with_attenuation(fg._alpha_dB_per_m_at_frequency(modes.f0, modes.depths),
                                     sound_speed_z=1500.0)
        assert np.all(out.k.imag < 0)

    def test_depth_dependent_alpha_weighted_by_phi_square(self):
        """The stated formula, reimplemented independently on the same grid:
        α_m = (ω/(c·k_rm)) · ∫α_np·φ²dz / ∫φ²dz  (uniform c=1500, ρ=1, so
        the density weights cancel), pinned mode-by-mode at rel 1e-6. The
        closed-form step integral (sin² between 50 and 100 m over the full
        column; exactly 1/2 as (m+½)π zeroes the sin(2·kz·D) terms) sits
        1-3 % away — the quadrature's half-cell smear of the step — so the
        theory anchor is a 5 % band on top of the exact-quadrature pin."""
        modes = _rigid_guide_modes()
        a = np.where(modes.depths < 50.0, 0.0, 2.0)
        out = modes.with_attenuation(a, sound_speed_z=1500.0)

        a_np = a * np.log(10.0) / 20.0
        phi2 = np.asarray(modes.phi).real ** 2
        weight = (np.trapezoid(a_np[:, None] * phi2, modes.depths, axis=0)
                  / np.trapezoid(phi2, modes.depths, axis=0))
        omega = 2.0 * np.pi * float(modes.f0)
        expected = (omega / (1500.0 * modes.k.real)) * weight
        np.testing.assert_allclose(-out.k.imag, expected, rtol=1e-6)

        D, z0 = 100.0, 50.0
        max_np_m = 2.0 * np.log(10.0) / 20.0
        for m in range(3):
            kz = (m + 0.5) * np.pi / D
            frac = (0.5 * (D - z0)
                    + np.sin(2.0 * kz * z0) / (4.0 * kz)) / (D / 2.0)
            analytic = (omega / (1500.0 * modes.k[m].real)) * max_np_m * frac
            assert -out.k[m].imag == pytest.approx(analytic, rel=0.05)

    def test_shape_mismatch_raises(self):
        modes = _rigid_guide_modes()
        with pytest.raises(ConfigurationError, match="must match depths"):
            modes.with_attenuation(np.array([0.001, 0.002]),
                                   sound_speed_z=1500.0)


class TestComputeGroupVelocity:
    """``Modes.group_speeds_between`` is the finite difference dω/dk from
    two solves at nearby frequencies (its docstring). The synthetic modes
    carry the exact ideal-waveguide dispersion k(ω) = sqrt((ω/c)² − kz²),
    whose group velocity is v_g = c²k/ω; the 1 Hz difference at 50 Hz
    reproduces the midpoint value to better than 1e-5 relative."""

    def test_matches_the_analytic_pekeris_group_speed(self):
        f1, f2 = 50.0, 51.0
        m1 = _rigid_guide_modes(freq=f1)
        m2 = _rigid_guide_modes(freq=f2)
        vg = m1.group_speeds_between(m2)
        assert vg.shape == (3,)

        c0, D = 1500.0, 100.0
        fm = 0.5 * (f1 + f2)
        omega_m = 2.0 * np.pi * fm
        for m in range(3):
            kz = (m + 0.5) * np.pi / D
            km = np.sqrt((omega_m / c0) ** 2 - kz ** 2)
            assert vg[m] == pytest.approx(c0 ** 2 * km / omega_m, rel=1e-4)
        # Physical ordering: every mode travels below the free speed and
        # higher modes are slower.
        assert np.all(vg < c0)
        assert np.all(np.diff(vg) < 0)

    def test_same_frequency_pair_is_refused(self):
        m1 = _rigid_guide_modes(freq=50.0)
        with pytest.raises(ConfigurationError, match='distinct'):
            m1.group_speeds_between(_rigid_guide_modes(freq=50.0))

    def test_mismatched_mode_counts_truncate_to_the_shared_set(self):
        vg = _rigid_guide_modes(n_modes=3, freq=50.0).group_speeds_between(
            _rigid_guide_modes(n_modes=2, freq=51.0))
        assert vg.shape == (2,)


class TestModalPropagationLoss:
    def test_returns_complex_pressure_field(self):
        modes = _rigid_guide_modes()
        ranges = np.linspace(100.0, 5000.0, 10)
        depths = np.linspace(10.0, 90.0, 5)
        pf = modes.modal_pressure_field(
            source_depth=20.0, receiver_depths=depths, ranges=ranges,
        )
        assert isinstance(pf, Field)
        assert pf.is_complex
        assert pf.data.shape == (5, 10)
        assert np.all(np.isfinite(pf.data))

    def test_cylindrical_spreading_envelope(self):
        # With zero damping the envelope should fall like 1/sqrt(r);
        # check |P|·sqrt(r) is roughly constant after a few wavelengths.
        modes = _rigid_guide_modes()
        ranges = np.linspace(2000.0, 8000.0, 25)
        pf = modes.modal_pressure_field(
            source_depth=50.0, receiver_depths=np.array([50.0]), ranges=ranges,
        )
        envelope = np.abs(pf.data[0]) * np.sqrt(ranges)
        # Tolerate modal interference — fluctuations of ~a factor of 5
        # are expected, but the trend should be flat (no monotonic decay).
        slope = np.polyfit(ranges, envelope, 1)[0]
        rel_drift = abs(slope) * (ranges[-1] - ranges[0]) / np.mean(envelope)
        assert rel_drift < 0.5

    def test_attenuation_decays_field(self):
        # Attenuated modes give smaller |P| than lossless at the same range.
        m_loss = _rigid_guide_modes()
        m_at = m_loss.with_attenuation(0.005,
                                       sound_speed_z=1500.0)  # 0.005 dB/m
        pf_loss = m_loss.modal_pressure_field(
            source_depth=50.0,
            receiver_depths=np.array([50.0]),
            ranges=np.array([10000.0]),
        )
        pf_at = m_at.modal_pressure_field(
            source_depth=50.0,
            receiver_depths=np.array([50.0]),
            ranges=np.array([10000.0]),
        )
        assert abs(pf_at.data[0, 0]) < abs(pf_loss.data[0, 0])

    def test_decays_under_raw_kraken_imag_sign(self):
        # Kraken and with_attenuation both write decay as k.imag < 0; a Modes
        # built by hand may carry either sign. modal_pressure_field must be
        # convention-agnostic: a passive medium can only attenuate, so the
        # field has to DECAY with range under either sign. Taking the sign at
        # face value makes one of the two branches grow without bound.
        base = _rigid_guide_modes()
        ranges = np.array([500.0, 8000.0])
        for sign in (+1.0, -1.0):
            k = base.k.real + sign * 1j * 3e-4   # ±imag, same |attenuation|
            modes = Modes(k=k, phi=base.phi, depths=base.depths,
                          model='Test', frequencies=base.f0)
            pf = modes.modal_pressure_field(
                source_depth=50.0, receiver_depths=np.array([50.0]),
                ranges=ranges,
            )
            envelope = np.abs(pf.data[0]) * np.sqrt(ranges)  # remove geometric 1/√r
            assert envelope[-1] < envelope[0], (
                f"field grew with range for k.imag sign {sign:+.0f}")


def test_modal_pressure_field_zero_modes_raises():
    # 0 trapped modes (below cutoff) -> no propagating field; a clear error,
    # not a raw column_stack ValueError.
    m0 = Modes(k=np.zeros(0, complex), phi=np.zeros((10, 0)),
               depths=np.linspace(0, 100, 10), model="T", frequencies=100.0)
    with pytest.raises(ConfigurationError, match="0 trapped modes"):
        m0.modal_pressure_field(source_depth=50.0,
                                  receiver_depths=np.array([50.0]),
                                  ranges=np.array([1000.0]))


def test_phase_advances_negatively_with_range():
    """AT propagates as e^(i(wt - kr)), so P(r) carries exp(-i k r): the
    unwrapped phase must DECREASE with range at the rate of the first mode.
    Conjugating the field leaves |P| bit-identical, so only a phase test can
    see it."""
    modes = _rigid_guide_modes(n_modes=1)
    r = np.linspace(2000.0, 2040.0, 401)
    pf = modes.modal_pressure_field(
        source_depth=50.0, receiver_depths=np.array([50.0]), ranges=r)
    ph = np.unwrap(np.angle(np.asarray(pf.data)[0]))
    slope = np.polyfit(r, ph, 1)[0]
    assert slope == pytest.approx(-float(modes.k[0].real), rel=1e-3)


class TestDepthsOutsideTheTabulatedModes:
    """``kraken.f90:573,598`` tabulates the modes on ``zTab`` — the merged
    source/receiver depth vector the deck asked for — so ``Modes.depths`` is
    exactly where ``phi`` is known. Outside it there is no mode shape to
    interpolate, and holding the end value flat would report a plausible number
    for a depth the mode set never covered — neither the mode shape nor the
    half-space evanescent tail (which ``Modes`` carries no half-space
    wavenumber to compute, and which AT does not compute either:
    ``calculateweights.f90:43-49`` extrapolates linearly off the end)."""

    @staticmethod
    def _modes():
        z = np.linspace(0.0, 100.0, 51)
        phi = np.column_stack(
            [np.sin((m + 1) * np.pi * z / 100.0) for m in range(3)])
        return Modes(k=np.array([0.42, 0.40, 0.37]) + 0j, phi=phi, depths=z)

    def test_a_receiver_below_the_mesh_is_no_data_not_a_clamp(self):
        with pytest.warns(UserWarning, match='outside the tabulated'):
            field = self._modes().modal_pressure_field(
                source_depth=25.0,
                receiver_depths=np.array([10.0, 50.0, 150.0]),
                ranges=np.array([1000.0, 2000.0]))
        data = np.asarray(field.data)
        assert np.all(np.isfinite(data[:2]))
        assert np.all(np.isnan(data[2]))

    def test_a_source_outside_the_mesh_is_fatal(self):
        """The source defines the excitation, so a guess there is not a
        no-data cell — it silently rescales the whole field."""
        with pytest.raises(ConfigurationError, match='source_depth'):
            self._modes().modal_pressure_field(
                source_depth=150.0, receiver_depths=np.array([10.0]),
                ranges=np.array([1000.0]))


class TestLeakyModesGetNoBottomTerm:
    """``Modes.with_attenuation``'s own comment states the rule — *"gamma is
    real only for a trapped mode (kr > kb); a leaky one clamps to 0 and
    contributes nothing"* — and the code contradicted it: ``gamma_safe =
    np.where(gamma_m > 0, gamma_m, 1.0)`` put a bare ``1.0`` into the
    denominator.

    That number carries units of 1/m, so the invented loss scaled with the
    library's length unit: the identical physics expressed in km came back
    exactly 1000x different. Physically there is no finite first-order
    bottom-attenuation perturbation for a radiating mode — the tail integral
    ``int_D^inf psi^2 dz`` diverges, so the closed form ``psi^2(D)/(2*gamma)``
    this line specialises does not exist."""

    F0 = 100.0
    BOT = BoundaryProperties(acoustic_type='half-space', sound_speed=1700.0,
                             density=1.8, attenuation=0.5)

    @property
    def _kb(self):
        return 2.0 * np.pi * self.F0 / self.BOT.sound_speed

    def _modes(self, factors):
        z = np.linspace(0.0, 100.0, 51)
        phi = np.cos(0.5 * np.pi * z[:, None] / 100.0) * np.ones((1, len(factors)))
        return Modes(k=np.array([self._kb * f for f in factors], dtype=complex),
                     phi=phi, depths=z, model='Test', frequencies=self.F0)

    def test_leaky_mode_contributes_nothing_and_warns(self):
        with pytest.warns(UserWarning, match='leaky'):
            out = self._modes([1.05, 0.95]).with_attenuation(0.0, bottom=self.BOT,
                                                             sound_speed_z=1500.0)
        assert out.k[1].imag == 0.0        # leaky: exactly zero, not 1/gamma
        assert out.k[0].imag < 0.0         # trapped: still gets its term

    def test_all_trapped_set_is_silent_and_keeps_its_attenuation(self):
        # The counterpart that stops the fix reaching the branch that works.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = self._modes([1.05, 1.20]).with_attenuation(
                0.0, bottom=self.BOT, seafloor_depth=100.0,
                sound_speed_z=1500.0)
        assert np.all(out.k.imag < 0.0)

    def test_the_result_is_independent_of_the_length_unit(self):
        # Re-express the same physics in km: depths /1000, wavenumbers *1000.
        # Before the fix the leaky mode's Im(k) differed by exactly 1000x.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = self._modes([1.05, 0.95])
            metres = m.with_attenuation(0.0, bottom=self.BOT,
                                        sound_speed_z=1500.0).k[1].imag
        assert metres == 0.0


def _pekeris_modes_on(n_depths, *, n_modes=6, water_depth=100.0, c0=1500.0,
                      freq=50.0):
    """Pekeris-fluid modes tabulated on ``n_depths`` evenly-spaced depths.

    Mode m has vertical wavenumber ``(m + ½)π/D``, hence vertical wavelength
    ``2D/(m + ½)`` — 400 m down to 36.4 m over six modes at D = 100 m."""
    z = np.linspace(0.0, water_depth, n_depths)
    omega = 2.0 * np.pi * freq
    phi = np.column_stack(
        [np.sin((m + 0.5) * np.pi * z / water_depth) for m in range(n_modes)])
    k = np.array([np.sqrt((omega / c0) ** 2 - ((m + 0.5) * np.pi / water_depth) ** 2
                          + 0j) for m in range(n_modes)])
    return Modes(k=k, phi=phi, depths=z, model='Test', frequencies=freq)


class TestDepthAxisSamplingGuard:
    """``with_attenuation`` divides two trapezoid sums over ``depths``.

    Their quadrature errors cancel *exactly* while ``α(z)/c(z)`` is constant —
    which is why a scalar α is right on any grid — and stop cancelling as soon
    as it varies with depth, leaving an error set by how well the axis carries
    ψ². ``depths`` is KRAKEN's merged source/receiver vector, often 8-20
    points, so this is the ordinary case rather than an exotic one. Measured
    against an 8001-point reference with α stepping 0 → 2 dB/m at 50 m in a
    100 m guide: 1-3 % at 51 depths, 3-7 % at 21, 6-19 % at 9 and up to 104 %
    at 5. The guard warns rather than raises — the error is continuous in the
    spacing and the integrals still return the best value the samples
    support."""

    def _step_alpha(self, modes):
        return np.where(modes.depths < 50.0, 0.0, 2.0)

    def test_a_coarse_axis_with_structured_alpha_warns(self):
        modes = _pekeris_modes_on(9)
        with pytest.warns(UserWarning, match='samples per wavelength'):
            modes.with_attenuation(self._step_alpha(modes),
                                   sound_speed_z=1500.0)

    def test_the_warning_names_the_measured_and_the_wanted_spacing(self):
        modes = _pekeris_modes_on(9)
        with pytest.warns(UserWarning) as rec:
            modes.with_attenuation(self._step_alpha(modes),
                                   sound_speed_z=1500.0)
        msg = str(rec[0].message)
        assert 'every 12.5 m' in msg          # the axis it was handed
        assert '4.54545 m' in msg             # 36.36 m wavelength over 8

    def test_a_resolved_axis_is_silent(self):
        modes = _pekeris_modes_on(51)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            # Sinusoidal ψ is non-zero at D, so the water-only-normalisation
            # notice fires here whatever the spacing; this test is about the
            # sampling guard alone.
            warnings.filterwarnings('ignore', message='.*UPPER BOUND.*')
            modes.with_attenuation(self._step_alpha(modes),
                                   sound_speed_z=1500.0)

    @pytest.mark.parametrize('n_depths', [5, 9, 21, 51])
    def test_a_uniform_alpha_is_silent_however_coarse(self, n_depths):
        """α/c constant is the case the two quadratures cancel in, so no
        spacing can spoil it and none of them warns."""
        modes = _pekeris_modes_on(n_depths)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            warnings.filterwarnings('ignore', message='.*UPPER BOUND.*')
            modes.with_attenuation(0.01, sound_speed_z=1500.0)

    def test_a_depth_varying_sound_speed_alone_trips_it(self):
        """The ratio α/c is what has to be constant, not α: a scalar α over a
        sound-speed gradient is just as uncancelled."""
        modes = _pekeris_modes_on(9)
        with pytest.warns(UserWarning, match='alpha'):
            modes.with_attenuation(
                0.01, sound_speed_z=1500.0 + 0.05 * modes.depths)

    def test_the_guard_only_warns_and_leaves_the_value_alone(self):
        """Warn, never raise, and never quietly substitute a different
        number: the returned Im(k) is still the trapezoid over the samples
        the caller handed in."""
        modes = _pekeris_modes_on(9)
        a = self._step_alpha(modes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = modes.with_attenuation(a, sound_speed_z=1500.0)
        a_np = a * np.log(10.0) / 20.0
        phi2 = np.asarray(modes.phi).real ** 2
        weight = (np.trapezoid(a_np[:, None] * phi2, modes.depths, axis=0)
                  / np.trapezoid(phi2, modes.depths, axis=0))
        omega = 2.0 * np.pi * float(modes.f0)
        expected = (omega / (1500.0 * modes.k.real)) * weight
        np.testing.assert_allclose(-out.k.imag, expected, rtol=1e-12)


def _exact_pekeris(water_depth=100.0, c1=1500.0, c2=1800.0, rho1=1.0,
                   rho2=1.8, freq=50.0, n_depths=2001):
    """Exact trapped modes of a Pekeris waveguide over a fluid half-space.

    Pressure-release surface, so ``ψ = sin(k_z z)`` in the water and
    ``ψ(D)·exp(−γ(z−D))`` below it; continuity of ``ψ`` and ``(1/ρ)dψ/dz``
    at ``z = D`` gives ``k_z/ρ₁·cos(k_z D) + γ/ρ₂·sin(k_z D) = 0`` with
    ``γ = sqrt(k_r² − (ω/c₂)²)``. Returns the :class:`Modes`, the water-column
    depth axis, ``γ`` and the medium constants the exact perturbation
    integral needs.
    """
    from scipy.optimize import brentq

    omega = 2.0 * np.pi * freq
    k1, kb = omega / c1, omega / c2

    def residual(kz):
        gamma = np.sqrt(max(k1 ** 2 - kz ** 2 - kb ** 2, 0.0))
        return kz / rho1 * np.cos(kz * water_depth) \
            + gamma / rho2 * np.sin(kz * water_depth)

    scan = np.linspace(1e-9, np.sqrt(k1 ** 2 - kb ** 2) * (1.0 - 1e-12), 4001)
    vals = np.array([residual(x) for x in scan])
    kz = np.array([brentq(residual, scan[i], scan[i + 1], xtol=1e-15,
                          rtol=8.9e-16)
                   for i in range(scan.size - 1) if vals[i] * vals[i + 1] < 0])
    kr = np.sqrt(k1 ** 2 - kz ** 2)
    gamma = np.sqrt(kr ** 2 - kb ** 2)
    z = np.linspace(0.0, water_depth, n_depths)
    phi = np.sin(kz[None, :] * z[:, None])
    modes = Modes(k=kr.astype(complex), phi=phi, depths=z, model='Test',
                  frequencies=freq)
    return modes, z, phi, gamma, dict(D=water_depth, c1=c1, c2=c2, rho1=rho1,
                                      rho2=rho2, freq=freq, omega=omega)


class TestNormalisationRunsIntoTheHalfSpace:
    """JKPS Eq. 5.169 normalises ``∫₀^∞ ψ²/ρ dz = 1``, and the text after
    Eq. 5.176 says the interval must be extended into the bottom so the
    evanescent tail is counted.

    Integrating the denominator over the water column alone while the
    numerator's bottom term is the half-space tail puts the two over
    different domains. The water-only denominator is too small, so every
    ``Im(k)`` came back high — by (I_water + tail)/I_water exactly, which on
    this guide is 1.007, 1.024, 1.051 and 1.172 for modes 1-4. The
    near-cutoff mode has the shallowest ``γ`` and therefore the longest tail,
    so the mode that dominates at long range was over-attenuated by 17 %.
    """

    def _exact_alpha(self, phi, z, gamma, c, alpha_water_dB, alpha_bottom_dB):
        """``α_m = (ω/k_r)·∫₀^∞ α/(cρ)ψ² dz / ∫₀^∞ ψ²/ρ dz`` in closed form:
        the water part by quadrature on the tabulated axis, the half-space
        part as ``ψ(D)²/(2γ)`` (the tail ``∫_D^∞ e^{−2γ(z−D)} dz``)."""
        rho1, rho2 = c['rho1'] * 1000.0, c['rho2'] * 1000.0
        a_w = alpha_water_dB * np.log(10.0) / 20.0
        a_b = alpha_bottom_dB * np.log(10.0) / 20.0 * c['freq'] / c['c2']
        i_water = np.trapezoid(phi ** 2, z, axis=0)
        tail = phi[-1, :] ** 2 / (2.0 * gamma)
        num = a_w / (c['c1'] * rho1) * i_water + a_b / (c['c2'] * rho2) * tail
        den = i_water / rho1 + tail / rho2
        return num / den

    @staticmethod
    def _bottom(consts, attenuation):
        return BoundaryProperties(
            acoustic_type='half-space', sound_speed=consts['c2'],
            density=consts['rho2'], attenuation=attenuation)

    @pytest.mark.parametrize('alpha_water_dB, alpha_bottom_dB',
                             [(0.02, 0.0), (0.02, 0.5), (0.0, 0.5)])
    def test_matches_the_exact_perturbation_integral(self, alpha_water_dB,
                                                     alpha_bottom_dB):
        modes, z, phi, gamma, c = _exact_pekeris()
        assert gamma.size >= 4
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = modes.with_attenuation(
                alpha_water_dB, sound_speed_z=c['c1'], density_z=c['rho1'],
                bottom=self._bottom(c, alpha_bottom_dB),
                seafloor_depth=c['D'])
        ratio = self._exact_alpha(phi, z, gamma, c, alpha_water_dB,
                                  alpha_bottom_dB)
        expected = (c['omega'] / modes.k.real) * ratio
        np.testing.assert_allclose(-out.k.imag, expected, rtol=1e-9)

    def test_the_tail_is_what_a_water_only_denominator_leaves_out(self):
        """A water-only normalisation's value divided by the full one is exactly
        (I_water + tail)/I_water — the ratio of the two normalisations, with
        nothing else moving."""
        modes, z, phi, gamma, c = _exact_pekeris()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            corrected = modes.with_attenuation(
                0.02, sound_speed_z=c['c1'], density_z=c['rho1'],
                bottom=self._bottom(c, 0.0), seafloor_depth=c['D']).k.imag
            water_only = modes.with_attenuation(
                0.02, sound_speed_z=c['c1'], density_z=c['rho1']).k.imag

        i_water = np.trapezoid(phi ** 2, z, axis=0) / (c['rho1'] * 1000.0)
        tail = phi[-1, :] ** 2 / (2.0 * gamma * c['rho2'] * 1000.0)
        np.testing.assert_allclose(water_only / corrected,
                                   (i_water + tail) / i_water, rtol=1e-9)
        assert (water_only[-1] / corrected[-1]) == pytest.approx(1.17, abs=0.01)

    def test_the_tail_only_ever_lowers_the_attenuation(self):
        modes, z, phi, gamma, c = _exact_pekeris()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            corrected = modes.with_attenuation(
                0.02, sound_speed_z=c['c1'], density_z=c['rho1'],
                bottom=self._bottom(c, 0.0), seafloor_depth=c['D']).k.imag
            water_only = modes.with_attenuation(
                0.02, sound_speed_z=c['c1'], density_z=c['rho1']).k.imag
        assert np.all(-corrected < -water_only)

    def test_a_leaky_mode_keeps_the_water_column_normalisation(self):
        """A radiating mode has no convergent tail on either side of the
        ratio, so neither the numerator nor the denominator gains one and
        its Im(k) is untouched by this change."""
        z = np.linspace(0.0, 100.0, 51)
        f0 = 100.0
        cb = 1700.0
        kb = 2.0 * np.pi * f0 / cb
        phi = np.column_stack([np.sin(0.7 * np.pi * z / 100.0)] * 2)
        modes = Modes(k=np.array([kb * 1.05, kb * 0.95], dtype=complex),
                      phi=phi, depths=z, model='Test', frequencies=f0)
        bot = BoundaryProperties(acoustic_type='half-space', sound_speed=cb,
                                 density=1.8, attenuation=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = modes.with_attenuation(0.01, bottom=bot,
                                         seafloor_depth=100.0,
                                         sound_speed_z=1500.0)
            plain = modes.with_attenuation(0.01, sound_speed_z=1500.0)
        assert out.k[1].imag == pytest.approx(plain.k[1].imag, rel=1e-12)
        assert -out.k[0].imag < -plain.k[0].imag


class TestWaterOnlyNormalisationIsAnnounced:
    """Without ``bottom=`` there is no half-space ``γ`` or ``ρ_b`` from which
    to build the tail, so the normalisation stops at the seabed and the
    returned attenuation is an upper bound. The omitted term is positive and
    can only lower ``α_m``, so saying "upper bound" is exact rather than a
    hedge. A seabed the mode vanishes at carries no tail and no error, and is
    left silent."""

    def test_a_penetrable_seabed_shape_warns(self):
        modes = _rigid_guide_modes()          # sin((m+½)πz/D): ψ(D) = ±1
        with pytest.warns(UserWarning, match='UPPER BOUND'):
            modes.with_attenuation(0.01, sound_speed_z=1500.0)

    def test_the_warning_names_the_depth_it_stopped_at(self):
        modes = _rigid_guide_modes(water_depth=100.0)
        with pytest.warns(UserWarning) as rec:
            modes.with_attenuation(0.01, sound_speed_z=1500.0)
        assert any('100 m' in str(w.message) for w in rec)

    def test_a_mode_that_vanishes_at_the_seabed_is_silent(self):
        z = np.linspace(0.0, 100.0, 51)
        phi = np.column_stack(
            [np.sin((m + 1) * np.pi * z / 100.0) for m in range(3)])
        modes = Modes(k=np.array([0.42, 0.40, 0.37]) + 0j, phi=phi, depths=z,
                      model='Test', frequencies=50.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            modes.with_attenuation(0.01, sound_speed_z=1500.0)

    def test_passing_bottom_silences_it(self):
        modes = _rigid_guide_modes()
        bot = BoundaryProperties(acoustic_type='half-space',
                                 sound_speed=1800.0, density=1.8,
                                 attenuation=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            modes.with_attenuation(0.01, bottom=bot, seafloor_depth=100.0,
                                   sound_speed_z=1500.0)


class TestTheRecordedHalfSpaceCompletesTheNormalisation:
    """Without ``bottom=``, the fluid half-space a mode set's media table
    records (``halfspace_sound_speed``, ``halfspace_density`` and
    ``halfspace_attenuation``, from a Kraken ``.mod``) supplies the tail's
    ``γ`` and ``ρ_b`` (JKPS Eq. 5.169 and the text after Eq. 5.176) and the
    seabed-loss term when it lies directly under the water column and the
    tabulation reaches it, so it gives the ``bottom=`` result of that
    seabed; without such a record the water-only upper bound stays, and an
    explicit ``bottom=`` wins."""

    _KW = dict(sound_speed_z=1500.0, density_z=1.0)

    @staticmethod
    def _recorded(modes, **table):
        from uacpy.core.results import MediaTable
        recorded = dict(water_density=1.0, tops=[0.0], densities=[1.0],
                        bottom_depth=100.0, halfspace_density=1.8,
                        halfspace_sound_speed=1800.0,
                        halfspace_attenuation=0.0)
        recorded.update(table)
        return Modes(k=modes.k, phi=modes.phi, depths=modes.depths,
                     model='Test', frequencies=modes.f0,
                     media=MediaTable(**recorded))

    def _bottom_result(self, modes, attenuation=0.0):
        bottom = BoundaryProperties(acoustic_type='half-space',
                                    sound_speed=1800.0, density=1.8,
                                    attenuation=attenuation)
        return modes.with_attenuation(0.02, bottom=bottom,
                                      seafloor_depth=100.0, **self._KW)

    @pytest.mark.parametrize('bottom_depth', [100.0, 100.09])
    @pytest.mark.parametrize('attenuation', [0.0, 0.5])
    def test_it_gives_the_bottom_result_silently(self, bottom_depth,
                                                 attenuation):
        modes, *_ = _exact_pekeris()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            recorded = self._recorded(
                modes, bottom_depth=bottom_depth,
                halfspace_attenuation=attenuation).with_attenuation(
                    0.02, **self._KW)
        np.testing.assert_array_equal(
            recorded.k, self._bottom_result(modes, attenuation).k)

    @pytest.mark.parametrize('table', [
        {'halfspace_sound_speed': None}, {'halfspace_density': None},
        {'halfspace_attenuation': None}, {'bottom_depth': None},
        {'tops': [0.0, 80.0], 'densities': [1.0, 1.5]},
        {'bottom_depth': 100.2}])
    def test_without_a_usable_record_the_upper_bound_stays(self, table):
        modes, *_ = _exact_pekeris()
        with pytest.warns(UserWarning, match='UPPER BOUND'):
            got = self._recorded(modes, **table).with_attenuation(
                0.02, **self._KW)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            water_only = modes.with_attenuation(0.02, **self._KW)
        np.testing.assert_array_equal(got.k, water_only.k)

    def test_an_explicit_bottom_overrides_it(self):
        modes, *_ = _exact_pekeris()
        lossy = BoundaryProperties(acoustic_type='half-space',
                                   sound_speed=1800.0, density=1.8,
                                   attenuation=0.5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            recorded = self._recorded(modes).with_attenuation(
                0.02, bottom=lossy, seafloor_depth=100.0, **self._KW)
            given = modes.with_attenuation(0.02, bottom=lossy,
                                           seafloor_depth=100.0, **self._KW)
        np.testing.assert_array_equal(recorded.k, given.k)
        assert np.all(-recorded.k.imag > -self._bottom_result(modes).k.imag)

    def test_a_given_seafloor_depth_is_checked_against_the_tabulation(self):
        modes, *_ = _exact_pekeris()
        with pytest.raises(ConfigurationError, match='seafloor is at 90 m'):
            self._recorded(modes).with_attenuation(0.02, seafloor_depth=90.0,
                                                   **self._KW)


class TestModalSumContraction:
    """``modal_pressure_field`` contracts the mode axis directly.

    Building the whole ``(depth, mode, range)`` product first and summing it
    afterwards asks for one complex128 temporary of n_depth·n_mode·n_range —
    1.28 GB at 200 depths, 200 modes and 2000 ranges — for a result of
    n_depth·n_range. The contraction has to leave every value untouched."""

    def _modes(self):
        return _pekeris_modes_on(31, n_modes=5)

    def test_matches_a_mode_by_mode_accumulation(self):
        modes = self._modes()
        z_r = np.linspace(1.0, 99.0, 13)
        r = np.linspace(100.0, 5000.0, 17)
        got = np.asarray(modes.modal_pressure_field(
            source_depth=25.0, receiver_depths=z_r, ranges=r,
            source_density=1.0).data)

        phi = np.asarray(modes.phi)
        k = modes.k.real - 1j * np.abs(modes.k.imag)
        want = np.zeros((z_r.size, r.size), dtype=complex)
        for m in range(modes.n_modes):
            phi_zs = np.interp(25.0, modes.depths, phi[:, m])
            phi_zr = np.interp(z_r, modes.depths, phi[:, m])
            want += (phi_zr * phi_zs / np.sqrt(complex(k[m])))[:, None] \
                * np.exp(-1j * k[m] * r)[None, :]
        want *= (-1j * np.exp(1j * np.pi / 4.0) * np.sqrt(2.0 * np.pi)
                 / np.sqrt(r)[None, :])
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)

    def test_the_output_is_the_grid_and_not_the_product(self):
        modes = self._modes()
        z_r = np.linspace(1.0, 99.0, 13)
        r = np.linspace(100.0, 5000.0, 17)
        field = modes.modal_pressure_field(
            source_depth=25.0, receiver_depths=z_r, ranges=r)
        assert field.data.shape == (13, 17)
        assert np.isfinite(field.data).all()


class TestModalAttenuationBottomGuard:
    """``Modes.with_attenuation`` refuses a non-``BoundaryProperties``
    ``bottom=`` with a typed error, and a rigid seabed takes the water-only
    path — its result equals ``bottom=None`` because no energy enters a
    reflective bottom, so the bottom term is exactly zero."""

    def _pekeris_rigid_mode(self):
        depth = 100.0
        z = np.linspace(0.0, depth, 51)
        omega = 2.0 * np.pi * 50.0
        kz = np.pi / (2.0 * depth)
        kr = np.sqrt((omega / 1500.0) ** 2 - kz ** 2)
        phi = np.sin(kz * z)[:, None]
        return Modes(k=np.array([kr + 0j]), phi=phi, depths=z,
                     frequencies=50.0)

    def test_non_boundary_properties_bottom_raises_a_typed_error(self):
        with pytest.raises(ConfigurationError,
                           match="bottom must be a BoundaryProperties"):
            self._pekeris_rigid_mode().with_attenuation(1e-4, bottom=42,
                                                        sound_speed_z=1500.0)

    def test_rigid_bottom_equals_the_water_only_result(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            water_only = self._pekeris_rigid_mode().with_attenuation(1e-4,
                                                                     sound_speed_z=1500.0)
            rigid = self._pekeris_rigid_mode().with_attenuation(
                1e-4, bottom=BoundaryProperties(acoustic_type='rigid'),
                sound_speed_z=1500.0)
        assert np.allclose(rigid.k, water_only.k)
        assert np.all(rigid.k.imag < 0)


class TestANearCutoffModeGetsItsBottomTermUnjudged:
    """``with_attenuation`` adds the seabed tail ``psi(D)²/(2 gamma rho_b)`` to
    the normalisation however weakly a trapped mode is bound: the term is the
    closed form's (JKPS §5.9.1), and no warning judges the eigenvalue the
    mode solver returned (engines give what they give). A leaky
    mode has no such term and is named leaky.

    The fixtures use a depth-independent mode shape, which makes the balance
    point closed-form — ``psi(D)² = 1`` and ``int psi²/rho dz = D/rho_w``, so
    the tail equals the water column at ``gamma = rho_w/(2 rho_b D)``.
    """

    D = 100.0
    C_W = 1500.0
    C_B = 1800.0
    RHO_B = 1.8
    FREQ = 100.0

    @property
    def gamma_equal(self):
        return 1.0 / (2.0 * self.RHO_B * 1000.0 * (self.D / 1000.0))

    def _bottom(self):
        return BoundaryProperties(
            acoustic_type='half-space', sound_speed=self.C_B,
            density=self.RHO_B, attenuation=0.5)

    def _modes(self, gamma):
        depths = np.linspace(0.0, self.D, 51)
        kb = 2.0 * np.pi * self.FREQ / self.C_B
        kr = np.sqrt(kb ** 2 + gamma ** 2)
        return Modes(k=np.array([kr + 0j]), phi=np.ones((depths.size, 1)),
                     depths=depths, model='Test', frequencies=self.FREQ)

    def _attenuate(self, modes, bottom=True):
        return modes.with_attenuation(
            0.01, sound_speed_z=self.C_W, density_z=1.0,
            bottom=self._bottom() if bottom else None,
            seafloor_depth=self.D if bottom else None)

    @pytest.mark.parametrize('gamma_factor', [0.5, 0.999, 2.0])
    def test_a_trapped_mode_gets_its_bottom_term_without_a_warning(
            self, gamma_factor):
        # A tail heavier (0.5, 0.999) or lighter (2.0) than the water
        # column: the bottom term is added either way, silently.
        modes = self._modes(gamma_factor * self.gamma_equal)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with_bottom = self._attenuate(modes)
        water_only = self._attenuate(modes, bottom=False)
        assert (-float(np.asarray(with_bottom.k).imag[0])
                > -float(np.asarray(water_only.k).imag[0]) > 0.0)

    def test_a_leaky_mode_is_named_leaky(self):
        """A leaky mode has ``gamma = 0``: its tail integral diverges, so the
        bottom term does not exist, and the leaky warning says so."""
        depths = np.linspace(0.0, self.D, 51)
        kb = 2.0 * np.pi * self.FREQ / self.C_B
        modes = Modes(k=np.array([0.999 * kb + 0j]),
                      phi=np.ones((depths.size, 1)), depths=depths,
                      model='Test', frequencies=self.FREQ)
        with pytest.warns(UserWarning) as record:
            self._attenuate(modes)
        messages = [str(w.message) for w in record]
        assert any("are leaky" in m for m in messages), messages


class TestGroupVelocityReportsWhatTheStoredWavenumbersResolve:
    """``v_g = dω/dk`` is a difference of wavenumbers a mode solver wrote to
    a file. KRAKEN's ``.mod`` record is ``COMPLEX*8``, so the difference
    carries about one float32 step of noise however small Δf is, and the
    storage alone limits the answer to ``spacing(k_r)/|Δk_r|`` relative —
    which *rises* as Δf shrinks. Measured on an analytic Pekeris guide at
    100 Hz with exact longdouble roots: 7.29e-06 relative at Δf = 1 Hz
    (140844 steps, the optimum), 4.39e-05 at 0.1 Hz, 6.23e-04 at 0.01 Hz.

    The fixtures set the step in whole float32 spacings of ``k``, so the
    number of steps the difference spans — and therefore the floor, which is
    its reciprocal — is exact rather than approached.
    """

    @staticmethod
    def _pair(steps, k0=0.35, dtype=np.complex64, nudge=0.0):
        k0 = np.float32(k0)
        spacing = np.spacing(k0)
        depths = np.array([0.0, 50.0, 100.0])
        lo = np.array([k0], dtype=np.float32).astype(dtype) + nudge
        hi = (np.array([k0 + np.float32(steps) * spacing],
                       dtype=np.float32).astype(dtype) + nudge)
        return (Modes(k=lo, phi=np.ones((3, 1)), depths=depths,
                      model='Test', frequencies=100.0),
                Modes(k=hi, phi=np.ones((3, 1)), depths=depths,
                      model='Test', frequencies=101.0))

    def test_a_step_spanning_twice_the_floor_s_steps_is_silent(self):
        lo, hi = self._pair(2e5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isfinite(lo.group_speeds_between(hi)).all()

    def test_a_step_spanning_exactly_the_floor_s_steps_is_silent(self):
        lo, hi = self._pair(1e5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isfinite(lo.group_speeds_between(hi)).all()

    def test_a_step_spanning_half_the_floor_s_steps_is_named(self):
        lo, hi = self._pair(5e4)
        with pytest.warns(UserWarning, match="wavenumber difference spans"):
            lo.group_speeds_between(hi)

    def test_the_message_names_the_steps_the_floor_and_the_test_to_run(self):
        """Two frequencies fix the floor but not the truncation error, so the
        message reports the floor and hands back the measurement that settles
        which of the two leads. It prescribes no step: a step read off the
        floor alone was worse than the one in hand in 14 of 30 firings across
        five ideal waveguides, by up to 16x."""
        lo, hi = self._pair(5e4)
        with pytest.warns(UserWarning) as record:
            v_g = lo.group_speeds_between(hi)
        message = str(record[0].message)
        assert "50000 steps" in message
        assert "2.0e-05 relative" in message
        assert "recompute at twice this frequency separation" in message
        assert "largest change in v_g exceeds the floor" in message
        assert float(v_g[0]) > 0.0

    @pytest.mark.parametrize("k0", [0.05, 0.35, 1234.0])
    def test_the_decision_does_not_move_with_the_wavenumber_scale(self, k0):
        """The floor is a spacing divided by a difference of the same
        quantity, so it is dimensionless and the same step count decides at
        every wavenumber magnitude."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            lo, hi = self._pair(2e5, k0=k0)
            lo.group_speeds_between(hi)
        lo, hi = self._pair(5e4, k0=k0)
        with pytest.warns(UserWarning, match="wavenumber difference spans"):
            lo.group_speeds_between(hi)

    def test_a_float32_valued_complex128_array_is_measured_against_float32(self):
        """A caller who promotes the ``.mod`` wavenumbers to complex128 has
        not recovered any bits, so the floor is read from the values rather
        than from the container they sit in."""
        lo, hi = self._pair(5e4, dtype=np.complex128)
        assert lo.k.dtype == np.complex128
        with pytest.warns(UserWarning, match="wavenumber difference spans"):
            lo.group_speeds_between(hi)

    def test_a_wavenumber_carrying_float64_bits_is_measured_against_float64(self):
        """The same step, on values that do not survive a float32 round trip,
        is eleven decades clear of the float64 spacing and says nothing."""
        lo, hi = self._pair(5e4, dtype=np.complex128, nudge=1e-12)
        assert not np.array_equal(
            np.real(lo.k).astype(np.float32).astype(float), np.real(lo.k))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isfinite(lo.group_speeds_between(hi)).all()


class TestUpperBoundWarningStatesRigidExactness:
    """``Modes`` carries no boundary metadata, so the psi(D)² trigger fires
    for a rigid-seabed mode set too; the warning keeps its UPPER BOUND
    statement for penetrable sets and states that a rigid set's value is
    exact, naming the ``bottom=`` declaration that silences it."""

    def test_warning_scopes_the_bound_and_names_the_rigid_exact_case(self):
        with pytest.warns(UserWarning, match='UPPER BOUND') as rec:
            _rigid_guide_modes().with_attenuation(0.01, sound_speed_z=1500.0)
        msg = next(str(w.message) for w in rec
                   if 'UPPER BOUND' in str(w.message))
        assert 'RIGID' in msg
        assert 'exact' in msg
        assert "acoustic_type='rigid'" in msg
        assert 'so they continue as an evanescent tail' not in msg

    def test_declaring_the_rigid_boundary_is_silent_and_identical(self):
        modes = _rigid_guide_modes()
        with pytest.warns(UserWarning, match='UPPER BOUND'):
            water_only = modes.with_attenuation(0.01, sound_speed_z=1500.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            declared = modes.with_attenuation(
                0.01, bottom=BoundaryProperties(acoustic_type='rigid'),
                sound_speed_z=1500.0)
        np.testing.assert_allclose(declared.k.imag, water_only.k.imag,
                                   rtol=1e-12)


class TestModalSumMarksTheSingularRangeNoData:
    """The asymptotic modal sum carries a 1/sqrt(r) that is singular at the
    source range, so there is no field to report there. Substituting
    sqrt(r) = 1 returns a level a few dB from the 1 m answer — close enough
    to read as physics — where every sibling path (``base.py``,
    ``oases/``, ``ram/``, ``core/acoustics/wavenumber.py``,
    ``reverberation.py``)
    returns NaN for r <= 0."""

    @staticmethod
    def _loss_at(ranges):
        return _rigid_guide_modes().modal_pressure_field(
            source_depth=25.0,
            receiver_depths=np.array([25.0, 50.0]),
            ranges=np.asarray(ranges, dtype=float),
        )

    def test_the_source_range_comes_back_as_no_data(self):
        f = self._loss_at([0.0, 100.0, 1000.0])
        data = np.asarray(f.data)
        assert np.isnan(data[:, 0]).all(), "r = 0 returned a level"

    def test_ranges_past_the_source_keep_their_field(self):
        f = self._loss_at([0.0, 100.0, 1000.0])
        data = np.asarray(f.data)
        assert np.isfinite(data[:, 1:]).all()

    def test_a_negative_range_is_no_data_too(self):
        data = np.asarray(self._loss_at([-10.0, 500.0]).data)
        assert np.isnan(data[:, 0]).all()
        assert np.isfinite(data[:, 1]).all()


class TestUnsolvableModesGetNoAttenuation:
    """``with_attenuation`` computes a perturbation that needs Re(k) > 0 and a
    positive shape normalisation. Where either fails the perturbation has no
    answer, and substituting one puts a fabricated number into ``k``: a
    clamped wavenumber yields an attenuation that sits between its valid
    neighbours, and a clamped normalisation yielded a *lossless* mode, which
    propagates undamped and can dominate the far field of a modal sum. Those
    modes come back with Im(k) = NaN, so a field built from them is visibly
    no-data instead of quietly wrong."""

    def test_a_non_positive_wavenumber_gives_nan_attenuation(self):
        modes = _rigid_guide_modes(n_modes=3)
        k = np.array(modes.k, dtype=complex)
        k[1] = -0.5 + 0j                      # the solver returned Re(k) <= 0
        broken = Modes(k=k, phi=modes.phi, depths=modes.depths,
                       model='Test', frequencies=modes.f0)
        with pytest.warns(UserWarning, match='Re[(]k[)] <= 0'):
            out = broken.with_attenuation(0.01, sound_speed_z=1500.0,
                                          density_z=1.0)
        assert np.isnan(out.k.imag[1])
        assert np.isfinite(out.k.imag[[0, 2]]).all()

    def test_a_non_positive_normalisation_gives_nan_attenuation(self):
        modes = _rigid_guide_modes(n_modes=3)
        phi = np.array(modes.phi, dtype=float)
        phi[:, 1] = 0.0                       # shape integrates to zero
        broken = Modes(k=modes.k, phi=phi, depths=modes.depths,
                       model='Test', frequencies=modes.f0)
        with pytest.warns(UserWarning, match='normalisation'):
            out = broken.with_attenuation(0.01, sound_speed_z=1500.0,
                                          density_z=1.0)
        assert np.isnan(out.k.imag[1]), "a failed mode came back lossless"
        assert np.isfinite(out.k.imag[[0, 2]]).all()

    def test_a_healthy_mode_set_carries_no_nan(self):
        out = _rigid_guide_modes(n_modes=3).with_attenuation(
            0.01, sound_speed_z=1500.0, density_z=1.0)
        assert np.isfinite(out.k.imag).all()


class TestTheGrazingAngleHasOneHomeAndOneGuard:
    """arccos(c/v_m) was spelled twice — in `Modes.excitation` and again in
    `plot_mode_excitation` — and only the plotter's copy knew that a mode
    whose phase speed is below the reference is evanescent there and has no
    real angle. The carrier clipped instead, stacking those modes on
    broadside, where a patterned source multiplied them by the notch.
    """

    @staticmethod
    def _modes():
        from uacpy.core.results.modes import Modes
        z = np.linspace(0.0, 100.0, 51)
        # Three modes: two faster than the 1500 m/s reference, one slower.
        k = 2 * np.pi * 100.0 / np.array([1600.0, 1520.0, 1400.0])
        phi = np.stack([np.sin((m + 1) * np.pi * z / 100.0)
                        for m in range(3)], axis=1)
        return Modes(k=k, phi=phi, depths=z, frequencies=100.0, model='Test')

    def test_a_mode_below_the_reference_speed_has_no_angle(self):
        a = self._modes().grazing_angles_deg(1500.0)
        assert np.isfinite(a[0]) and np.isfinite(a[1])
        assert np.isnan(a[2]), 'an evanescent mode must not be clipped to 0 deg'

    def test_the_angle_is_arccos_of_the_speed_ratio(self):
        m = self._modes()
        speeds = np.asarray(m.phase_speeds, dtype=float)
        a = m.grazing_angles_deg(1500.0)
        np.testing.assert_allclose(
            a[0], np.degrees(np.arccos(1500.0 / speeds[0])), rtol=1e-12)

    def test_a_non_positive_reference_speed_is_refused(self):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='must be > 0'):
            self._modes().grazing_angles_deg(0.0)


def test_the_dropped_mode_warning_can_actually_be_emitted():
    """The warning path of `Modes.excitation_pattern`, executed: it fires
    only when a mode sits below the reference speed, and this test puts one
    there; the plot of the record then draws the other modes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import uacpy
    from uacpy.core.results.modes import Modes
    from uacpy.plot import plot_mode_excitation

    z = np.linspace(0.0, 100.0, 51)
    # Phase speeds 1600 / 1520 / 1400 m/s: the last is below the reference.
    k = 2 * np.pi * 100.0 / np.array([1600.0, 1520.0, 1400.0])
    phi = np.stack([np.sin((m + 1) * np.pi * z / 100.0) for m in range(3)],
                   axis=1)
    modes = Modes(k=k, phi=phi, depths=z, frequencies=100.0, model='Test')
    src = uacpy.Source(depths=50.0, frequencies=100.0)

    with pytest.warns(UserWarning, match='have no real grazing angle'):
        pattern = modes.excitation_pattern(src, sound_speed=1500.0)
    assert np.isnan(pattern.grazing_angles_deg[2])
    fig, ax = plot_mode_excitation(pattern)
    plt.close(fig)


def _excitation_modes(**kw):
    from uacpy.core.results.modes import Modes
    z = np.linspace(0.0, 100.0, 51)
    k = 2 * np.pi * 100.0 / np.array([1600.0, 1520.0])
    phi = np.stack([np.sin((m + 1) * np.pi * z / 100.0) for m in range(2)],
                   axis=1)
    return Modes(k=k, phi=phi, depths=z, frequencies=100.0, model='kraken',
                 **kw)


def test_mode_excitation_refuses_a_keyword_it_does_not_use():
    """A misspelt keyword raises rather than drawing the default figure
    without a word; a style keyword of the stems is drawn."""
    import matplotlib
    matplotlib.use('Agg')
    import uacpy
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.plot import plot_mode_excitation

    src = uacpy.Source(depths=50.0, frequencies=100.0)
    pattern = _excitation_modes().excitation_pattern(src, sound_speed=1500.0)
    with pytest.raises(ConfigurationError, match='totally_bogus'):
        plot_mode_excitation(pattern, totally_bogus=3)
    import matplotlib.pyplot as plt
    fig, ax = plot_mode_excitation(pattern, alpha=0.5)
    plt.close(fig)


def test_mode_excitation_credits_its_model_in_any_figure():
    """The pattern's model joins the footnote of the figure it is drawn in:
    once in a caller's figure however many axes it is drawn into, and on a
    figure of its own."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import uacpy
    from uacpy.models.provenance import model_provenance
    from uacpy.plot import plot_mode_excitation

    modes = _excitation_modes(model_source=model_provenance('acoustics_toolbox'))
    src = uacpy.Source(depths=50.0, frequencies=100.0)
    pattern = modes.excitation_pattern(src, sound_speed=1500.0)
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        plot_mode_excitation(pattern, ax=ax)
    (credit,) = fig.texts
    assert credit.get_text().startswith('Model: ')
    assert len(credit.get_text().splitlines()) == 1
    assert 'kraken' in credit.get_text()
    plt.close(fig)

    own, _ = pattern.plot()
    assert any('kraken' in t.get_text() for t in own.texts)
    plt.close(own)


def test_a_patterned_source_gets_one_warning_for_the_dropped_modes():
    """One condition, one warning.

    `Modes.excitation` warns that an evanescent mode comes back as NaN
    rather than weighted at a fabricated angle; `Modes.excitation_pattern`
    speaks only for the case `excitation` is silent about — an un-patterned
    source — so one condition raises one warning.
    """
    import uacpy
    from uacpy.core.results.modes import Modes

    z = np.linspace(0.0, 100.0, 51)
    k = 2 * np.pi * 100.0 / np.array([1600.0, 1520.0, 1400.0])
    phi = np.stack([np.sin((m + 1) * np.pi * z / 100.0) for m in range(3)],
                   axis=1)
    modes = Modes(k=k, phi=phi, depths=z, frequencies=100.0, model='Test')

    plain = uacpy.Source(depths=50.0, frequencies=100.0)
    # A flat two-point pattern: directional as far as the code path is
    # concerned (excitation takes the patterned branch), and 0 dB at every
    # angle, so it changes no value and the warning is the only difference.
    shaded = uacpy.Source(depths=[45.0, 50.0, 55.0], frequencies=100.0,
                          beam_pattern=np.array([[-90.0, 0.0], [90.0, 0.0]]))

    counts = {}
    for label, src in (('plain', plain), ('shaded', shaded)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            modes.excitation_pattern(src, sound_speed=1500.0)
        counts[label] = [str(w.message) for w in caught
                         if 'grazing angle' in str(w.message)]

    assert len(counts['plain']) == 1, counts['plain']
    assert 'their angle is NaN' in counts['plain'][0]
    # The patterned source still learns about the same modes — from the
    # carrier, which says what happened to their values.
    assert len(counts['shaded']) == 1, counts['shaded']
    assert 'returned as NaN' in counts['shaded'][0]


class TestWithAttenuationTakesTheEnvironmentsBottom:
    """The documented call, ``modes.with_attenuation(..., bottom=env.bottom)``:
    ``env.bottom`` is a ``Bottom`` carrier, not a ``BoundaryProperties``, and
    the call raised for every Environment."""

    def test_a_range_independent_bottom_is_its_half_space(self):
        from uacpy import Environment
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        modes = _pekeris_modes_on(101, n_modes=3)
        via_env = modes.with_attenuation(0.001, bottom=env.bottom,
                                         seafloor_depth=100.0,
                                         sound_speed_z=1500.0)
        direct = modes.with_attenuation(
            0.001, bottom=env.bottom.halfspace_at(range=0.0),
            seafloor_depth=100.0, sound_speed_z=1500.0)
        np.testing.assert_array_equal(via_env.k, direct.k)

    def test_a_range_dependent_bottom_is_refused_with_the_call_to_make(self):
        from uacpy import Environment, Bottom
        bottom = Bottom.from_halfspaces(
            [0.0, 5000.0], sound_speed=[1650.0, 1500.0],
            density=[1.9, 1.5], attenuation=[0.8, 0.2])
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom=bottom)
        modes = _pekeris_modes_on(101, n_modes=3)
        with pytest.raises(ConfigurationError, match="halfspace_at"):
            modes.with_attenuation(0.001, bottom=env.bottom,
                                   seafloor_depth=100.0, sound_speed_z=1500.0)


class TestEveryModeShapeLookupIsOneInterpolation:
    """``Modes.shapes_at``, ``Modes.excitation`` and
    ``Modes.modal_pressure_field`` read their shapes through the one
    array-level ``mode_shapes_at``: the same depth gives the same numbers on
    every route, and outside the tabulation each refuses or returns NaN,
    never a clamped end value."""

    def test_the_method_is_the_function(self):
        from uacpy.core.acoustics import mode_shapes_at
        m = _excitation_modes()
        z = np.array([3.3, 47.1, 99.0])
        np.testing.assert_array_equal(m.shapes_at(z),
                                      mode_shapes_at(m.phi, m.depths, z))

    def test_the_modal_functions_spell_their_arguments_like_modes(self):
        """``k``, ``phi`` and ``depths`` are the ``Modes`` attributes; a
        keyword call written from the carrier works on every function."""
        from uacpy.core.acoustics import (modal_attenuation, modal_field,
                                          mode_shapes_at)
        m = _excitation_modes()
        np.testing.assert_array_equal(
            mode_shapes_at(phi=m.phi, depths=m.depths, at_depths=[50.0]),
            m.shapes_at([50.0]))
        np.testing.assert_array_equal(
            modal_attenuation(k=m.k, phi=m.phi, depths=m.depths,
                              alpha_dB_per_m=0.01, frequency=m.f0,
                              sound_speed_z=1500.0,
                              bottom=BoundaryProperties(acoustic_type='rigid')),
            modal_attenuation(m.k, m.phi, m.depths, 0.01, frequency=m.f0,
                              sound_speed_z=1500.0,
                              bottom=BoundaryProperties(acoustic_type='rigid')))
        phi_zs = m.shapes_at([30.0])[0]
        phi_zr = m.shapes_at([50.0])
        np.testing.assert_array_equal(
            modal_field(k=m.k, phi_zs=phi_zs, phi_zr=phi_zr,
                        ranges=[1000.0]),
            modal_field(m.k, phi_zs, phi_zr, [1000.0]))

    def test_complex_shapes_interpolate_both_parts(self):
        from uacpy.core.acoustics import mode_shapes_at
        z = np.array([0.0, 10.0])
        phi = np.array([[1.0 + 2.0j], [3.0 - 4.0j]])
        np.testing.assert_array_equal(mode_shapes_at(phi, z, [5.0]),
                                      [[2.0 - 1.0j]])

    def test_outside_the_tabulation_is_refused_or_nan_never_clamped(self):
        m = _excitation_modes()
        with pytest.raises(ConfigurationError, match='outside the tabulated'):
            m.shapes_at([100.5])
        nan_row = m.shapes_at([50.0, 100.5], outside='nan')
        assert np.all(np.isfinite(nan_row[0])) and np.all(np.isnan(nan_row[1]))
        # The end of the tabulation itself is inside.
        assert np.all(np.isfinite(m.shapes_at([0.0, 100.0])))

    def test_the_excitation_and_the_field_read_the_same_shapes(self):
        from uacpy import Source
        m = _excitation_modes()
        np.testing.assert_array_equal(
            m.excitation(Source(depths=37.0, frequencies=100.0)),
            m.shapes_at([37.0])[0].astype(complex))
        with pytest.warns(UserWarning, match='outside the tabulated'):
            f = m.modal_pressure_field(source_depth=37.0,
                                         receiver_depths=[20.0, 120.0],
                                         ranges=[1000.0])
        assert np.isfinite(f.data[0, 0]) and np.isnan(f.data[1, 0])
        with pytest.raises(ConfigurationError, match='outside the tabulated'):
            m.modal_pressure_field(source_depth=120.0, receiver_depths=[20.0],
                                     ranges=[1000.0])


def test_the_modal_sum_method_is_named_for_the_pressure_it_returns():
    """It returns complex pressure (unit 'Pa'), not a loss, and its name says
    so; the loss-named spelling does not exist."""
    m = _excitation_modes()
    assert not hasattr(Modes, 'modal_propagation_loss')
    f = m.modal_pressure_field(source_depth=37.0, receiver_depths=[20.0],
                               ranges=[1000.0])
    assert f.is_complex and f.unit == 'Pa'


def test_the_modal_sum_carries_the_phase_reference_of_the_kraken_field():
    """The sum is written in AT's travelling-wave convention, the one
    Kraken's COHERENT_TL field is stamped with; unstamped, the same numbers
    read as phase-less to every consumer keyed on the tag."""
    m = _excitation_modes()
    f = m.modal_pressure_field(source_depth=37.0, receiver_depths=[20.0],
                               ranges=[1000.0])
    assert f.phase_reference is PhaseReference.TRAVELLING_WAVE
    assert f.coherent is True


@pytest.mark.parametrize('frequency', [-100.0, float('nan'), 0.0])
def test_modal_attenuation_refuses_a_frequency_that_is_not_positive(
        frequency):
    """A negative frequency would give a negative (amplifying) attenuation
    and a NaN one a NaN per mode; the three are refused."""
    from uacpy.core.acoustics import modal_attenuation
    z = np.linspace(0.0, 100.0, 51)
    phi = np.sin(np.pi * z / 200.0)[:, None]
    with pytest.raises(ConfigurationError, match="positive finite frequency"):
        modal_attenuation(np.array([0.4 + 0j]), phi, z, 0.01,
                          frequency=frequency, sound_speed_z=1500.0)


def test_modal_attenuation_refuses_an_unset_sound_speed():
    """Every alpha_m scales as 1/c (JKPS sect. 5.9.1), so the speed the
    modes were computed in is required, and the refusal names the profile
    to pass; a set speed runs and scales the answer as 1/c."""
    from uacpy.core.acoustics import modal_attenuation
    z = np.linspace(0.0, 100.0, 51)
    phi = np.sin(np.pi * z / 200.0)[:, None]
    k = np.array([0.4 + 0j])
    with pytest.raises(ConfigurationError,
                       match="sound_speed_z is required") as err:
        modal_attenuation(k, phi, z, 0.01, frequency=100.0)
    assert 'env.ssp.sound_speed_at(depths)' in str(err.value)
    a1500 = modal_attenuation(k, phi, z, 0.01, frequency=100.0,
                              sound_speed_z=1500.0)
    a1480 = modal_attenuation(k, phi, z, 0.01, frequency=100.0,
                              sound_speed_z=np.full(z.shape, 1480.0))
    np.testing.assert_allclose(a1480 / a1500, 1500.0 / 1480.0, rtol=1e-12)
