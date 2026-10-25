"""Time-frequency transforms in ``uacpy.acoustic_signal.timefreq``.

The analytic signal and its envelope and instantaneous frequency; the
spectrogram; the continuous wavelet transform and its inverse; the
Wigner-Ville distribution; and the cepstrum family, real and complex.

Three things are pinned here. **Agreement** — the spectrogram is checked
against scipy at matched settings, so a default that drifts apart shows up as
a number rather than as a shape. **Invertibility** — a transform that claims
an inverse must return the input, so ``inverse_cwt`` and
``inverse_complex_cepstrum`` are checked against round trips rather than
against a reference implementation. And **what the transform is entitled to
assume**: an axis that is not monotonic, a rate that is not positive, a window
longer than the record. Each is refused by name rather than answered with a
number that looks plausible.

The plotters that draw these transforms are exercised alongside them, since a
transform and the figure it produces share the axis conventions.
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.signal import get_window as _get_window  # noqa: E402
from scipy.signal import spectrogram as _scipy_spec  # noqa: E402

from uacpy.acoustic_signal import (  # noqa: E402
    analytic_signal,
    cepstrum,
    complex_cepstrum,
    cwt,
    envelope,
    instantaneous_frequency,
    inverse_complex_cepstrum,
    inverse_cwt,
    spectrogram,
    wigner_ville,
)
from uacpy.acoustic_signal.timefreq import _smoothing_window
from uacpy.core.exceptions import ConfigurationError  # noqa: E402
from uacpy.visualization.plots.signal import (  # noqa: E402
    plot_cepstrum, plot_cwt, plot_spectrogram, plot_wigner_ville)

FS = 10000.0


# ── round trips, refusals, and what each transform assumes ──────────────────

class TestTimeFrequency:
    def test_analytic_signal_real_part(self):
        x = np.cos(2 * np.pi * 50 * np.arange(1000) / FS)
        z = analytic_signal(x)
        assert np.allclose(z.real, x, atol=1e-9)

    def test_envelope_of_tone_is_flat(self):
        x = np.cos(2 * np.pi * 200 * np.arange(2000) / FS)
        env = envelope(x)
        assert np.std(env[100:-100]) < 0.05

    def test_instantaneous_frequency_of_tone(self):
        f0 = 300.0
        x = np.cos(2 * np.pi * f0 * np.arange(2000) / FS)
        inst = instantaneous_frequency(x, FS)
        # np.gradient gives a centred, time-aligned estimate of length len(x).
        assert inst.shape == x.shape
        assert np.median(inst[50:-50]) == pytest.approx(f0, abs=2.0)

    @pytest.mark.parametrize('name, call', [
        ('analytic_signal', lambda x: analytic_signal(x)),
        ('envelope', lambda x: envelope(x)),
        ('instantaneous_frequency', lambda x: instantaneous_frequency(x, FS)),
    ])
    def test_each_refusal_names_the_function_called(self, name, call):
        """``envelope`` and ``instantaneous_frequency`` refuse a scalar or a
        complex record in their own name, not in ``analytic_signal``'s."""
        from uacpy.core.exceptions import ConfigurationError
        for bad in (np.float64(0.0), np.ones(100, complex)):
            with pytest.raises(ConfigurationError, match=rf"^{name}: "):
                call(bad)

    @pytest.mark.parametrize('call', [
        lambda x, **k: analytic_signal(x, **k),
        lambda x, **k: envelope(x, **k),
        lambda x, **k: instantaneous_frequency(x, FS, **k),
    ])
    def test_a_multichannel_record_is_transformed_channel_by_channel(
            self, call):
        """Time along ``axis``, every other axis a channel: each row is the
        1-D answer for that row, and the layout of ``data`` is kept."""
        t = np.arange(2000) / FS
        x = np.stack([np.cos(2 * np.pi * 200 * t),
                      0.5 * np.cos(2 * np.pi * 310 * t + 1.0)])
        rows = call(x)
        assert rows.shape == x.shape
        for i in range(2):
            np.testing.assert_allclose(rows[i], call(x[i]), rtol=1e-12,
                                       atol=1e-12)
        np.testing.assert_allclose(call(x.T, axis=0), rows.T, rtol=1e-12,
                                   atol=1e-12)

    def test_wigner_ville_localises_tone(self):
        f0 = 250.0
        x = np.cos(2 * np.pi * f0 * np.arange(256) / FS)
        f, t, W = wigner_ville(x, FS)
        peak_f = f[np.argmax(W.mean(axis=1))]
        assert peak_f == pytest.approx(f0, abs=FS / 256)

    def test_wigner_ville_nfft_grows_frequency_axis(self):
        x = np.cos(2 * np.pi * 250.0 * np.arange(256) / FS)
        f, t, W = wigner_ville(x, FS, nfft=512)
        assert W.shape == (512, 256) and f.size == 512
        assert f[np.argmax(W.mean(axis=1))] == pytest.approx(250.0, abs=FS / 512)

    def test_wigner_ville_smoothing_suppresses_cross_terms(self):
        # Two tones produce a spurious cross-term midway between them in the
        # plain WVD; smoothed-pseudo-WVD windows attenuate it.
        nfft_n = 256
        nn = np.arange(nfft_n)
        x = np.cos(2 * np.pi * 150.0 * nn / FS) + np.cos(2 * np.pi * 400.0 * nn / FS)
        f, _, W_plain = wigner_ville(x, FS)
        _, _, W_smooth = wigner_ville(x, FS, lag_smoothing=65, time_smoothing=33)
        mid = np.argmin(np.abs(f - 275.0))   # cross-term location
        band = slice(mid - 2, mid + 3)
        # Cross-terms oscillate in time, so use magnitude (not a time-mean that
        # would cancel them); smoothing damps that oscillation.
        cross_plain = np.abs(W_plain[band]).mean()
        cross_smooth = np.abs(W_smooth[band]).mean()
        assert cross_smooth < 0.5 * cross_plain

    def test_wigner_ville_axis_order_matches_siblings(self):
        """All three time-frequency results carry an ``(n_freq, n_time)``
        payload, so all three must name their axes in that order — otherwise a
        square distribution transposes silently."""
        from uacpy.acoustic_signal.cqt import constant_q_spectrogram
        from uacpy.acoustic_signal.timefreq import (
            SpectrogramResult, WignerVilleResult, spectrogram,
        )
        assert (WignerVilleResult._fields[:2]
                == SpectrogramResult._fields[:2] == ("frequencies", "times"))
        x = np.cos(2 * np.pi * 250.0 * np.arange(1024) / FS)
        for res in (wigner_ville(x[:256], FS), spectrogram(x, FS, nperseg=256),
                    constant_q_spectrogram(x, FS, freq_min=200.0, freq_max=2000.0)):
            assert res[2].shape == (res.frequencies.size, res.times.size)

    def test_wigner_ville_nfft_truncation_raises(self):
        with pytest.raises(ConfigurationError, match='must be >= n'):
            wigner_ville(np.zeros(256), FS, nfft=128)

    def test_wigner_ville_refuses_negative_frequency_complex_input(self):
        """The discrete WVD is periodic in frequency with period fs/2, so a
        complex component at -f is drawn at fs/2 - f on the [0, fs/2) axis
        (-100 Hz at fs = 1 kHz peaked at 400 Hz). A complex signal with its
        content at +f, like an analytic signal, is drawn where it is."""
        from uacpy.acoustic_signal.timefreq import _WIGNER_NEGATIVE_ENERGY_MAX
        fs, t = 1000.0, np.arange(256) / 1000.0
        with pytest.raises(ConfigurationError, match='negative frequencies'):
            wigner_ville(np.exp(-2j * np.pi * 100.0 * t), fs)
        f, _, W = wigner_ville(np.exp(2j * np.pi * 100.0 * t), fs)
        assert f[np.argmax(W.mean(axis=1))] == pytest.approx(100.0,
                                                             abs=fs / 256)
        # Both sides of the energy-fraction threshold: a -f component of
        # energy fraction just under / just over the cap.
        up = np.exp(2j * np.pi * 100.0 * t)
        down = np.exp(-2j * np.pi * 100.0 * t)
        for frac, refused in ((0.9 * _WIGNER_NEGATIVE_ENERGY_MAX, False),
                              (1.1 * _WIGNER_NEGATIVE_ENERGY_MAX, True)):
            z = np.sqrt(1.0 - frac) * up + np.sqrt(frac) * down
            if refused:
                with pytest.raises(ConfigurationError,
                                   match='energy is at negative frequencies'):
                    wigner_ville(z, fs)
            else:
                wigner_ville(z, fs)

    def test_wigner_ville_refuses_surface_past_cell_cap_before_allocating(
            self, monkeypatch):
        # (nfft, n) = (1 << 17, 2000) is 2.6e8 float64 cells, past the 1 << 27
        # ceiling ambiguity_function shares. The refusal must come before
        # np.zeros runs: the kernel backs the surface lazily, so a cap checked
        # after the allocation would still let the per-time loop swap the host
        # instead of raising.
        import uacpy.acoustic_signal.timefreq as timefreq

        class AllocationAttempted(Exception):
            pass

        class NumpyRefusingZeros:
            def __getattr__(self, name):
                if name == "zeros":
                    def refuse(*args, **kwargs):
                        raise AllocationAttempted(args)
                    return refuse
                return getattr(np, name)

        monkeypatch.setattr(timefreq, "np", NumpyRefusingZeros())
        z = np.ones(2000, dtype=complex)
        with pytest.raises(ConfigurationError, match=r"131072 x 2000.*nfft"):
            wigner_ville(z, 48000.0, nfft=1 << 17)

    def test_wigner_ville_cell_cap_admits_equality_and_refuses_one_past(
            self, monkeypatch):
        import uacpy.acoustic_signal.timefreq as timefreq
        n = 64
        monkeypatch.setattr(timefreq, "_MAX_WIGNER_CELLS", n * n)
        z = np.ones(n, dtype=complex)
        assert wigner_ville(z, FS, nfft=n).distribution.shape == (n, n)
        with pytest.raises(ConfigurationError, match=r"65 x 64 = 4160"):
            wigner_ville(z, FS, nfft=n + 1)

    def test_wigner_ville_time_marginal_and_energy(self):
        # Defining WVD property (convention-independent): sum_f W(t,f) is
        # exactly proportional to the instantaneous power |z(t)|^2, and the
        # total integrates to the signal energy — validates the normalisation.
        n = 256
        t = np.arange(n) / FS
        x = np.cos(2 * np.pi * 0.1 * FS * t) * np.exp(-((t - t[n // 3]) / 0.04) ** 2)
        power = np.abs(analytic_signal(x)) ** 2
        _, _, W = wigner_ville(x, FS)
        m = power > 1e-6 * power.max()
        ratio = W.sum(axis=0)[m] / power[m]
        assert np.allclose(ratio, n, rtol=1e-9)            # constant = N exactly
        assert np.isclose(W.sum(), n * power.sum(), rtol=1e-9)   # energy

    def test_spwvd_smoothing_preserves_invariants(self):
        # Signal localised to the window centre so the time-smoothing window is
        # never edge-clipped (its energy conservation is then exact).
        n = 256
        t = np.arange(n) / FS
        x = np.cos(2 * np.pi * 0.12 * FS * t) * np.exp(-((t - t[n // 2]) / 0.0025) ** 2)
        power = np.abs(analytic_signal(x)) ** 2
        m = power > 1e-6 * power.max()
        _, _, W = wigner_ville(x, FS)
        # pseudo-WVD: the lag window has h(0)=1, so the time marginal is intact
        _, _, Wp = wigner_ville(x, FS, lag_smoothing=65)
        assert np.allclose(Wp.sum(axis=0)[m] / power[m], n, rtol=1e-9)
        # smoothed-pseudo-WVD: the (Σg-normalised) time window conserves energy
        _, _, Ws = wigner_ville(x, FS, lag_smoothing=65, time_smoothing=33)
        assert np.isclose(Ws.sum(), W.sum(), rtol=1e-9)

    def test_cepstrum_finite(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(512)
        assert np.all(np.isfinite(cepstrum(x).cepstrum))
        assert np.all(np.isfinite(complex_cepstrum(x).cepstrum))

    def test_complex_cepstrum_round_trip(self):
        # Smooth signal: phase unwraps cleanly so the homomorphic round trip
        # is near-exact (white noise is the pathological case for unwrap).
        t = np.arange(256) / FS
        x = np.sin(2 * np.pi * 60 * t) * np.exp(-0.5 * ((t - 0.12) / 0.04) ** 2)
        rec = inverse_complex_cepstrum(complex_cepstrum(x))
        assert np.max(np.abs(x - rec)) < 1e-8

    def test_cepstrum_echo_peak(self):
        # An echo at delay D shows a cepstral peak at quefrency D.
        rng = np.random.default_rng(0)
        n = 2048
        x = rng.standard_normal(n)
        d = 120
        x[d:] += 0.8 * x[:-d]
        c = cepstrum(x).cepstrum
        lo, hi = 20, n // 2
        assert lo + np.argmax(c[lo:hi]) == pytest.approx(d, abs=1)

    def test_cepstrum_window_nfft_lifter(self):
        rng = np.random.default_rng(1)
        n = 512
        x = rng.standard_normal(n)
        c = cepstrum(x, window="hann", nfft=1024).cepstrum
        assert c.size == 1024 and np.all(np.isfinite(c))
        # Long-pass lifter zeros the low quefrencies (spectral envelope).
        lifted = cepstrum(x, lifter=-10).cepstrum
        assert np.allclose(lifted[:10], 0.0) and lifted[0] == 0.0

    def test_cepstrum_echo_survives_longpass_lifter(self):
        rng = np.random.default_rng(0)
        n = 2048
        x = rng.standard_normal(n)
        d = 120
        x[d:] += 0.8 * x[:-d]
        c = cepstrum(x, lifter=-30).cepstrum  # remove smooth envelope, keep echo peak
        lo, hi = 40, n // 2
        assert lo + np.argmax(c[lo:hi]) == pytest.approx(d, abs=1)

    def test_cepstrum_nfft_truncation_raises(self):
        with pytest.raises(ConfigurationError,
                           match=r'must be >= the record length \(512\)'):
            cepstrum(np.zeros(512), nfft=256)

    def test_the_cepstrum_window_defaults_to_no_taper(self):
        """``'boxcar'`` is the default, and ``None`` selects it."""
        x = np.random.default_rng(2).standard_normal(512)
        plain = np.fft.irfft(np.log(np.abs(np.fft.rfft(x))))
        np.testing.assert_allclose(cepstrum(x).cepstrum, plain, atol=1e-12)
        np.testing.assert_array_equal(cepstrum(x, window=None).cepstrum,
                                      cepstrum(x, window='boxcar').cepstrum)
        assert not np.allclose(cepstrum(x, window='hann').cepstrum, plain)

    def test_a_multichannel_cepstrum_puts_the_quefrencies_last(self):
        x = np.random.default_rng(3).standard_normal((3, 512))
        both = cepstrum(x, FS, nfft=1024, lifter=-4)
        assert both.cepstrum.shape == (3, 1024)
        for i in range(3):
            np.testing.assert_allclose(
                both.cepstrum[i],
                cepstrum(x[i], FS, nfft=1024, lifter=-4).cepstrum,
                rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cepstrum(x.T, FS, axis=0).cepstrum,
                                   cepstrum(x, FS).cepstrum, rtol=1e-12,
                                   atol=1e-12)

    def test_the_complex_cepstrum_carries_its_quefrencies(self):
        x = np.random.default_rng(4).standard_normal(256)
        r = complex_cepstrum(x, sample_rate=FS)
        np.testing.assert_array_equal(r.quefrencies, np.arange(256) / FS)
        np.testing.assert_array_equal(complex_cepstrum(x).quefrencies,
                                      np.arange(256.0))
        c, delay = r                         # the tuple is unchanged
        np.testing.assert_array_equal(c, complex_cepstrum(x).cepstrum)
        fig, ax = r.plot()
        np.testing.assert_allclose(ax.get_lines()[0].get_xdata(),
                                   r.quefrencies)
        assert ax.get_xlabel() == 'Quefrency (s)'
        plt.close(fig)
        np.testing.assert_allclose(inverse_complex_cepstrum(r),
                                   inverse_complex_cepstrum(
                                       complex_cepstrum(x)))


class TestCWT:
    def test_a_multichannel_record_gives_one_scalogram_per_channel(self):
        x = np.random.default_rng(5).standard_normal((2, 3, 512))
        r = cwt(x, FS, n_frequencies=6)
        assert r.coefficients.shape == (2, 3, 6, 512)
        np.testing.assert_allclose(
            r.coefficients[1, 2], cwt(x[1, 2], FS, n_frequencies=6).coefficients,
            rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            cwt(np.moveaxis(x, -1, 0), FS, n_frequencies=6,
                axis=0).coefficients, r.coefficients, rtol=1e-12, atol=1e-12)
        assert r.to_xarray()['coefficients'].dims == (
            'coefficients_dim0', 'coefficients_dim1', 'frequencies', 'times')

    @pytest.mark.parametrize("wavelet", ["morlet", "paul", "dog"])
    def test_localizes_tone(self, wavelet):
        x = np.cos(2 * np.pi * 200 * np.arange(2048) / FS)
        freqs, _, W = cwt(x, FS, wavelet=wavelet)
        ridge = freqs[np.argmax(np.abs(W).mean(axis=1))]
        assert ridge == pytest.approx(200.0, rel=0.08)

    def test_shape_and_explicit_freqs(self):
        x = np.cos(2 * np.pi * 100 * np.arange(1024) / FS)
        freqs = np.array([50.0, 100.0, 200.0])
        f, _, W = cwt(x, FS, frequencies=freqs)
        assert W.shape == (3, 1024)
        assert np.iscomplexobj(W)

    @pytest.mark.parametrize("fs", [4000.0, 8000.0, 16000.0, 22050.0,
                                    44100.0, 48000.0, 96000.0])
    def test_default_grid_runs_from_four_cycles_to_exactly_nyquist(self, fs):
        # The default grid caps itself at fs/2, which the analyser rule admits
        # (require_at_most_nyquist); its endpoints are exact, not 10**log10.
        n = 1024
        x = np.cos(2 * np.pi * 0.1 * fs * np.arange(n) / fs)
        freqs, _, W = cwt(x, fs)
        assert freqs[-1] == fs / 2.0
        assert freqs[0] == 4.0 * fs / n
        assert W.shape == (freqs.size, n)

    def test_explicit_grid_admits_nyquist_and_refuses_one_ulp_past(self):
        x = np.cos(2 * np.pi * 100 * np.arange(256) / FS)
        nyq = FS / 2.0
        f, _, _ = cwt(x, FS, frequencies=[100.0, nyq])
        assert f[-1] == nyq
        with pytest.raises(ConfigurationError, match="above the Nyquist"):
            cwt(x, FS, frequencies=[100.0, np.nextafter(nyq, np.inf)])

    def test_bad_wavelet_raises(self):
        with pytest.raises(ConfigurationError, match="unknown wavelet 'haar'"):
            cwt(np.zeros(128), FS, wavelet="haar")

    @pytest.mark.parametrize("wavelet", ["morlet", "paul", "dog"])
    def test_icwt_round_trip_shape(self, wavelet):
        t = np.arange(512) / FS
        x = (np.sin(2 * np.pi * 60 * t) * np.exp(-0.5 * ((t - 0.25) / 0.05) ** 2)
             + 0.4 * np.sin(2 * np.pi * 150 * t))
        xr = inverse_cwt(cwt(x, FS, wavelet=wavelet, n_frequencies=96))
        # A 96-scale bank over a finite frequency span cannot resolve the
        # identity, and the cone of influence corrupts both ends of the record,
        # so 0.95 is a shape check across all three wavelets rather than a
        # reconstruction bound. The amplitude fidelity that IS pinned lives in
        # test_icwt_amplitude_holds_for_nondefault_orders, which measures the
        # interior only.
        assert np.corrcoef(x, xr)[0, 1] > 0.95

    def test_icwt_takes_the_cwt_result_whole(self):
        """The result carries the rate and the wavelet settings the inverse
        needs; bare coefficients are refused, and coefficients that no
        longer match the frequencies after a ``_replace`` too."""
        with pytest.raises(ConfigurationError,
                           match=r'^inverse_cwt: takes the CWTResult cwt '
                                 r'returned') as e:
            inverse_cwt(np.zeros((3, 10)))
        assert '_replace(coefficients=' in str(e.value)
        r = cwt(np.random.default_rng(0).standard_normal(256), FS,
                n_frequencies=8)
        assert (r.sample_rate, r.wavelet, r.w0, r.order) == (
            FS, 'morlet', 6.0, None)
        with pytest.raises(ConfigurationError,
                           match=r'coefficients must be \(\.\.\., '
                                 r'n_frequencies, n_time\)'):
            inverse_cwt(r._replace(coefficients=np.zeros((3, 10))))

    def test_the_forward_settings_survive_every_save_form(self, tmp_path):
        """The settings the inverse reads, including the ``None`` of the
        shape setting the wavelet does not read, come back from dict,
        xarray and netCDF, so a saved scalogram still inverts."""
        xr = pytest.importorskip('xarray')
        from uacpy.acoustic_signal import CWTResult
        r = cwt(np.random.default_rng(0).standard_normal(256), FS,
                wavelet='paul', n_frequencies=8)
        r.to_netcdf(tmp_path / 'r.nc')
        with xr.open_dataset(tmp_path / 'r.nc') as ds:
            from_file = CWTResult.from_xarray(ds.load())
        for back in (CWTResult.from_dict(r.to_dict()),
                     CWTResult.from_xarray(r.to_xarray()), from_file):
            assert (back.sample_rate, back.wavelet, back.w0, back.order) == (
                FS, 'paul', None, 4)
            np.testing.assert_allclose(inverse_cwt(back), inverse_cwt(r),
                                       rtol=1e-12, atol=1e-15)

    def test_icwt_reconstructs_every_channel(self):
        """A multichannel cwt (channel axes first) goes back whole: each
        channel is the 1-D inverse of that channel, channels first and time
        last."""
        rng = np.random.default_rng(3)
        x = rng.standard_normal((2, 3, 512))
        r = cwt(x, FS, wavelet='paul', n_frequencies=24)
        assert r.order == 4 and r.w0 is None
        back = inverse_cwt(r)
        assert back.shape == (2, 3, 512)
        for i in range(2):
            for j in range(3):
                np.testing.assert_allclose(
                    back[i, j],
                    inverse_cwt(cwt(x[i, j], FS, wavelet='paul',
                                    n_frequencies=24)),
                    rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("wavelet,kw", [
        ("morlet", {"w0": 4.0}), ("morlet", {"w0": 6.0}), ("morlet", {"w0": 12.0}),
        ("paul", {"order": 2}), ("paul", {"order": 4}), ("paul", {"order": 8}),
        ("dog", {"order": 2}), ("dog", {"order": 4}), ("dog", {"order": 8}),
    ])
    def test_icwt_amplitude_holds_for_nondefault_orders(self, wavelet, kw):
        """``inverse_cwt`` must reconstruct at the right amplitude for whatever
        ``w0``/``order`` :func:`cwt` was run with — pinned reconstruction
        constants mis-scale non-default orders by up to 2x and, for DOG m=4,
        invert the sign."""
        n = 2048
        t = np.arange(n) / FS
        x = (1.7 * np.sin(2 * np.pi * 450.0 * t)
             + 0.8 * np.sin(2 * np.pi * 1500.0 * t))
        xr = inverse_cwt(cwt(x, FS, wavelet=wavelet, n_frequencies=200, **kw))
        mid = slice(n // 4, 3 * n // 4)      # outside the cone of influence
        assert np.std(xr[mid]) / np.std(x[mid]) == pytest.approx(1.0, rel=0.06)

    @pytest.mark.parametrize("wavelet,w0,order,c_delta,psi0", [
        ("morlet", 6.0, 2, 0.776, 0.7511),
        ("paul", 6.0, 4, 1.132, 1.079),
        ("dog", 6.0, 2, 3.541, 0.867),
    ])
    def test_reconstruction_constants_match_torrence_compo(
            self, wavelet, w0, order, c_delta, psi0):
        """The derived constants must agree with Torrence & Compo (1998)
        Table 2 at the three tabulated orders.

        Theory-vs-numeric tolerances, not float noise. ``_reconstruction_constants``
        derives both by quadrature while T&C's caption calls the table
        "empirically derived", so the two disagree by a real, wavelet-dependent
        amount: C_delta is out by 0.31 % (Morlet), 0.10 % (Paul) and 2.13 %
        (DOG m=2, 3.616 derived vs 3.541 tabulated) — rel=0.03 is sized by the
        DOG case. psi0(0) is a closed-form integral and matches to <4e-4, so
        rel=0.01 only has to cover T&C's 4-significant-figure rounding.
        """
        from uacpy.acoustic_signal.timefreq import _reconstruction_constants
        cd, p0 = _reconstruction_constants(wavelet, w0, order)
        assert cd == pytest.approx(c_delta, rel=0.03)
        assert p0 == pytest.approx(psi0, rel=0.01)

    @pytest.mark.parametrize("order", [1, 3, 5])
    def test_icwt_odd_dog_order_raises(self, order):
        """An odd DOG is an odd function: psi0(0) = 0 and the eq.-11 inverse
        does not exist. Reject it instead of dividing by a pinned constant."""
        r = cwt(np.zeros(512), FS, wavelet="dog", order=order, n_frequencies=16)
        with pytest.raises(ConfigurationError, match='is an odd function'):
            inverse_cwt(r)

    @pytest.mark.parametrize("wavelet, unread, value", [
        ("morlet", "order", 3), ("paul", "w0", 10.0), ("dog", "w0", 10.0)])
    def test_a_setting_the_wavelet_does_not_read_gets_a_notice(
            self, wavelet, unread, value):
        """Morlet reads ``w0`` alone, Paul and DOG read ``order`` alone: a
        given setting the wavelet does not read is named in a
        FallbackWarning by both ``cwt`` and ``inverse_cwt``, and the
        transform is the unset one, coefficient for coefficient. The
        settings the wavelet reads, and unset ones, pass silently."""
        from uacpy.core.exceptions import FallbackWarning
        x = np.sin(2 * np.pi * 60 * np.arange(1024) / FS)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            base = cwt(x, FS, wavelet=wavelet, n_frequencies=16)
            read = {"morlet": {"w0": 8.0}, "paul": {"order": 6},
                    "dog": {"order": 4}}[wavelet]
            cwt(x, FS, wavelet=wavelet, n_frequencies=16, **read)
            x0 = inverse_cwt(base)
        with pytest.warns(FallbackWarning,
                          match=rf"^cwt: wavelet='{wavelet}' does not read "
                                rf"{unread}= \(got {value!r}\)"):
            got = cwt(x, FS, wavelet=wavelet, n_frequencies=16,
                      **{unread: value})
        np.testing.assert_array_equal(got.coefficients, base.coefficients)
        with pytest.warns(FallbackWarning,
                          match=rf"^inverse_cwt: wavelet='{wavelet}' does "
                                rf"not read {unread}="):
            back = inverse_cwt(base._replace(**{unread: value}))
        np.testing.assert_array_equal(back, x0)


class TestComplexCepstrumRemovesLinearPhase:
    """The unwrapped phase of a delayed signal carries a linear ramp whose
    inverse transform is a ``1/q`` tail. Left in, it swamps the echo structure
    the cepstrum exists to show — an echo at quefrency 120 measured 0.195
    against a tail of 100 at q=1 — and makes the result depend on the
    signal's absolute arrival time rather than on its echo delays."""

    @staticmethod
    def _two_arrivals(n=1024, t0=50, gap=120, amp=0.6):
        x = np.zeros(n)
        x[t0] = 1.0
        x[t0 + gap] = amp
        return x

    def test_echo_dominates_the_tail(self):
        from uacpy.acoustic_signal import complex_cepstrum
        c = np.asarray(complex_cepstrum(self._two_arrivals()).cepstrum)
        assert abs(c[120]) == pytest.approx(0.6, abs=1e-6)
        assert abs(c[1]) < 1e-9          # the 1/q tail is gone

    def test_result_is_independent_of_arrival_time(self):
        # The discriminating property: the cepstrum describes echo delays, so
        # shifting the whole signal must not change it.
        from uacpy.acoustic_signal import complex_cepstrum
        a = np.asarray(complex_cepstrum(self._two_arrivals(t0=50)).cepstrum)
        b = np.asarray(complex_cepstrum(self._two_arrivals(t0=200)).cepstrum)
        assert np.max(np.abs(a - b)) < 1e-9

    def test_round_trip_is_exact(self):
        from uacpy.acoustic_signal import (complex_cepstrum,
                                           inverse_complex_cepstrum)
        x = self._two_arrivals()
        assert np.max(np.abs(x - inverse_complex_cepstrum(
            complex_cepstrum(x)))) < 1e-9


# ── agreement with scipy, and the plotters that draw these transforms ───────

def test_spectrogram_matches_scipy():
    x = np.random.default_rng(0).standard_normal(48000)
    # spectrogram resolves noverlap=None to half a segment, as welch does;
    # the reference states the same overlap.
    f0, t0, S0 = _scipy_spec(x, 48000.0, window="hann", nperseg=8192,
                             noverlap=4096, scaling="density", mode="psd")
    f, t, S = spectrogram(x, 48000.0)
    assert np.allclose(f, f0) and np.allclose(S, S0)
    fig, ax = plot_spectrogram(f, t, S)
    assert ax.images
    plt.close(fig)


def test_timefreq_plots():
    fs = 1000.0
    x = np.sin(2 * np.pi * 50 * np.arange(1024) / fs)
    fr, _, W = cwt(x, fs, frequencies=np.linspace(20, 200, 40))
    fig, ax = plot_cwt(fr, W, fs)
    assert ax.collections
    plt.close(fig)
    f, t, wv = wigner_ville(x[:256], fs)
    fig, ax = plot_wigner_ville(f, t, wv)
    plt.close(fig)
    c = cepstrum(x).cepstrum
    fig, ax = plot_cepstrum(c, sample_rate=fs)
    assert ax.lines
    plt.close(fig)

def test_an_odd_window_keeps_the_transform_real_and_an_even_one_is_refused():
    """An odd window centred on its middle sample keeps acc(-tau) =
    conj(acc(tau)), so the imaginary part the transform discards is pure
    rounding error. An even-length window has no centre sample: it is
    refused, naming the odd lengths to pass, rather than rewritten."""
    fs = 1000.0
    x = np.sin(2 * np.pi * 100 * np.arange(256) / fs)
    even = _get_window("hann", 4, fftbins=False)
    odd = np.delete(even, even.size // 2)
    hv, Lh = _smoothing_window(odd, "freq_window")
    assert hv.size % 2 == 1
    np.testing.assert_allclose(hv, hv[::-1])
    # Measure the imaginary part wigner_ville's `.real` discards by rebuilding
    # its lag kernel with the same window.
    z = analytic_signal(x)
    n = z.size
    num = den = 0.0
    for ti in range(n):
        taumax = min(ti, n - 1 - ti, Lh)
        taus = np.arange(-taumax, taumax + 1)
        kernel = np.zeros(n, dtype=complex)
        kernel[(taus + n) % n] = (z[ti + taus] * np.conj(z[ti - taus])
                                  * hv[Lh + taus])
        F = np.fft.fft(kernel)
        num += np.sum(np.imag(F) ** 2)
        den += np.sum(np.real(F) ** 2)
    assert np.sqrt(num / den) < 1e-12
    for name in ("lag_smoothing", "time_smoothing"):
        with pytest.raises(ConfigurationError,
                           match=rf"^wigner_ville: {name} is 4 samples long, "
                                 r"an even length") as caught:
            wigner_ville(x, fs, **{name: even})
        assert "Pass a window of 3 or 5 samples" in str(caught.value)
        with pytest.raises(ConfigurationError,
                           match=rf"^wigner_ville: {name} is 6 samples long"):
            wigner_ville(x, fs, **{name: 6})
    assert wigner_ville(x, fs, lag_smoothing=odd).distribution.shape == (256,
                                                                         256)


def test_analytic_on_complex_data_gets_a_notice():
    """``analytic`` says how a REAL record is formed; on complex data it is
    not read, so a given one is named in a FallbackWarning and the result is
    the unset one. Unset, or on real data, the call is silent."""
    from uacpy.core.exceptions import FallbackWarning
    fs = 1000.0
    x = np.sin(2 * np.pi * 100 * np.arange(128) / fs)
    z = analytic_signal(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = wigner_ville(z, fs)
        wigner_ville(x, fs, analytic=False)
        assert np.array_equal(wigner_ville(x, fs, analytic=True).distribution,
                              wigner_ville(x, fs).distribution)
    for value in (True, False):
        with pytest.warns(FallbackWarning,
                          match=rf"^wigner_ville: analytic={value} chooses "
                                r"how a REAL record is formed"):
            got = wigner_ville(z, fs, analytic=value)
        np.testing.assert_array_equal(got.distribution, base.distribution)


def test_smoothed_pseudo_wvd_matches_per_lag_reference():
    """The time-smoothed lag kernel equals a per-lag scalar-loop reference."""
    fs = 1000.0
    n = 96
    tt = np.arange(n) / fs
    x = np.sin(2 * np.pi * 80 * tt) + 0.5 * np.sin(2 * np.pi * 200 * tt)
    z = analytic_signal(x)
    hv, Lh = _smoothing_window(15, "freq_window")
    gv, Lg = _smoothing_window(7, "time_window")
    W_ref = np.zeros((n, n))
    for ti in range(n):
        taumax = min(ti, n - 1 - ti, Lh)
        taus = np.arange(-taumax, taumax + 1)
        acc = np.empty(taus.size, dtype=complex)
        for a, tau in enumerate(taus):
            mmax = min(Lg, ti - abs(tau), n - 1 - ti - abs(tau))
            ms = np.arange(-mmax, mmax + 1)
            gw = gv[Lg + ms]
            acc[a] = (np.sum(gw * z[ti + tau + ms]
                             * np.conj(z[ti - tau + ms])) / np.sum(gw))
        acc = acc * hv[Lh + taus]
        kernel = np.zeros(n, dtype=complex)
        kernel[(taus + n) % n] = acc
        W_ref[:, ti] = np.real(np.fft.fft(kernel))
    W = wigner_ville(x, fs, lag_smoothing=15, time_smoothing=7)
    np.testing.assert_allclose(W.distribution, W_ref, atol=1e-12)


def test_cwt_takes_its_options_by_keyword():
    """As spectrogram / stft / wigner_ville: everything after the rate is a
    keyword, so ``cwt(x, fs, freqs)`` is refused, not read as frequencies."""
    import inspect
    params = inspect.signature(cwt).parameters
    assert [n for n, p in params.items()
            if p.kind is p.POSITIONAL_OR_KEYWORD] == ['data', 'sample_rate']
    x = np.random.default_rng(0).standard_normal(256)
    with pytest.raises(TypeError, match='positional argument'):
        cwt(x, FS, np.array([50.0, 100.0]))
    assert cwt(x, FS, frequencies=np.array([50.0, 100.0])).frequencies.size == 2


def test_cwt_rejects_complex_input():
    xc = np.exp(2j * np.pi * 0.1 * np.arange(512))
    with pytest.raises(ConfigurationError, match="complex"):
        cwt(xc, 1000.0)


def test_cwt_explicit_frequency_above_nyquist_raises():
    """An explicit analysis frequency above fs/2 raises a typed error naming
    Nyquist; exactly fs/2 — the top of the default grid — is analysed."""
    fs = 1000.0
    x = np.sin(2 * np.pi * 50 * np.arange(128) / fs)
    with pytest.raises(ConfigurationError, match="Nyquist"):
        cwt(x, fs, frequencies=[50.0, 700.0])
    r = cwt(x, fs, frequencies=[50.0, fs / 2.0])
    assert r.coefficients.shape == (2, 128)
    np.testing.assert_allclose(r.frequencies, [50.0, fs / 2.0])
    assert np.isfinite(r.coefficients).all()


def test_analytic_signal_and_cepstrum_reject_complex_input():
    xc = np.exp(2j * np.pi * 0.05 * np.arange(256))
    with pytest.raises(ConfigurationError, match="complex"):
        analytic_signal(xc)
    with pytest.raises(ConfigurationError, match="complex"):
        cepstrum(xc)


@pytest.mark.parametrize('name', ['spectrogram', 'stft'])
def test_the_short_time_segment_is_welchs(name):
    """``nperseg`` is resolved as on ``welch``: unset, a 512-sample record
    shorter than the 8192-sample default is one whole-record segment with no
    warning (scipy's clamp warning never reaches the caller); an array window
    is the segment; a given ``nperseg`` longer than the record is refused by
    name rather than clamped by scipy."""
    import inspect
    import uacpy.acoustic_signal as sig
    transform = getattr(sig, name)
    assert inspect.signature(transform).parameters['nperseg'].default is None
    x = np.sin(2 * np.pi * 50 * np.arange(512) / 1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = transform(x, 1000.0)
        tapered = transform(x, 1000.0, window=np.hanning(128))
    assert r.times.size == 1 and r.frequencies.size == 257
    assert tapered.frequencies.size == 65 and tapered.times.size == 7
    assert transform(x, 1000.0, nperseg=512).times.size == 1
    with pytest.raises(ConfigurationError,
                       match=rf"^{name}: nperseg=513 is longer than the "
                             r"record \(512 samples\)"):
        transform(x, 1000.0, nperseg=513)


def test_two_tone_instantaneous_frequency_is_the_mean():
    """Two equal-amplitude tones at f1 and f2: the analytic-signal
    instantaneous frequency reads (f1+f2)/2 — 115 Hz for 100 and 130 Hz, a
    frequency not present in the signal. The trace holds that value wherever
    the beat envelope is away from its nulls; at each null the sampled phase
    steps by ~ -pi, so the naive full-record mean lands near f1 instead."""
    fs, f1, f2 = 2000.0, 100.0, 130.0
    t = np.arange(int(fs)) / fs
    x = np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t)
    fi = instantaneous_frequency(x, fs)
    env = envelope(x)
    core = slice(100, -100)
    assert np.median(fi[core]) == pytest.approx((f1 + f2) / 2, abs=1e-6)
    kept = fi[core][env[core] > 0.25 * env[core].max()]
    assert kept.mean() == pytest.approx((f1 + f2) / 2, abs=1e-3)
    assert np.abs(kept - (f1 + f2) / 2).max() < 1e-6
    assert fi[core].mean() == pytest.approx(f1, abs=2.0)


def test_cwt_and_spectrogram_reject_nonpositive_sample_rate():
    x = np.ones(512)
    with pytest.raises(ConfigurationError, match="sample_rate"):
        cwt(x, 0.0)
    with pytest.raises(ConfigurationError, match="sample_rate"):
        spectrogram(x, 0.0)


def test_inverse_cwt_warns_off_log2_uniform_scale_grid():
    fs = 1000.0
    x = np.sin(2 * np.pi * 50 * np.arange(2048) / fs)
    lin = cwt(x, fs, frequencies=np.linspace(10, 400, 64))
    with pytest.warns(UserWarning, match="log2"):
        inverse_cwt(lin)
    single = cwt(x, fs, frequencies=np.array([50.0]))
    with pytest.warns(UserWarning, match="single scale"):
        inverse_cwt(single)
    # cwt's default log-spaced grid reconstructs silently at the right level.
    log = cwt(x, fs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        xr = inverse_cwt(log)
    mid = slice(256, 1792)
    assert abs(np.std(xr[mid]) / np.std(x[mid]) - 1.0) < 0.05


class TestTheCepstrumDelayIsTheDelay:
    def test_a_late_signal_reports_a_positive_delay_and_round_trips(self):
        from uacpy.acoustic_signal.timefreq import (
            complex_cepstrum, inverse_complex_cepstrum,
        )
        rng = np.random.default_rng(0)
        n = 256
        base = np.zeros(n); base[10:40] = rng.standard_normal(30)
        c0 = complex_cepstrum(base)
        c7 = complex_cepstrum(np.roll(base, 7))
        assert c7.delay - c0.delay == 7
        np.testing.assert_allclose(inverse_complex_cepstrum(c7), np.roll(base, 7), atol=1e-8)

def test_spectrogram_overlaps_half_a_segment_by_default():
    """``noverlap=None`` is ``nperseg // 2`` — welch's overlap, so the frame
    average of a spectrogram is the welch estimate of the same record — and
    on a record shorter than the default segment it is the overlap of the
    whole-record segment, so the call does not raise."""
    x = np.random.default_rng(1).standard_normal(8192)
    sg = spectrogram(x, 1000.0, nperseg=1024)
    assert sg.times.size == (8192 - 1024) // 512 + 1
    from uacpy.acoustic_signal import welch
    est = welch(x, 1000.0, nperseg=1024)
    np.testing.assert_allclose(sg.power.mean(axis=-1), est.power, rtol=1e-12)
    short = spectrogram(x[:300], 1000.0)
    assert short.times.size == 1 and short.frequencies.size == 151


class TestWignerSmoothingWindowConstruction:
    """Both paths return an odd, symmetric, centre-peaked window: an odd
    scalar L generates hann(L), an odd array is used as given, and an even
    length on either path is refused. No smoothing is ``(None, 0)``."""

    def test_none_is_no_smoothing(self):
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        assert _smoothing_window(None, "time") == (None, 0)

    def test_an_odd_scalar_generates_that_length_and_an_even_one_is_refused(
            self):
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        w, half = _smoothing_window(5, "time")
        assert w.size == 5 and half == 2
        np.testing.assert_allclose(w, w[::-1], rtol=0)
        assert w.argmax() == half
        with pytest.raises(ConfigurationError,
                           match=r"time is 6 samples long, an even length"):
            _smoothing_window(6, "time")

    def test_length_one_scalar_is_legal_zero_is_not(self):
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        w, half = _smoothing_window(1, "time")
        assert w.size == 1 and half == 0
        with pytest.raises(ConfigurationError, match=">= 1"):
            _smoothing_window(0, "time")

    @pytest.mark.parametrize("n", [6, 8])
    def test_an_even_array_is_refused_not_rewritten(self, n):
        import scipy.signal as _sig
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        even = _sig.get_window("hann", n, fftbins=False)
        with pytest.raises(ConfigurationError,
                           match=rf"time is {n} samples long, an even "
                                 rf"length") as caught:
            _smoothing_window(even, "time")
        assert "np.delete(w, w.size // 2)" in str(caught.value)
        w, half = _smoothing_window(np.delete(even, n // 2), "time")
        assert w.size == n - 1 and half == n // 2 - 1

    def test_two_dimensional_array_raises(self):
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        with pytest.raises(ConfigurationError, match="1-D"):
            _smoothing_window(np.ones((3, 3)), "time")


class TestWignerVilleTimeAxis:
    """``times = arange(n)/fs`` — starts at zero, in seconds."""

    def test_times_axis(self):
        from uacpy.acoustic_signal.timefreq import wigner_ville
        fs = 500.0
        x = np.sin(2 * np.pi * 50.0 * np.arange(64) / fs)
        r = wigner_ville(x, fs)
        np.testing.assert_allclose(r.times, np.arange(64) / fs, rtol=1e-12)


class TestReconstructionConstantsPinned:
    """``(C_delta, psi0(0))`` pinned to this implementation's converged
    quadrature (deterministic grid), with ``psi0(0)`` agreeing with
    Torrence & Compo (1998) Table 2 to the tabulated digits."""

    @pytest.mark.parametrize("wavelet, w0, order, c_delta, psi0, tc_psi0", [
        ("morlet", 6.0, 2, 0.7784324428938577, 0.7511255437203238, 0.751),
        ("paul", 6.0, 4, 1.1330895139729555, 1.0789368501515262, 1.079),
        ("dog", 6.0, 2, 3.6162903894907927, 0.8673250705840745, 0.867),
    ])
    def test_constants(self, wavelet, w0, order, c_delta, psi0, tc_psi0):
        from uacpy.acoustic_signal.timefreq import _reconstruction_constants
        cd, p0 = _reconstruction_constants(wavelet, w0, order)
        assert cd == pytest.approx(c_delta, rel=1e-6)
        assert p0 == pytest.approx(psi0, rel=1e-6)
        assert p0 == pytest.approx(tc_psi0, abs=5e-4)


class TestCwtFrequencyContract:
    """Sub-hertz sampling rates are legal; the default grid tops out at
    Nyquist; a record too short for the default grid raises; explicit
    zero frequencies raise while sub-unity ones are legal."""

    def test_sub_hertz_sample_rate_is_legal(self):
        from uacpy.acoustic_signal.timefreq import cwt
        r = cwt(np.random.default_rng(3).normal(size=64), 0.5)
        assert np.isfinite(np.asarray(r.coefficients)).all()

    def test_default_grid_tops_out_at_nyquist(self):
        from uacpy.acoustic_signal.timefreq import cwt
        fs = 100.0
        r = cwt(np.random.default_rng(4).normal(size=128), fs)
        assert float(np.max(r.frequencies)) == pytest.approx(fs / 2.0,
                                                             rel=1e-9)

    def test_record_of_eight_samples_raises(self):
        # f_lo = 4*fs/n hits Nyquist exactly at n = 8 — the >= boundary.
        from uacpy.acoustic_signal.timefreq import cwt
        with pytest.raises(ConfigurationError, match='signal too short'):
            cwt(np.zeros(8), 100.0)

    def test_zero_frequency_rejected_subunity_legal(self):
        from uacpy.acoustic_signal.timefreq import cwt
        x = np.random.default_rng(5).normal(size=256)
        with pytest.raises(ConfigurationError,
                           match='frequencies must be > 0'):
            cwt(x, 100.0, frequencies=np.array([0.0, 10.0]))
        r = cwt(x, 100.0, frequencies=np.array([0.5, 10.0]))
        assert np.isfinite(np.asarray(r.coefficients)).all()


class TestSpectrogramSubHertzSampleRate:
    def test_legal(self):
        from uacpy.acoustic_signal.timefreq import spectrogram
        r = spectrogram(np.random.default_rng(6).normal(size=256), 0.5,
                        nperseg=64)
        assert np.isfinite(np.asarray(r.power)).all()


class TestWignerSmoothingWindowSingleSampleArray:
    """A one-sample user window is legal on the array path too."""

    def test_single_sample_array(self):
        from uacpy.acoustic_signal.timefreq import _smoothing_window
        w, half = _smoothing_window(np.array([0.7]), "time")
        assert w.size == 1 and half == 0


class TestTheTimeFrequencyResultsCarryTheirAxes:
    """``CWTResult.times`` and ``Cepstrum.quefrencies`` are the axes the
    plotters built from a sample rate, carried on the result."""

    FS = 2000.0

    def _chirp(self):
        t = np.arange(1024) / self.FS
        return np.sin(2 * np.pi * (50 + 300 * t) * t)

    def test_cwt_times_are_the_sample_times(self):
        from uacpy.acoustic_signal import cwt
        r = cwt(self._chirp(), self.FS, n_frequencies=12)
        f, t, W = r
        assert t is r.times and W is r.coefficients
        assert np.array_equal(t, np.arange(1024) / self.FS)
        assert r.units == {'frequencies': 'Hz', 'times': 's',
                           'coefficients': None}

    def test_the_scalogram_is_drawn_on_the_carried_times(self):
        from uacpy.acoustic_signal import cwt
        from uacpy.core.exceptions import ConfigurationError
        r = cwt(self._chirp(), self.FS, n_frequencies=12)
        fig, ax = r.plot()
        mesh = ax.collections[0]
        assert mesh.get_coordinates()[0, :, 0].max() == pytest.approx(
            r.times[-1], abs=1.0 / self.FS)
        plt.close(fig)
        with pytest.raises(ConfigurationError, match='carries its own time'):
            plot_cwt(r, sample_rate=self.FS)

    @pytest.mark.parametrize('rate, unit', [(None, 'samples'), (2000.0, 's')])
    def test_the_cepstrum_carries_its_quefrencies(self, rate, unit):
        from uacpy.acoustic_signal import cepstrum
        r = cepstrum(self._chirp(), sample_rate=rate, nfft=2048)
        q, c = r
        n = np.arange(2048)
        assert np.array_equal(q, n if rate is None else n / rate)
        assert c.size == 2048 and r.sample_rate == rate
        assert r.units['quefrencies'] == unit
        fig, ax = r.plot()
        line = ax.get_lines()[0]
        assert np.array_equal(line.get_xdata(), q)
        assert ax.get_xlabel() == f'Quefrency ({unit})'
        plt.close(fig)

    @pytest.mark.parametrize('rate', [0.0, -1.0, np.nan, np.inf])
    def test_a_rate_that_is_not_positive_and_finite_is_refused(self, rate):
        from uacpy.acoustic_signal import cepstrum
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='cepstrum: sample_rate'):
            cepstrum(self._chirp(), sample_rate=rate)

    def test_a_tiny_positive_rate_is_accepted(self):
        from uacpy.acoustic_signal import cepstrum
        assert cepstrum(self._chirp(), sample_rate=1e-3).quefrencies[1] == 1e3

    def test_a_carried_axis_refuses_a_second_rate(self):
        from uacpy.acoustic_signal import cepstrum
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError,
                           match='carries its own quefrency axis'):
            plot_cepstrum(cepstrum(self._chirp()), sample_rate=self.FS)


class TestTheShortTimeTransformStatesItsUnit:
    """``stft`` holds the transform scaled by the square root of the
    scaling's factor, with no one-sided doubling: Pa/√Hz under 'density',
    Pa under 'spectrum' (a tone of amplitude A reads A/2)."""

    FS, F0, N = 1000.0, 125.0, 256

    def _tone(self):
        return np.cos(2 * np.pi * self.F0 * np.arange(4 * self.N) / self.FS)

    def _stft(self, scaling):
        from uacpy.acoustic_signal import stft
        return stft(self._tone(), self.FS, window="boxcar", nperseg=self.N,
                    noverlap=0, detrend=False, scaling=scaling)

    @pytest.mark.parametrize("scaling, unit", [("density", "Pa/√Hz"),
                                               ("spectrum", "Pa")])
    def test_the_coefficients_carry_the_scalings_amplitude_unit(
            self, scaling, unit):
        result = self._stft(scaling)
        assert result.units["coefficients"] == unit
        assert np.iscomplexobj(result.coefficients)

    def test_a_tone_reads_half_its_amplitude_under_spectrum_scaling(self):
        result = self._stft("spectrum")
        k = int(np.argmin(np.abs(result.frequencies - self.F0)))
        np.testing.assert_allclose(np.abs(result.coefficients[k]), 0.5,
                                   rtol=1e-12)

    def test_its_square_is_half_the_one_sided_density_off_dc(self):
        coefficients = self._stft("density").coefficients
        psd = spectrogram(self._tone(), self.FS, window="boxcar",
                          nperseg=self.N, noverlap=0, detrend=False).power
        np.testing.assert_allclose(np.abs(coefficients[1:-1]) ** 2,
                                   psd[1:-1] / 2, rtol=1e-12, atol=1e-30)

    def test_it_runs_on_the_spectrograms_segments(self):
        from uacpy.acoustic_signal import stft
        x = np.random.default_rng(4).standard_normal(3000)
        st, sp = stft(x, self.FS, nperseg=256), spectrogram(x, self.FS,
                                                            nperseg=256)
        np.testing.assert_array_equal(st.frequencies, sp.frequencies)
        np.testing.assert_array_equal(st.times, sp.times)

    def test_the_plot_names_the_squared_panel_two_sided(self):
        fig, ax = self._stft("density").plot()
        label = fig.axes[-1].get_ylabel()
        assert label == "Level (dB re 1 µPa²/Hz, two-sided)", label
        plt.close(fig)

    def test_a_spectrogram_keeps_the_one_sided_caption(self):
        fig, ax = plot_spectrogram(spectrogram(
            self._tone(), self.FS, nperseg=self.N))
        assert fig.axes[-1].get_ylabel() == "Level (dB re 1 µPa²/Hz)"
        plt.close(fig)


class TestTheShortTimeTransformInverts:
    """``inverse_stft`` overlap-adds the segments the coefficients hold with
    the window, over the summed squared window (Mallat Theorem 4.2, eq.
    4.28): the record ``stft(detrend=False)`` read comes back over its whole
    segments, the samples no window weights NaN."""

    FS = 1000.0

    @pytest.mark.parametrize('kw, n_out, n_nan', [
        ({}, 5000, 1),                                   # one 5000-sample segment
        ({'nperseg': 256}, 4992, 1),                     # 38 whole hops of 128
        ({'nperseg': 256, 'noverlap': 200}, 4960, 1),
        ({'nperseg': 255, 'nfft': 512, 'window': 'boxcar'}, 4991, 0),
        ({'nperseg': 128, 'scaling': 'spectrum',
          'window': ('kaiser', 8.0)}, 4992, 0),
        ({'nperseg': 100, 'noverlap': 0, 'window': np.hamming(100)}, 5000, 0),
    ], ids=['default', 'hann-256', 'overlap-200', 'boxcar-padded',
            'kaiser-spectrum', 'array-window'])
    def test_the_record_comes_back_over_its_whole_segments(self, kw, n_out,
                                                           n_nan):
        from uacpy.acoustic_signal import inverse_stft, stft
        x = np.random.default_rng(0).standard_normal(5000)
        back = inverse_stft(stft(x, self.FS, detrend=False, **kw))
        assert back.shape == (n_out,) and np.isrealobj(back)
        seen = np.isfinite(back)
        assert int((~seen).sum()) == n_nan
        if n_nan:
            assert not seen[0]          # the periodic Hann window's zero
        np.testing.assert_allclose(back[seen], x[:n_out][seen], rtol=0,
                                   atol=1e-9)

    def test_complex_and_multichannel_records_come_back(self):
        from uacpy.acoustic_signal import inverse_stft, stft
        rng = np.random.default_rng(1)
        z = rng.standard_normal(3000) + 1j * rng.standard_normal(3000)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')      # the two-sided-axis notice
            back = inverse_stft(stft(z, self.FS, detrend=False, nperseg=256))
        assert np.iscomplexobj(back) and back.size == 2944
        np.testing.assert_allclose(back[1:], z[1:2944], atol=1e-9)
        x = rng.standard_normal((2, 3, 4000))
        back = inverse_stft(stft(x, self.FS, detrend=False, nperseg=512))
        assert back.shape == (2, 3, 3840)
        np.testing.assert_allclose(back[..., 1:], x[..., 1:3840], atol=1e-9)

    def test_edited_coefficients_go_back_through_replace(self):
        """Zeroing the panel above 150 Hz removes a 300 Hz tone and keeps
        a 50 Hz one in the interior of the record."""
        from uacpy.acoustic_signal import inverse_stft, stft
        t = np.arange(8000) / self.FS
        low = np.cos(2 * np.pi * 50.0 * t)
        S = stft(low + np.cos(2 * np.pi * 300.0 * t), self.FS, detrend=False,
                 nperseg=256)
        masked = S._replace(coefficients=np.where(
            S.frequencies[:, None] > 150.0, 0.0, S.coefficients))
        assert masked.nperseg == 256 and masked.detrend is False
        back = inverse_stft(masked)
        inner = slice(256, back.size - 256)
        np.testing.assert_allclose(back[inner], low[inner], atol=1e-5)

    def test_a_transform_it_cannot_invert_is_refused(self):
        from uacpy.acoustic_signal import STFTResult, inverse_stft, stft
        x = np.random.default_rng(2).standard_normal(1000)
        with pytest.raises(ConfigurationError,
                           match="detrend='constant'") as caught:
            inverse_stft(stft(x, self.FS, nperseg=128))
        assert 'detrend=False' in caught.value.remediation
        bare = STFTResult(np.arange(3.0), np.arange(2.0),
                          np.zeros((3, 2), complex))
        with pytest.raises(ConfigurationError, match='records no segmentation'):
            inverse_stft(bare)
        with pytest.raises(ConfigurationError, match='takes the STFTResult'):
            inverse_stft(np.zeros((3, 2), complex))

    def test_a_detrend_of_none_is_the_no_detrend_it_runs(self):
        # scipy detrends nothing for None, so the record says False and the
        # transform inverts like detrend=False's.
        from uacpy.acoustic_signal import inverse_stft, stft
        x = np.random.default_rng(4).standard_normal(4096)
        S = stft(x, self.FS, detrend=None, nperseg=256)
        assert S.detrend is False
        np.testing.assert_array_equal(
            inverse_stft(S),
            inverse_stft(stft(x, self.FS, detrend=False, nperseg=256)))


def test_a_spectrogram_window_of_none_is_its_documented_hann():
    x = np.random.default_rng(3).standard_normal(4096)
    np.testing.assert_array_equal(
        spectrogram(x, 1000.0, nperseg=256, window=None).power,
        spectrogram(x, 1000.0, nperseg=256, window='hann').power)


@pytest.mark.parametrize('n_frequencies, refused', [(16, False), (17, True)])
def test_cwt_refuses_a_scalogram_past_its_byte_cap(monkeypatch, n_frequencies,
                                                   refused):
    """Both sides of the cap: 16 complex rows of 1024 samples is exactly
    256 KiB, 17 is past it. The default cap is 1 GiB, the WVD's."""
    from uacpy.acoustic_signal import timefreq
    monkeypatch.setattr(timefreq, "_MAX_SURFACE_BYTES", 16 * 16 * 1024)
    x = np.sin(2 * np.pi * 50 * np.arange(1024) / 1000.0)
    if refused:
        with pytest.raises(ConfigurationError,
                           match=r"cwt: the scalogram would be 17 x 1024"):
            cwt(x, 1000.0, n_frequencies=n_frequencies)
    else:
        assert cwt(x, 1000.0, n_frequencies=n_frequencies).coefficients.shape == (16, 1024)


def test_the_wigner_cap_is_the_surface_byte_cap_in_float64_cells():
    from uacpy.acoustic_signal import timefreq
    assert timefreq._MAX_WIGNER_CELLS * 8 == timefreq._MAX_SURFACE_BYTES == 2 ** 30


@pytest.mark.parametrize('scaling', ['density', 'spectrum'])
def test_a_spectrogram_level_is_power_to_dB_of_its_panel(scaling):
    from uacpy.core.acoustics import power_to_dB
    x = np.random.default_rng(5).standard_normal(4096)
    res = spectrogram(x, 1000.0, nperseg=256, scaling=scaling)
    np.testing.assert_array_equal(res.level_dB(), power_to_dB(res.power))
    np.testing.assert_array_equal(res.level_dB(2e-5),
                                  power_to_dB(res.power, 2e-5))
