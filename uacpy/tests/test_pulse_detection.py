"""Tests for ``uacpy.acoustic_signal.detect`` — matched filtering, pulse
compression, the ambiguity function, and the CFAR threshold, loss and
normaliser (Abraham, *Underwater Acoustic Signal Processing*, §8.6).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import gammaln

from uacpy.acoustic_signal import (
    ambiguity_function,
    analytic_signal,
    cfar_loss_dB,
    cfar_normalize,
    cfar_threshold,
    lfm_chirp,
    matched_filter,
    processing_gain_dB,
    pulse_compression,
)
from uacpy.core.exceptions import ConfigurationError, FallbackWarning


FS = 20000.0


def _chirp():
    return lfm_chirp(1000.0, 5000.0, 0.02, sample_rate=FS)


class TestMatchedFilter:
    def test_autocorrelation_peak_is_unity(self):
        s = _chirp()
        y = matched_filter(s, s)
        assert np.abs(y).max() == pytest.approx(1.0, abs=1e-6)
        # Peak sits at zero lag (centre of the 'full' correlation).
        assert np.argmax(np.abs(y)) == s.size - 1

    def test_locates_two_echoes(self):
        s = _chirp()
        rx = np.zeros(3000)
        rx[500:500 + s.size] += s
        rx[1200:1200 + s.size] += 0.4 * s
        lags, comp = pulse_compression(rx, s, FS)
        from scipy.signal import find_peaks
        mag = np.abs(comp)
        idx, _ = find_peaks(mag, height=0.2 * mag.max(),
                            distance=int(0.005 * FS))
        top = idx[np.argsort(mag[idx])[-2:]]
        delays = np.sort(lags[top])
        assert delays[0] == pytest.approx(500 / FS, abs=2 / FS)
        assert delays[1] == pytest.approx(1200 / FS, abs=2 / FS)

    def test_the_replica_is_one_record(self):
        with pytest.raises(ConfigurationError,
                           match=r'replica must be 1-D; got replica shape '
                                 r'\(2, 2\)'):
            matched_filter(np.zeros(8), np.zeros((2, 2)))

    def test_an_array_recording_is_filtered_per_channel(self):
        """``axis`` names the time axis of an array recording, as on
        ``welch``: every channel is the 1-D filter of that channel, the
        channels first and the lag axis last; ``pulse_compression`` passes
        it through with the same lag axis. Unset, a ``read_wav``-shaped
        ``(n_samples, n_channels)`` block is refused, not filtered across
        its channels."""
        s = _chirp()
        rng = np.random.default_rng(3)
        rec = rng.standard_normal((1500, 3))
        rec[300:300 + s.size, 1] += s
        per_channel = np.array([matched_filter(rec[:, i], s)
                                for i in range(3)])
        got = matched_filter(rec, s, axis=0)
        assert got.shape == per_channel.shape
        np.testing.assert_allclose(got, per_channel, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(matched_filter(rec.T, s), per_channel,
                                   rtol=1e-10, atol=1e-12)
        lags, comp = pulse_compression(rec, s, FS, axis=0)
        np.testing.assert_allclose(comp, per_channel, rtol=1e-10, atol=1e-12)
        assert lags.size == comp.shape[-1]
        assert lags[np.argmax(np.abs(comp[1]))] == pytest.approx(300 / FS,
                                                                 abs=1 / FS)
        with pytest.raises(ConfigurationError) as excinfo:
            matched_filter(rec, s)
        assert excinfo.value.code == 'axis.ambiguous'
        assert excinfo.value.parameter == 'axis'


class TestProcessingGain:
    def test_processing_gain_is_10log10_time_bandwidth(self):
        assert processing_gain_dB(3000.0, 0.02) == pytest.approx(10 * np.log10(60.0))

    def test_nonpositive_raises(self):
        with pytest.raises(ConfigurationError, match=r'B and T must each be > 0'):
            processing_gain_dB(0.0, 1.0)

    @pytest.mark.parametrize('bandwidth, duration', [(-100.0, -1.0),
                                                     (np.nan, 1.0),
                                                     (100.0, np.inf)])
    def test_each_factor_is_checked_on_its_own(self, bandwidth, duration):
        """Two negatives make a positive product, and a NaN fails no
        comparison of the product, so each factor is checked."""
        with pytest.raises(ConfigurationError, match=r'B and T must each be > 0'):
            processing_gain_dB(bandwidth, duration)

    def test_the_two_gain_forms_carry_one_name_each(self):
        """The BT form is ``acoustic_signal.processing_gain_dB`` and the
        chip-code form ``comms.spreading_gain_dB``: one public name per
        function, both carrying the unit suffix, and they agree when
        ``N = B*T``."""
        import uacpy.acoustic_signal as sig
        import uacpy.comms as comms
        assert not hasattr(sig, 'processing_gain')
        assert 'processing_gain' not in sig.__all__
        assert not hasattr(comms, 'processing_gain_dB')
        assert 'processing_gain_dB' not in comms.__all__
        assert comms.spreading_gain_dB(np.ones(60)) == pytest.approx(
            processing_gain_dB(3000.0, 0.02))


class TestAmbiguity:
    """``_chirp()`` is a REAL LFM; ``astype(complex)`` only changes the dtype,
    it does not form the analytic signal. The surface therefore carries the
    negative-frequency image as well as the wanted term. Both properties
    asserted below are image-independent (the peak still sits at the origin,
    and the zero-Doppler cut is the autocorrelation of whatever was passed in).
    A range-Doppler *coupling* check is not: the measured ridge slope is
    +2.1e-6 s/Hz for this real input against the analytic signal's exact
    -1/k = -5.0e-6 s/Hz, so any such test must build the analytic signal first.
    """

    def test_n_doppler_given_with_the_doppler_axis_gets_a_notice(self):
        """``n_doppler_shifts`` sizes the Doppler axis the function builds; with
        ``doppler_shifts=`` given it is not used, so a given one is named in
        a FallbackWarning. Unset, the built axis is 101 shifts over
        +/-sample_rate/20."""
        import warnings
        from uacpy.core.exceptions import FallbackWarning
        s = _chirp()[:64].astype(complex)
        shifts = np.linspace(-50.0, 50.0, 7)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            given = ambiguity_function(s, FS, doppler_shifts=shifts)
            built = ambiguity_function(s, FS)
        assert built.doppler_shifts.size == 101
        assert built.doppler_shifts[-1] == pytest.approx(FS / 20.0)
        with pytest.warns(FallbackWarning,
                          match=r"^ambiguity_function: doppler_shifts= is the "
                                r"Doppler axis itself, so n_doppler_shifts=31"):
            got = ambiguity_function(s, FS, doppler_shifts=shifts, n_doppler_shifts=31)
        np.testing.assert_array_equal(got.amplitude, given.amplitude)

    def test_peak_at_origin(self):
        s = _chirp().astype(complex)
        lags, dop, A = ambiguity_function(s, FS, n_doppler_shifts=31)
        i, j = np.unravel_index(np.argmax(A), A.shape)
        assert A[i, j] == pytest.approx(1.0, abs=1e-6)
        assert dop[i] == pytest.approx(0.0, abs=1e-9)
        assert lags[j] == pytest.approx(0.0, abs=1e-9)

    def test_zero_doppler_slice_is_autocorrelation(self):
        s = _chirp().astype(complex)
        lags, dop, A = ambiguity_function(s, FS, doppler_shifts=[0.0])
        auto = np.abs(matched_filter(s, s))
        assert np.allclose(A[0], auto, atol=1e-9)

    def test_default_doppler_span_is_plus_minus_fs_over_20(self):
        """Leaving ``doppler_shifts`` unset evaluates ``n_doppler_shifts`` (default 101)
        evenly spaced points across exactly ``+/- sample_rate/20``, zero
        included."""
        s = np.exp(2j * np.pi * 1000.0 * np.arange(64) / FS)
        lags, dop, A = ambiguity_function(s, FS)
        assert dop.size == 101
        assert dop[0] == pytest.approx(-FS / 20.0)
        assert dop[-1] == pytest.approx(FS / 20.0)
        assert np.any(dop == 0.0)
        np.testing.assert_allclose(np.diff(dop), (FS / 10.0) / 100)
        assert A.shape == (101, 2 * s.size - 1)
        _, dop11, _ = ambiguity_function(s, FS, n_doppler_shifts=11)
        assert dop11.size == 11
        assert dop11[0] == pytest.approx(-FS / 20.0)
        assert dop11[-1] == pytest.approx(FS / 20.0)

    def test_lfm_ridge_slope_is_minus_t_over_b(self):
        """The delay-Doppler ridge of an analytic LFM of duration T and
        bandwidth B slides at -T/B seconds of delay per hertz of Doppler
        (range-Doppler coupling: a Doppler-shifted echo is mis-ranged, not
        lost)."""
        fs, T, B = 4000.0, 0.05, 1000.0
        s = lfm_chirp(300.0, 300.0 + B, T, sample_rate=fs)
        z = analytic_signal(s)
        doppler = np.linspace(-200.0, 200.0, 41)
        lags, dop, A = ambiguity_function(z, fs, doppler_shifts=doppler)
        ridge = lags[np.argmax(A, axis=1)]
        slope, intercept = np.polyfit(dop, ridge, 1)
        assert slope == pytest.approx(-T / B, rel=0.02)
        assert abs(intercept) < 1.0 / fs
        resid = ridge - (slope * dop + intercept)
        assert np.abs(resid).max() < 1.0 / fs


class TestAmbiguityFunctionCapsItsAllocation:
    """The surface is ``n_doppler_shifts x (2N-1)`` float64 and one full-length FFT
    convolution runs per Doppler row, so a long pulse at a high sample rate
    asks for gigabytes and minutes from a call that names neither: a 10 s
    pulse at 96 kHz on the default 101-Doppler grid is 1.44 GiB.
    ``channel._MAX_DEFAULT_TAPS`` and ``_MAX_DEFAULT_IR_SAMPLES`` cap the same
    kind of self-sizing allocation in the same package."""

    def test_the_cap_is_one_gibibyte_of_float64(self):
        from uacpy.acoustic_signal.detect import _MAX_AMBIGUITY_CELLS
        assert _MAX_AMBIGUITY_CELLS * 8 == 1 << 30

    def test_a_surface_over_the_cap_is_refused_by_name(self):
        from uacpy.acoustic_signal.detect import (_MAX_AMBIGUITY_CELLS,
                                                  ambiguity_function)
        # Just over the cap on the default 101-row grid, chosen by arithmetic
        # so the refused surface is never allocated.
        n = _MAX_AMBIGUITY_CELLS // 101 // 2 + 2
        with pytest.raises(ConfigurationError, match='cell cap') as exc:
            ambiguity_function(np.ones(n), 96000.0)
        message = str(exc.value)
        assert 'ambiguity_function' in message
        assert 'n_doppler_shifts' in message

    def test_a_surface_just_under_the_cap_is_accepted(self):
        """Both sides of the threshold: the cap is checked on the cell count,
        so a narrow Doppler grid buys back a long waveform."""
        from uacpy.acoustic_signal.detect import (_MAX_AMBIGUITY_CELLS,
                                                  ambiguity_function)
        n = 4096
        n_doppler_shifts = _MAX_AMBIGUITY_CELLS // (2 * n - 1)
        assert n_doppler_shifts * (2 * n - 1) <= _MAX_AMBIGUITY_CELLS
        # Verified by arithmetic rather than allocation: the accepted call
        # below uses a small grid, and the boundary itself is the comparison.
        assert (n_doppler_shifts + 1) * (2 * n - 1) > _MAX_AMBIGUITY_CELLS
        result = ambiguity_function(np.ones(n), 96000.0, n_doppler_shifts=5)
        assert result.amplitude.shape == (5, 2 * n - 1)

    def test_an_ordinary_call_produces_the_full_surface(self):
        from uacpy.acoustic_signal.detect import ambiguity_function
        from uacpy.acoustic_signal.generate import lfm_chirp
        x = lfm_chirp(2000.0, 8000.0, 0.01, sample_rate=96000.0)
        result = ambiguity_function(x, 96000.0)
        assert result.amplitude.shape == (101, 2 * x.size - 1)
        assert result.amplitude.max() == pytest.approx(1.0)


class TestCfarThreshold:
    @pytest.mark.parametrize('pfa, length', [
        (1e-6, 32), (1e-2, 11), (0.5, 1), (1e-12, 2.5)])
    def test_ca_threshold_is_abraham_8_336_and_barkat_11_18(self, pfa, length):
        h = cfar_threshold(pfa, n_independent=length)
        assert h == pytest.approx(length * (pfa ** (-1 / length) - 1), rel=1e-12)
        assert (1 + h / length) ** (-length) == pytest.approx(pfa, rel=1e-10)

    def test_ca_threshold_pin(self):
        assert cfar_threshold(1e-6, n_independent=32) == pytest.approx(
            17.277648833903744, rel=1e-12)

    def test_ca_threshold_tends_to_minus_log_pf(self):
        assert cfar_threshold(1e-6, n_independent=1e6) == pytest.approx(
            -np.log(1e-6), rel=1e-5)
        pfa = 1 - 1e-12
        assert cfar_threshold(pfa, n_independent=32) == pytest.approx(
            -np.log(pfa), rel=1e-9)

    @pytest.mark.parametrize('pfa, length, k', [
        (1e-6, 32, 24), (1e-3, 40, 30), (1e-8, 100, 75), (0.1, 5, 5),
        (1e-300, 32, 2)])
    def test_os_product_and_gamma_forms_agree(self, pfa, length, k):
        h = cfar_threshold(pfa, n_independent=length,
                           method='order_statistic', rank=k)
        ls = np.arange(1, k + 1)
        assert np.prod(1 / (1 + h / (length - ls + 1))) == pytest.approx(
            pfa, rel=1e-10)
        if pfa > 1e-100:
            # At 1e-300 h is ~3e151 and the gammaln differences cancel.
            gamma_form = np.exp(
                gammaln(h + length + 1 - k) + gammaln(length + 1)
                - gammaln(h + length + 1) - gammaln(length - k + 1))
            assert gamma_form == pytest.approx(pfa, rel=1e-10)

    def test_os_threshold_pin(self):
        assert cfar_threshold(1e-6, n_independent=32,
                              method='order_statistic',
                              rank=24) == pytest.approx(
            14.398524731261793, rel=1e-10)

    @pytest.mark.parametrize('pfa', [1e-6, 0.1, 1e-300])
    def test_os_one_cell_equals_ca_one_cell(self, pfa):
        for method in ('cell_averaging', 'order_statistic'):
            assert cfar_threshold(pfa, n_independent=1,
                                  method=method) == pytest.approx(
                1 / pfa - 1, rel=1e-12)

    @pytest.mark.parametrize('length, k', [(32, 24), (5, 4), (1, 1)])
    def test_the_default_rank_is_three_quarters_of_the_window(self, length, k):
        assert cfar_threshold(
            1e-4, n_independent=length, method='order_statistic') == (
            cfar_threshold(1e-4, n_independent=length,
                           method='order_statistic', rank=k))

    def test_a_rank_under_cell_averaging_warns(self):
        with pytest.warns(FallbackWarning, match='rank'):
            cfar_threshold(1e-6, n_independent=32, rank=5)

    @pytest.mark.parametrize('args, kwargs, code, parameter', [
        ((0.0,), dict(n_independent=32), 'probability.out_of_range', 'pfa'),
        ((1e-6,), dict(n_independent=0.0),
         'value.not_positive', 'n_independent'),
        ((1e-6,), dict(n_independent=2.5, method='order_statistic'),
         'count.not_whole', 'n_independent'),
        ((1e-6,), dict(n_independent=32, method='order_statistic', rank=33),
         'rank.out_of_range', 'rank'),
        ((1e-6,), dict(n_independent=32, method='order_statistic', rank=2.5),
         'count.not_whole', 'rank'),
        ((1e-6,), dict(n_independent=32, method='greatest_of'),
         'choice.unknown', 'method'),
        (([1e-6, 1e-3],), dict(n_independent=32), 'value.not_a_number', 'pfa'),
        ((np.full((2, 2), 1e-6),), dict(n_independent=32),
         'value.not_a_number', 'pfa'),
        (([],), dict(n_independent=32), 'value.not_a_number', 'pfa'),
    ])
    def test_malformed_threshold_arguments_are_refused(
            self, args, kwargs, code, parameter):
        with pytest.raises(ConfigurationError) as excinfo:
            cfar_threshold(*args, **kwargs)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter


_CFAR_GRID = [(pd, pfa, length)
              for pd in (0.1, 0.5, 0.9, 0.99)
              for pfa in (1e-2, 1e-6, 1e-10)
              for length in (1, 2.5, 10, 32, 1000)]


class TestCfarLoss:
    @pytest.mark.parametrize('pd, pfa, length', _CFAR_GRID)
    def test_ca_loss_is_abraham_8_356(self, pd, pfa, length):
        ref = 10 * np.log10(
            np.log(pd) * np.expm1(np.log(pd / pfa) / length)
            / (np.log(pd / pfa) * np.expm1(np.log(pd) / length)))
        assert cfar_loss_dB(pd, pfa, n_independent=length) == pytest.approx(
            ref, rel=1e-9)

    def test_ca_loss_pin(self):
        assert cfar_loss_dB(0.9, 1e-6, n_independent=32) == pytest.approx(
            0.9706641543706728, rel=1e-10)

    @pytest.mark.parametrize('pd, pfa, length', _CFAR_GRID)
    def test_ca_loss_under_bound(self, pd, pfa, length):
        bound = 10 * np.log10(
            length * (pfa ** (-1 / length) - 1) / (-np.log(pfa)))
        assert cfar_loss_dB(pd, pfa, n_independent=length) <= bound + 1e-12

    def test_ca_loss_bound_pin(self):
        bound = 10 * np.log10(32 * (1e-6 ** (-1 / 32) - 1) / (-np.log(1e-6)))
        assert bound == pytest.approx(0.9711770369317456, rel=1e-12)

    def test_ca_loss_reaches_one_db_at_abrahams_sample_counts(self):
        for pfa, below, above in ((1e-6, 31, 32), (1e-2, 10, 11)):
            assert (cfar_loss_dB(0.9, pfa, n_independent=below) > 1.0
                    > cfar_loss_dB(0.9, pfa, n_independent=above))

    def test_ca_loss_vanishes_with_a_long_window(self):
        assert cfar_loss_dB(0.9, 1e-6, n_independent=1e6) < 1e-4

    def test_os_loss_is_the_snr_of_abraham_8_376(self):
        length, k, pfa, pd = 32, 24, 1e-6, 0.9
        h = cfar_threshold(pfa, n_independent=length, method='order_statistic')
        cells = length - np.arange(k)

        def excess(s):
            return np.prod(1 / (1 + h / (cells * (1 + s)))) - pd

        s = brentq(excess, 1e-6, 1e6, xtol=1e-14, rtol=1e-14)
        ref = 10 * np.log10(s / (np.log(pfa) / np.log(pd) - 1))
        loss = cfar_loss_dB(pd, pfa, n_independent=length,
                            method='order_statistic')
        assert loss == pytest.approx(ref, rel=1e-9)
        assert loss == pytest.approx(1.451001649256753, abs=1e-9)

    def test_os_loss_approaches_ca_loss_at_its_equivalent_count(self):
        def gap(length, k, pd):
            a = 1.0 / (length - np.arange(1, k + 1) + 1)
            l_eq = a.sum() ** 2 / (a ** 2).sum()
            os_loss = cfar_loss_dB(pd, 1e-6, n_independent=length,
                                method='order_statistic', rank=k)
            return abs(os_loss - cfar_loss_dB(pd, 1e-6, n_independent=l_eq))
        for pd in (0.5, 0.9):
            assert gap(100, 81, pd) <= 0.02
            assert gap(200, 161, pd) < gap(100, 81, pd)

    def test_os_loss_exceeds_ca_loss(self):
        assert (cfar_loss_dB(0.9, 1e-6, n_independent=32,
                             method='order_statistic')
                > cfar_loss_dB(0.9, 1e-6, n_independent=32))

    @pytest.mark.parametrize('args, kwargs, code, parameter', [
        ((1e-6, 1e-3), dict(n_independent=32),
         'operating_point.below_chance', 'pd'),
        ((0.9, 1.0), dict(n_independent=32),
         'probability.out_of_range', 'pfa'),
        ((0.9, 1e-6),
         dict(n_independent=32, method='order_statistic', rank=40),
         'rank.out_of_range', 'rank'),
    ])
    def test_malformed_loss_arguments_are_refused(
            self, args, kwargs, code, parameter):
        with pytest.raises(ConfigurationError) as excinfo:
            cfar_loss_dB(*args, **kwargs)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter
        assert str(excinfo.value).startswith('cfar_loss_dB')


def _cfar_direct(y, length, guard, method, rank=None):
    """Reference normaliser: one loop over the cells."""
    half = length // 2
    c = half + guard
    k = rank if rank is not None else int(np.ceil(0.75 * length))
    out = np.full(y.shape, np.nan)
    for i in range(c, y.size - c):
        train = np.r_[y[i - c:i - guard], y[i + guard + 1:i + c + 1]]
        lam = train.mean() if method == 'cell_averaging' else np.sort(train)[k - 1]
        out[i] = y[i] / lam
    return out


class TestCfarNormalize:
    def test_normalize_4_3_4_window(self):
        y = [1, 2, 3, 4, 100, 50, 100, 5, 6, 7, 8]
        out = cfar_normalize(y, n_training=8, n_guard=1)
        assert out.shape == (11,)
        assert out[5] == pytest.approx(50 / 4.5, rel=1e-15)
        assert np.all(np.isnan(np.delete(out, 5)))
        out = cfar_normalize(y, n_training=8, n_guard=1,
                             method='order_statistic', rank=8)
        assert out[5] == pytest.approx(50 / 8, rel=1e-15)
        out = cfar_normalize(y, n_training=8, n_guard=1,
                             method='order_statistic', rank=1)
        assert out[5] == pytest.approx(50 / 1, rel=1e-15)

    @pytest.mark.parametrize('length, guard', [(2, 0), (8, 1), (32, 2)])
    @pytest.mark.parametrize('method', ['cell_averaging', 'order_statistic'])
    def test_normalize_matches_a_direct_loop(self, length, guard, method):
        y = np.random.default_rng(7).exponential(size=300)
        out = cfar_normalize(y, n_training=length, n_guard=guard,
                             method=method)
        ref = _cfar_direct(y, length, guard, method)
        np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
        np.testing.assert_allclose(out, ref, rtol=1e-12, equal_nan=True)

    def test_the_mean_after_a_strong_echo_is_exact(self):
        y = np.random.default_rng(8).exponential(size=400)
        y[50] = 1e12
        out = cfar_normalize(y, n_training=32, n_guard=2)
        ref = _cfar_direct(y, 32, 2, 'cell_averaging')
        np.testing.assert_allclose(out[69:382], ref[69:382], rtol=1e-12)

    def test_normalize_edges_are_nan(self):
        out = cfar_normalize(np.ones(40), n_training=8, n_guard=2)
        expected = np.zeros(40, dtype=bool)
        expected[:6] = expected[34:] = True
        np.testing.assert_array_equal(np.isnan(out), expected)

    @pytest.mark.parametrize('method', ['cell_averaging', 'order_statistic'])
    def test_normalize_is_scale_invariant(self, method):
        y = np.random.default_rng(3).exponential(size=200)
        a = cfar_normalize(y, n_training=16, n_guard=1, method=method)
        b = cfar_normalize(37 * y, n_training=16, n_guard=1, method=method)
        np.testing.assert_allclose(b, a, rtol=1e-12, equal_nan=True)

    def test_normalize_holds_pf_on_scaled_exponential_noise(self):
        y = 37.0 * np.random.default_rng(20261205).exponential(size=1_000_000)
        pfa = 1e-3
        for method in ('cell_averaging', 'order_statistic'):
            t = cfar_normalize(y, n_training=32, n_guard=2, method=method)
            h = cfar_threshold(pfa, n_independent=32, method=method)
            finite = np.isfinite(t)
            n = int(finite.sum())
            assert n == 999_964
            assert abs(np.count_nonzero(t[finite] > h) - pfa * n) <= (
                5 * np.sqrt(n * pfa))

    def test_normalize_works_along_an_axis(self):
        y = np.random.default_rng(5).exponential(size=(3, 200))
        out = cfar_normalize(y, n_training=8, n_guard=1)
        for i in range(3):
            np.testing.assert_array_equal(
                out[i], cfar_normalize(y[i], n_training=8, n_guard=1))
        yc = y.T.copy()
        outc = cfar_normalize(yc, n_training=8, n_guard=1, axis=0)
        assert outc.shape == (200, 3)
        for j in range(3):
            np.testing.assert_array_equal(
                outc[:, j], cfar_normalize(yc[:, j], n_training=8, n_guard=1))
        with pytest.raises(ConfigurationError) as excinfo:
            cfar_normalize(yc, n_training=8, n_guard=1)
        assert excinfo.value.code == 'axis.ambiguous'
        assert excinfo.value.parameter == 'axis'

    def test_a_window_of_zero_power_gives_nan_or_inf_silently(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = cfar_normalize(np.zeros(20), n_training=4)
            assert np.all(np.isnan(out))
            y = np.zeros(20)
            y[10] = 1.0
            out = cfar_normalize(y, n_training=4)
            assert np.isinf(out[10])

    @pytest.mark.parametrize('intensity, kwargs, code, parameter', [
        (np.ones(40), dict(n_training=31), 'count.not_even', 'n_training'),
        (np.ones(40), dict(n_training=2.5), 'count.not_whole', 'n_training'),
        (np.ones(40), dict(n_training=8, n_guard=-1),
         'value.negative', 'n_guard'),
        (np.ones(10), dict(n_training=8, n_guard=1),
         'signal.too_short', 'intensity'),
        (np.ones(40) + 1j, dict(n_training=8), 'signal.complex', 'intensity'),
        (np.r_[np.ones(39), np.nan], dict(n_training=8),
         'signal.not_finite', 'intensity'),
        (np.ones(0), dict(n_training=8), 'signal.empty', 'intensity'),
        (np.r_[np.ones(39), -1.0], dict(n_training=8),
         'value.negative', 'intensity'),
        (np.ones(40), dict(n_training=8, method='order_statistic', rank=9),
         'rank.out_of_range', 'rank'),
    ])
    def test_malformed_normalizer_input_is_refused(
            self, intensity, kwargs, code, parameter):
        with pytest.raises(ConfigurationError) as excinfo:
            cfar_normalize(intensity, **kwargs)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter
