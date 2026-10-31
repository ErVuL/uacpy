"""Tests for the ``uacpy.comms`` package — modulation, channels, receivers, coding.

Behavioral: BER vs AWGN theory, equalizer opens a closed eye, OFDM/FEC/DSSS
round-trip, sparse channel estimation. Pure-Python; no model binary.
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from uacpy import comms
from uacpy.comms import janus
from uacpy.comms.equalize import mmse_equalizer
from uacpy.comms.constellations import dpsk_demodulate, dpsk_modulate
from uacpy.comms.ofdm import (
    ofdm_demodulate, ofdm_modulate, schmidl_cox_preamble, schmidl_cox_sync,
)
from uacpy.comms.phy import rrc_matched_filter as phy_matched_filter
from uacpy.comms.phy import pulse_shape
from uacpy.comms.sync import symbol_sync
from uacpy.comms.sync import detect_preamble, matched_filter_metric
from uacpy.comms import JanusPacket, ReceiverDiagnostics
from uacpy.core._export import CarrierExport, ExportRecord
from uacpy.core.exceptions import ConfigurationError

NAN = float('nan')
#: The scalars every sample-rate / dimension guard must refuse.
BAD_SCALARS = [0.0, -100.0, np.nan, np.inf]
from uacpy.acoustic_signal.generate import (bpsk_modulate,
                                             make_mseq_probe, m_sequence)
from uacpy.acoustic_signal.generate import (hfm_chirp, lfm_chirp,
                                             tone_burst)
from uacpy.comms.constellations import Modulator
from uacpy.comms.constellations import _DEMOD_CHUNK
from uacpy.tests.conftest import recorded_warnings


class TestModulation:
    @pytest.mark.parametrize("scheme", ["bpsk", "qpsk", "8psk", "16qam", "64qam"])
    def test_bit_symbol_round_trip(self, scheme):
        rng = np.random.default_rng(0)
        mod = comms.Modulator(scheme)
        bits = rng.integers(0, 2, mod.bits_per_symbol * 500)
        assert np.array_equal(bits, mod.demodulate(mod.modulate(bits))[: bits.size])

    def test_constellation_unit_average_energy(self):
        for scheme in ["bpsk", "qpsk", "16qam", "256qam"]:
            c = comms.constellation(scheme)
            assert np.mean(np.abs(c) ** 2) == pytest.approx(1.0)

    def test_unknown_scheme_raises(self):
        with pytest.raises(ConfigurationError, match="unknown scheme '32qam'"):
            comms.constellation("32qam")
        for scheme in (4, None, ['qpsk']):
            with pytest.raises(ConfigurationError,
                               match=rf"unknown scheme {re.escape(repr(scheme))}"
                                     r"; choose from"):
                comms.constellation(scheme)

    def test_plot_helpers_return_fig_ax(self):
        from uacpy.plot import plot_constellation, plot_received_symbols
        mod = comms.Modulator("qpsk")
        fig, ax = plot_constellation(mod.constellation, scheme=mod.scheme)
        assert ax.has_data()
        fig2, ax2 = plot_received_symbols(mod.constellation, ideal=mod.constellation)
        assert ax2.has_data()

    def test_no_received_symbols_is_refused_like_an_empty_constellation(self):
        """An empty I/Q panel reads as a result: refused by name, as
        plot_constellation refuses an empty constellation."""
        from uacpy.plot import plot_constellation, plot_received_symbols
        with pytest.raises(ConfigurationError,
                           match='plot_received_symbols: symbols is empty'):
            plot_received_symbols([])
        with pytest.raises(ConfigurationError, match='is empty'):
            plot_constellation([])

    def test_the_channel_stems_draw_no_baseline(self):
        """One stem style across the package: no red baseline under the
        taps, as plot_mode_excitation draws its stems."""
        import matplotlib.pyplot as plt
        from uacpy.plot import plot_channel
        fig, ax = plot_channel(np.array([1.0, 0.5, 0.2]), 1000.0)
        try:
            (stems,) = ax.containers
            assert not stems.baseline.get_visible() or \
                stems.baseline.get_linestyle() in ('None', 'none', ' ', '')
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("M", [2, 4])
    def test_dpsk_round_trip(self, M):
        rng = np.random.default_rng(1)
        bits = rng.integers(0, 2, int(np.log2(M)) * 400)
        out = comms.dpsk_demodulate(comms.dpsk_modulate(bits, f'dpsk{M}'),
                                    f'dpsk{M}')
        assert np.array_equal(bits, out[: bits.size])

    def test_fsk_round_trip(self):
        rng = np.random.default_rng(2)
        bits = rng.integers(0, 2, 200)
        freqs = [1000, 2000, 3000, 4000]
        wav = comms.fsk_modulate(bits, freqs, 0.01, sample_rate=48000)
        out = comms.fsk_demodulate(wav, 48000, freqs, 0.01)
        assert np.array_equal(bits, out[: bits.size])


class TestMetrics:
    def test_awgn_snr_is_over_the_sampled_band_not_in_band(self):
        """``snr_dB`` is signal power over the TOTAL noise power, white over
        the sampled band, so an oversampled complex RRC baseband reads
        ``10*log10(sps/(1+rolloff))`` = 8.06 dB higher inside its band."""
        rng = np.random.default_rng(0)
        sps, beta = 8, 0.25
        sym = ((rng.integers(0, 2, 40000) * 2 - 1)
               + 1j * (rng.integers(0, 2, 40000) * 2 - 1))
        x = comms.pulse_shape(sym, sps, beta)
        n = comms.awgn(x, 10.0, rng=rng) - x
        assert 10 * np.log10(np.mean(np.abs(x) ** 2)
                             / np.mean(np.abs(n) ** 2)) == pytest.approx(
                                 10.0, abs=0.05)
        X, N, f = np.fft.fft(x), np.fft.fft(n), np.fft.fftfreq(x.size)
        band = np.abs(f) <= (1 + beta) / (2 * sps)
        in_band = 10 * np.log10(np.sum(np.abs(X[band]) ** 2)
                                / np.sum(np.abs(N[band]) ** 2))
        assert in_band - 10.0 == pytest.approx(
            10 * np.log10(sps / (1 + beta)), abs=0.1)

    @pytest.mark.parametrize("scheme", ["bpsk", "qpsk", "16qam"])
    def test_awgn_ber_matches_theory(self, scheme):
        # Monte-Carlo sampling error sets the tolerance. At Eb/N0 = 7 dB over
        # 300 000 bits the expected error COUNT is 232 for BPSK/QPSK
        # (BER 7.7e-4) and 5090 for 16QAM (BER 1.7e-2), so the relative
        # standard error is 1/sqrt(count) = 6.6 % and 1.4 %; rel=0.2 is ~3
        # sigma on the worst case. Shrinking n_bits without widening rel makes
        # this flaky, not stricter.
        rng = np.random.default_rng(0xACED)
        ebn0 = 7.0
        meas = comms.simulate_link(scheme, ebn0, 300000, rng=rng).ber
        theory = float(comms.ber_theory(scheme, ebn0))
        assert meas == pytest.approx(theory, rel=0.2)

    def test_the_noncoherent_modems_match_their_ber_curves(self):
        """``ber_theory('dpsk2')`` and ``('bfsk')`` against the package's own
        dpsk/fsk demodulators. Expected error counts: ~1300 (DBPSK, 400 000
        bits at 7 dB) and ~2700 (BFSK, 40 000 bits at 6 dB), so rel=0.15 is
        over 5 sigma; the two curves are 3 dB apart, which rel=0.15 tells
        apart easily."""
        from uacpy.comms.constellations import fsk_demodulate, fsk_modulate
        rng = np.random.default_rng(3)
        g = 10 ** 0.7
        bits = rng.integers(0, 2, 400000)
        s = dpsk_modulate(bits, 'dpsk2')
        r = s + np.sqrt(0.5 / g) * (rng.standard_normal(s.size)
                                    + 1j * rng.standard_normal(s.size))
        ber = np.mean(dpsk_demodulate(r, 'dpsk2')[:bits.size] != bits)
        assert ber == pytest.approx(float(comms.ber_theory('dpsk2', 7.0)),
                                    rel=0.15)
        fs, T, freqs = 8000.0, 0.01, [1000.0, 1100.0]
        g = 10 ** 0.6
        bits = rng.integers(0, 2, 40000)
        x = fsk_modulate(bits, freqs, T, sample_rate=fs)
        sigma = np.sqrt(np.mean(x ** 2) * T / g * fs / 2)
        out = fsk_demodulate(x + sigma * rng.standard_normal(x.size),
                             fs, freqs, T)
        ber = np.mean(out[:bits.size] != bits)
        assert ber == pytest.approx(float(comms.ber_theory('bfsk', 6.0)),
                                    rel=0.15)

    def test_evm_zero_for_identical(self):
        s = comms.constellation("qpsk")
        assert comms.evm(received=s, reference=s) == pytest.approx(0.0)

    def test_bit_error_rate_half_for_inverted(self):
        b = np.array([0, 1, 0, 1])
        assert comms.bit_error_rate(reference=b, received=1 - b) == pytest.approx(1.0)

    @pytest.mark.parametrize("scheme", ["4psk", "32qam", "2qam", "fsk", "psk"])
    def test_ber_theory_unsupported_order_is_typed(self, scheme):
        """'4psk'/'32qam' are the near-misses a user types; the PSK/QAM
        branches must not leak a raw KeyError past the typed guard."""
        with pytest.raises(ConfigurationError,
                           match='ber_theory: unsupported scheme'):
            comms.ber_theory(scheme, 8.0)

    @pytest.mark.parametrize("scheme", [4, None, ("qpsk",)])
    def test_ber_theory_refuses_a_scheme_that_is_no_name(self, scheme):
        """A non-string scheme is refused typed, naming the valid names,
        not by a bare AttributeError from ``.lower()``."""
        with pytest.raises(ConfigurationError,
                           match=r"ber_theory: scheme must be a scheme name;"
                                 r".*valid: .*qpsk"):
            comms.ber_theory(scheme, 8.0)

    def test_evm_rejects_empty_input_like_its_siblings(self):
        """bit_error_rate/symbol_error_rate raise on empty input; evm must not
        silently return nan."""
        with pytest.raises(ConfigurationError, match='evm: empty input'):
            comms.evm(received=[], reference=[])

    def test_ber_sweep_matches_simulate_link(self):
        # ber_sweep is one simulate_link call per Eb/N0 point drawing from a
        # single rng stream, so a same-seeded sequential simulate_link run
        # reproduces it bit-exactly.
        pts = [2.0, 8.0]
        rng = np.random.default_rng(0xBE12)
        direct = [comms.simulate_link("qpsk", e, 20000, rng=rng).ber
                  for e in pts]
        sweep = comms.ber_sweep("qpsk", pts, 20000,
                                rng=np.random.default_rng(0xBE12))
        assert np.array_equal(sweep.ber, direct)
        # 2 dB measures 0.0385 against 0.0375 theory (770 error events, so
        # rel=0.2 is ~5 sigma); 8 dB measures 3e-4 — the ordering holds by
        # two orders of magnitude.
        assert sweep.ber[0] > sweep.ber[1]
        assert sweep.ber[0] == pytest.approx(
            float(comms.ber_theory("qpsk", 2.0)), rel=0.2)


class TestDoppler:
    def test_estimate_and_compensate(self):
        fs = 48000.0
        t = np.arange(4000) / fs
        # wideband chirp probe — what a real Doppler estimator operates on
        template = np.exp(1j * 2 * np.pi * (6000 * t + 0.5 * 4e6 * t ** 2))
        a_true = 2e-3
        # simulate a closing geometry (v/c = a_true): rx is compressed
        received = comms.compensate_doppler(template, -a_true)
        best, scales, peak = comms.estimate_doppler_scale(
            received, template, np.linspace(0, 4e-3, 41))
        # estimate returns +v/c; compensate_doppler(received, best) recovers
        # template. The estimate is a node of this 41-point 0..4e-3 scan, so
        # its resolution is the 1e-4 spacing; a_true sits exactly on a node
        # and abs=2e-4 allows a two-node miss.
        assert best == pytest.approx(a_true, abs=2e-4)

    @pytest.mark.parametrize('scales', [None, np.linspace(0, 4e-3, 41)])
    def test_every_scan_returns_a_doppler_estimate(self, scales):
        """The default two-stage grid and an explicit scan both return the
        record, whose best_scale is the first field and whose .plot() draws
        the curve it holds."""
        fs = 48000.0
        t = np.arange(4000) / fs
        template = np.exp(1j * 2 * np.pi * (6000 * t + 0.5 * 4e6 * t ** 2))
        estimate = comms.estimate_doppler_scale(
            comms.compensate_doppler(template, -2e-3), template, scales)
        assert type(estimate) is comms.DopplerEstimate
        assert estimate[0] == estimate.best_scale
        assert estimate.scales.shape == estimate.peak_metric.shape
        assert hasattr(estimate, 'plot')

    def test_a_candidate_the_record_cannot_support_is_not_a_zero_metric(self):
        """With the record exactly the template's length, the compensation
        that shortens it leaves the template longer than the record: that
        candidate is not evaluated (NaN, a gap in the curve), not scored 0;
        the estimate is still the evaluated maximum."""
        import matplotlib.pyplot as plt
        fs = 48000.0
        t = np.arange(4000) / fs
        template = np.exp(1j * 2 * np.pi * (6000 * t + 0.5 * 4e6 * t ** 2))
        best, scales, peak = comms.estimate_doppler_scale(
            template, template, np.array([-2e-3, 0.0, 2e-3]))
        assert np.isnan(peak).sum() == 1
        assert np.all(peak[np.isfinite(peak)] > 0)
        assert best == 0.0
        fig, ax = comms.estimate_doppler_scale(
            template, template, np.array([-2e-3, 0.0, 2e-3])).plot()
        assert np.nanmax(ax.lines[0].get_ydata()) == pytest.approx(1.0)
        plt.close(fig)

    def test_doppler_from_speed_is_the_v_over_c_scale(self):
        """The estimator's output is the same quantity a platform speed maps
        to, so the two are directly comparable."""
        c = 1500.0
        assert comms.doppler_from_speed(3.0, c) == pytest.approx(3.0 / c)
        assert comms.doppler_from_speed(-3.0, c) == pytest.approx(-3.0 / c)
        v = np.array([[1.0, 2.0], [-3.0, 0.0]])
        a = comms.doppler_from_speed(v, c)
        assert isinstance(a, np.ndarray) and a.shape == v.shape
        assert np.allclose(a, v / c)
        assert isinstance(comms.doppler_from_speed(np.float64(3.0), c), float)


class TestSync:
    def test_preamble_detected_at_offset(self):
        rng = np.random.default_rng(5)
        pre = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 128))
        offset = 200
        rx = np.concatenate([np.zeros(offset, complex), pre,
                             0.1 * (rng.standard_normal(300) + 1j * rng.standard_normal(300))])
        k, metric = comms.detect_preamble(rx, pre, threshold=0.5)
        assert abs(k - offset) <= 1

    def test_matched_filter_metric_bounded_and_scale_invariant(self):
        rng = np.random.default_rng(70)
        pre = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 64))
        noise = 0.3 * (rng.standard_normal(100) + 1j * rng.standard_normal(100))
        tail = 0.3 * (rng.standard_normal(100) + 1j * rng.standard_normal(100))
        rx = np.concatenate([noise, pre, tail])
        m = comms.matched_filter_metric(rx, pre)
        # Cauchy-Schwarz bounds |corr| <= sqrt(pe*win), so the metric lies in
        # [0, 1] with 1 at a perfect match.
        assert np.all(m >= 0.0) and np.all(m <= 1.0)
        assert m.argmax() == noise.size
        # A receive-level change a scales corr by a and the window energy by
        # a^2, so a cancels out of the metric.
        for a in (0.01, 3.7, 250.0):
            assert np.allclose(comms.matched_filter_metric(a * rx, pre), m,
                               atol=1e-9)
        # rx == preamble gives |corr| = win = pe: the perfect-match value 1.
        assert comms.matched_filter_metric(pre, pre)[0] == pytest.approx(1.0)

    @pytest.mark.parametrize('extra', [500, 917])
    def test_a_preamble_nearly_as_long_as_the_record_is_scored_in_milliseconds(
            self, extra):
        """A 1 s probe at 12 kHz in a record a few hundred samples longer is
        a size scipy's cost model sends to the direct sum: seconds per call,
        and estimate_doppler_scale makes one call per candidate (152 s on
        the comms guide's default grid)."""
        import time
        rng = np.random.default_rng(3)
        pre = rng.standard_normal(12000) + 1j * rng.standard_normal(12000)
        rx = rng.standard_normal(12000 + extra) + 0j
        rx[extra // 2:extra // 2 + pre.size] += pre
        t0 = time.perf_counter()
        m = comms.matched_filter_metric(rx, pre)
        assert time.perf_counter() - t0 < 0.5
        assert m.argmax() == extra // 2

    def test_preamble_longer_than_signal_raises_typed(self):
        """A receiver preamble that outruns the whole record is a caller
        error, and the funnel every detector shares raises it typed —
        matched_filter_metric, detect_preamble and CommsReceiver.receive all
        surface the same ConfigurationError."""
        with pytest.raises(ConfigurationError,
                           match="preamble longer than signal"):
            comms.matched_filter_metric(np.ones(32, complex),
                                        np.ones(64, complex))
        with pytest.raises(ConfigurationError,
                           match="preamble longer than signal"):
            comms.detect_preamble(np.ones(32, complex), np.ones(64, complex))
        rx = comms.CommsReceiver("qpsk", preamble=128)
        with pytest.raises(ConfigurationError,
                           match="preamble longer than signal"):
            rx.receive(np.zeros(64, dtype=complex))


class TestSimulateLinkChannelInput:
    """A ``(times, taps)`` pair handed to simulate_link died in numpy
    ('object too deep for desired array'); ``pulse_shaped_taps`` returned one
    before it returned a ChannelTaps."""

    @staticmethod
    def _shaped():
        return comms.pulse_shaped_taps([1.0, 0.4], [0.0, 2.0e-3], 1000.0)

    def test_a_times_and_taps_pair_is_refused_naming_the_taps(self):
        shaped = self._shaped()
        with pytest.raises(ConfigurationError,
                           match=r"tuple of 2 arrays(?s:.*)ChannelTaps"):
            comms.simulate_link('qpsk', 10.0, 200,
                                channel=(shaped.delays, shaped.taps),
                                rng=np.random.default_rng(0))

    def test_pulse_shaped_taps_is_the_type_arrivals_channel_taps_returns(self):
        shaped = self._shaped()
        assert isinstance(shaped, comms.ChannelTaps)
        assert shaped.fc is None and shaped.sps == 1
        assert shaped.delays[0] == pytest.approx(-4.0e-3)
        # Its leading skirt is 4 symbols, so the harness reads symbol j at
        # output j + 4: clean at high SNR, where the bare taps would be off
        # by those four symbols.
        out = comms.simulate_link('qpsk', 30.0, 400, channel=shaped,
                                  rng=np.random.default_rng(0))
        assert out.ber == 0.0

    @pytest.mark.parametrize('name, value', [('sps', 2.5), ('sps', 0),
                                             ('span', 4.5), ('span', 0),
                                             ('sps', True)])
    def test_a_count_that_is_not_whole_is_refused_not_truncated(self, name,
                                                                value):
        # int() made sps=2.5 a 2-sample grid in silence; Arrivals.channel_taps
        # refuses it, and so does the plain-array placer.
        with pytest.raises(ConfigurationError,
                           match=f"pulse_shaped_taps: {name} must be a "
                                 f"whole number"):
            comms.pulse_shaped_taps([1.0, 0.4], [0.0, 2.0e-3], 1000.0,
                                    **{name: value})
        assert comms.pulse_shaped_taps([1.0], [0.0], 1000.0, sps=2.0,
                                       span=4.0).sps == 2

    @pytest.mark.parametrize('channel', ['taps', 'tuple_of_numbers'])
    def test_the_taps_or_a_tuple_of_numbers_is_a_channel(self, channel):
        h = (self._shaped().taps if channel == 'taps' else (1.0, 0.4))
        out = comms.simulate_link('qpsk', 10.0, 200, channel=h,
                                  rng=np.random.default_rng(0))
        assert 0.0 <= out.ber <= 1.0


class TestMultipathChannel:
    def test_shares_the_acoustic_signal_primitive(self):
        """``comms.multipath_channel`` and
        ``acoustic_signal.impulse_response`` are one primitive with one
        argument order — a reversed ``(delays, gains)`` call is silent, since
        both arguments are same-length float arrays."""
        from uacpy.acoustic_signal import impulse_response
        fs = 8000.0
        gains, delays = [1.0, 0.6, 0.3], [0.0, 1 / fs, 2 / fs]
        h = comms.multipath_channel(gains, delays, sample_rate=fs)
        _, h_ref = impulse_response(gains, delays, sample_rate=fs, fractional=False)
        assert np.array_equal(h, h_ref.astype(complex))
        assert h.dtype == complex

    def test_complex_gains_carry_path_phase(self):
        fs = 8000.0
        g = np.array([1.0, 0.6 * np.exp(1j * 1.1)])
        h = comms.multipath_channel(g, [0.0, 3 / fs], sample_rate=fs)
        assert h[0] == g[0] and h[3] == g[1]

    @pytest.mark.parametrize("gains,delays", [([1.0, 0.5], [0.0]),
                                              ([1.0], [-1e-3])])
    def test_bad_arrivals_raise_configurationerror(self, gains, delays):
        with pytest.raises(
                ConfigurationError,
                match='must be 1-D, equal length|delays must be >= 0'):
            comms.multipath_channel(gains, delays, sample_rate=8000.0)


class TestFadingChannelConvention:
    def test_gain_sampled_at_input_time(self):
        # Pins the documented convention y[n] = Σ taps[i, n-d_i]·x[n-d_i]:
        # tap gain multiplies the input sample it delays, so taps needs only
        # len(signal) columns.
        x = np.array([1.0, 2.0, 3.0], dtype=complex)
        taps = np.array([[1.0, 1.0, 1.0],
                         [10.0, 20.0, 30.0]], dtype=complex)
        y = comms.apply_fading_channel(x, taps, [0, 2])
        # direct path: x itself; delayed path: taps[1, m]*x[m] shifted by 2
        expected = np.array([1.0, 2.0, 3.0 + 10.0, 40.0, 90.0], dtype=complex)
        assert np.allclose(y, expected)
        # A whole-number float delay is that delay.
        assert np.array_equal(comms.apply_fading_channel(x, taps, [0.0, 2.0]),
                              y)

    @pytest.mark.parametrize('delays', [[0, 1.7], [], [[0, 2]], [0, np.nan]])
    def test_a_delay_that_is_not_a_whole_sample_count_is_refused(self,
                                                                  delays):
        # 1.7 was truncated to 1 sample, an empty list raised a bare
        # numpy error.
        x = np.ones(3, dtype=complex)
        taps = np.ones((2, 3), dtype=complex)
        with pytest.raises(ConfigurationError,
                           match="^apply_fading_channel: delays_samples must "
                                 "be a 1-D list of whole numbers"):
            comms.apply_fading_channel(x, taps, delays)

    @pytest.mark.parametrize('n_samples', [0, -4, 2.5, np.nan])
    def test_fading_taps_need_a_whole_positive_block(self, n_samples):
        with pytest.raises(ConfigurationError,
                           match="^fading_taps: n_samples must be a whole "
                                 "number of samples, at least 1"):
            comms.fading_taps(2, n_samples, 1.0, sample_rate=100.0,
                              rng=np.random.default_rng(0))
        assert comms.fading_taps(2, 4.0, 1.0, sample_rate=100.0,
                                 rng=np.random.default_rng(0)).shape == (2, 4)

    @pytest.mark.parametrize('sample_rate', [0.0, -1000.0, np.nan, np.inf])
    def test_fading_taps_need_a_positive_finite_rate(self, sample_rate):
        # 0 was a bare ZeroDivisionError from fftfreq, -1000 accepted.
        with pytest.raises(ConfigurationError,
                           match="fading_taps: sample_rate"):
            comms.fading_taps(2, 8, 1.0, sample_rate=sample_rate,
                              rng=np.random.default_rng(0))

    @pytest.mark.parametrize('n_taps', [0, -1, 2.5, True, 'two'])
    def test_fading_taps_need_a_whole_positive_tap_count(self, n_taps):
        with pytest.raises(ConfigurationError,
                           match="^fading_taps: n_taps must be a whole "
                                 "number of tap"):
            comms.fading_taps(n_taps, 8, 1.0, sample_rate=100.0,
                              rng=np.random.default_rng(0))
        assert comms.fading_taps(3.0, 8, 1.0, sample_rate=100.0,
                                 rng=np.random.default_rng(0)).shape == (3, 8)


class TestFadingStatistics:
    """``fading_taps`` must stay Rayleigh however few DFT bins the Doppler
    band spans. Normalising each realisation by its own RMS pins |H| to a
    constant whenever the band collapses to the DC bin, turning the channel
    into a unit-modulus phase — a *perfect* channel returned where the
    Rayleigh one is asked for, and the AWGN BER curve reported in its place."""

    @staticmethod
    def _stats(doppler_shift_max, seed, n=4096, fs=8000.0, n_taps=2000):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            H = comms.fading_taps(n_taps, n, doppler_shift_max, sample_rate=fs,
                                  rng=np.random.default_rng(seed))
        return float(np.mean(np.abs(H) ** 2)), float(np.abs(H).std())

    @pytest.mark.parametrize('doppler_shift_max', [0.5, 1.0, 1.9, 2.5, 10.0, 50.0])
    @pytest.mark.parametrize('seed', [3, 7])
    def test_envelope_is_rayleigh_at_every_doppler(self, doppler_shift_max, seed):
        # fs/n = 1.953 Hz, so the first three cases retain the DC bin alone —
        # exactly where a per-realisation normalisation gives
        # std|H| == 0.0000 (constant modulus). Rayleigh with unit mean power
        # has std|H| = sqrt(1 - pi/4) = 0.4633.
        #
        # The bound is sized from the scatter across SEEDS, not across
        # dopplers: below fs/n each tap is a single complex draw, so the
        # estimator has one degree of freedom and ~5x the scatter of the
        # many-bin case. Measured over 12 seeds, worst deviation is 0.021 in
        # std and 0.037 in power at 0.5 Hz, against 0.0013 / 0.005 at 50 Hz.
        # Sizing on the 50 Hz end (as a doppler-only sweep would) gives a
        # bound the 0.5 Hz rows exceed on most seeds. These admit the measured
        # spread with ~40 % margin and still exclude the pathology (std = 0)
        # by 15x.
        power, std = self._stats(doppler_shift_max, seed)
        assert power == pytest.approx(1.0, abs=0.06)
        assert std == pytest.approx(np.sqrt(1.0 - np.pi / 4.0), abs=0.03)

    def test_unresolvable_doppler_warns(self):
        # 0.5 Hz over a 4096-sample block at 8 kHz spans one bin: the process
        # has too few degrees of freedom to realise the requested spread.
        with pytest.warns(UserWarning, match='DFT bin'):
            comms.fading_taps(4, 4096, 0.5, sample_rate=8000.0, rng=np.random.default_rng(1))

    def test_well_resolved_doppler_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            comms.fading_taps(4, 4096, 50.0, sample_rate=8000.0, rng=np.random.default_rng(1))

    @pytest.mark.parametrize('rician_k', [0.0, 3.0, 10.0])
    def test_rician_k_sets_the_los_to_scatter_power_ratio(self, rician_k):
        # rician_k > 0 adds a constant LOS term sqrt(K/(K+1)) to scattered
        # taps of power 1/(K+1), so the Rice factor is recovered from the
        # taps as |mean|^2 / var — the ratio of coherent to incoherent power
        # (Abraham). 200 Hz over 2048 samples at 8 kHz spans 102 DFT bins
        # per tap; measured over four seeds the estimate lands at 2.7-3.1
        # for K=3, 9.4-9.9 for K=10, and below 0.005 for K=0.
        H = comms.fading_taps(4, 2048, 200.0, sample_rate=8000.0, rician_k=rician_k,
                              rng=np.random.default_rng(5))
        k_hat = np.abs(np.mean(H)) ** 2 / np.var(H)
        if rician_k == 0.0:
            assert k_hat < 0.05
        else:
            assert k_hat == pytest.approx(rician_k, rel=0.25)

    @pytest.mark.parametrize('bad', [-1.0, -1e-9, np.nan, np.inf])
    def test_a_rician_k_that_is_no_power_ratio_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match='rician_k must be'):
            comms.fading_taps(4, 2048, 200.0, sample_rate=8000.0, rician_k=bad)

    def test_the_doppler_warning_names_the_callers_line(self):
        with recorded_warnings() as rec:
            comms.fading_taps(4, 4096, 0.5, sample_rate=8000.0,
                              rng=np.random.default_rng(1))
        hit = [w for w in rec if 'DFT bin' in str(w.message)]
        assert hit and hit[0].filename == __file__


class TestChannelEstimation:
    def test_ls_and_omp_recover_sparse_channel(self):
        rng = np.random.default_rng(6)
        h = np.zeros(20, complex)
        h[[0, 5, 11]] = [1.0, 0.5j, -0.3]
        pilots = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 2000))
        rx = comms.apply_channel(pilots, h)[: pilots.size]
        # No noise is added, so 1e-6 is a float-conditioning bound on the
        # least-squares solve, not a statistical one. A regression that biases
        # either estimator shows up orders of magnitude above it.
        assert np.linalg.norm(comms.ls_estimate(rx, pilots, 20) - h) < 1e-6
        h_omp = comms.omp_estimate(rx, pilots, 20, sparsity=3)
        assert np.linalg.norm(h_omp - h) < 1e-6
        assert set(np.flatnonzero(np.abs(h_omp) > 1e-6)) == {0, 5, 11}

    @pytest.mark.parametrize('name, call', [
        ('ls_estimate', lambda rx, p: comms.ls_estimate(rx, p, 20)),
        ('omp_estimate', lambda rx, p: comms.omp_estimate(rx, p, 20, 3))])
    def test_too_few_pilots_is_refused_by_the_estimator_called(self, name,
                                                                call):
        pilots = np.ones(10, complex)
        with pytest.raises(ConfigurationError,
                           match=rf"^{name}: n_taps \(20\) exceeds"):
            call(pilots, pilots)


class TestOFDM:
    def test_round_trip_over_multipath(self):
        rng = np.random.default_rng(7)
        mod = comms.Modulator("qpsk")
        bits = rng.integers(0, 2, 4096)
        sig = comms.ofdm_modulate(mod.modulate(bits), 256, 32)
        h = np.zeros(8, complex)
        h[[0, 3, 6]] = [1.0, 0.4, 0.2]
        rx = comms.awgn(comms.apply_channel(sig, h), 25.0, rng=rng)
        out = comms.ofdm_demodulate(rx, 256, 32, channel=h)
        assert comms.bit_error_rate(reference=bits, received=mod.demodulate(out)[: bits.size]) < 1e-3

    def test_zero_forcing_survives_a_spectral_null(self):
        # A channel whose response is exactly zero on one subcarrier must not
        # turn that subcarrier into inf/NaN and poison the whole symbol.
        nsc, cp = 64, 16
        rng = np.random.default_rng(11)
        sym = np.exp(1j * np.pi / 2 * rng.integers(0, 4, nsc))
        tx = comms.ofdm_modulate(sym, nsc, cp)
        h = np.array([1.0, -1.0])                      # H[0] = 1 - 1 = 0 exactly
        out = comms.ofdm_demodulate(comms.apply_channel(tx, h)[: tx.size],
                                    nsc, cp, channel=h)
        assert np.all(np.isfinite(out))
        assert abs(out[0]) < 1e-6                      # null carries nothing
        assert np.allclose(out[1:], sym[1:], atol=1e-9)   # the rest is untouched

    def test_cyclic_prefix_boundary_is_exact(self):
        # cp_len >= len(h)-1 is the exact no-ISI condition: each block's
        # linear-convolution tail (len(h)-1 samples) must die inside the
        # next block's discarded prefix.
        rng = np.random.default_rng(60)
        nsc = 64
        sym = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 2 * nsc * 4))
        h = np.array([1.0, 0.5, 0.3, 0.2], dtype=complex)

        def run(cp):
            sig = comms.ofdm_modulate(sym, nsc, cp)
            rx = comms.apply_channel(sig, h)[: sig.size]
            return comms.evm(received=comms.ofdm_demodulate(rx, nsc, cp, channel=h)
                             [: sym.size], reference=sym)

        # The link is noiseless, so cp = len(h)-1 leaves only float error
        # (1.5e-12 for this seed) and one sample short leaks inter-block
        # interference at EVM 0.050 — an error floor no SNR would remove.
        assert run(len(h) - 1) < 1e-9
        assert run(len(h) - 2) > 0.03

    def test_mmse_beats_zero_forcing_at_a_near_null_under_noise(self):
        rng = np.random.default_rng(61)
        nsc, cp = 64, 8
        sym = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 2 * nsc * 10))
        h = np.array([1.0, -0.95], dtype=complex)   # |H[0]| = 0.05 near-null
        sig = comms.ofdm_modulate(sym, nsc, cp)
        rx = comms.awgn(comms.apply_channel(sig, h)[: sig.size], 20.0, rng=rng)
        zf = comms.ofdm_demodulate(rx, nsc, cp, channel=h)
        mmse = comms.ofdm_demodulate(rx, nsc, cp, channel=h, snr_linear=100.0)
        err_zf = np.abs(zf[: sym.size].reshape(-1, nsc)
                        - sym.reshape(-1, nsc))
        err_mmse = np.abs(mmse[: sym.size].reshape(-1, nsc)
                          - sym.reshape(-1, nsc))
        null = int(np.argmin(np.abs(np.fft.fft(h, nsc))))
        assert null == 0
        # On the null carrier ZF's error is the noise over |H|
        # (sigma/|H| = 0.1/0.05 = 2.0 at 20 dB); MMSE's is the Wiener bias
        # plus damped noise, sqrt(0.8^2 + 0.4^2) = 0.89. Measured over three
        # seeds with the regularizer expressed in the units of |H|^2
        # (mean(|H|^2)/snr, so damping follows the channel's own power —
        # 1.90x the bare 1/snr for this h): 2.35-2.93 against 0.89-0.99 on the
        # null carrier, overall EVM 0.40-0.47 against 0.25-0.26. The earlier
        # bare-1/snr regularizer gave 0.87-0.96 and 0.25-0.27 for the same
        # seeds; ZF is unaffected either way. The /2 keeps margin on a reseed.
        assert np.sqrt((err_mmse[:, null] ** 2).mean()) \
            < np.sqrt((err_zf[:, null] ** 2).mean()) / 2
        assert comms.evm(received=mmse[: sym.size], reference=sym) < comms.evm(received=zf[: sym.size], reference=sym)


class TestCoding:
    def test_viterbi_corrects_random_errors(self):
        rng = np.random.default_rng(8)
        info = rng.integers(0, 2, 1000)
        coded = comms.interleave(comms.conv_encode(info), 16)
        flip = rng.choice(coded.size, int(0.03 * coded.size), replace=False)
        coded[flip] ^= 1
        dec = comms.viterbi_decode(comms.deinterleave(coded, 16))
        assert np.array_equal(dec[: info.size], info)

    def test_interleave_round_trip(self):
        rng = np.random.default_rng(9)
        b = rng.integers(0, 2, 320)
        assert np.array_equal(b, comms.deinterleave(comms.interleave(b, 16), 16)[: b.size])

    @pytest.mark.parametrize('call, who', [
        (lambda b: comms.conv_encode(b), 'conv_encode'),
        (lambda b: comms.ConvCode().encode(b), 'ConvCode.encode'),
        (lambda b: comms.interleave(b, 4), 'interleave')])
    def test_fec_encoders_refuse_non_binary_bits(self, call, who):
        """A 2 encoded as 0 (``2 & 1``) and a -1 as 1, silently; the
        modulators already refused both."""
        from uacpy.core.exceptions import ConfigurationError
        for bad in ([2, 0, 1, 1], [-1, 0, 1, 0]):
            with pytest.raises(ConfigurationError, match=f"{who}: bits must be 0/1"):
                call(bad)
        call([1, 0, 1, 1])

    def test_convcode_codec_round_trip(self):
        rng = np.random.default_rng(11)
        code = comms.ConvCode(interleave_depth=16)
        assert code.rate == pytest.approx(0.5)
        info = rng.integers(0, 2, 800)
        coded = code.encode(info)
        flip = rng.choice(coded.size, int(0.03 * coded.size), replace=False)
        coded[flip] ^= 1
        assert np.array_equal(code.decode(coded)[: info.size], info)

    @pytest.mark.parametrize('who', ['conv_encode', 'viterbi_decode',
                                     'ConvCode'])
    def test_a_generator_wider_than_the_constraint_length_is_refused(
            self, who):
        """K = 7 holds generators below 0o200; 0o200 (eight taps) would have
        its top tap dropped. 0o177, the widest K = 7 generator, runs."""
        from uacpy.core.exceptions import ConfigurationError
        calls = {
            'conv_encode': lambda polys: comms.conv_encode(
                [1, 0, 1, 1], polys, 7),
            'viterbi_decode': lambda polys: comms.viterbi_decode(
                np.zeros(20, dtype=int), polys, 7),
            'ConvCode': lambda polys: comms.ConvCode(polys,
                                                     constraint_length=7),
        }
        with pytest.raises(ConfigurationError,
                           match=rf"^{who}: the generator 0o200 spans 8 taps, "
                                 r"more than constraint_length=7"):
            calls[who]((0o171, 0o200))
        calls[who]((0o171, 0o177))

    def test_coded_link_beats_uncoded(self):
        rng = np.random.default_rng(12)
        code = comms.ConvCode(interleave_depth=16)
        raw = comms.simulate_link("bpsk", 4.0, 40000, rng=rng).ber
        cod = comms.simulate_link("bpsk", 4.0, 40000, code=code, rng=rng).ber
        assert cod < raw

    @pytest.mark.parametrize("ebn0", [0.0, 1.0])
    def test_coded_link_is_worse_below_the_crossover(self, ebn0):
        # simulate_link's Eb/N0 is per CHANNEL bit (link.py scales the noise
        # by k*rate), so a rate-1/2 code halves the energy behind each
        # channel bit and the coded curve sits ABOVE the uncoded one below
        # the ~3.3 dB crossover the guide documents. Measured over three
        # seeds at 30 000 bits: 0.077-0.080 raw against 0.37-0.38 coded at
        # 0 dB, 0.055-0.058 against 0.256-0.268 at 1 dB — a 4.7x gap the 2x
        # bound clears with margin.
        code = comms.ConvCode(interleave_depth=16)
        rng = np.random.default_rng(12)
        raw = comms.simulate_link("bpsk", ebn0, 30000, rng=rng).ber
        cod = comms.simulate_link("bpsk", ebn0, 30000, code=code, rng=rng).ber
        assert cod > 2 * raw

    def test_decode_info_len_serves_a_separate_receive_codec(self):
        # A receive codec that never encoded holds no recorded length:
        # decode() returns the full Viterbi output — (777+6)*2 = 1566 coded
        # bits padded to 7 whole 256-bit interleaver blocks = 1792, decoded
        # to 1792/2 - 6 = 890 bits — and decode(info_len=) strips the
        # padding to exactly the payload.
        rng = np.random.default_rng(80)
        info = rng.integers(0, 2, 777)
        coded = comms.ConvCode(interleave_depth=16).encode(info)
        rx_code = comms.ConvCode(interleave_depth=16)
        full = rx_code.decode(coded)
        assert full.size == 890
        assert np.array_equal(full[: info.size], info)
        out = rx_code.decode(coded, info_len=info.size)
        assert out.size == info.size
        assert np.array_equal(out, info)

    def test_decode_reads_no_length_from_an_earlier_encode(self):
        """The codec holds no per-message state: after encoding an 800-bit
        message A, decoding a 1000-bit message B it did not encode returns
        B's full Viterbi output, not B cut to A's 800 bits."""
        rng = np.random.default_rng(81)
        code = comms.ConvCode(interleave_depth=16)
        code.encode(rng.integers(0, 2, 800))
        b = rng.integers(0, 2, 1000)
        coded_b = comms.ConvCode(interleave_depth=16).encode(b)
        full = code.decode(coded_b)
        assert full.size > b.size
        assert np.array_equal(full[: b.size], b)
        assert np.array_equal(code.decode(coded_b, info_len=b.size), b)

    def test_decode_info_len_spans_zero_to_the_decoded_length(self):
        # 777 information bits decode to 890 (see the test above).
        rng = np.random.default_rng(80)
        code = comms.ConvCode(interleave_depth=16)
        coded = code.encode(rng.integers(0, 2, 777))
        assert code.decode(coded, info_len=0).size == 0
        assert code.decode(coded, info_len=890).size == 890
        for bad in (-1, 891):
            with pytest.raises(ConfigurationError, match='must lie in 0..890'):
                code.decode(coded, info_len=bad)
        with pytest.raises(ConfigurationError, match='must be an integer'):
            code.decode(coded, info_len=2.5)


class TestFraming:
    def test_byte_bit_round_trip(self):
        data = b"hello underwater \x00\xff\x10"
        assert comms.bits_to_bytes(comms.bytes_to_bits(data)) == data

    @pytest.mark.parametrize('bad', [
        [2, 0, 0, 0, 0, 0, 0, 1], [-1, 0, 0, 0, 0, 0, 0, 1],
        [0.5, 0, 0, 0, 0, 0, 0, 1.0]])
    def test_packing_refuses_what_is_not_a_bit(self, bad):
        """A 2 or a -1 packed as 1 (b'\\x81') and a 0.5 as 0, silently;
        0.0 and 1.0 are bits."""
        with pytest.raises(ConfigurationError,
                           match=r"^bits_to_bytes: bits must be 0/1"):
            comms.bits_to_bytes(bad)
        with pytest.raises(ConfigurationError,
                           match=r"^unpack_frame: bits must be 0/1"):
            comms.unpack_frame(np.tile(bad, 12))
        assert comms.bits_to_bytes([1.0, 0, 0, 0, 0, 0, 0, 1.0]) == b'\x81'

    def test_frame_round_trip_and_crc(self):
        payload = b"the quick brown fox"
        bits = comms.pack_frame(payload)
        out, ok = comms.unpack_frame(bits)
        assert ok and out == payload

    def test_crc_catches_corruption(self):
        bits = comms.pack_frame(b"important data")
        bits[40] ^= 1
        _, ok = comms.unpack_frame(bits)
        assert not ok

    def test_frame_bit_layout_is_big_endian_msb_first(self):
        """Pins the wire format at the BIT level — a round trip alone would
        also pass under LSB-first packing or a little-endian length field.
        [length:4][payload][crc32:4]: length 2 as big-endian 00 00 00 02,
        payload 0xC1 0x02, CRC-32 over header+payload = 0x8EA9F2EE (zlib
        and an independent bitwise reflected-0xEDB88320 CRC agree), every
        byte unpacked MSB first."""
        expected = np.array([int(b) for b in
                             "00000000" "00000000" "00000000" "00000010"
                             "11000001" "00000010"
                             "10001110" "10101001" "11110010" "11101110"],
                            dtype=np.uint8)
        assert np.array_equal(comms.pack_frame(b"\xc1\x02"), expected)


class TestPHY:
    @pytest.mark.parametrize("sps,rolloff,span", [(8, 0.25, 8), (4, 0.35, 10),
                                                  (8, 0.0, 8), (2, 1.0, 6)])
    def test_rrc_filter_has_unit_energy(self, sps, rolloff, span):
        # span*sps + 1 symmetric taps normalised to sum(h^2) == 1, so the
        # matched RRC pair peaks at exactly 1 (the raised cosine at t=0).
        h = comms.rrc_filter(sps, rolloff, span)
        assert h.size == span * sps + 1
        assert np.sum(h ** 2) == pytest.approx(1.0)
        assert np.allclose(h, h[::-1])

    def test_rrc_pulse_then_matched_filter_recovers_symbols(self):
        rng = np.random.default_rng(20)
        sps = 8
        sym = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 2000))
        bb = comms.pulse_shape(sym, sps)
        mf = comms.rrc_matched_filter(bb, sps)
        gd = 8 * sps                                  # two RRC of span=8
        peaks = mf[gd:gd + sym.size * sps:sps]
        # The link is noiseless: the 5 % residual is the ISI left by truncating
        # the RRC pair to span 8, which a longer span would shrink. It is not a
        # sampling-error bar, so it does not move with the seed.
        assert np.linalg.norm(peaks - sym) / np.linalg.norm(sym) < 0.05

    def test_upconvert_real_and_downconvert_inverts(self):
        rng = np.random.default_rng(21)
        sps, fs, fc = 8, 96000.0, 24000.0
        sym = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 1000))
        bb = comms.pulse_shape(sym, sps)
        pb = comms.upconvert(bb, fs, fc)
        assert np.isrealobj(pb)
        mf = comms.rrc_matched_filter(comms.downconvert(pb, fs, fc), sps)
        gd = 8 * sps
        peaks = mf[gd:gd + sym.size * sps:sps]
        assert comms.bit_error_rate(
            reference=comms.Modulator("qpsk").demodulate(sym),
            received=comms.Modulator("qpsk").demodulate(peaks)) < 1e-3

    def test_symbol_sync_recovers_under_timing_offset(self):
        rng = np.random.default_rng(22)
        sps = 8
        mod = comms.Modulator("qpsk")
        sym = mod.modulate(rng.integers(0, 2, 3000))
        mf = comms.rrc_matched_filter(comms.pulse_shape(sym, sps), sps)
        # fractional-delay the (complex) matched-filter output, then recover timing
        f = np.fft.fftfreq(mf.size)
        delayed = np.fft.ifft(np.fft.fft(mf) * np.exp(-2j * np.pi * f * 2.7))
        out = comms.symbol_sync(delayed, sps, start=8 * sps)
        ph = np.angle(np.vdot(sym[:1000], out[:1000]))
        ber = comms.bit_error_rate(reference=mod.demodulate(sym[:1000]),
                                   received=mod.demodulate(out[:1000] * np.exp(-1j * ph)))
        assert ber < 1e-2


class TestDFEPLL:
    def test_pll_harmless_at_zero_offset(self):
        rng = np.random.default_rng(23)
        mod = comms.Modulator("qpsk")
        pre = mod.modulate(rng.integers(0, 2, 200))
        bits = rng.integers(0, 2, 6000); payload = mod.modulate(bits)
        sym = np.concatenate([pre, payload])
        rx = sym + np.sqrt(0.01) * (rng.standard_normal(sym.size)
                                    + 1j * rng.standard_normal(sym.size))
        dfe = comms.DFE(n_ff=8, n_fb=2, forget=0.998, pll_gain=0.05)
        delay = dfe.n_ff // 2
        ref = np.concatenate([np.zeros(delay, complex), pre])
        eq, _ = dfe.equalize(rx, mod.constellation, train=ref)
        rxp = eq[delay + pre.size: delay + pre.size + payload.size]
        assert comms.bit_error_rate(reference=bits, received=mod.demodulate(rxp)[:bits.size]) < 1e-3

    def test_pll_tracks_carrier_offset(self):
        rng = np.random.default_rng(24)
        mod = comms.Modulator("qpsk")
        pre = mod.modulate(rng.integers(0, 2, 200))
        bits = rng.integers(0, 2, 6000); payload = mod.modulate(bits)
        sym = np.concatenate([pre, payload])
        n = np.arange(sym.size)
        rx = sym * np.exp(2j * np.pi * 0.003 * n)       # 0.003 cycle/symbol offset
        rx = rx + np.sqrt(0.01) * (rng.standard_normal(rx.size)
                                   + 1j * rng.standard_normal(rx.size))
        without = comms.DFE(n_ff=8, n_fb=2, forget=0.998, pll_gain=0.0)
        withpll = comms.DFE(n_ff=8, n_fb=2, forget=0.998, pll_gain=0.06)
        delay = 4
        ref = np.concatenate([np.zeros(delay, complex), pre])
        eq0, _ = without.equalize(rx, mod.constellation, train=ref)
        eq1, _ = withpll.equalize(rx, mod.constellation, train=ref)
        b0 = comms.bit_error_rate(reference=bits, received=mod.demodulate(
            eq0[delay + pre.size: delay + pre.size + payload.size])[:bits.size])
        b1 = comms.bit_error_rate(reference=bits, received=mod.demodulate(
            eq1[delay + pre.size: delay + pre.size + payload.size])[:bits.size])
        assert b0 > 0.1 and b1 < 1e-3            # PLL essential to track the offset


class TestTransceiver:
    def test_symbol_domain_round_trip(self):
        rng = np.random.default_rng(25)
        bits = rng.integers(0, 2, 2000)
        tx = comms.Transmitter("qpsk", code=comms.ConvCode(interleave_depth=16))
        rx = comms.CommsReceiver("qpsk", code=comms.ConvCode(interleave_depth=16))
        out = rx.receive(tx.transmit(bits))
        assert np.array_equal(out[: bits.size], bits)

    @pytest.mark.parametrize("with_dfe", [False, True])
    def test_receiver_diagnostics_carry_what_the_bits_came_from(self,
                                                                with_dfe):
        """``return_diagnostics=True`` adds, and changes nothing: the same
        bits, the detect_preamble metric and start, the payload symbols that
        were demodulated, and the DFE's error curve (None without one)."""
        rng = np.random.default_rng(25)
        bits = rng.integers(0, 2, 2000)
        tx = comms.Transmitter("qpsk", preamble=256)
        sym = np.concatenate([np.zeros(7, complex), tx.transmit(bits)])
        sym = sym + 0.05 * (rng.standard_normal(sym.size)
                            + 1j * rng.standard_normal(sym.size))
        dfe = (comms.DFE(n_ff=8, n_fb=4, forget=0.99) if with_dfe else None)
        rx = comms.CommsReceiver("qpsk", equalizer=dfe, preamble=256)
        plain = rx.receive(sym)
        dfe2 = (comms.DFE(n_ff=8, n_fb=4, forget=0.99) if with_dfe else None)
        diag = comms.CommsReceiver("qpsk", equalizer=dfe2,
                                   preamble=256).receive(
                                       sym, return_diagnostics=True)
        assert isinstance(diag, comms.ReceiverDiagnostics)
        assert np.array_equal(diag.bits, plain)
        # Every payload symbol is decoded, the last n_ff//2 included.
        assert np.array_equal(diag.bits, bits)
        start, metric = comms.detect_preamble(sym, rx.preamble, threshold=0.4)
        assert diag.start == start == 7
        assert np.array_equal(diag.sync_metric, metric)
        # Uncoded, so the bits are exactly the demodulated symbols.
        assert np.array_equal(
            comms.Modulator("qpsk").demodulate(diag.symbols), diag.bits)
        if with_dfe:
            assert diag.mse is not None and diag.mse.size > rx.preamble.size
        else:
            assert diag.mse is None

    def test_the_one_call_path_detects_the_preamble_by_receives_rule(
            self, monkeypatch):
        """``receive_passband`` is ``from_passband`` then ``receive``: unset,
        the preamble threshold it runs ``receive`` with is ``receive``'s own
        default, PREAMBLE_THRESHOLD = 0.5, not a second rule; a given one
        goes through as given."""
        fs, fc, sps = 48000.0, 12000.0, 8
        bits = np.random.default_rng(3).integers(0, 2, 200)
        wav = comms.Transmitter("qpsk", preamble=64).transmit_passband(
            bits, sample_rate=fs, fc=fc, sps=sps)
        rx = comms.CommsReceiver("qpsk", preamble=64)
        seen = []
        receive = rx.receive

        def spy(symbols, *args, **kwargs):
            seen.append(kwargs["threshold"])
            return receive(symbols, *args, **kwargs)

        monkeypatch.setattr(rx, "receive", spy)
        rx.receive_passband(wav, fs, fc, sps=sps)
        rx.receive_passband(wav, fs, fc, sps=sps, threshold=0.42)
        assert seen == [comms.sync.PREAMBLE_THRESHOLD, 0.42]
        assert comms.sync.PREAMBLE_THRESHOLD == 0.5

    def test_real_payload_through_passband_channel(self):
        rng = np.random.default_rng(26)
        from scipy.signal import resample_poly
        fs, fc, sps = 96000.0, 24000.0, 8
        message = b"uacpy comms passband round-trip test 0123456789"
        code = comms.ConvCode(interleave_depth=16)
        tx = comms.Transmitter("qpsk", code=code, preamble=256)
        wav = tx.transmit_passband(comms.pack_frame(message), sample_rate=fs, fc=fc, sps=sps)
        assert np.isrealobj(wav)
        rxsig = np.convolve(wav, np.array([1.0, 0, 0.4, 0, 0.2]))   # multipath
        rxsig = resample_poly(rxsig, 100020, 100000)               # clock skew
        rxsig = np.concatenate([np.zeros(11), rxsig])
        rxsig = rxsig + np.sqrt(np.mean(rxsig ** 2) / 10 ** (22 / 10)) \
            * rng.standard_normal(rxsig.size)
        dfe = comms.DFE(n_ff=16, n_fb=6, forget=0.997, pll_gain=0.04)
        rx = comms.CommsReceiver("qpsk", code=code, equalizer=dfe, preamble=256)
        payload, ok = comms.unpack_frame(rx.receive_passband(rxsig, fs, fc, sps=sps))
        assert ok and payload == message

    @pytest.mark.parametrize("n_ff", [8, 24])
    @pytest.mark.parametrize("depth", [None, 16])
    def test_dfe_receiver_decodes_the_whole_frame_in_the_symbol_domain(
            self, n_ff, depth):
        """The DFE output lags its input by ``n_ff//2`` symbols; the receiver
        feeds it that many extra inputs, so a noiseless loopback returns the
        exact frame for any feedforward length. Without them the last
        ``n_ff//2`` payload symbols are never output, and with an interleaver
        the whole trailing block goes with them."""
        message = b"a frame whose tail must survive the equalizer delay"
        frame = comms.pack_frame(message)
        tx = comms.Transmitter("qpsk", code=comms.ConvCode(
            interleave_depth=depth), preamble=512)
        rx = comms.CommsReceiver(
            "qpsk", code=comms.ConvCode(interleave_depth=depth),
            equalizer=comms.DFE(n_ff=n_ff, n_fb=4, forget=0.995),
            preamble=512)
        payload, ok = comms.unpack_frame(rx.receive(tx.transmit(frame)))
        assert ok and payload == message

    @pytest.mark.parametrize("n_ff", [16, 24])
    def test_dfe_receiver_decodes_the_whole_frame_in_passband(self, n_ff):
        """Passband: the two RRC tails add ``span`` = 8 symbols after the
        payload, which covered the equalizer lag up to ``n_ff = 16`` only.
        ``n_ff = 24`` needs the receiver's own padding."""
        rng = np.random.default_rng(27)
        fs, fc, sps = 96000.0, 24000.0, 8
        message = b"a frame whose tail must survive the equalizer delay"
        code = comms.ConvCode(interleave_depth=16)
        tx = comms.Transmitter("qpsk", code=code, preamble=512)
        wav = tx.transmit_passband(comms.pack_frame(message), sample_rate=fs, fc=fc, sps=sps)
        rx = comms.CommsReceiver(
            "qpsk", code=comms.ConvCode(interleave_depth=16),
            equalizer=comms.DFE(n_ff=n_ff, n_fb=4, forget=0.995),
            preamble=512)
        bits = rx.receive_passband(comms.awgn(wav, 30.0, rng=rng), fs, fc,
                                   sps=sps)
        payload, ok = comms.unpack_frame(bits)
        assert ok and payload == message


class TestPassbandCarrierPlacement:
    """``fc < sample_rate/2`` is not the physical constraint. The RRC band is
    ``Rs*(1+rolloff)`` wide and its image sits at ``-2*fc``, so a carrier too
    near either edge folds a sideband back onto the signal — silently, on a
    noiseless loopback. Both ends of the link enforce it (Rule 6: the guard
    belongs on the funnel, not at each call site)."""

    FS, SPS, ROLLOFF = 48000.0, 8, 0.25       # Rs = 6 kHz, band = 7.5 kHz
    BW = FS * (1.0 + ROLLOFF) / SPS
    LO, HI = BW / 2.0, FS / 2.0 - BW / 2.0

    def test_the_admissible_band_is_the_formula_not_four_numbers(self):
        # Ties the cases below to Rs*(1+rolloff) rather than to hand-picked
        # carriers, so changing sps/rolloff moves the test with the physics.
        assert (self.LO, self.HI) == (3750.0, 20250.0)

    @pytest.mark.parametrize('fc', [960.0, 3000.0, 22006.0, 23760.0])
    def test_folding_carrier_is_refused_by_both_ends(self, fc):
        # 3000 Hz is inside the guard's brickwall bound but was measured to
        # round-trip at BER 0.0000, because an RRC skirt is not a brickwall.
        # The guard is deliberately conservative; this pins that choice, so
        # relaxing it later is a contract change, not a bug fix.
        assert not self.LO < fc < self.HI
        tx = comms.Transmitter("qpsk", preamble=64)
        rx = comms.CommsReceiver("qpsk", preamble=64)
        bits = np.random.default_rng(3).integers(0, 2, 400)
        with pytest.raises(ConfigurationError, match='must lie in'):
            tx.transmit_passband(bits, sample_rate=self.FS, fc=fc, sps=self.SPS,
                                 rolloff=self.ROLLOFF)
        with pytest.raises(ConfigurationError, match='must lie in'):
            rx.from_passband(np.zeros(4096), self.FS, fc, sps=self.SPS,
                             rolloff=self.ROLLOFF)

    @pytest.mark.parametrize('fc', [6000.0, 12000.0, 18000.0])
    def test_interior_carrier_round_trips_exactly(self, fc):
        # The discriminating half: an in-band carrier must still reach BER 0
        # on a noiseless loopback, so the guard cannot be satisfied by simply
        # refusing everything.
        tx = comms.Transmitter("qpsk", preamble=64)
        rx = comms.CommsReceiver("qpsk", preamble=64)
        bits = np.random.default_rng(3).integers(0, 2, 4000)
        pb = tx.transmit_passband(bits, sample_rate=self.FS, fc=fc, sps=self.SPS,
                                  rolloff=self.ROLLOFF)
        out = rx.receive_passband(pb, self.FS, fc, sps=self.SPS,
                                  rolloff=self.ROLLOFF)
        n = min(out.size, bits.size)
        assert np.mean(out[:n] != bits[:n]) == 0.0


class TestUnsyncedReceiveIsAnnounced:
    """Both receivers compute an explicit "no frame here" verdict and then
    fall back to sample 0. The fallback is legitimate — a detector finding
    nothing is a real outcome — but returning a full, same-dtype bit array
    with no signal at all made a 43 %-BER decode indistinguishable from a
    clean one. The verdict has to reach the caller."""

    def test_undetected_preamble_warns_and_clean_decode_does_not(self):
        tx = comms.Transmitter("qpsk", preamble=64)
        rx = comms.CommsReceiver("qpsk", preamble=64)
        bits = np.random.default_rng(4).integers(0, 2, 1200)
        sym = tx.transmit(bits)

        with warnings.catch_warnings():       # acquired: must stay silent
            warnings.simplefilter('error')
            clean = rx.receive(comms.awgn(sym, 20.0,
                                          rng=np.random.default_rng(101)))
        assert np.array_equal(clean[:bits.size], bits)

        buried = comms.awgn(sym, -15.0, rng=np.random.default_rng(101))
        assert comms.detect_preamble(buried, tx.preamble, threshold=0.4)[0] is None
        with pytest.warns(UserWarning, match='preamble not detected'):
            rx.receive(buried)

    def test_unsynced_ofdm_frame_warns(self):
        rx = comms.OFDMReceiver("qpsk", n_subcarriers=64, cp_len=8)
        rng = np.random.default_rng(9)
        noise = (rng.standard_normal(64 * 12) + 1j * rng.standard_normal(64 * 12))
        assert comms.schmidl_cox_sync(noise, 64)[0] is None
        with pytest.warns(UserWarning, match='no preamble was found'):
            rx.receive(noise)


class TestOFDMModem:
    def test_schmidl_cox_preamble_has_two_identical_halves(self):
        nsc, cp = 256, 32
        pre = comms.schmidl_cox_preamble(nsc, cp)
        assert np.allclose(pre[cp:cp + nsc // 2], pre[cp + nsc // 2:cp + nsc], atol=1e-9)

    def test_schmidl_cox_estimates_timing_and_cfo(self):
        rng = np.random.default_rng(30)
        nsc, cp = 256, 32
        pre = comms.schmidl_cox_preamble(nsc, cp)
        tail = rng.standard_normal(3 * (nsc + cp)) + 1j * rng.standard_normal(3 * (nsc + cp))
        frame = np.concatenate([pre, 0.5 * tail])
        off, cfo_true = 137, 0.0007
        rx = comms.remove_cfo(np.concatenate([np.zeros(off, complex), frame]), -cfo_true)
        rx = rx + 0.02 * (rng.standard_normal(rx.size) + 1j * rng.standard_normal(rx.size))
        start, cfo = comms.schmidl_cox_sync(rx, nsc)
        assert abs(start - off) <= cp           # within the cyclic prefix
        assert abs(cfo - cfo_true) < 1e-4

    def test_ofdm_baseband_round_trip_multipath(self):
        rng = np.random.default_rng(31)
        nsc, cp = 256, 32
        code = comms.ConvCode(interleave_depth=16)
        bits = rng.integers(0, 2, 4000)
        tx = comms.OFDMTransmitter("qpsk", nsc, cp, code=code)
        rx = comms.OFDMReceiver("qpsk", nsc, cp, code=code)
        bb = tx.transmit(bits)
        y = np.convolve(bb, np.array([1.0, 0, 0, 0.4, 0, 0, 0.25j]))
        y = comms.remove_cfo(y, -6e-4)
        y = np.concatenate([np.zeros(50, complex), y])
        y = y + 0.02 * (rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size))
        assert np.array_equal(rx.receive(y)[: bits.size], bits)

    def test_ofdm_real_payload_through_passband_with_doppler(self):
        from scipy.signal import resample_poly
        rng = np.random.default_rng(32)
        nsc, cp = 256, 32
        fs, fc, os = 96000.0, 24000.0, 4
        code = comms.ConvCode(interleave_depth=16)
        message = b"OFDM passband round-trip 0123456789 abcdefghij"
        tx = comms.OFDMTransmitter("qpsk", nsc, cp, code=code)
        rx = comms.OFDMReceiver("qpsk", nsc, cp, code=code)
        pb = tx.transmit_passband(comms.pack_frame(message), sample_rate=fs, fc=fc, oversample=os)
        assert np.isrealobj(pb)
        sig = np.convolve(pb, [1, 0, 0, 0.3, 0, 0, 0.2])
        sig = resample_poly(sig, 100015, 100000)          # 150 ppm Doppler
        sig = np.concatenate([np.zeros(40), sig])
        sig = sig + np.sqrt(np.mean(sig ** 2) / 10 ** (25 / 10)) * rng.standard_normal(sig.size)
        out = rx.receive_passband(sig, fs, fc, oversample=os,
                                  scales=np.linspace(-3e-4, 3e-4, 31))
        payload, ok = comms.unpack_frame(out)
        assert ok and payload == message

    def _ofdm_frame(self):
        rng = np.random.default_rng(31)
        nsc, cp = 256, 32
        code = comms.ConvCode(interleave_depth=16)
        bits = rng.integers(0, 2, 4000)
        tx = comms.OFDMTransmitter("qpsk", nsc, cp, code=code)
        rx = comms.OFDMReceiver("qpsk", nsc, cp, code=code)
        y = np.convolve(tx.transmit(bits), np.array([1.0, 0, 0, 0.4]))
        y = np.concatenate([np.zeros(50, complex), comms.remove_cfo(y, -6e-4)])
        y = y + 0.02 * (rng.standard_normal(y.size)
                        + 1j * rng.standard_normal(y.size))
        return rx, y, bits, nsc

    def test_schmidl_cox_metric_is_the_curve_sync_searches(self):
        """The public metric equals the paper's M(d) = |P|^2/R^2 summed
        directly, evaluated where the second half carries at least a quarter
        of the first half's energy; sync's start is where that curve's
        plateau begins; and the curve does not move with the record's
        units."""
        rx, y, _, nsc = self._ofdm_frame()
        m = comms.schmidl_cox_metric(y, nsc)
        L = nsc // 2
        n = y.size - 2 * L
        prod = np.conj(y[:-L]) * y[L:]
        p = np.array([prod[d:d + L].sum() for d in range(n)])
        e = np.abs(y) ** 2
        first = np.array([e[d:d + L].sum() for d in range(n)])
        rr = np.array([e[d + L:d + 2 * L].sum() for d in range(n)])
        loud = (rr > 0) & (rr >= 0.25 * first)
        direct = np.where(loud, np.abs(p) ** 2 / np.where(loud, rr, 1.0) ** 2,
                          0.0)
        assert m.shape == (n,)
        assert np.max(np.abs(m - direct)) < 1e-9
        start, _ = comms.schmidl_cox_sync(y, nsc)
        assert m[start] >= 0.9 * m.max() > m[start - 1]
        for scale in (1e-6, 1e6):
            assert np.allclose(comms.schmidl_cox_metric(scale * y, nsc), m,
                               atol=1e-9)
        assert comms.schmidl_cox_metric(y[:nsc], nsc).size == 0

    @staticmethod
    def _complex_noise(rng, n):
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)

    @pytest.mark.parametrize('burst_dB', [6.0, 40.0, 120.0])
    def test_a_louder_burst_elsewhere_does_not_hide_the_preamble(self, burst_dB):
        """A burst far from the frame leaves the frame's windows alone: a
        gate relative to the record's loudest window lost the frame from
        6 dB up, and sums accumulated over the whole record lost it at
        120 dB (rounding set by the burst). Measured on this fixture: start
        5000 - 7 and metric peak 0.977 at every level."""
        nsc, cp = 256, 32
        pre = comms.schmidl_cox_preamble(nsc, cp)
        power = float(np.mean(np.abs(pre) ** 2))
        rng = np.random.default_rng(5)
        x = np.sqrt(1e-2 * power) * self._complex_noise(rng, 8000)
        x[5000:5000 + pre.size] += pre
        x[500:1100] += (np.sqrt(power * 10 ** (burst_dB / 10))
                        * self._complex_noise(rng, 600))
        start, _ = comms.schmidl_cox_sync(x, nsc)
        assert start is not None and 5000 - cp <= start <= 5000
        assert comms.schmidl_cox_metric(x, nsc).max() <= 1.05

    def test_the_trailing_edge_into_a_quiet_floor_does_not_outscore_the_preamble(
            self):
        """``M(d)`` is at most the first half's energy over the second's, so
        where a 30 dB-SNR frame ends in noise an ungated metric reaches 6.9
        and the sync lands there (1666) rather than at the frame (300);
        the half-energy gate keeps the preamble's plateau the peak (1.006)."""
        nsc, cp = 256, 32
        pre = comms.schmidl_cox_preamble(nsc, cp)
        power = float(np.mean(np.abs(pre) ** 2))
        rng = np.random.default_rng(3)
        data = comms.ofdm_modulate(
            comms.Modulator('qpsk').modulate(rng.integers(0, 2, 2048)),
            nsc, cp)
        x = np.concatenate([np.zeros(300, complex), pre, data,
                            np.zeros(1000, complex)])
        x = x + np.sqrt(power / 1e3) * self._complex_noise(rng, x.size)
        start, _ = comms.schmidl_cox_sync(x, nsc)
        assert 300 - cp <= start <= 300
        assert comms.schmidl_cox_metric(x, nsc).max() <= 1.05

    def test_ofdm_receiver_diagnostics_carry_what_the_bits_came_from(self):
        rx, y, bits, nsc = self._ofdm_frame()
        plain = rx.receive(y)
        diag = rx.receive(y, return_diagnostics=True)
        assert isinstance(diag, comms.ReceiverDiagnostics)
        assert np.array_equal(diag.bits, plain)
        assert np.array_equal(diag.bits[:bits.size], bits)
        assert diag.start == comms.schmidl_cox_sync(y, nsc)[0]
        assert np.array_equal(diag.sync_metric,
                              comms.schmidl_cox_metric(y, nsc))
        assert diag.symbols.size == diag.mse.size > 0
        # QPSK at this SNR sits tight on its constellation.
        assert float(np.median(diag.mse)) < 0.05

    def test_ofdm_diagnostics_carry_the_channel_estimate(self):
        """The per-subcarrier response the payload was equalised by is on
        the diagnostics (no re-run of the receiver to reach it): through
        taps [1, 0, 0, 0.4] its magnitude is the channel's own
        |subcarrier_response| (the sync offset only rotates the phase),
        within the unaveraged pilot's noise; a single-carrier receiver
        has none."""
        rx, y, _, nsc = self._ofdm_frame()
        diag = rx.receive(y, return_diagnostics=True)
        H = comms.subcarrier_response(np.array([1.0, 0, 0, 0.4]), nsc)
        assert diag.channel_estimate.shape == (nsc,)
        assert np.iscomplexobj(diag.channel_estimate)
        np.testing.assert_allclose(np.abs(diag.channel_estimate), np.abs(H),
                                   atol=0.1)
        assert float(np.ptp(np.abs(diag.channel_estimate))) > 0.6
        tx = comms.Transmitter("qpsk", preamble=64)
        sc = comms.CommsReceiver("qpsk", preamble=64).receive(
            tx.transmit(np.zeros(64, int)), return_diagnostics=True)
        assert sc.channel_estimate is None

    @pytest.mark.parametrize("modulation, depth", [("qpsk", 16), ("16qam", None),
                                                   ("8psk", 8)])
    def test_ofdm_diagnostics_trim_to_the_payload_symbols(self, modulation,
                                                          depth):
        """The last data block is zero-padded to whole subcarriers and a zero
        guard block follows, so untrimmed diagnostics carry symbols at the
        origin; n_symbols=payload_symbol_count(n_bits) keeps exactly the
        symbols the transmitter mapped, none of them padding."""
        rng = np.random.default_rng(8)
        nsc, cp = 256, 32
        code = comms.ConvCode(interleave_depth=depth)
        bits = rng.integers(0, 2, 1000)
        tx = comms.OFDMTransmitter(modulation, nsc, cp, code=code)
        rx = comms.OFDMReceiver(modulation, nsc, cp,
                                code=comms.ConvCode(interleave_depth=depth))
        mapped = comms.Modulator(modulation).modulate(
            comms.ConvCode(interleave_depth=depth).encode(bits))
        n = rx.payload_symbol_count(bits.size)
        assert n == mapped.size
        y = np.concatenate([np.zeros(30, complex), tx.transmit(bits)])
        y = y + 1e-3 * (rng.standard_normal(y.size)
                        + 1j * rng.standard_normal(y.size))
        whole = rx.receive(y, return_diagnostics=True)
        trimmed = rx.receive(y, return_diagnostics=True, n_symbols=n)
        assert np.min(np.abs(whole.symbols)) < 0.1        # padding present
        assert trimmed.symbols.size == trimmed.mse.size == n
        assert np.min(np.abs(trimmed.symbols)) > 0.1      # none left
        assert np.allclose(trimmed.symbols, mapped, atol=0.05)
        assert np.array_equal(trimmed.bits, whole.bits)
        with pytest.raises(ConfigurationError, match="n_symbols"):
            rx.receive(y, return_diagnostics=True,
                       n_symbols=whole.symbols.size + 1)


class TestJanus:
    def _packet(self):
        adb = np.zeros(34, dtype=int)
        adb[:8] = [1, 0, 1, 0, 1, 1, 0, 0]
        return comms.JanusPacket(class_id=16, app_type=0, app_data=adb, mobility=1)

    def test_packet_bits_layout_and_crc(self):
        pkt = self._packet()
        bits = pkt.to_bits()
        assert bits.size == 64
        assert list(bits[:4]) == [0, 0, 1, 1]            # version 3
        out, ok = comms.JanusPacket.from_bits(bits)
        assert ok
        assert out.class_id == 16 and out.app_type == 0 and out.mobility == 1
        assert np.array_equal(out.app_data, pkt.app_data)

    def test_crc_detects_corruption(self):
        bits = self._packet().to_bits()
        bits[30] ^= 1
        _, ok = comms.JanusPacket.from_bits(bits)
        assert not ok

    def test_encode_matches_cmre_reference_vector(self):
        # Golden vector captured from the CMRE janus-c reference (janus-tx) for
        # this exact packet -> locks the encoder convention to the standard.
        pkt = comms.JanusPacket(class_id=16, app_type=0,
                                app_data=np.zeros(34, dtype=int), mobility=1, tx_rx=1)
        bits = pkt.to_bits()
        assert int("".join(map(str, bits[56:64])), 2) == 0xBF      # reference CRC
        ref_hex = 0x101e0200e8200580900581f0280600c00303
        ref = np.array([(ref_hex >> (143 - i)) & 1 for i in range(144)])
        assert np.array_equal(comms.janus_encode(bits), ref)

    def test_fec_is_144_symbols_and_corrects_errors(self):
        bits = self._packet().to_bits()
        sym = comms.janus_encode(bits)
        assert sym.size == 144
        assert np.array_equal(comms.janus_decode(sym), bits)
        noisy = sym.copy()
        noisy[np.random.default_rng(0).choice(144, 8, replace=False)] ^= 1
        assert np.array_equal(comms.janus_decode(noisy), bits)

    def test_waveform_duration_chip_and_band_pins(self):
        # STANAG 4748 initial band (Potter et al. 2014 sec. K): Fc = 11520 Hz,
        # Bw = 4160 Hz, FSw = Bw/26 = 160 Hz, Cd = 1/FSw = 6.25 ms. The
        # packet is 32 preamble + 144 data chips = 176 x 6.25 ms = 1.10 s.
        assert janus.FC_INITIAL == 11520.0
        assert janus.BW_INITIAL == 4160.0
        fs = 48000.0
        wav = comms.janus_modulate(self._packet().to_bits(), sample_rate=fs)
        assert wav.size == 52800
        assert wav.size / fs == pytest.approx(1.10)
        assert wav.size == 176 * int(0.00625 * fs)   # 300 samples per chip
        # Tone table freq_min + (2*hop + bit)*FSw over the 13 hop pairs spans
        # 9440..13440 Hz, inside the band edges 9440 and 13600 Hz.
        freq_min = janus.FC_INITIAL - janus.BW_INITIAL / 2
        tones = [janus._tone_freq(hop, bit, freq_min, 160.0)
                 for hop in range(13) for bit in (0, 1)]
        assert min(tones) == 9440.0 and max(tones) == 13440.0
        # 97 % of the waveform energy sits inside the band (measured; the
        # remainder is the Tukey chip-edge sidelobes).
        spec = np.abs(np.fft.rfft(wav)) ** 2
        freqs = np.fft.rfftfreq(wav.size, 1.0 / fs)
        band = (freqs >= freq_min) & (freqs <= freq_min + janus.BW_INITIAL)
        assert spec[band].sum() > 0.95 * spec.sum()

    def test_fh_bfsk_waveform_round_trip_clean(self):
        bits = self._packet().to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        assert np.isrealobj(wav)
        start, metric = comms.janus_detect(wav, fs)
        assert start is not None and metric.size > 0
        bits_out, ok = comms.janus_demodulate(wav, fs)
        assert ok and np.array_equal(bits_out, bits)

    @pytest.mark.parametrize('fs', [48000.0, 44100.0])
    def test_the_detection_carries_its_time_axis(self, fs):
        """``janus_detect`` returns a JanusDetection: it unpacks as
        ``(start, statistic)``, and ``times`` places each quarter-chip column
        in seconds, so the statistic peaks at the preamble's own time (0.1 s
        of lead here; the detector's 2-point max filter across columns puts
        the peak up to one column early) and ``detected`` says GO-CFAR
        crossed. 44.1 kHz holds no whole number of samples per chip, so the
        detector runs on a resampled record and the axis must be in seconds
        of the canonical rate, not of the recording's."""
        lead = int(0.1 * fs)
        wav = np.concatenate([np.zeros(lead), comms.janus_modulate(
            self._packet().to_bits(), sample_rate=fs)])
        detection = comms.janus_detect(wav, fs)
        assert isinstance(detection, comms.JanusDetection)
        start, statistic = detection
        assert start == detection.start and statistic is detection.statistic
        assert detection.detected is True
        column = (26.0 / janus.BW_INITIAL) / 4    # a quarter of the 6.25 ms chip
        np.testing.assert_allclose(np.diff(detection.times), column,
                                   rtol=1e-3)
        assert detection.times.size == statistic.size
        peak = detection.times[int(np.argmax(statistic))]
        assert -column * (1 + 1e-9) <= peak - lead / fs <= 0.0
        assert abs(start / fs - lead / fs) <= column

    def test_doppler_settings_the_run_does_not_read_get_a_notice(self):
        """``start=`` skips the detector and the Doppler stage, and
        ``doppler_max_speed=0`` the Doppler stage: a Doppler setting either
        leaves unread is named in a FallbackWarning and the decode is the
        unset one. Unset settings, or ones the run reads, pass silently."""
        from uacpy.core.exceptions import FallbackWarning
        fs = 48000.0
        bits = comms.JanusPacket().to_bits()
        wav = np.concatenate([np.zeros(960), comms.janus_modulate(
            bits, sample_rate=fs)])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            at = comms.janus_demodulate(wav, fs, start=960)
            comms.janus_demodulate(wav, fs, doppler_max_speed=0)
            comms.janus_demodulate(wav, fs, sound_speed=1480.0)
        cases = [({'start': 960, 'doppler_max_speed': 3.0},
                  r"start= skips the detector and the Doppler compensation, "
                  r"so doppler_max_speed=3\.0 is not used"),
                 ({'start': 960, 'doppler_max_speed': 3.0,
                   'sound_speed': 1480.0},
                  r"so doppler_max_speed=3\.0 and sound_speed=1480\.0 are "
                  r"not used"),
                 ({'doppler_max_speed': 0, 'sound_speed': 1480.0},
                  r"doppler_max_speed=0 disables the Doppler compensation, "
                  r"so sound_speed=1480\.0 is not used")]
        for kwargs, match in cases:
            with pytest.warns(FallbackWarning,
                              match=rf"^janus_demodulate: .*{match}"):
                got = comms.janus_demodulate(wav, fs, **kwargs)
            assert np.array_equal(got.bits, at.bits) and got.crc_ok

    @pytest.mark.parametrize('speed', [-1.0, np.inf, np.nan, '5'])
    def test_a_doppler_range_that_is_not_one_is_refused(self, speed):
        """Unset is the documented 5 m/s on the detector and the receiver
        alike; a negative, non-finite or non-numeric half-range is refused
        on both rather than skipping the Doppler stage or entering the
        detector-window formula."""
        import inspect
        assert all(inspect.signature(f).parameters['doppler_max_speed']
                   .default is None
                   for f in (comms.janus_detect, comms.janus_demodulate))
        wav = np.zeros(48000)
        for f in (comms.janus_detect, comms.janus_demodulate):
            with pytest.raises(ConfigurationError,
                               match=rf"^{f.__name__}: doppler_max_speed is "
                                     r"the half-range"):
                f(wav, 48000.0, doppler_max_speed=speed)

    def test_a_doppler_estimate_at_the_search_edge_gets_a_notice(self):
        """The Doppler search spans |a| <= doppler_max_speed/sound_speed and
        clips there: a 6 m/s packet under the 5 m/s default comes back at
        the edge, 5/1500, and a NumericsWarning says the true speed may lie
        beyond it; searched to 10 m/s it is found inside, silently."""
        from uacpy.core.exceptions import NumericsWarning
        fs = 48000.0
        bits = comms.JanusPacket().to_bits()
        wav = np.concatenate([np.zeros(4800), comms.janus_modulate(
            bits, sample_rate=fs), np.zeros(4800)])
        moving = np.real(comms.compensate_doppler(wav, -6.0 / 1500.0))
        moving = moving + 1e-3 * np.random.default_rng(0).standard_normal(
            moving.size)
        with pytest.warns(NumericsWarning,
                          match=r"^janus_demodulate: the Doppler estimate "
                                r"a = v/c = \+0\.003333 sits at the edge"):
            edge = comms.janus_demodulate(moving, fs)
        assert edge.doppler_scale == pytest.approx(5.0 / 1500.0, rel=1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            wide = comms.janus_demodulate(moving, fs, doppler_max_speed=10.0)
        assert abs(wide.doppler_scale - 6.0 / 1500.0) < 2e-4
        assert wide.crc_ok

    def test_demodulation_refuses_a_rate_that_aliases_the_band(self):
        # The upper band edge is fc + bw/2 = 13 600 Hz: 27 200 Hz is the
        # lowest rate that holds it, and demodulates what modulation made.
        bits = self._packet().to_bits()
        wav = comms.janus_modulate(bits, sample_rate=27200.0)
        out, ok = comms.janus_demodulate(wav, 27200.0)
        assert ok and np.array_equal(out, bits)
        with pytest.raises(ConfigurationError,
                           match=r"janus_demodulate: the band edge .* require "
                                 r"sample_rate >= 27200 Hz"):
            comms.janus_demodulate(wav, 27199.0)

    def test_detection_refuses_a_rate_that_aliases_the_band(self):
        """janus_detect ran on an aliased recording that janus_modulate and
        janus_demodulate both refuse; the three share one rule."""
        wav = comms.janus_modulate(self._packet().to_bits(), sample_rate=27200.0)
        assert comms.janus_detect(wav, 27200.0)[0] is not None
        with pytest.raises(ConfigurationError,
                           match=r"janus_detect: the band edge .* require "
                                 r"sample_rate >= 27200 Hz"):
            comms.janus_detect(wav, 27199.0)

    def test_fh_bfsk_through_noisy_delayed_channel(self):
        rng = np.random.default_rng(1)
        bits = self._packet().to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        rx = np.concatenate([np.zeros(523), wav])
        rx = rx + np.sqrt(np.mean(wav ** 2) / 10 ** (10 / 10)) * rng.standard_normal(rx.size)
        bits_out, ok = comms.janus_demodulate(rx, fs)
        pkt, _ = comms.JanusPacket.from_bits(bits_out)
        assert ok and pkt.class_id == 16

    def test_decode_at_non_integer_samples_per_chip(self):
        # 44.1 kHz -> 6.25 ms chip = 275.625 samples; sub-sample chip tracking
        # must still align and decode.
        bits = self._packet().to_bits()
        fs = 44100.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        out, ok = comms.janus_demodulate(wav, fs)
        assert ok and np.array_equal(out, bits)

    def test_decode_with_doppler_resampling(self):
        bits = self._packet().to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        c = 1500.0
        for v in (-4.0, 4.0):
            scale = 1.0 + v / c          # time-scale a moving-platform Doppler
            n = int(round(wav.size / scale))
            shifted = np.interp(np.linspace(0, wav.size - 1, n),
                                np.arange(wav.size), wav)
            out, ok = comms.janus_demodulate(shifted, fs)
            assert ok and np.array_equal(out, bits)

    @pytest.mark.parametrize("speed", [-1.5, 1.5])
    def test_the_doppler_estimate_is_the_package_v_over_c(self, speed,
                                                         monkeypatch):
        """JANUS estimates the same scale ``a = v/c`` that
        ``doppler_from_speed`` gives, with its sign: a closing record
        (compressed to N/(1+a) samples) reads positive, an opening one
        negative."""
        wav = comms.janus_modulate(self._packet().to_bits(), sample_rate=48000.0)
        a = comms.doppler_from_speed(speed)
        record = np.concatenate([np.zeros(2000), wav, np.zeros(2000)])
        n = int(round(record.size / (1.0 + a)))
        shifted = np.interp(np.linspace(0, record.size - 1, n),
                            np.arange(record.size), record)
        seen = []
        estimate = janus._estimate_doppler
        monkeypatch.setattr(janus, '_estimate_doppler',
                            lambda *args: seen.append(estimate(*args))
                            or seen[-1])
        out, ok = comms.janus_demodulate(shifted, 48000.0)
        assert ok
        # The estimate lands within 2.5 % of a here (measured -1.0252e-3 at
        # a = -1e-3); 10 % still tells a from 1 + a and from -a.
        assert seen[0] == pytest.approx(a, rel=0.1)

    @pytest.mark.parametrize("lead", [None, 2000])
    def test_a_frame_ending_at_the_record_end_decodes(self, lead):
        """``lead=None`` passes ``start=0`` (no detection); 2000 samples of
        silence ahead of the packet go through the detector and Doppler."""
        bits = self._packet().to_bits()
        wav = comms.janus_modulate(bits, sample_rate=48000.0)
        assert wav.size == 176 * 300          # the frame's last chip ends it
        if lead is None:
            out, ok = comms.janus_demodulate(wav, 48000.0, start=0)
        else:
            out, ok = comms.janus_demodulate(
                np.concatenate([np.zeros(lead), wav]), 48000.0)
        assert ok and np.array_equal(out, bits)

    @pytest.mark.parametrize("lead", [None, 2000])
    def test_a_frame_one_chip_short_of_the_record_is_not_decoded(self, lead):
        """The last data chip has no sample: scored as silence it would read
        as a 0, and a frame of such chips decodes to the all-zero packet,
        whose CRC-8 is valid. It comes back with no bits and crc_ok False,
        saying where the frame was found."""
        wav = comms.janus_modulate(self._packet().to_bits(), sample_rate=48000.0)[:-300]
        if lead is None:
            rx = comms.janus_demodulate(wav, 48000.0, start=0)
            assert rx.start == 0 and rx.detected is None
        else:
            rx = comms.janus_demodulate(
                np.concatenate([np.zeros(lead), wav]), 48000.0)
            assert rx.start == pytest.approx(lead, abs=40)
        bits, crc_ok = rx
        assert bits is None and crc_ok is False

    @pytest.mark.parametrize("cut,refused", [(149, False), (151, True)])
    def test_the_last_chip_needs_half_its_samples(self, cut, refused):
        """The tolerance is half a chip (150 of 300 samples), the span the
        detector refines the start over: 151 samples held decode, 149 are
        refused."""
        bits = self._packet().to_bits()
        wav = comms.janus_modulate(bits, sample_rate=48000.0)[:-cut]
        if refused:
            bits, ok = comms.janus_demodulate(wav, 48000.0, start=0)
            assert bits is None and ok is False
        else:
            out, ok = comms.janus_demodulate(wav, 48000.0, start=0)
            assert ok and np.array_equal(out, bits)

    def test_noise_alone_yields_no_crc_valid_packet(self):
        """16 seeded 1.5 s noise-only records. The detector's best candidate
        in noise often runs past the record end; decoded, such a frame would
        come back as the CRC-valid all-zero packet (measured: 36 of 141
        truncated candidates over 400 noise records). Every record returns a
        reception, none of them CRC-valid, and the cut-off frames hold no
        bits."""
        rng = np.random.default_rng(20)
        valid, cut = 0, 0
        for _ in range(16):
            x = rng.standard_normal(int(1.5 * 48000))
            bits, ok = comms.janus_demodulate(x, 48000.0)
            valid += int(ok)
            cut += int(bits is None)
        assert valid == 0 and cut > 0

    def test_janus_receive_on_noise_returns_no_packet_and_its_reception(
            self):
        rng = np.random.default_rng(20)
        outcomes = [comms.janus_receive(rng.standard_normal(int(1.5 * 48000)),
                                        48000.0) for _ in range(6)]
        assert all(not rx.crc_ok for _, rx in outcomes)
        assert any(pkt is None and rx.bits is None for pkt, rx in outcomes)

    def test_a_clean_packet_is_reported_detected(self):
        bits = self._packet().to_bits()
        x = np.concatenate([np.zeros(2000),
                            comms.janus_modulate(bits, sample_rate=48000.0),
                            np.zeros(2000)])
        rec = comms.janus_demodulate(x, 48000.0)
        assert isinstance(rec, comms.JanusReception)
        assert rec.detected is True and rec.crc_ok
        assert np.array_equal(rec.bits, bits)
        assert abs(rec.start - 2000) <= 150
        assert abs(rec.doppler_scale) < 1e-4
        assert rec.statistic.ndim == 1 and rec.statistic.size > 0

    def test_a_threshold_packet_decodes_without_a_crossing(self):
        """At -6 dB in-band SNR the GO-CFAR threshold is not crossed, yet the
        argmax candidate decodes correctly (measured: every correct decode at
        -6 dB, v in {0, +/-4} m/s, 16 seeds). The fallback stays, and the
        reception says it was used."""
        bits, x = self._threshold_record(seed=0, speed=0.0, snr_dB=-6.0)
        rec = comms.janus_demodulate(x, 48000.0)
        assert rec.detected is False
        assert rec.crc_ok and np.array_equal(rec.bits, bits)

    @staticmethod
    def _threshold_record(seed, speed, snr_dB):
        """``(bits, record)``: a random packet Doppler-shifted exactly (the
        transmit waveform sampled at ``fs / (1 + v/c)``, c = 1500 m/s), a
        random 0.05-0.3 s lead, 0.1 s tail, and white noise at ``snr_dB``
        over the 4160 Hz JANUS band."""
        fs = 48000.0
        rng = np.random.default_rng(1000 * seed + 7)
        bits = comms.JanusPacket(app_data=rng.integers(0, 2, 34)).to_bits()
        tx = comms.janus_modulate(bits, sample_rate=fs / (1.0 + speed / 1500.0))
        sigma = np.sqrt(np.mean(tx ** 2) / 10 ** (snr_dB / 10)
                        * (fs / 2) / janus.BW_INITIAL)
        lead = int(rng.uniform(0.05, 0.3) * fs)
        x = np.concatenate([np.zeros(lead), tx, np.zeros(int(0.1 * fs))])
        return bits, x + sigma * rng.standard_normal(x.size)

    @staticmethod
    def _estimate(x):
        """The Doppler scale the receiver compensates, in m/s (c = 1500)."""
        return 1500.0 * comms.janus_demodulate(
            x, 48000.0).doppler_scale

    @pytest.mark.parametrize("speed", [-4.0, 4.0])
    def test_the_doppler_estimate_is_unbiased_near_threshold(self, speed):
        """-6 dB in-band, seeds 0-3: the mean estimate is within 1 m/s of the
        speed (measured -4.56 and +3.78). A per-chip median shrinks toward
        zero there (measured -1.43 and +2.10 on the same records)."""
        estimates = [self._estimate(self._threshold_record(s, speed, -6.0)[1])
                     for s in range(4)]
        assert abs(np.mean(estimates) - speed) < 1.0

    def test_the_doppler_estimate_is_accurate_at_high_snr(self):
        """+20 dB in-band: every estimate within 0.3 m/s (measured at most
        0.15 m/s on these six records)."""
        errors = [self._estimate(self._threshold_record(s, v, 20.0)[1]) - v
                  for v in (-4.0, 0.0, 4.0) for s in (0, 1)]
        assert np.max(np.abs(errors)) < 0.3

    def test_a_fast_threshold_packet_decodes(self):
        """-6 dB in-band at +5 m/s, seed 12: decoded, with the scale within
        1 m/s. The per-chip median estimated +0.5 m/s on this record and the
        packet failed its CRC."""
        bits, x = self._threshold_record(seed=12, speed=5.0, snr_dB=-6.0)
        rec = comms.janus_demodulate(x, 48000.0)
        assert rec.crc_ok and np.array_equal(rec.bits, bits)
        assert abs(1500.0 * rec.doppler_scale - 5.0) < 1.0

    def test_noise_alone_is_reported_undetected(self):
        rng = np.random.default_rng(21)
        seen = 0
        for _ in range(4):
            x = rng.standard_normal(int(4.0 * 48000))
            try:
                rec = comms.janus_demodulate(x, 48000.0)
            except ConfigurationError:
                continue
            seen += 1
            assert rec.detected is False
        assert seen >= 2

    def test_a_given_start_runs_no_detection(self):
        bits = self._packet().to_bits()
        rec = comms.janus_demodulate(comms.janus_modulate(bits, sample_rate=48000.0),
                                     48000.0, start=0)
        assert rec.crc_ok and np.array_equal(rec.bits, bits)
        assert rec.detected is None and rec.statistic is None
        assert rec.start == 0 and rec.doppler_scale == 0.0

    def test_the_reception_unpacks_as_bits_and_crc(self):
        bits = self._packet().to_bits()
        rec = comms.janus_demodulate(comms.janus_modulate(bits, sample_rate=48000.0),
                                     48000.0)
        assert len(rec) == 2
        out, ok = rec
        assert out is rec.bits and ok is rec.crc_ok is True
        assert rec.units == {'bits': '', 'crc_ok': ''}

    def test_the_reception_keeps_its_attributes_through_pickle_and_replace(
            self):
        import copy
        import pickle
        bits = self._packet().to_bits()
        x = np.concatenate([np.zeros(2000),
                            comms.janus_modulate(bits, sample_rate=48000.0)])
        rec = comms.janus_demodulate(x, 48000.0)
        for back in (pickle.loads(pickle.dumps(rec)), copy.deepcopy(rec),
                     rec._replace(crc_ok=False)):
            assert back.detected is rec.detected is True
            assert back.start == rec.start
            assert back.doppler_scale == rec.doppler_scale
            assert np.array_equal(back.statistic, rec.statistic)
        assert rec._replace(crc_ok=False).crc_ok is False

    def test_detect_locates_buried_packet(self):
        # GO-CFAR detector must find a packet buried in silence + noise and
        # report its sample offset in the original recording.
        bits = self._packet().to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        lead = 4321
        rng = np.random.default_rng(2)
        rx = np.concatenate([np.zeros(lead), wav, np.zeros(2000)])
        rx = rx + 0.05 * np.max(np.abs(wav)) * rng.standard_normal(rx.size)
        start, stat = comms.janus_detect(rx, fs)
        assert start is not None and stat.size > 0
        # janus_detect reports a column of the quarter-chip alignment grid
        # mapped back to samples, so its resolution is a fraction of the
        # 6.25 ms chip; 10 ms is under two chips and pins the packet to the
        # right hop, which is what the demodulator needs.
        assert abs(start - lead) <= int(0.01 * fs)

    @pytest.mark.parametrize("m, expected", [(104, 0.1538 * 104),      # initial band
                                             (300, 0.1538 * 300),
                                             (1200, 0.1538 * 1200 * (176 / 300))])
    def test_cfar_window_correction_scales_with_training_window(self, m, expected):
        # CMRE janus-c: external:rx.c:413 passes
        # 0.1538 * freq_min(176 / (step_length // 4), 1) and external:go_cfar.c:327
        # multiplies it by the training-window length hn - hg == m.
        # The clamp only bites above m = 704, hence the third case.
        assert janus._cfar_window_correction(m) == pytest.approx(expected)
        assert janus._cfar_window_correction(104) == pytest.approx(16.0, abs=0.01)

    def test_cfar_threshold_discounts_contaminated_right_window(self):
        # The correction exists so the preamble's own energy, which fills the right
        # training window for the 128 quarter-chip columns that follow the leading
        # edge, does not inflate the threshold above the edge itself. Levels are
        # chosen to sit between the two multipliers: with w = 0.1538 * m the leading
        # edge crosses, with the bare 0.1538 it does not and the detector falls
        # through to the global argmax of a stronger later arrival.
        cd = 1.0 / (janus.BW_INITIAL / (2 * janus._N_SLOTS))
        m = int(np.floor(janus._CHIP_OVERSAMPLING
                         * max(janus._CFAR_MOV_AVG_TIME, 2 * janus._N_SLOTS * cd) / cd))
        assert m == 104
        edge = 300
        stat = np.full(1200, 3.0)
        stat[edge] = 10.0                                    # leading edge
        stat[edge + 1:edge + 129] = 4.8                      # preamble in the right window
        stat[edge + 500] = 12.0        # beyond the 464-column channel spread
        assert janus._go_cfar(stat, cd) == (edge, True)

    def test_doppler_search_can_be_disabled(self):
        bits = self._packet().to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        out, ok = comms.janus_demodulate(wav, fs, doppler_max_speed=0)
        assert ok and np.array_equal(out, bits)

    def test_receive_returns_packet_at_non_default_rate(self):
        # End-to-end convenience path at a non-48 kHz rate (resample-first).
        pkt = self._packet()
        fs = 96000.0
        wav = comms.janus_transmit(pkt, sample_rate=fs)
        out, reception = comms.janus_receive(wav, fs)
        assert reception.crc_ok and out.class_id == 16 and out.mobility == 1
        assert reception.detected


class TestJanusInteroperatesWithTheCmreReference:
    """Waveforms from the CMRE janus-c 3.0.5 reference and back
    (``data/janus_cmre/README.md`` names how each was made).

    uacpy decodes janus-tx's own output, clean, Doppler-compressed and noisy,
    to the bits janus-tx printed. For the other direction janus-rx decoded
    uacpy's ``janus_modulate`` output for packets A and B once. Pinning that
    output bit for bit keeps that decode true."""

    DATA = Path(__file__).parent / 'data' / 'janus_cmre'

    @classmethod
    def _record(cls):
        return json.loads((cls.DATA / 'janus_cmre.json').read_text())

    @staticmethod
    def _bits(text):
        return np.array([int(c) for c in text])

    @pytest.mark.parametrize('fixture', [
        'cmre_a_clean.wav', 'cmre_b_clean.wav', 'cmre_c_doppler.wav',
        'cmre_a_noisy.wav'])
    def test_uacpy_decodes_the_reference_waveform(self, fixture):
        from uacpy.io import read_wav
        entry = self._record()['fixtures'][fixture]
        x, _ = read_wav(self.DATA / fixture)
        rec = comms.janus_demodulate(x, float(entry['read_rate_hz']))
        assert rec.crc_ok and rec.detected
        np.testing.assert_array_equal(rec.bits, self._bits(entry['bits']))
        if fixture == 'cmre_c_doppler.wav':
            assert rec.doppler_scale == pytest.approx(48000 / 47904 - 1,
                                                      abs=2e-5)

    @pytest.mark.parametrize('packet', ['A', 'B'])
    def test_the_waveform_the_reference_decoded_is_unchanged(self, packet):
        """int16 at 0.95 full scale, as janus-rx read it, from Tukey chips
        (the waveform janus-rx decoded). The nearest sample sits 5e-5 LSB
        from a rounding tie, far past float round-off."""
        import hashlib
        entry = self._record()['uacpy_to_cmre'][packet]
        assert entry['janus_rx_crc_valid']
        assert entry['janus_rx_bits'] == entry['bits']
        wav = comms.janus_modulate(self._bits(entry['bits']), sample_rate=48000.0,
                                   window='tukey')
        pcm = np.round(wav * 0.95 * 32767.0).astype('<i2')
        assert hashlib.sha256(pcm.tobytes()).hexdigest() == \
            entry['pcm16_sha256']


class TestSpread:
    def test_despread_recovers_and_gain(self):
        rng = np.random.default_rng(10)
        code = comms.m_sequence(5, [5, 2])
        assert code.size == 31
        syms = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 200))
        rec = comms.despread(comms.spread(syms, code), code)
        assert np.linalg.norm(rec - syms) < 1e-9
        assert comms.spreading_gain_dB(code) == pytest.approx(10 * np.log10(31))


class TestAgainstPublishedExpressions:
    """Closed forms checked against Proakis & Salehi *Digital Communications*
    5th ed, and the convolutional generators against the code's own trellis.

    Read what the error-probability tests do and do not establish. The expected
    side re-states each expression with ``M`` and ``k`` as literals instead of
    calling :func:`comms.ber_theory`, which pins the scheme-name → ``(M, k)``
    tables and freezes the expressions against later edits. It is not an
    independent reading of the printed equations: the expressions themselves
    are the same ones the implementation carries, so a misreading shared by
    both survives. The equation numbers below are what to re-read for that.

    :meth:`test_constellations_are_gray_mapped` is the one genuinely
    independent check here — it derives the Gray property from the
    constellation rather than assuming it.
    """

    def test_ber_theory_matches_proakis_closed_forms(self):
        """eq. (4.3-29)/(4.3-27): square M-QAM symbol error
        ``4(1-1/sqrt(M))Q(sqrt(3k/(M-1) Eb/N0))``; eq. (4.3-17), M-PSK
        ``2Q(sqrt(2k Eb/N0) sin(pi/M))``; and eq. (4.3-20), Gray mapping makes
        ``P_b = P_M / k``. BPSK/QPSK are exact."""
        from scipy.special import erfc

        def q(x):
            return 0.5 * erfc(np.asarray(x, float) / np.sqrt(2.0))

        ebn0_dB = np.array([4.0, 8.0, 12.0, 16.0])
        e = 10 ** (ebn0_dB / 10)
        assert np.allclose(comms.ber_theory('bpsk', ebn0_dB), q(np.sqrt(2 * e)))
        assert np.allclose(comms.ber_theory('qpsk', ebn0_dB), q(np.sqrt(2 * e)))
        for scheme, M in (('8psk', 8), ('16psk', 16)):
            k = np.log2(M)
            assert np.allclose(comms.ber_theory(scheme, ebn0_dB),
                               (2 / k) * q(np.sqrt(2 * k * e) * np.sin(np.pi / M)))
        for scheme, M in (('16qam', 16), ('64qam', 64), ('256qam', 256)):
            k = np.log2(M)
            assert np.allclose(
                comms.ber_theory(scheme, ebn0_dB),
                (4 / k) * (1 - 1 / np.sqrt(M)) * q(np.sqrt(3 * k / (M - 1) * e)))

    @pytest.mark.parametrize("scheme", ["qpsk", "8psk", "16psk", "16qam", "64qam"])
    def test_constellations_are_gray_mapped(self, scheme):
        """``P_b = P_M/k`` only holds because nearest neighbours differ in one
        bit — the assumption eq. (4.3-20) is built on."""
        mod = comms.Modulator(scheme)
        c = mod.constellation
        k = mod.bits_per_symbol
        bits = ((np.arange(c.size)[:, None] >> np.arange(k)[::-1]) & 1)
        for i in range(c.size):
            d = np.abs(c - c[i])
            d[i] = np.inf
            for j in np.where(np.isclose(d, d.min()))[0]:
                assert np.sum(bits[i] != bits[j]) == 1

    def test_convolutional_generators_give_the_published_free_distance(self):
        """(171, 133) octal at K=7 is the standard rate-1/2 code, free distance
        10. Computing it from uacpy's own trellis checks the generators and the
        state/output mapping together."""
        import heapq
        from uacpy.comms.coding import DEFAULT_CONSTRAINT_LENGTH, DEFAULT_POLYS

        K = DEFAULT_CONSTRAINT_LENGTH

        def out_bit(state, inbit, poly):
            return bin(((inbit << (K - 1)) | state) & poly).count('1') & 1

        best, pq, dfree = {}, [(0, 0, 0)], None
        while pq:
            w, s, moved = heapq.heappop(pq)
            if moved and s == 0:
                dfree = w
                break
            if best.get((s, moved), 1 << 30) < w:
                continue
            for b in (0, 1):
                if not moved and b == 0:
                    continue                      # must leave the all-zero path
                ns = (s >> 1) | (b << (K - 2))
                nw = w + sum(out_bit(s, b, p) for p in DEFAULT_POLYS)
                if best.get((ns, 1), 1 << 30) > nw:
                    best[(ns, 1)] = nw
                    heapq.heappush(pq, (nw, ns, 1))
        assert dfree == 10

    def test_dsss_spreading_gain_is_ten_log_n(self):
        from uacpy.comms import m_sequence, spreading_gain_dB
        for n, taps in ((3, [3, 2]), (5, [5, 3]), (7, [7, 6])):
            code = m_sequence(n, taps)
            assert code.size == 2 ** n - 1
            assert spreading_gain_dB(code) == pytest.approx(
                10 * np.log10(code.size))


class TestMSequencePrimitivity:
    """A non-primitive tap set returns to the seed early, so the register
    cycles a subset of its states. The output still has the right length,
    dtype and +/-1 alphabet, and ``spreading_gain_dB`` reports the full
    ``10log10(N)`` — nothing looks wrong until a link budget is far out.
    Measured off-peak autocorrelation: 1 for a real m-sequence, 11 for
    ``[5,1]``, 31 for ``[5]``."""

    @staticmethod
    def _offpeak(s):
        return int(max(abs(np.dot(s, np.roll(s, k))) for k in range(1, s.size)))

    @pytest.mark.parametrize('n,taps', [(5, [5, 2]), (5, [5, 3]),
                                        (6, [6, 1]), (7, [7, 6])])
    def test_primitive_taps_give_a_real_m_sequence(self, n, taps):
        s = comms.m_sequence(n, taps)
        assert s.size == 2 ** n - 1
        assert set(np.unique(s)) <= {-1, 1}
        assert self._offpeak(s) == 1        # the defining property

    @pytest.mark.parametrize('taps', [[5, 1], [5], [5, 4]])
    def test_non_primitive_taps_raise(self, taps):
        with pytest.raises(ConfigurationError, match='not primitive'):
            comms.m_sequence(5, taps)

    @pytest.mark.parametrize('taps', [[0, 2], [9], [2, 2]])
    def test_malformed_tap_sets_raise(self, taps):
        # tap 0 silently aliased to reg[-1] before; tap 9 raised an untyped
        # IndexError; a repeated tap cancels itself leaving no feedback.
        with pytest.raises(
                ConfigurationError,
                match='repeated tap position|taps must be 1-based positions'):
            comms.m_sequence(5, taps)


class TestFramingReportsInsteadOfRaising:
    """A corrupted length header is a *failed frame*, not a caller error — a
    receiver cannot tell "corrupt" from "malformed" and should not have to.
    A raise there would read ``ConfigurationError: frame truncated (need
    4294902280 bytes, have 520)``. The CRC covers the header too: with the header
    outside it, a corrupted length steers the slice the CRC is read from, so
    the check could never see the error that caused it."""

    MSG = b"uacpy framing round trip"

    def test_clean_round_trip(self):
        assert comms.unpack_frame(comms.pack_frame(self.MSG)) == (self.MSG, True)

    def test_corrupt_length_header_is_reported_not_raised(self):
        bits = comms.pack_frame(self.MSG).copy()
        bits[3] ^= 1
        assert comms.unpack_frame(bits) == (b"", False)

    def test_corrupt_payload_fails_the_crc(self):
        bits = comms.pack_frame(self.MSG).copy()
        bits[100] ^= 1
        _, ok = comms.unpack_frame(bits)
        assert ok is False

    def test_short_stream_is_reported_not_raised(self):
        assert comms.unpack_frame(np.zeros(8, dtype=np.uint8)) == (b"", False)


class TestEbN0ToSnr:
    """``ebn0_to_snr_dB`` is the awgn ``snr_dB`` for an information-bit
    Eb/N0: ``SNR = Eb/N0 * k * R * Rs / B`` with ``B = fs`` (complex) or
    ``fs/2`` (real)."""

    def test_one_complex_sample_per_symbol_is_es_over_n0(self):
        # 16-QAM, rate 1/2: Es/N0 = Eb/N0 + 10log10(4 * 0.5).
        assert comms.ebn0_to_snr_dB(
            7.0, bits_per_symbol=4, symbol_rate=1.0, sample_rate=1.0,
            code_rate=0.5) == pytest.approx(7.0 + 10 * np.log10(2.0))

    def test_real_passband_noise_spreads_over_half_the_sample_rate(self):
        # The BFSK noise the published-curve test sets by hand,
        # sigma**2 = P * T / (Eb/N0) * fs / 2, is this SNR.
        fs, T, ebn0_dB = 8000.0, 0.01, 6.0
        snr = comms.ebn0_to_snr_dB(ebn0_dB, bits_per_symbol=1,
                                   symbol_rate=1.0 / T, sample_rate=fs,
                                   real=True)
        by_hand = 10 * np.log10(1.0 / (T / 10 ** (ebn0_dB / 10) * fs / 2))
        assert snr == pytest.approx(by_hand)

    def test_the_two_conversions_are_inverses(self):
        kw = dict(bits_per_symbol=2, symbol_rate=1000.0, sample_rate=8000.0,
                  code_rate=0.5, real=True)
        ebn0 = np.array([0.0, 3.0, 10.0])
        np.testing.assert_allclose(
            comms.snr_to_ebn0_dB(comms.ebn0_to_snr_dB(ebn0, **kw), **kw),
            ebn0)

    def test_simulate_link_sets_its_noise_through_the_conversion(self):
        """16-QAM at one sample per symbol: the measured BER follows the
        Eb/N0 curve, which a 6 dB (factor k) error would move off."""
        rng = np.random.default_rng(12)
        meas = comms.simulate_link('16qam', 10.0, 200000, rng=rng).ber
        assert meas == pytest.approx(float(comms.ber_theory('16qam', 10.0)),
                                     rel=0.2)

    @pytest.mark.parametrize("rate, ok", [(0.0, False), (1e-3, True),
                                          (1.0, True), (1.001, False)])
    def test_code_rate_lies_in_zero_to_one(self, rate, ok):
        kw = dict(bits_per_symbol=1, symbol_rate=1.0, sample_rate=1.0,
                  code_rate=rate)
        if ok:
            comms.ebn0_to_snr_dB(0.0, **kw)
        else:
            with pytest.raises(ConfigurationError, match="code_rate"):
                comms.ebn0_to_snr_dB(0.0, **kw)


def test_ber_sweep_hands_n_train_to_every_point():
    """A 16-QAM DFE over a 3-tap channel: a sweep point equals the
    single-link run with the same ``n_train`` and the same generator state,
    and differs from the one with the default training length."""
    ch = [1.0, 0.5, 0.25]
    dfe = comms.DFE(n_ff=8, n_fb=4, step=0.01)
    swept = comms.ber_sweep('16qam', [14.0], 4000, channel=ch, equalizer=dfe,
                            n_train=40, rng=np.random.default_rng(3)).ber[0]
    single = comms.simulate_link('16qam', 14.0, 4000, channel=ch,
                                 equalizer=dfe, n_train=40,
                                 rng=np.random.default_rng(3)).ber
    default = comms.simulate_link('16qam', 14.0, 4000, channel=ch,
                                  equalizer=dfe,
                                  rng=np.random.default_rng(3)).ber
    assert swept == single
    assert swept != default


class TestBerSweepReturnsACurve:
    """The Eb/N0 axis and the sweep's settings travel with the BERs."""

    def test_the_curve_unpacks_as_its_axis_and_rates(self):
        curve = comms.ber_sweep('qpsk', [2, 6], 2000,
                                rng=np.random.default_rng(1))
        ebn0, ber = curve
        assert ebn0.dtype == float and np.array_equal(ebn0, [2.0, 6.0])
        assert ber is curve.ber and ber.shape == (2,)
        assert curve.units == {'ebn0_dB': 'dB', 'ber': ''}

    def test_a_scalar_point_is_a_curve_of_one(self):
        curve = comms.ber_sweep('bpsk', 4.0, 1000,
                                rng=np.random.default_rng(1))
        assert curve.ebn0_dB.shape == curve.ber.shape == (1,)

    def test_the_settings_ride_as_attributes(self):
        import pickle
        code = comms.ConvCode(interleave_depth=16)
        curve = comms.ber_sweep('qpsk', [1.0], 2000, code=code, n_train=10,
                                rng=np.random.default_rng(1))
        back = pickle.loads(pickle.dumps(curve))
        assert curve.code is code
        for c in (curve, back):
            assert (c.scheme, c.n_bits, c.n_train) == ('qpsk', 2000, 10)
            assert isinstance(c.code, comms.ConvCode)
            assert c.code.interleave_depth == 16
            assert c.channel is None and c.equalizer is None

    @pytest.mark.parametrize('kw', [
        {}, {'code': 'conv'}, {'channel': [1.0, 0.3]}])
    def test_the_plot_draws_the_measurement_and_computes_no_theory(self, kw):
        """The closed-form curve is ``ber_theory_curve``'s, overlaid by the
        caller; a measured curve's plot draws the measurement alone."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if kw.get('code') == 'conv':
            kw = {'code': comms.ConvCode(interleave_depth=16)}
        curve = comms.ber_sweep('qpsk', [0.0, 2.0], 2000,
                                rng=np.random.default_rng(1), **kw)
        fig, ax = curve.plot()
        labels = [line.get_label() for line in ax.get_lines()]
        assert not any('theory' in label for label in labels), labels
        comms.ber_theory_curve('qpsk', [0.0, 2.0]).plot(ax=ax)
        assert [line.get_label() for line in ax.get_lines()][-1] == \
            'qpsk theory'
        plt.close(fig)

    def test_the_plot_marks_an_error_free_point_at_one_over_n_bits(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        curve = comms.ber_sweep('bpsk', [0.0, 14.0], 500,
                                rng=np.random.default_rng(1))
        assert curve.ber[1] == 0.0 and curve.ber[0] > 0.0
        fig, ax = curve.plot()
        floor = [line for line in ax.get_lines()
                 if 'no errors' in line.get_label()]
        assert len(floor) == 1
        assert np.array_equal(floor[0].get_ydata(), [1.0 / 500])
        plt.close(fig)


@pytest.mark.parametrize('oversample', [0, 2.7, '4'])
def test_the_ofdm_passband_refuses_an_oversample_that_is_not_a_count(
        oversample):
    """``oversample`` is a whole interpolation factor, at least 1: 0 would
    divide by zero in the band check, and ``int()`` would run 2.7 as 2."""
    tx = comms.OFDMTransmitter('qpsk', 64, 16)
    rx = comms.OFDMReceiver('qpsk', 64, 16)
    for call, who in (
            (lambda: tx.to_passband(np.ones(80, complex), sample_rate=48000.0,
                                    fc=12000.0, oversample=oversample),
             'OFDMTransmitter.to_passband'),
            (lambda: rx.from_passband(np.zeros(4096), 48000.0, 12000.0,
                                      oversample=oversample),
             'OFDMReceiver.from_passband')):
        with pytest.raises(ConfigurationError,
                           match=rf"^{who}: oversample must be a whole number"):
            call()


def test_the_ofdm_passband_band_refusal_names_the_method():
    """Both refusals of ``to_passband`` name it the same way."""
    tx = comms.OFDMTransmitter('qpsk', 64, 16)
    with pytest.raises(ConfigurationError,
                       match=r"^OFDMTransmitter\.to_passband: OFDM band"):
        tx.to_passband(np.ones(80, complex), sample_rate=48000.0, fc=1000.0,
                       oversample=4)


@pytest.mark.parametrize('make', [
    lambda: comms.fsk_modulate([0, 1], [1000.0, 2000.0], 0.01, 48000.0),
    lambda: comms.Transmitter('qpsk').transmit_passband(
        np.zeros(8, int), 48000.0, 12000.0),
    lambda: comms.Transmitter('qpsk').to_passband(
        np.ones(4, complex), 48000.0, 12000.0),
    lambda: comms.OFDMTransmitter('qpsk', 64, 16).transmit_passband(
        np.zeros(8, int), 48000.0, 12000.0),
    lambda: comms.OFDMTransmitter('qpsk', 64, 16).to_passband(
        np.ones(80, complex), 48000.0, 12000.0),
])
def test_a_function_that_creates_samples_takes_its_rate_by_keyword(make):
    """DOCUMENTATION §15: a function that creates samples takes
    ``sample_rate=`` keyword-only, as lfm_chirp, bpsk_modulate and
    janus_modulate do; a rate passed by position is a TypeError."""
    with pytest.raises(TypeError, match='positional argument'):
        make()


class TestOfdmBerSweep:
    """``ofdm_ber_sweep`` is ``ber_sweep`` for the OFDM pair: frames of
    ``frame_bits`` through OFDMTransmitter → channel → AWGN →
    OFDMReceiver at each Eb/N0, the noise from the same Eb/N0 rule referred
    to the payload's received power, the result a BerCurve."""

    @staticmethod
    def _pair(modulation='qpsk', nsc=256, cp=32, code=None):
        return (comms.OFDMTransmitter(modulation, nsc, cp, code=code),
                comms.OFDMReceiver(modulation, nsc, cp, code=code))

    def test_the_noise_realises_the_eb_n0_on_the_payload(self, monkeypatch):
        """In the payload blocks the noise variance is the payload's power
        over ``Eb/N0 · k · R · nsc/(nsc+cp)`` — the cyclic prefix is energy
        spent — although awgn scales off the whole record, whose silence,
        preamble, pilot and guard carry other powers. Checked on the very
        samples awgn received and returned."""
        from uacpy.comms import link
        seen = []
        awgn = link.awgn

        def spy(signal, snr_dB, rng=None):
            out = awgn(signal, snr_dB, rng=rng)
            seen.append((np.asarray(signal), out))
            return out

        monkeypatch.setattr(link, 'awgn', spy)
        tx, rx = self._pair('16qam', code=comms.ConvCode())
        comms.ofdm_ber_sweep(tx, rx, ebn0_dB=[6.0], n_bits=40000,
                             frame_bits=40000, rng=np.random.default_rng(2))
        clean, noisy = seen[0]
        block = 288
        n_data = clean.size // block - 4
        span = slice(3 * block, (3 + n_data - 1) * block)
        p_payload = np.mean(np.abs(clean[span]) ** 2)
        snr = 10 ** 0.6 * 4 * 0.5 * 256 / 288
        n0 = np.mean(np.abs(noisy[span] - clean[span]) ** 2)
        assert n0 == pytest.approx(p_payload / snr, rel=0.03)

    def test_the_curve_falls_with_eb_n0_and_carries_its_settings(self):
        tx, rx = self._pair()
        h = np.array([1.0, 0.0, 0.5j, 0.0, 0.2])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # sync misses at 0 dB
            curve = comms.ofdm_ber_sweep(tx, rx, ebn0_dB=[0.0, 8.0, 14.0],
                                         n_bits=8192, channel=h,
                                         rng=np.random.default_rng(3))
        assert isinstance(curve, comms.BerCurve)
        assert np.array_equal(curve.ebn0_dB, [0.0, 8.0, 14.0])
        # Measured over seeds 3-4: 0.31-0.38, 0.042-0.045, 0.0066-0.0082
        # (the channel's weakest subcarrier is at |H| = 0.3).
        assert curve.ber[0] > curve.ber[1] > curve.ber[2]
        assert curve.ber[0] > 0.2 and curve.ber[1] < 0.1
        assert curve.ber[2] < 0.02
        assert curve.scheme == 'OFDM qpsk' and curve.n_bits == 8192
        assert curve.channel is h and curve.code is None

    def test_the_bits_go_in_frames_of_frame_bits(self, monkeypatch):
        tx, rx = self._pair()
        sent = []
        transmit = tx.transmit
        monkeypatch.setattr(tx, 'transmit',
                            lambda bits: sent.append(len(bits))
                            or transmit(bits))
        comms.ofdm_ber_sweep(tx, rx, ebn0_dB=[20.0], n_bits=5000,
                             rng=np.random.default_rng(4))
        assert sent == [2048, 2048, 904]

    def test_a_pair_that_cannot_talk_is_refused(self):
        tx, _ = self._pair()
        _, rx = self._pair(nsc=128, code=comms.ConvCode())
        with pytest.raises(ConfigurationError,
                           match=r"^ofdm_ber_sweep: the transmitter and the "
                                 r"receiver differ in n_subcarriers, code"):
            comms.ofdm_ber_sweep(tx, rx, ebn0_dB=[10.0])

    def test_a_frame_the_receiver_refuses_names_the_point(self,
                                                          monkeypatch):
        tx, rx = self._pair()

        def refuse(baseband):
            raise ConfigurationError("OFDMReceiver: frame too short.")

        monkeypatch.setattr(rx, 'receive', refuse)
        with pytest.raises(ConfigurationError,
                           match=r"^ofdm_ber_sweep: at Eb/N0 = 4 dB the "
                                 r"receiver could not decode a frame "
                                 r"\(OFDMReceiver: frame too short\.\)"):
            comms.ofdm_ber_sweep(tx, rx, ebn0_dB=[4.0], n_bits=100,
                                 rng=np.random.default_rng(5))


class TestSchmidlCoxThreshold:
    """The plateau a preamble reaches falls with the SNR, so the peak that
    counts as a preamble is the caller's ``threshold``; both sides of it are
    pinned against the record's own measured peak."""

    @staticmethod
    def _noisy_frame(snr_dB=3.0):
        rng = np.random.default_rng(31)
        pre = comms.schmidl_cox_preamble(256, 32)
        data = comms.ofdm_modulate(
            comms.Modulator('qpsk').modulate(rng.integers(0, 2, 2048)),
            256, 32)
        x = np.concatenate([np.zeros(300, complex), pre, data])
        return comms.awgn(x, snr_dB, rng=rng)

    def test_sync_accepts_a_peak_at_the_threshold_and_refuses_one_below(self):
        x = self._noisy_frame()
        peak = float(comms.schmidl_cox_metric(x, 256).max())
        start, _ = comms.schmidl_cox_sync(x, 256, threshold=peak)
        assert start is not None and abs(start - 300) <= 32
        assert comms.schmidl_cox_sync(
            x, 256, threshold=peak + 1e-9) == (None, 0.0)

    def test_ofdm_receiver_hands_its_threshold_to_the_sync(self):
        x = self._noisy_frame()
        peak = float(comms.schmidl_cox_metric(x, 256).max())
        rx = comms.OFDMReceiver('qpsk', 256, 32)
        with recorded_warnings() as rec:
            rx.receive(x, threshold=peak)
        assert not [w for w in rec if 'never reached' in str(w.message)]
        with pytest.warns(UserWarning, match='never reached'):
            rx.receive(x, threshold=peak + 1e-9)

    @pytest.mark.parametrize("thr, ok", [(0.0, False), (1e-6, True),
                                         (1.0, True), (1.01, False)])
    def test_threshold_lies_in_the_metric_range(self, thr, ok):
        x = self._noisy_frame(20.0)
        if ok:
            comms.schmidl_cox_sync(x, 256, threshold=thr)
        else:
            with pytest.raises(ConfigurationError, match="threshold"):
                comms.schmidl_cox_sync(x, 256, threshold=thr)


class TestFskToneOrthogonality:
    """Non-coherent FSK detection is orthogonal only for tones a whole,
    non-zero number of cycles apart over a symbol; any other spacing
    warns."""

    @staticmethod
    def _warnings(freqs, dur=0.01, fs=8000.0):
        wav = comms.fsk_modulate([0, 1, 1, 0], freqs, dur, sample_rate=fs)
        with recorded_warnings() as rec:
            comms.fsk_demodulate(wav, fs, freqs, dur)
        return [w for w in rec if 'cycles apart' in str(w.message)]

    @pytest.mark.parametrize("spacing", [100.0, 200.0])
    def test_whole_cycle_spacings_are_silent(self, spacing):
        assert not self._warnings([1000.0, 1000.0 + spacing])

    @pytest.mark.parametrize("spacing", [150.0, 100.5, 50.0])
    def test_other_spacings_warn(self, spacing):
        assert self._warnings([1000.0, 1000.0 + spacing])


def test_janus_wakeup_tones_keep_their_baseline_length_under_a_longer_chip():
    """Each wake-up tone is four BASELINE chips, 4/FSw (Potter et al. 2014,
    sec. G): doubling ``cd`` doubles the 176 packet chips and leaves the
    three wake-up tones and the 0.4 s gap as they are."""
    bits = comms.JanusPacket().to_bits()
    fs = 48000.0
    fsw = janus.BW_INITIAL / 26.0
    baseline_chip = int(round(fs / fsw))                      # 300 samples
    wakeup = 3 * 4 * baseline_chip + int(round(0.4 * fs))
    for factor in (1, 2):
        wav = comms.janus_modulate(bits, sample_rate=fs, chip_duration=factor / fsw, wakeup=True)
        assert wav.size == wakeup + 176 * factor * baseline_chip


def test_janus_wakeup_round_trip():
    """janus_modulate(wakeup=True) and janus_demodulate are inverses: the
    CFAR's forward search must reach past the wake-up prefix the modulator
    itself emits (12 tone chips + the 0.4 s gap = 76 chips; the C
    implementation's 64-chip spread left the preamble outside the window
    and the round trip failed with crc_ok=False)."""
    adb = np.zeros(34, dtype=int)
    adb[:8] = [1, 0, 1, 0, 1, 1, 0, 0]
    bits = comms.JanusPacket(class_id=16, app_type=0, app_data=adb,
                             mobility=1).to_bits()
    fs = 48000.0
    for wakeup in (False, True):
        wav = comms.janus_modulate(bits, sample_rate=fs, wakeup=wakeup)
        out_bits, ok = comms.janus_demodulate(wav, fs)
        assert ok, f"crc failed (wakeup={wakeup})"
        assert np.array_equal(out_bits, bits), f"bits differ (wakeup={wakeup})"


def test_janus_wakeup_decodes_behind_leading_silence_and_quiet_noise():
    """The CFAR argmax window covers the statistic's full support — the
    76-chip wake-up prefix plus the 31-chip forward reach of the 32-chip
    alignment sum — so a wake-up packet decodes behind any leading silence,
    and behind a quiet (5 % of peak) noise floor, not only when the recording
    starts at the first wake-up sample. doppler_max_speed=0 pins the detector
    alone, without the Doppler re-estimation stage."""
    adb = np.zeros(34, dtype=int)
    adb[:8] = [1, 0, 1, 0, 1, 1, 0, 0]
    bits = comms.JanusPacket(class_id=16, app_type=0, app_data=adb,
                             mobility=1).to_bits()
    fs = 48000.0
    wav = comms.janus_modulate(bits, sample_rate=fs, wakeup=True)
    chip = 300                          # 6.25 ms initial-band chip at 48 kHz
    for prefix_chips in (8, 40, 80, 160):
        rx = np.concatenate([np.zeros(prefix_chips * chip), wav])
        out_bits, ok = comms.janus_demodulate(rx, fs, doppler_max_speed=0)
        assert ok, f"crc failed (silence prefix {prefix_chips} chips)"
        assert np.array_equal(out_bits, bits), \
            f"bits differ (silence prefix {prefix_chips} chips)"
    rng = np.random.default_rng(5)
    rx = np.concatenate([np.zeros(40 * chip), wav])
    rx = rx + 0.05 * np.max(np.abs(wav)) * rng.standard_normal(rx.size)
    out_bits, ok = comms.janus_demodulate(rx, fs, doppler_max_speed=0)
    assert ok and np.array_equal(out_bits, bits), \
        "packet behind a 40-chip lead in 5% noise failed to decode"


class TestViterbiTieDeterminism:
    """The trellis update resolves equal path metrics toward the even
    predecessor (a state-ascending scan replacing only on improvement), so
    degenerate tie-heavy inputs decode deterministically."""

    def test_all_zero_symbols_decode_to_zeros(self):
        dec = comms.viterbi_decode(np.zeros(200, dtype=int))
        assert np.array_equal(dec, np.zeros(dec.size, dtype=int))
        jdec = comms.janus_decode(np.zeros(144, dtype=int))
        assert np.array_equal(jdec, np.zeros(64, dtype=int))

    def test_roundtrip_survives_heavy_ties(self):
        rng = np.random.default_rng(7)
        info = rng.integers(0, 2, 120)
        coded = comms.conv_encode(info)
        assert np.array_equal(comms.viterbi_decode(coded), info)
        noisy = coded.copy()
        idx = rng.choice(coded.size, size=8, replace=False)
        noisy[idx] ^= 1
        assert np.array_equal(comms.viterbi_decode(noisy), info)
        bits64 = rng.integers(0, 2, 64)
        assert np.array_equal(comms.janus_decode(comms.janus_encode(bits64)),
                              bits64)


class TestDopplerCoarseStrideTracksTheResampleQuantum:
    """The coarse stride keeps the coarse candidates at most ``1/(4N)``
    apart in ``a`` (four per ``1/N``, the scale change that moves the end of
    an ``N``-sample record by one sample), and it is set from the record
    length. The cap of 15 and the grid step put the crossover at
    ``N = 1/(4*15*step) = 1000`` samples.
    """

    STEP = 1e-2 / 600.0

    def test_the_cap_holds_at_1000_samples_and_releases_at_1001(self):
        from uacpy.comms.sync import _coarse_stride
        assert _coarse_stride(1000, self.STEP) == 15
        assert _coarse_stride(1001, self.STEP) == 14

    @pytest.mark.parametrize('n', [1, 100, 999])
    def test_short_records_keep_the_widest_stride(self, n):
        from uacpy.comms.sync import _coarse_stride
        assert _coarse_stride(n, self.STEP) == 15

    @pytest.mark.parametrize('n', [1001, 2800, 4286, 5773, 6370, 10552])
    def test_four_coarse_candidates_fall_in_each_one_over_n(self, n):
        from uacpy.comms.sync import _coarse_stride
        stride = _coarse_stride(n, self.STEP)
        assert stride * self.STEP <= 1.0 / (4 * n)
        assert (stride + 1) * self.STEP > 1.0 / (4 * n)

    def test_the_longest_records_degrade_to_a_full_scan(self):
        from uacpy.comms.sync import _coarse_stride
        assert _coarse_stride(15000, self.STEP) == 1
        assert _coarse_stride(14999, self.STEP) == 1
        assert _coarse_stride(7499, self.STEP) == 2
        assert _coarse_stride(10 ** 6, self.STEP) == 1


class TestDopplerTwoStageMatchesFullScan:
    """The default-grid search (a coarse pass at the ``N``-adaptive stride
    plus a fine window) returns the same grid candidate as a full 601-point
    scan, and the all-zero-metric guard raises.

    The fixture is ~5800 samples, above the 4000 at which ``1/N`` drops below
    a 15-step coarse stride, so the stride is set by the record length. Any
    record over ~4000 samples reaches this through
    ``OFDMReceiver.from_passband``, which leaves ``scales=None``.
    """

    def _rx(self, a_true, seed, noise=0.3):
        fs = 12000.0
        dur = 0.45
        t = np.arange(int(dur * fs)) / fs
        template = np.sin(2 * np.pi * (2000 * t + 3000 / dur * t ** 2 / 2))
        rng = np.random.default_rng(seed)
        n_rx = int(round(template.size / (1.0 + a_true)))
        sig = np.interp(np.linspace(0, template.size - 1, n_rx),
                        np.arange(template.size), template)
        rx = np.concatenate([np.zeros(200), sig, np.zeros(200)])
        return rx + rng.standard_normal(rx.size) * noise, template

    def test_the_fixture_is_long_enough_to_exercise_the_adaptive_stride(self):
        from uacpy.comms.sync import _coarse_stride
        rx, _ = self._rx(0.0, seed=1)
        assert rx.size == 5800
        assert _coarse_stride(rx.size, 1e-2 / 600.0) == 2

    @pytest.mark.parametrize('a_true', [-4e-4, 0.0, 4e-4, 2.1e-3, 5e-3])
    def test_same_candidate_as_full_scan(self, a_true):
        rx, template = self._rx(a_true, seed=int(abs(a_true) * 1e6) + 1)
        best2, scales2, _ = comms.estimate_doppler_scale(rx, template)
        full = np.linspace(-5e-3, 5e-3, 601)
        bestf, _, _ = comms.estimate_doppler_scale(rx, template, scales=full)
        assert best2 == bestf
        # Still a two-stage search, not a full scan wearing its name.
        assert scales2.size < full.size

    def test_a_short_record_evaluates_a_two_stage_pass(self):
        fs = 12000.0
        t = np.arange(int(0.2 * fs)) / fs
        template = np.sin(2 * np.pi * (2000 * t + 3000 / 0.2 * t ** 2 / 2))
        rng = np.random.default_rng(3)
        rx = np.concatenate([np.zeros(200), template, np.zeros(200)])
        rx = rx + rng.standard_normal(rx.size) * 0.3
        best2, scales2, _ = comms.estimate_doppler_scale(rx, template)
        bestf, _, _ = comms.estimate_doppler_scale(
            rx, template, scales=np.linspace(-5e-3, 5e-3, 601))
        assert best2 == bestf
        # A 2800-sample record takes a stride of 5: 121 coarse (5 divides
        # the 600-step span, so the forced last index is already one of
        # them) + 9 fine - 1 shared.
        assert scales2.size == 129

    def test_a_maximum_at_the_top_edge_is_evaluated(self):
        """``arange(0, 601, stride)`` stops at 595 for a stride of 7, so
        indices 596-600 hold no coarse candidate unless the last index is
        forced into the coarse pass. This fixture puts the global maximum
        there."""
        from uacpy.comms.sync import _coarse_stride
        fs, dur, a_true = 12000.0, 0.134, 5e-3
        t = np.arange(int(dur * fs)) / fs
        template = np.sin(2 * np.pi * (2000 * t + 3000 / dur * t ** 2 / 2))
        rng = np.random.default_rng(int(a_true * 1e6) + 1)
        n_rx = int(round(template.size / (1.0 + a_true)))
        sig = np.interp(np.linspace(0, template.size - 1, n_rx),
                        np.arange(template.size), template)
        rx = np.concatenate([np.zeros(200), sig, np.zeros(200)])
        rx = rx + rng.standard_normal(rx.size) * 0.3
        assert rx.size == 2000
        stride = _coarse_stride(rx.size, 1e-2 / 600.0)
        assert stride == 7 and 600 % stride != 0

        full = np.linspace(-5e-3, 5e-3, 601)
        best2, _, _ = comms.estimate_doppler_scale(rx, template)
        bestf, _, peakf = comms.estimate_doppler_scale(rx, template,
                                                       scales=full)
        assert int(np.argmax(peakf)) > 595
        assert best2 == bestf

    def test_all_zero_metric_raises(self):
        with pytest.raises(ConfigurationError, match='no scale candidate'):
            comms.estimate_doppler_scale(np.zeros(100), np.ones(500))


class TestDopplerCompensationAppliesTheScaleGiven:
    """``compensate_doppler`` stretches the time base by exactly ``1 + a``:
    output sample ``m`` is the record's Fourier series at ``m/(1+a)``, for
    any ``a`` — ``3e-4`` on 1000 samples included, where ``(1+a)N`` is not a
    whole number — so the matched-filter metric over ``a`` is a curve, with
    no run of tied candidates."""

    FS, DUR = 12000.0, 0.2

    @pytest.mark.parametrize('scale', [3e-4, -3e-4, 1.4e-3, -7.7e-3])
    def test_the_scale_applied_is_the_scale_asked_for(self, scale):
        n, k = 1000, 37          # a periodic tone: its series is the tone
        x = np.cos(2 * np.pi * k * np.arange(n) / n)
        y = comms.compensate_doppler(x, scale)
        m = np.arange(y.size)
        assert y.size == int(round(n * (1 + scale)))
        np.testing.assert_allclose(
            y, np.cos(2 * np.pi * k * m / (n * (1 + scale))), atol=1e-9)
        z = comms.compensate_doppler(np.exp(2j * np.pi * k * np.arange(n) / n),
                                     scale)
        assert np.iscomplexobj(z) and not np.iscomplexobj(y)
        np.testing.assert_allclose(
            z, np.exp(2j * np.pi * k * m / (n * (1 + scale))), atol=1e-9)

    def test_a_whole_sample_count_is_scipys_fourier_resample(self):
        from scipy.signal import resample
        x = np.random.default_rng(0).standard_normal(1000)
        for n_out in (1003, 1048, 998):
            np.testing.assert_allclose(
                comms.compensate_doppler(x, n_out / 1000 - 1),
                resample(x, n_out), atol=1e-9)

    def _undoppler_shifted_record(self):
        """A chirp with NO Doppler at all, so the true answer is exactly 0."""
        t = np.arange(int(self.DUR * self.FS)) / self.FS
        template = np.sin(2 * np.pi * (2000 * t + 3000 / self.DUR * t ** 2 / 2))
        rng = np.random.default_rng(3)
        rx = np.concatenate([np.zeros(200), template, np.zeros(200)])
        return rx + rng.standard_normal(rx.size) * 0.3, template

    def test_the_metric_is_a_curve_with_one_maximum_at_no_doppler(self):
        """On the 2800-sample fixture the 21 candidates inside one ``1/N``
        step of ``a`` score differently, and both routes return the grid
        node at 0."""
        rx, template = self._undoppler_shifted_record()
        full = np.linspace(-5e-3, 5e-3, 601)
        best, scales, peak = comms.estimate_doppler_scale(rx, template,
                                                          scales=full)
        top = int(np.argmax(peak))
        assert np.flatnonzero(peak == peak[top]).size == 1
        assert np.all(np.diff(peak[top - 10:top + 11]) != 0.0)
        assert best == 0.0
        assert comms.estimate_doppler_scale(rx, template).best_scale == 0.0


def test_detect_frames_finds_every_frame_and_suppresses_neighbours():
    rng = np.random.default_rng(40)
    preamble = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 256))
    gap = np.zeros(300, dtype=complex)
    sig = np.concatenate([np.zeros(50, dtype=complex), preamble, gap,
                          preamble, np.zeros(80, dtype=complex)])
    sig = comms.awgn(sig, 10.0, rng=rng)
    starts, metric = comms.detect_frames(sig, preamble, threshold=0.5)
    assert starts == [50, 50 + preamble.size + gap.size]
    assert metric.size == sig.size - preamble.size + 1
    # min_gap suppresses the weaker of two candidates closer than the gap.
    starts_wide, _ = comms.detect_frames(sig, preamble, threshold=0.05,
                                         min_gap=sig.size)
    assert len(starts_wide) == 1


class TestOmpAtomNormalisationIsScaleInvariant:
    """``|A^H r| / norms`` is scale-invariant on its own — scaling the pilots
    and the record together scales every projection identically, so the argmax
    does not move. A bare ``+ 1e-12`` offset broke that: absolute, against a
    dimensional norm.

    It bites whenever adjacent columns are near-degenerate, which is the normal
    condition for a dense delay grid — neighbouring lags are highly correlated.
    On a 40-lag grid whose column norms span 49x, the top three normalised
    projections tie to six decimals; the offset is 2.3e-11 of the smallest norm
    at unit scale (harmless) and 2.3e-5 at 1e-6 scale, where it reorders the
    tie. The same channel expressed in Pa rather than µPa estimated a different
    delay.
    """

    @staticmethod
    def _case():
        # Pilot energy at the END, so truncation in column l strips real
        # energy and the column norms fall steeply with lag. Energy at the
        # start leaves every truncation near-full and the norms flat, which
        # cannot exercise the normalisation at all.
        import numpy as np
        n, n_taps = 120, 40
        t = np.arange(n)
        pilots = np.exp((t - n) / 10.0) * np.exp(2j * np.pi * 0.11 * t)
        h = np.zeros(n_taps, complex)
        h[[3, 30]] = [1.0, 0.9]
        return pilots, np.convolve(pilots, h)[:n], n_taps

    @staticmethod
    def _support(estimate):
        import numpy as np
        return sorted(np.flatnonzero(np.abs(estimate) > 0).tolist())

    def test_the_column_norms_span_enough_to_exercise_the_normalisation(self):
        import numpy as np
        pilots, _, n_taps = self._case()
        n = pilots.size
        A = np.zeros((n, n_taps), complex)
        for l in range(n_taps):
            A[l:, l] = pilots[:n - l]
        norms = np.linalg.norm(A, axis=0)
        assert norms.max() / norms.min() > 40.0

    @pytest.mark.parametrize('scale', [1.0, 1e-3, 1e-6, 1e-9, 1e-12, 1e-14])
    def test_the_recovered_support_does_not_depend_on_units(self, scale):
        from uacpy.comms.equalize import omp_estimate
        pilots, rx, n_taps = self._case()
        got = self._support(omp_estimate(rx * scale, pilots * scale,
                                         n_taps, 2))
        assert got == [3, 30]

    def test_an_all_zero_pilot_does_not_divide_by_zero(self):
        # The offset's one legitimate job; the relative floor keeps it.
        import numpy as np
        from uacpy.comms.equalize import omp_estimate
        z = np.zeros(120, dtype=complex)
        assert np.all(np.isfinite(omp_estimate(z, z, 4, 1)))

    def test_the_floor_is_relative_not_absolute(self):
        from uacpy.comms import equalize
        assert equalize._COLUMN_NORM_REL_FLOOR == 1e-12


class TestFskDemodulateCarriesItsModulatorsGuards:
    FS = 8000.0
    FREQS = np.array([1000.0, 2000.0])

    def test_the_rate_comes_right_after_the_samples(self):
        """A function handed samples takes their rate right after them:
        ``fsk_demodulate(signal, sample_rate, frequencies,
        symbol_duration)``."""
        import inspect
        assert list(inspect.signature(comms.fsk_demodulate).parameters) == [
            'signal', 'sample_rate', 'frequencies', 'symbol_duration']
        bits = np.random.default_rng(3).integers(0, 2, 16)
        wav = comms.fsk_modulate(bits, self.FREQS, 0.01, sample_rate=self.FS)
        np.testing.assert_array_equal(
            comms.fsk_demodulate(wav, self.FS, self.FREQS, 0.01), bits)

    def _waveform(self):
        bits = np.random.default_rng(21).integers(0, 2, 32)
        return comms.fsk_modulate(bits, self.FREQS, 0.01, sample_rate=self.FS)

    @pytest.mark.parametrize("dur", [-0.01, NAN, np.inf])
    def test_non_positive_or_non_finite_symbol_duration_raises(self, dur):
        # -0.01 gave nsym < 0 and so an empty bit array; NaN reached int() as a
        # raw ValueError.
        with pytest.raises(ConfigurationError, match="symbol_duration must be"):
            comms.fsk_demodulate(self._waveform(), self.FS, self.FREQS, dur)

    def test_subsample_symbol_duration_raises_instead_of_dividing_by_zero(self):
        with pytest.raises(ConfigurationError, match="rounds to zero samples"):
            comms.fsk_demodulate(self._waveform(), self.FS, self.FREQS, 1e-6)

    def test_above_nyquist_tones_raise_instead_of_decoding_their_aliases(self):
        # The correlation bank matched the aliased images and returned
        # plausible-looking bits.
        with pytest.raises(ConfigurationError, match="Nyquist"):
            comms.fsk_demodulate(self._waveform(),
                                 self.FS, np.array([1000.0, 7000.0]), 0.01)

    def test_a_valid_call_round_trips(self):
        bits = np.random.default_rng(21).integers(0, 2, 32)
        wav = comms.fsk_modulate(bits, self.FREQS, 0.01, sample_rate=self.FS)
        assert np.array_equal(
            comms.fsk_demodulate(wav, self.FS, self.FREQS, 0.01), bits)


class TestEstimateChannelNamesTheFrameLayout:
    NSC, CP = 64, 16

    def test_short_block_raises_naming_cp_plus_n_subcarriers(self):
        pilot = np.exp(1j * np.linspace(0.0, 6.0, self.NSC))
        with pytest.raises(ConfigurationError,
                           match=r"cp_len \+ n_subcarriers"):
            comms.estimate_channel(np.zeros(40, dtype=complex), pilot,
                                   self.NSC, self.CP)

    @pytest.mark.parametrize("n_samples", [64, 79])
    def test_a_block_holding_the_subcarriers_but_not_the_prefix_raises(
            self, n_samples):
        # The frame is cp_len + n_subcarriers = 80 samples. Between 64 and 79
        # the record is long enough to slice a full FFT window out of, so the
        # division by ``pilot`` succeeds on samples that are not the pilot
        # block; only a guard against cp + nsc catches it.
        pilot = np.exp(1j * np.linspace(0.0, 6.0, self.NSC))
        with pytest.raises(ConfigurationError,
                           match=r"cp_len \+ n_subcarriers"):
            comms.estimate_channel(np.zeros(n_samples, dtype=complex), pilot,
                                   self.NSC, self.CP)

    def test_a_full_block_estimates_every_subcarrier(self):
        pilot = np.exp(1j * np.linspace(0.0, 6.0, self.NSC))
        block = np.zeros(self.CP + self.NSC, dtype=complex)
        block[self.CP] = 1.0
        assert comms.estimate_channel(block, pilot, self.NSC,
                                      self.CP).size == self.NSC


class TestFadingTapsStaticLimit:
    """``fading_taps`` at ``doppler_shift_max = 0`` is the static channel: each tap
    one complex-Gaussian draw held constant over the block, with the same
    ensemble statistics the near-zero Doppler cases realise."""

    def test_zero_doppler_holds_each_tap_constant_over_the_block(self):
        H = comms.fading_taps(8, 2048, 0.0, sample_rate=8000.0,
                              rng=np.random.default_rng(3))
        step = np.abs(np.diff(H, axis=1)).max()
        assert step < 1e-12 * np.abs(H).max()

    def test_zero_doppler_ensemble_matches_the_small_doppler_limit(self):
        # The 0.5 Hz rows of TestFadingStatistics (test_comms) retain the DC
        # bin alone; doppler 0 must draw from the same ensemble: unit mean
        # power and the Rayleigh envelope std sqrt(1 - pi/4) = 0.4633.
        H = comms.fading_taps(2000, 64, 0.0, sample_rate=8000.0,
                              rng=np.random.default_rng(7))
        assert float(np.mean(np.abs(H) ** 2)) == pytest.approx(1.0, abs=0.06)
        assert float(np.abs(H).std()) == pytest.approx(
            np.sqrt(1.0 - np.pi / 4.0), abs=0.03)

    def test_zero_doppler_is_silent(self):
        # A constant tap is the requested static limit, not a degenerate
        # configuration, so the few-degrees-of-freedom warning stays quiet.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            comms.fading_taps(2, 64, 0.0, sample_rate=8000.0,
                              rng=np.random.default_rng(1))

    def test_negative_doppler_raises_a_typed_error(self):
        with pytest.raises(ConfigurationError, match='doppler_shift_max'):
            comms.fading_taps(2, 64, -1.0, sample_rate=8000.0)


class TestOfdmTimingMarginFitsTheCyclicPrefix:
    """``schmidl_cox_sync`` returns its start about ``n_subcarriers/40``
    samples ahead of the frame, a multipath margin every FFT window spends
    from the cyclic prefix. ``OFDMReceiver`` holds it to half the prefix, so a
    short prefix decodes a clean frame; at the default ``(256, 32)`` the
    margin already fits and the start is the sync's own."""

    @staticmethod
    def _frame(nsc, cp):
        bits = np.random.default_rng(0).integers(0, 2, 4 * nsc * 4)
        tx = comms.OFDMTransmitter('16qam', nsc, cp)
        return bits, np.concatenate([np.zeros(500, complex),
                                     tx.transmit(bits)])

    @pytest.mark.parametrize("nsc, cp", [(256, 4), (1024, 16), (256, 7),
                                         (64, 2)])
    def test_a_short_prefix_decodes_a_clean_16qam_frame(self, nsc, cp):
        bits, x = self._frame(nsc, cp)
        got = comms.OFDMReceiver('16qam', nsc, cp).receive(x)[: bits.size]
        np.testing.assert_array_equal(got, bits)

    def test_the_default_prefix_keeps_the_sync_start(self):
        from uacpy.comms.ofdm import _schmidl_cox_backoff
        assert _schmidl_cox_backoff(256) <= 32 // 2
        assert _schmidl_cox_backoff(256) == 7
        assert _schmidl_cox_backoff(1024) == 27


class TestOfdmCyclicPrefixIsiWarning:
    """``ofdm_demodulate`` warns when the channel carries real energy beyond
    the cyclic prefix — the criterion is the tail's energy fraction, not the
    tap count, so a long representation of a short channel stays silent."""

    def test_channel_energy_beyond_the_cyclic_prefix_warns_of_isi(self):
        rx = comms.ofdm_modulate(np.ones(32, complex), 16, 4)
        with pytest.warns(UserWarning, match='cyclic prefix'):
            comms.ofdm_demodulate(rx, 16, 4, channel=np.ones(16, complex) / 4)

    def test_channel_fitting_the_cyclic_prefix_is_silent(self):
        rx = comms.ofdm_modulate(np.ones(32, complex), 16, 16)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            comms.ofdm_demodulate(rx, 16, 16,
                                  channel=np.ones(16, complex) / 4)

    @staticmethod
    def _tail_fraction_channel(fraction, nsc=16, cp=4):
        """Channel holding ``fraction`` of its energy past the ``cp``-sample
        prefix: a unit tap at lag 0 and one tap at lag ``cp + 2`` carrying
        ``fraction / (1 - fraction)`` of the main tap's power."""
        h = np.zeros(nsc, dtype=complex)
        h[0] = 1.0
        h[cp + 2] = np.sqrt(fraction / (1.0 - fraction))
        return h

    def test_a_two_percent_energy_tail_warns_of_isi(self):
        # The threshold is 1 % of the channel's energy, so 2 % is over it.
        # Without a case near the boundary the criterion is pinned only to
        # somewhere below the 68.75 % tail the test above uses.
        rx = comms.ofdm_modulate(np.ones(32, complex), 16, 4)
        with pytest.warns(UserWarning, match='cyclic prefix'):
            comms.ofdm_demodulate(rx, 16, 4,
                                  channel=self._tail_fraction_channel(0.02))

    def test_a_half_percent_energy_tail_is_silent(self):
        # Under the 1 % threshold, so the same channel shape stays quiet.
        rx = comms.ofdm_modulate(np.ones(32, complex), 16, 4)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            comms.ofdm_demodulate(rx, 16, 4,
                                  channel=self._tail_fraction_channel(0.005))

    def test_full_length_representation_of_a_short_channel_is_silent(self):
        # ifft(fft(h, nsc)) holds nsc taps but only numerical noise past the
        # true support, so it must neither warn nor change the equalization.
        nsc, cp = 64, 8
        rng = np.random.default_rng(29)
        sym = Modulator('qpsk').modulate(rng.integers(0, 2, 2 * nsc * 2))
        rx = comms.ofdm_modulate(sym, nsc, cp)
        h_short = np.array([1.0, 0.5, 0.25], dtype=complex)
        h_full = np.fft.ifft(np.fft.fft(h_short, nsc))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out_full = comms.ofdm_demodulate(rx, nsc, cp, channel=h_full)
        out_short = comms.ofdm_demodulate(rx, nsc, cp, channel=h_short)
        np.testing.assert_allclose(out_full, out_short, atol=1e-9)


class TestNyquistGuards:
    """Every generator that takes a sample rate rejects content at or above
    ``sample_rate/2``, naming the offending frequency in a typed error."""

    def test_lfm_chirp_rejects_a_sweep_reaching_nyquist(self):
        with pytest.raises(ConfigurationError, match='Nyquist'):
            lfm_chirp(100.0, 4000.0, 0.1, sample_rate=8000.0)

    def test_hfm_chirp_rejects_a_down_sweep_starting_at_nyquist(self):
        with pytest.raises(ConfigurationError, match='Nyquist'):
            hfm_chirp(4000.0, 100.0, 0.1, sample_rate=8000.0)

    def test_tone_burst_rejects_a_tone_at_nyquist(self):
        with pytest.raises(ConfigurationError, match='Nyquist'):
            tone_burst(4000.0, 5, sample_rate=8000.0)

    def test_make_mseq_probe_rejects_a_band_reaching_nyquist(self):
        # The BPSK main lobe tops out at fc + chip rate = freq_max, so freq_max at
        # sample_rate/2 aliases even though the carrier itself is below it.
        with pytest.raises(ConfigurationError, match='Nyquist'):
            make_mseq_probe(3000.0, 5000.0, sample_rate=10000.0, duration=5.0)

    def test_make_mseq_probe_names_the_widths_that_fit_the_rate(self):
        # 4 kHz wide at 44.1 kHz is 22.05 samples per chip; m = 23 and 22
        # give 3834.78 Hz and 4009.09 Hz.
        with pytest.raises(ConfigurationError,
                           match=r"(?s)freq_max - freq_min = 4000 Hz.*22\.05 samples"
                                 r".*3834\.78 Hz and 4009\.09 Hz"):
            make_mseq_probe(8000.0, 12000.0, sample_rate=44100.0, duration=2.0)

    @pytest.mark.parametrize("m", [7, 11, 13, 17, 19, 22, 23, 29, 31, 37])
    def test_make_mseq_probe_takes_every_width_its_advice_names(self, m):
        # 2*44100/m divides back to m only within rounding for m = 22, 29,
        # 31 and 37; the refusal above names 2*sample_rate/22 as "wider".
        probe = make_mseq_probe(8000.0, 8000.0 + 2 * 44100.0 / m, sample_rate=44100.0,
                                duration=2.0)
        assert probe.size == 88200

    @pytest.mark.parametrize("m", [22, 29, 31, 37])
    def test_bpsk_modulate_takes_a_chip_rate_of_sample_rate_over_m(self, m):
        s = bpsk_modulate(m_sequence(3), 5000.0, sample_rate=44100.0, chip_rate=44100.0 / m)
        assert s.size == 7 * m

    def test_bpsk_modulate_refuses_a_chip_rate_just_off_a_whole_chip(self):
        # 22 samples per chip missed by 1e-8 relative: past the 1e-9
        # tolerance a rounding error sits inside.
        with pytest.raises(ConfigurationError, match='must be an integer'):
            bpsk_modulate(m_sequence(3), 5000.0, sample_rate=44100.0,
                          chip_rate=44100.0 / (22 * (1 + 1e-8)))

    @pytest.mark.parametrize("freq_min,freq_max", [(2000.0, 1000.0),
                                           (1000.0, 1000.0),
                                           (-10.0, 1000.0)])
    def test_make_mseq_probe_refuses_a_band_it_cannot_span(self, freq_min, freq_max):
        with pytest.raises(ConfigurationError,
                           match=r"make_mseq_probe: require 0 <= freq_min < freq_max"):
            make_mseq_probe(freq_min, freq_max, sample_rate=10000.0, duration=10.0)

    def test_make_mseq_probe_accepts_a_band_from_zero(self):
        assert make_mseq_probe(0.0, 2000.0, sample_rate=10000.0, duration=2.0).size == 20000

    def test_bpsk_modulate_rejects_a_carrier_at_nyquist(self):
        with pytest.raises(ConfigurationError, match='Nyquist'):
            bpsk_modulate(m_sequence(3), 500.0, sample_rate=1000.0, chip_rate=100.0)

    def test_fsk_modulate_rejects_a_tone_at_nyquist(self):
        with pytest.raises(ConfigurationError, match='Nyquist'):
            comms.fsk_modulate([0, 1], [1000.0, 24000.0], 0.01, sample_rate=48000.0)

    def test_fsk_demodulate_rejects_a_tone_at_nyquist(self):
        # The detector builds its correlation bank from the same tone list, so
        # a tone at exactly sample_rate/2 matches its own aliased image and
        # decodes to plausible bits unless the demodulator carries the
        # modulator's guard. 'at or above' includes the boundary itself.
        with pytest.raises(ConfigurationError, match='Nyquist'):
            comms.fsk_demodulate(np.zeros(480), 48000.0, [1000.0, 24000.0],
                                 0.01)

    def test_janus_modulate_rejects_a_rate_below_twice_the_band_edge(self):
        # The loopback demodulator correlates with the same aliased tone
        # kernels and decodes an aliased waveform cleanly, so this guard is
        # the only protection against emitting one.
        with pytest.raises(ConfigurationError, match='sample_rate'):
            comms.janus_modulate(np.zeros(64, dtype=int), sample_rate=16000.0)


class TestBlockwiseDemodulate:
    """Hard decisions are per symbol, so demodulating a record longer than
    one processing block equals demodulating its pieces separately."""

    def test_long_record_equals_its_piecewise_demodulation(self):
        rng = np.random.default_rng(17)
        mod = Modulator('qpsk')
        n = _DEMOD_CHUNK + 5
        noisy = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        whole = mod.demodulate(noisy)
        cut = 1000
        parts = np.concatenate([mod.demodulate(noisy[:cut]),
                                mod.demodulate(noisy[cut:])])
        np.testing.assert_array_equal(whole, parts)

    def test_round_trip_recovers_bits_past_the_block_boundary(self):
        rng = np.random.default_rng(23)
        mod = Modulator('bpsk')
        bits = rng.integers(0, 2, _DEMOD_CHUNK + 7)
        np.testing.assert_array_equal(mod.demodulate(mod.modulate(bits)),
                                      bits)

    def test_the_slicer_makes_the_same_decisions_in_bounded_memory(
            self, monkeypatch):
        # 40 000 256-QAM symbols searched at once hold a 245 MiB distance
        # stack; at a 1000-symbol block it is 6 MiB.
        import tracemalloc
        from uacpy.comms import constellations
        monkeypatch.setattr(constellations, '_DEMOD_CHUNK', 1000)
        mod = Modulator('256qam')
        rng = np.random.default_rng(29)
        x = (rng.standard_normal(40000) + 1j * rng.standard_normal(40000))
        tracemalloc.start()
        try:
            got = comms.slicer(x, mod.constellation)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 32 * 2 ** 20
        labels = mod.demodulate(x).reshape(-1, 8) @ (1 << np.arange(7, -1, -1))
        np.testing.assert_array_equal(got, mod.constellation[labels])

    def test_the_slicer_keeps_the_shape_it_was_given(self):
        c = Modulator('qpsk').constellation
        x = np.array([[1 + 1j, -1 - 1j, 1 - 1j], [-1 + 1j, 0.9 + 1.1j, 2j]])
        assert comms.slicer(x, c).shape == (2, 3)
        assert comms.slicer(0.5 + 0.5j, c).shape == (1,)


class TestSchmidlCoxEvenSubcarriers:
    def test_odd_subcarrier_count_raises(self):
        with pytest.raises(ConfigurationError, match='even'):
            comms.schmidl_cox_preamble(63, 8)

    def test_ofdm_transceiver_constructors_reject_odd_subcarrier_counts(self):
        with pytest.raises(ConfigurationError, match='even'):
            comms.OFDMTransmitter('qpsk', n_subcarriers=63, cp_len=8)
        with pytest.raises(ConfigurationError, match='even'):
            comms.OFDMReceiver('qpsk', n_subcarriers=63, cp_len=8)


class TestCfarFloorIsRelative:
    def test_detection_start_is_invariant_to_recording_amplitude(self):
        # The floor scales with max(stat), so a recording in Pa and the same
        # recording in µPa (or GPa) cross the CFAR threshold at the same
        # column; an absolute floor sent quiet recordings down the argmax
        # fallback and loud ones down the CFAR path.
        bits = comms.JanusPacket(class_id=16).to_bits()
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs, wakeup=True)
        rx = np.concatenate([np.zeros(40 * 300), wav])
        starts = set()
        for scale in (1.0, 1e-12, 1e9):
            start, _ = comms.janus_detect(rx * scale, fs, doppler_max_speed=0)
            starts.add(start)
        assert len(starts) == 1 and None not in starts


class TestDespreadNormalisesByCodeEnergy:
    def test_amplitude_two_code_round_trips_16qam_symbols(self):
        # 16-QAM carries information in amplitude, so a wrong normalisation
        # (dividing by the chip count gives 4x symbols here) breaks the
        # round trip where BPSK/QPSK signs would hide it.
        rng = np.random.default_rng(3)
        code = 2.0 * comms.m_sequence(5, [5, 2])
        syms = comms.Modulator("16qam").modulate(rng.integers(0, 2, 4 * 50))
        rec = comms.despread(comms.spread(syms, code), code)
        assert np.allclose(rec, syms)

    def test_unit_total_energy_code_round_trips(self):
        # c/sqrt(N) has sum|c|^2 = 1; a chip-count normalisation
        # returns symbols scaled by 1/N.
        code = comms.m_sequence(5, [5, 2]) / np.sqrt(31.0)
        syms = np.array([1 + 1j, -1 - 1j, 3 - 1j])
        rec = comms.despread(comms.spread(syms, code), code)
        assert np.allclose(rec, syms)

    def test_empty_code_raises_typed_error(self):
        with pytest.raises(ConfigurationError, match="empty code"):
            comms.despread(np.zeros(10), [])

    def test_zero_energy_code_raises_typed_error(self):
        with pytest.raises(ConfigurationError, match="zero"):
            comms.despread(np.zeros(10), np.zeros(5))


class TestFailedJanusDecodeDiagnostics:
    def _version_13_bits_with_broken_crc(self):
        bits = comms.JanusPacket(class_id=16).to_bits().copy()
        bits[0:4] = [1, 1, 0, 1]      # version 13, CRC left over version 3
        return bits

    def test_from_bits_with_failed_crc_reports_false_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, ok = comms.JanusPacket.from_bits(
                self._version_13_bits_with_broken_crc())
        assert ok is False

    def test_from_bits_warns_for_a_crc_valid_other_version_packet(self):
        payload = np.zeros(56, dtype=int)
        payload[0:4] = [0, 1, 0, 1]                  # version 5
        bits = np.concatenate([payload, janus._crc8(payload)])
        with pytest.warns(UserWarning, match="version 5"):
            _, ok = comms.JanusPacket.from_bits(bits)
        assert ok is True

    def test_demodulating_noise_reports_failed_crc_without_warning(self):
        rng = np.random.default_rng(0)
        fs = 48000.0
        noise = rng.standard_normal(int(1.2 * fs))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, ok = comms.janus_demodulate(noise, fs, start=0)
        assert ok is False

    def test_receive_warns_exactly_once_for_an_other_version_packet(self):
        payload = np.zeros(56, dtype=int)
        payload[0:4] = [0, 1, 0, 1]                  # version 5
        bits = np.concatenate([payload, janus._crc8(payload)])
        fs = 48000.0
        wav = comms.janus_modulate(bits, sample_rate=fs)
        with recorded_warnings() as caught:
            _, reception = comms.janus_receive(wav, fs, doppler_max_speed=0)
        assert reception.crc_ok is True
        version_warnings = [w for w in caught
                            if "version 5" in str(w.message)]
        assert len(version_warnings) == 1


class TestAwgnZeroPowerSignal:
    def test_zero_power_signal_warns_and_returns_unchanged(self):
        with pytest.warns(UserWarning, match="zero power"):
            out = comms.awgn(np.zeros(64), 10.0,
                             rng=np.random.default_rng(0))
        assert np.array_equal(out, np.zeros(64))

    def test_live_signal_adds_noise_silently(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = comms.awgn(np.ones(64), 10.0,
                             rng=np.random.default_rng(0))
        assert not np.array_equal(out, np.ones(64))

    @pytest.mark.parametrize('snr_dB', [np.nan, -np.inf])
    def test_an_snr_that_has_no_noise_power_is_refused(self, snr_dB):
        # NaN made every sample NaN and -inf every sample infinite.
        with pytest.raises(ConfigurationError, match='snr_dB='):
            comms.awgn(np.ones(64), snr_dB, rng=np.random.default_rng(0))

    def test_an_infinite_snr_adds_no_noise(self):
        out = comms.awgn(np.ones(64), np.inf, rng=np.random.default_rng(0))
        assert np.array_equal(out, np.ones(64))


class TestAwgnReferencePower:
    """``reference_power`` is the power the SNR is referred to: the noise
    power is ``reference_power / 10**(snr_dB/10)`` whatever the array
    holds, and unset it is the array's own mean power."""

    def test_the_noise_power_is_referred_to_the_given_power(self):
        quiet = np.zeros(200_000)
        for x in (quiet, quiet + 0j):
            with warnings.catch_warnings():
                warnings.simplefilter("error")       # no zero-power notice
                noise = comms.awgn(x, 10.0, reference_power=2.0,
                                   rng=np.random.default_rng(1))
            assert np.mean(np.abs(noise) ** 2) == pytest.approx(0.2,
                                                                rel=0.02)

    def test_unset_it_is_the_signals_own_mean_power(self):
        x = np.random.default_rng(2).standard_normal(4096) * 3.0
        own = comms.awgn(x, 6.0, rng=np.random.default_rng(5))
        named = comms.awgn(x, 6.0, reference_power=np.mean(x ** 2),
                           rng=np.random.default_rng(5))
        np.testing.assert_array_equal(own, named)

    @pytest.mark.parametrize('bad', [0.0, -1.0, np.nan, np.inf])
    def test_a_power_that_is_not_positive_and_finite_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match='reference_power'):
            comms.awgn(np.ones(64), 10.0, reference_power=bad,
                       rng=np.random.default_rng(0))


class TestModulateBitValidation:
    def test_bipolar_mseq_chips_raise_naming_the_mapping(self):
        # m_sequence() returns ±1 chips; a -1 label indexed the Gray table from
        # the end, mapping onto a wrong-but-valid constellation point.
        with pytest.raises(ConfigurationError,
                           match=r"bits must be 0/1.*\(1 - chips\) // 2"):
            comms.Modulator("qpsk").modulate(m_sequence(3))

    def test_bit_value_two_raises_typed(self):
        with pytest.raises(ConfigurationError, match="bits must be 0/1"):
            comms.Modulator("16qam").modulate([0, 1, 2, 0])

    def test_string_bits_raise_typed(self):
        with pytest.raises(ConfigurationError, match="str"):
            comms.Modulator("qpsk").modulate("0101")

    def test_zero_one_bits_round_trip(self):
        bits = np.array([0, 1, 1, 0, 1, 0, 0, 1])
        mod = comms.Modulator("qpsk")
        np.testing.assert_array_equal(mod.demodulate(mod.modulate(bits)),
                                      bits)

    def test_janus_encode_rejects_bipolar_bits(self):
        # A bipolar chip (-1) is not a bit. Before the guard it indexed the
        # encoder's trellis table from the wrong end and emitted a
        # valid-looking but wrong 144-symbol codeword.
        chips = 1 - 2 * np.tile([0, 1], 32)
        with pytest.raises(ConfigurationError, match="bits must be 0/1"):
            comms.janus_encode(chips)

    def test_janus_encode_rejects_string_bits(self):
        with pytest.raises(ConfigurationError, match="str"):
            comms.janus_encode("0" * 64)

    def test_janus_encode_round_trips_zero_one_bits(self):
        bits = np.random.default_rng(19).integers(0, 2, 64)
        decoded = comms.janus_decode(comms.janus_encode(bits))
        np.testing.assert_array_equal(decoded, bits)


class TestCompensateDopplerScaleBound:
    @pytest.mark.parametrize("scale", [1000.0, 0.11, -0.9, np.nan])
    def test_scale_outside_physical_range_raises_naming_v_over_c(self, scale):
        with pytest.raises(ConfigurationError, match="v/c"):
            comms.compensate_doppler(np.ones(16), scale)

    def test_boundary_scale_resamples_to_one_point_one_x(self):
        assert comms.compensate_doppler(np.ones(100), 0.1).size == 110

    def test_physical_scale_stretches_by_one_plus_a(self):
        assert comms.compensate_doppler(np.ones(1000), 1e-3).size == 1001

    def test_short_signal_error_names_the_output_length(self):
        # One input sample resamples to round(1.05) = 1 output sample; the
        # error reports that count instead of blaming the scale magnitude.
        with pytest.raises(ConfigurationError, match="fewer than the 2"):
            comms.compensate_doppler(np.ones(1), 0.05)


class TestDopplerFromSpeed:
    @pytest.mark.parametrize("bad", BAD_SCALARS)
    def test_nonpositive_or_nonfinite_sound_speed_raises(self, bad):
        with pytest.raises(ConfigurationError, match="sound_speed"):
            comms.doppler_from_speed(3.0, bad)

    def test_ratio_is_speed_over_sound_speed(self):
        assert comms.doppler_from_speed(3.0, 1500.0) == pytest.approx(0.002)


class TestSmallCommsGuards:
    def test_pulse_shape_zero_sps_raises(self):
        with pytest.raises(ConfigurationError, match="sps >= 1"):
            comms.pulse_shape(np.ones(4, dtype=complex), 0)

    def test_pulse_shape_one_sample_per_symbol_convolves(self):
        # 4 symbols at sps=1 through the 9-tap (span*sps + 1) RRC filter
        # give a 4 + 9 - 1 = 12-sample full convolution.
        assert comms.pulse_shape(np.ones(4, dtype=complex), 1).size == 12

    def test_pulse_shape_integral_float_sps_matches_int(self):
        # fs / baud naturally lands a float (4.0, np.float64(4.0)) that
        # names the same sample grid as int 4, so it must shape
        # identically instead of crashing in the up[::sps] stride.
        sym = np.arange(1, 5, dtype=complex)
        ref = comms.pulse_shape(sym, 4)
        np.testing.assert_array_equal(comms.pulse_shape(sym, 4.0), ref)
        np.testing.assert_array_equal(
            comms.pulse_shape(sym, np.float64(4.0)), ref)

    def test_pulse_shape_fractional_sps_raises_naming_sps(self):
        with pytest.raises(ConfigurationError, match="sps.*whole number"):
            comms.pulse_shape(np.ones(4, dtype=complex), 2.5)

    def test_rrc_filter_integral_float_sps_matches_int(self):
        np.testing.assert_array_equal(comms.rrc_filter(4.0, 0.25, 8),
                                      comms.rrc_filter(4, 0.25, 8))

    def test_rrc_filter_fractional_sps_raises_naming_sps(self):
        # 2.5 silently built 21 taps on a time axis no integer symbol
        # stride matches.
        with pytest.raises(ConfigurationError, match="sps.*whole number"):
            comms.rrc_filter(2.5, 0.25, 8)

    def test_symbol_sync_fractional_sps_raises_naming_sps(self):
        # Same receive chain, same documented ``sps : int``: the Gardner
        # loop's integer stride is defined only on a whole sample grid.
        with pytest.raises(ConfigurationError, match="sps.*whole number"):
            comms.symbol_sync(np.ones(64, dtype=complex), 2.5)

    def test_symbol_sync_integral_float_sps_matches_int(self):
        rng = np.random.default_rng(0)
        x = (rng.standard_normal(128) + 1j * rng.standard_normal(128))
        np.testing.assert_array_equal(comms.symbol_sync(x, 4.0),
                                      comms.symbol_sync(x, 4))

    def test_apply_channel_empty_taps_raise(self):
        with pytest.raises(ConfigurationError, match="empty channel h"):
            comms.apply_channel(np.ones(8), [])

    def test_a_long_channel_is_applied_by_fft_and_matches_the_direct_sum(self):
        # 20 000 samples through 4 000 complex taps: overlap-add, equal to
        # the direct convolution to rounding.
        import time
        rng = np.random.default_rng(11)
        x = rng.standard_normal(20000) + 1j * rng.standard_normal(20000)
        h = rng.standard_normal(4000) + 1j * rng.standard_normal(4000)
        comms.apply_channel(x[:100], h[:50])
        t0 = time.perf_counter()
        y = comms.apply_channel(x, h)
        fast = time.perf_counter() - t0
        t0 = time.perf_counter()
        want = np.convolve(x, h)
        direct = time.perf_counter() - t0
        assert y.size == want.size
        assert np.max(np.abs(y - want)) < 1e-12 * np.max(np.abs(want))
        assert fast < 0.5 * direct

    def test_estimate_doppler_scale_empty_template_raises(self):
        with pytest.raises(ConfigurationError, match="empty template"):
            comms.estimate_doppler_scale(np.ones(32), np.array([]))

    def test_bytes_to_bits_str_raises_naming_bytes(self):
        with pytest.raises(ConfigurationError, match="str.*encode"):
            comms.bytes_to_bits("SOS")

    def test_bytes_to_bits_unpacks_msb_first(self):
        assert comms.bytes_to_bits(b"\x80").tolist() == [1, 0, 0, 0,
                                                         0, 0, 0, 0]

    @pytest.mark.parametrize("bad", BAD_SCALARS)
    def test_fsk_modulate_bad_symbol_duration_raises(self, bad):
        with pytest.raises(ConfigurationError,
                           match="symbol_duration must be > 0 s"):
            comms.fsk_modulate([0, 1], [1000.0, 2000.0], bad, sample_rate=48000.0)

    def test_fsk_modulate_subsample_symbol_duration_raises(self):
        # 1e-6 s at 48 kHz is 0.048 samples per symbol, which int(round())
        # turned into silently empty output.
        with pytest.raises(ConfigurationError, match="rounds to zero"):
            comms.fsk_modulate([0, 1], [1000.0, 2000.0], 1e-6, sample_rate=48000.0)

    def test_fsk_modulate_emits_n_samples_per_symbol(self):
        wav = comms.fsk_modulate([0, 1], [1000.0, 2000.0], 0.001, sample_rate=48000.0)
        assert wav.size == 2 * 48


class TestDpskFskBitValidation:
    def test_dpsk_modulate_rejects_bipolar_bits_naming_the_mapping(self):
        # A -1 bit made the Gray-point lookup raise a raw KeyError.
        with pytest.raises(ConfigurationError,
                           match=r"dpsk_modulate: bits must be 0/1"
                                 r".*\(1 - chips\) // 2"):
            comms.dpsk_modulate(m_sequence(3), scheme='dpsk2')

    def test_fsk_modulate_rejects_bipolar_bits_naming_the_mapping(self):
        # Bits [-1, -1] gave symbol -3, so f[-3] emitted the f[1] tone —
        # a valid-looking waveform carrying the wrong symbol.
        with pytest.raises(ConfigurationError,
                           match=r"fsk_modulate: bits must be 0/1"
                                 r".*\(1 - chips\) // 2"):
            comms.fsk_modulate([-1, -1], [1000.0, 2000.0, 3000.0, 4000.0],
                               0.01, sample_rate=48000.0)

    def test_dpsk_modulate_rejects_string_bits(self):
        with pytest.raises(ConfigurationError, match="str"):
            comms.dpsk_modulate("0101", scheme='dpsk2')

    def test_dpsk_round_trips_zero_one_bits(self):
        bits = np.random.default_rng(20).integers(0, 2, 80)
        out = comms.dpsk_demodulate(comms.dpsk_modulate(bits, 'dpsk4'),
                                    'dpsk4')
        np.testing.assert_array_equal(out[:bits.size], bits)

    def test_fsk_round_trips_zero_one_bits(self):
        bits = np.random.default_rng(21).integers(0, 2, 40)
        freqs = [1000.0, 2000.0, 3000.0, 4000.0]
        wav = comms.fsk_modulate(bits, freqs, 0.01, sample_rate=48000.0)
        out = comms.fsk_demodulate(wav, 48000.0, freqs, 0.01)
        np.testing.assert_array_equal(out[:bits.size], bits)


class TestSyncMetricsAreScaleInvariant:
    """Both detection metrics divide by a quantity that scales as
    amplitude**4, so an absolute epsilon made them a function of the units the
    caller held the record in — the same frame synced in µPa and failed in Pa.
    ``system_id._etfe_divide`` documents the same lesson."""

    NSC, CP, OFFSET = 64, 16, 53

    @pytest.mark.parametrize("amplitude", [1e3, 1.0, 1e-4, 1e-9, 1e-12])
    def test_schmidl_cox_syncs_at_every_amplitude(self, amplitude):
        pre = schmidl_cox_preamble(self.NSC, self.CP,
                                   rng=np.random.default_rng(7))
        rx = np.concatenate([np.zeros(self.OFFSET, complex),
                             pre * amplitude,
                             np.zeros(40, complex)])
        start, _ = schmidl_cox_sync(rx, self.NSC)
        assert start is not None
        # The plateau search deliberately stops a margin short of the frame.
        assert self.OFFSET - self.CP <= start <= self.OFFSET

    def test_schmidl_cox_returns_no_detection_on_a_silent_record(self):
        assert schmidl_cox_sync(np.zeros(200, complex), self.NSC) == (None, 0.0)

    @pytest.mark.parametrize("amplitude", [1.0, 1e-6, 1e-12])
    def test_matched_filter_metric_peaks_at_one_at_every_amplitude(self,
                                                                   amplitude):
        rng = np.random.default_rng(1)
        p = np.exp(2j * np.pi * rng.random(32)) * amplitude
        rx = np.concatenate([np.zeros(20, complex), p, np.zeros(20, complex)])
        metric = matched_filter_metric(rx, p)
        assert np.all(np.isfinite(metric))
        assert metric.max() == pytest.approx(1.0)
        assert detect_preamble(rx, p)[0] == 20

    def test_matched_filter_metric_scores_a_silent_record_zero(self):
        metric = matched_filter_metric(np.zeros(50, complex),
                                       np.zeros(8, complex))
        assert np.all(metric == 0.0)

    @pytest.mark.parametrize("burst_dB", [100.0, 120.0, 140.0, 200.0])
    def test_a_preamble_beside_a_far_louder_burst_scores_one(
            self, burst_dB):
        """The running sums round at a scale set by the whole record's
        energy; a preamble 110 dB or more below a burst elsewhere in the
        record fell under that floor and scored 0, with the peak landing in
        the burst. Recomputed on its own stretch it scores 1 at its start."""
        rng = np.random.default_rng(1)
        p = rng.normal(size=500) + 1j * rng.normal(size=500)
        rx = np.zeros(20000, complex)
        rx[:300] = 0.1 * 10 ** (burst_dB / 20) * rng.normal(size=300)
        rx[12000:12500] += 0.1 * p
        metric = matched_filter_metric(rx, p)
        assert int(np.argmax(metric)) == 12000
        assert metric[12000] == pytest.approx(1.0, abs=1e-7)

    def test_matched_filter_metric_equals_the_direct_sum(self):
        """The FFT correlation and running-sum window energy reproduce the
        direct ``|sum r[k+n] conj(p[n])| / sqrt(|p|^2 sum |r[k:k+M]|^2)``,
        including exact zeros over silent stretches after a loud one."""
        rng = np.random.default_rng(4)
        p = rng.normal(size=64) + 1j * rng.normal(size=64)
        rx = np.concatenate([np.zeros(300), 1e4 * rng.normal(size=900),
                             np.zeros(300)]).astype(complex)
        rx[500:564] += 1e4 * p
        m = p.size
        direct = np.array([
            abs(np.sum(rx[k:k + m] * np.conj(p)))
            / np.sqrt(np.sum(abs(p) ** 2) * np.sum(abs(rx[k:k + m]) ** 2))
            if np.any(rx[k:k + m]) else 0.0
            for k in range(rx.size - m + 1)])
        got = matched_filter_metric(rx, p)
        assert np.max(np.abs(got - direct)) < 1e-10
        assert np.all(got[-(300 - m + 1):] == 0.0)
        assert int(np.argmax(got)) == 500


class TestOFDMArgumentValidation:
    def test_negative_cp_len_is_rejected(self):
        # A negative cp_len emitted blocks with no cyclic prefix and mis-framed
        # the demodulator, where an over-long one already raised.
        with pytest.raises(ConfigurationError, match="cp_len"):
            ofdm_modulate(np.ones(16, complex), 8, -4)
        assert ofdm_modulate(np.ones(16, complex), 8, 0).size == 16

    def test_demodulate_negative_cp_len_is_rejected(self):
        # A negative cp reframes the record on an nsc + cp stride and the
        # [:, cp:] slice keeps the last |cp| columns of every block, so
        # demodulation returned the wrong number of garbage symbols where
        # ofdm_modulate already raised for the same value.
        rx = ofdm_modulate(np.ones(16, complex), 8, 2)
        with pytest.raises(ConfigurationError, match="cp_len"):
            ofdm_demodulate(rx, 8, -2)
        assert ofdm_demodulate(rx, 8, 2).size == 16

    def test_estimate_channel_negative_cp_len_is_rejected(self):
        # A negative cp shrinks the frame-length guard and empties the
        # rx[cp:cp + nsc] slice, which reached np.fft as a bare
        # zero-point-FFT ValueError naming nothing the caller passed.
        pilot = np.ones(8, dtype=complex)
        block = ofdm_modulate(pilot, 8, 0)
        with pytest.raises(ConfigurationError, match="cp_len"):
            comms.estimate_channel(block, pilot, 8, -4)
        assert comms.estimate_channel(block, pilot, 8, 0).size == 8

    def test_preamble_unset_rng_draws_the_fixed_pn_sequence(self):
        """``rng=None`` is the fixed sequence both ends of a link rebuild:
        bit-identical to a generator seeded with the package's PN seed, and
        different from any other generator's draw."""
        from uacpy.comms.ofdm import _PREAMBLE_PN_SEED
        default = schmidl_cox_preamble(64, 16)
        assert np.array_equal(default, schmidl_cox_preamble(
            64, 16, rng=np.random.default_rng(_PREAMBLE_PN_SEED)))
        assert not np.array_equal(default, schmidl_cox_preamble(
            64, 16, rng=np.random.default_rng(7)))

    def test_preamble_draws_from_the_generator_it_is_given(self):
        a = schmidl_cox_preamble(64, 16, rng=np.random.default_rng(7))
        b = schmidl_cox_preamble(64, 16, rng=np.random.default_rng(7))
        assert np.array_equal(a, b)

    @pytest.mark.parametrize("rng", [7, np.random.PCG64(7)])
    def test_preamble_refuses_an_rng_that_is_not_a_generator(self, rng):
        with pytest.raises(ConfigurationError,
                           match=r"schmidl_cox_preamble: rng must be a "
                                 r"numpy\.random\.Generator or None; got "):
            schmidl_cox_preamble(64, 16, rng=rng)

    def test_preamble_negative_cp_len_is_rejected(self):
        # A negative cp makes ofdm_symbol's t[n_sc - cp:] slice empty, so
        # the training symbol went out with no cyclic prefix, silently.
        with pytest.raises(ConfigurationError, match="cp_len"):
            schmidl_cox_preamble(8, -4)
        assert schmidl_cox_preamble(8, 2).size == 10

    def test_ofdm_symbol_negative_cp_len_is_rejected(self):
        from uacpy.comms.ofdm import ofdm_symbol
        freq = np.ones(8, dtype=complex)
        with pytest.raises(ConfigurationError, match="cp_len"):
            ofdm_symbol(freq, 8, -4)
        assert ofdm_symbol(freq, 8, 2).size == 10

    @pytest.mark.parametrize('n_values', [4, 7, 9, 16])
    def test_ofdm_symbol_refuses_a_spectrum_of_another_length(self, n_values):
        """A 4-value spectrum came back as 4 samples with no prefix, a
        16-value one as 26; one block is exactly n_subcarriers
        values, and the 8 that are accepted give 8 + cp samples."""
        from uacpy.comms.ofdm import ofdm_symbol
        with pytest.raises(ConfigurationError,
                           match=r"ofdm_symbol: subcarrier_values must hold "
                                 r"the n_subcarriers = 8"):
            ofdm_symbol(np.ones(n_values, complex), 8, 2)
        with pytest.raises(ConfigurationError, match="ofdm_symbol"):
            ofdm_symbol(np.ones((2, 8), complex), 8, 2)

    def test_channel_longer_than_the_transform_is_rejected(self):
        x = ofdm_modulate(np.ones(16, complex), 8, 2)
        with pytest.raises(ConfigurationError, match="taps"):
            ofdm_demodulate(x, 8, 2, channel=np.ones(9))
        assert ofdm_demodulate(x, 8, 2, channel=np.ones(8)).size == 16

    def test_mmse_equalizer_rejects_a_channel_longer_than_rx(self):
        # np.fft.fft(h, rx.size) truncated h and equalized a channel the
        # caller never described.
        with pytest.raises(ConfigurationError, match="taps"):
            mmse_equalizer(np.ones(16, complex), np.ones(17), 10.0)
        assert mmse_equalizer(np.ones(16, complex), np.ones(16), 10.0).size == 16


class TestSymbolSyncIsScaleInvariant:
    """The Gardner timing-error detector divides by the record's mean power to
    put its error at O(1); the numerator scales as amplitude**2, so that
    normalization is exact only while nothing absolute is added to it. With a
    fixed floor the loop gain fell away with the signal below ~1e-6 amplitude,
    the correction went to zero, and the loop silently stopped adapting —
    degenerating into a fixed-stride decimator on any record carrying
    realistic propagation loss.

    ``symbol_sync`` is homogeneous of degree one in its input, so scaling the
    record must scale the output and nothing else. That is checkable without a
    correct absolute timing reference: it compares the function against
    itself."""

    SPS = 4
    SCALES = [1e6, 1.0, 1e-3, 1e-6, 1e-8, 1e-12, 1e-18]

    def _waveform(self, seed=5, n_bits=400):
        rng = np.random.default_rng(seed)
        sym = Modulator("qpsk").modulate(rng.integers(0, 2, n_bits))
        return phy_matched_filter(pulse_shape(sym, sps=self.SPS), sps=self.SPS)

    @pytest.mark.parametrize("amplitude", SCALES)
    def test_recovered_symbols_scale_with_the_record(self, amplitude):
        wave = self._waveform()
        base = symbol_sync(wave, sps=self.SPS)
        got = symbol_sync(wave * amplitude, sps=self.SPS) / amplitude
        assert got.size == base.size
        assert np.abs(got - base).max() < 1e-12

    def test_a_silent_record_stays_finite(self):
        # No timing information at all: the detector's numerator is zero too,
        # so the loop must coast rather than divide by zero.
        out = symbol_sync(np.zeros(200, dtype=complex), sps=self.SPS)
        assert out.size > 0
        assert np.all(np.isfinite(out))
        assert np.all(out == 0.0)


class TestDPSKOrderValidation:
    """``bits_per_symbol`` is ``floor(log2(M))``, so a non-power-of-two M
    modulates onto only ``2**floor(log2(M))`` of the M phases (M = 12 uses 8
    phases spaced 2*pi/12) and M <= 1 divides by zero. ``fsk_modulate`` has
    made this check all along."""

    @pytest.mark.parametrize("M", [0, 1, 3, 12])
    def test_non_power_of_two_order_is_rejected(self, M):
        with pytest.raises(ConfigurationError, match="power of two"):
            dpsk_modulate(np.array([0, 1, 1, 0]), f'dpsk{M}')
        with pytest.raises(ConfigurationError, match="power of two"):
            dpsk_demodulate(np.ones(4, complex), f'dpsk{M}')

    @pytest.mark.parametrize("M", [2, 4, 8])
    def test_power_of_two_orders_round_trip(self, M):
        rng = np.random.default_rng(1)
        bits = rng.integers(0, 2, int(np.log2(M)) * 40)
        out = dpsk_demodulate(dpsk_modulate(bits, f'dpsk{M}'), f'dpsk{M}')
        assert np.array_equal(bits, out[: bits.size])

    @pytest.mark.parametrize("scheme", [2, 'dbpsk', 'qpsk', 'dpsk', 'DPSK-2'])
    def test_a_scheme_that_is_not_a_dpsk_name_is_refused(self, scheme):
        """The order is named as psk_qam_modulate names its schemes,
        'dpsk' and M; a bare order or another family's name is refused."""
        with pytest.raises(ConfigurationError,
                           match=r"^dpsk_modulate: scheme=.* is not a DPSK "
                                 r"scheme name"):
            dpsk_modulate(np.array([0, 1, 1, 0]), scheme)
        assert comms.ber_theory('dpsk2', 7.0) == pytest.approx(
            0.5 * np.exp(-10 ** 0.7))


class TestFadingTapsRefusesNonFiniteDoppler:
    """``doppler_shift_max < 0`` is False for NaN, so a NaN Doppler produced all-NaN
    taps; ``|f| <= inf`` is all-True, so an infinite one silently disabled the
    low-pass and returned unfiltered white noise that looks like a plausible
    fading process. The guard is the negated admissible condition plus
    ``isfinite``, which is what the six siblings in this package write."""

    @pytest.mark.parametrize('bad', [-1.0, float('nan'), float('inf')])
    def test_a_negative_or_non_finite_doppler_raises(self, bad):
        with pytest.raises(ConfigurationError, match='doppler_shift_max'):
            comms.fading_taps(2, 64, doppler_shift_max=bad, sample_rate=1000.0,
                              rng=np.random.default_rng(0))

    @pytest.mark.parametrize('good', [0.0, 5.0])
    def test_the_admissible_boundary_and_above_it_are_accepted(self, good):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            taps = comms.fading_taps(2, 64, doppler_shift_max=good,
                                     sample_rate=1000.0,
                                     rng=np.random.default_rng(0))
        assert taps.shape == (2, 64)
        assert np.all(np.isfinite(taps))

    def test_a_zero_doppler_holds_each_tap_constant(self):
        """The negative control for the boundary: 0 is the documented static
        limit, so it must stay admissible and produce a constant gain."""
        taps = comms.fading_taps(2, 64, doppler_shift_max=0.0, sample_rate=1000.0,
                                 rng=np.random.default_rng(0))
        assert np.allclose(taps, taps[:, :1])


class TestJanusHopSequenceIsValidated:
    """A JANUS band holds 13 slot pairs and the modulator reads 176 hop
    indices. A short sequence raised a bare ``IndexError``; an out-of-range
    index placed its chip at ``freq_min + (2k + bit)*FSw``, outside the band the
    receiver searches, and returned a full-length waveform with no
    diagnostic — the quieter of the two."""

    BITS = np.zeros(64, dtype=int)

    def test_a_short_sequence_names_the_chip_count(self):
        with pytest.raises(
                ConfigurationError,
                match='hop_sequence must be a 1-D sequence of at least 176 hop indices') as exc:
            comms.janus_modulate(self.BITS, sample_rate=48000.0, hop_sequence=np.arange(10))
        message = str(exc.value)
        assert 'janus_modulate' in message and '176' in message

    @pytest.mark.parametrize('max_index', [13, 99, 175])
    def test_an_out_of_range_hop_index_is_refused(self, max_index):
        seq = np.arange(176) % (max_index + 1)
        with pytest.raises(ConfigurationError, match='0..12'):
            comms.janus_modulate(self.BITS, sample_rate=48000.0, hop_sequence=seq)

    def test_the_largest_admissible_index_is_accepted(self):
        # Both sides of the range boundary: 12 is in the band, 13 is not.
        seq = np.full(176, 12)
        waveform = comms.janus_modulate(self.BITS, sample_rate=48000.0, hop_sequence=seq)
        assert waveform.size == 52800
        with pytest.raises(ConfigurationError,
                           match=r'hop_sequence hop indices must be in 0\.\.12'):
            comms.janus_modulate(self.BITS, sample_rate=48000.0, hop_sequence=np.full(176, 13))

    def test_an_admissible_sequence_stays_inside_the_band(self):
        from uacpy.comms.janus import (BW_INITIAL, FC_INITIAL, _band_params,
                                       _tone_freq)
        freq_min, fsw = _band_params(FC_INITIAL, BW_INITIAL)
        tones = [_tone_freq(k, b, freq_min, fsw)
                 for k in range(13) for b in (0, 1)]
        assert min(tones) >= freq_min
        assert max(tones) < freq_min + BW_INITIAL

    @pytest.mark.parametrize('entry', ['janus_detect', 'janus_demodulate'])
    def test_the_receiver_entry_points_carry_the_same_guard(self, entry):
        call = getattr(comms, entry)
        with pytest.raises(ConfigurationError, match='0..12'):
            call(np.zeros(52800), 48000.0, hop_sequence=np.full(176, 99))


class TestOfdmAndPhyCountGuards:
    """``n_subcarriers`` is the FFT length of one OFDM block, so every entry
    point divides or reshapes by it: zero reached ``%`` as ``integer modulo by
    zero`` and a negative value reached ``np.fft`` as ``negative dimensions are
    not allowed``. ``rrc_filter`` divided its time axis by ``sps`` and returned
    ``[nan]`` at 0 and ``[]`` at -2, both of which convolve without
    complaint."""

    SYMBOLS = np.ones(16, dtype=complex)
    RX = np.ones(256, dtype=complex)

    @pytest.mark.parametrize('bad', [0, -4])
    @pytest.mark.parametrize('name', ['ofdm_modulate', 'ofdm_demodulate',
                                      'schmidl_cox_preamble',
                                      'schmidl_cox_sync'])
    def test_every_ofdm_entry_point_refuses_a_bad_subcarrier_count(
            self, name, bad):
        from uacpy.comms import ofdm
        calls = {
            'ofdm_modulate': lambda n: ofdm.ofdm_modulate(self.SYMBOLS, n, 0),
            'ofdm_demodulate': lambda n: ofdm.ofdm_demodulate(self.RX, n, 0),
            'schmidl_cox_preamble': lambda n: ofdm.schmidl_cox_preamble(n, 0),
            'schmidl_cox_sync': lambda n: ofdm.schmidl_cox_sync(self.RX, n),
        }
        with pytest.raises(ConfigurationError, match='n_subcarriers'):
            calls[name](bad)

    def test_one_subcarrier_is_the_admissible_boundary(self):
        from uacpy.comms import ofdm
        out = ofdm.ofdm_modulate(self.SYMBOLS, 1, 0)
        assert out.size == self.SYMBOLS.size
        with pytest.raises(ConfigurationError,
                           match='n_subcarriers must be >= 1'):
            ofdm.ofdm_modulate(self.SYMBOLS, 0, 0)

    @pytest.mark.parametrize('bad', [0, -2])
    def test_rrc_filter_refuses_a_bad_samples_per_symbol(self, bad):
        from uacpy.comms.phy import rrc_filter
        with pytest.raises(ConfigurationError, match='sps'):
            rrc_filter(bad, 0.25, 8)

    def test_one_sample_per_symbol_is_the_admissible_boundary(self):
        from uacpy.comms.phy import rrc_filter
        taps = rrc_filter(1, 0.25, 8)
        assert taps.size == 9 and np.all(np.isfinite(taps))

    @pytest.mark.parametrize('kwargs', [{'damping': 0.0}, {'damping': -1.0},
                                        {'loop_bw': 0.0},
                                        {'loop_bw': float('nan')}])
    def test_symbol_sync_refuses_a_dead_loop(self, kwargs):
        from uacpy.comms.sync import symbol_sync
        with pytest.raises(
                ConfigurationError,
                match='symbol_sync: (damping|loop_bw) must be > 0 and finite'):
            symbol_sync(self.RX, 4, **kwargs)

    def test_the_documented_loop_defaults_are_accepted(self):
        from uacpy.comms.sync import symbol_sync
        out = symbol_sync(self.RX, 4)
        assert out.size > 0 and np.all(np.isfinite(out))


class TestPacketAndLinkResultCompareByValue:
    """``JanusPacket`` and ``LinkResult`` carry ndarray fields, so a generated
    ``__eq__`` puts an array inside ``bool()`` and raises "The truth value of
    an array with more than one element is ambiguous" — which made the first
    assertion a codec user writes,
    ``JanusPacket.from_bits(p.to_bits())[0] == p``, impossible to write."""

    def test_the_codec_round_trip_can_be_asserted(self):
        packet = comms.JanusPacket(class_id=16, app_type=3,
                                   app_data=np.arange(34) % 2)
        assert comms.JanusPacket.from_bits(packet.to_bits())[0] == packet

    def test_two_default_packets_are_equal(self):
        assert comms.JanusPacket() == comms.JanusPacket()

    @pytest.mark.parametrize('field, value', [
        ('class_id', 17), ('app_type', 4), ('mobility', 1),
        ('schedule', 1), ('tx_rx', 0), ('forward', 1),
    ])
    def test_a_difference_in_any_scalar_field_compares_unequal(self, field,
                                                               value):
        other = comms.JanusPacket(**{field: value})
        assert comms.JanusPacket() != other

    def test_a_difference_in_the_array_field_compares_unequal(self):
        a = comms.JanusPacket(app_data=np.zeros(34, dtype=int))
        b = comms.JanusPacket(app_data=np.zeros(34, dtype=int))
        b.app_data[7] = 1
        assert a != b

    def test_a_packet_is_not_equal_to_an_unrelated_object(self):
        assert comms.JanusPacket() != 3
        assert comms.JanusPacket() != 'JanusPacket()'

    def test_link_results_compare_field_wise(self):
        from uacpy.comms.link import LinkResult
        args = (0.1, 0.2, 'qpsk', 5.0, np.ones(4, dtype=complex),
                np.ones(4, dtype=complex))
        assert LinkResult(*args) == LinkResult(*args)
        other = LinkResult(0.1, 0.2, 'qpsk', 5.0,
                           np.ones(4, dtype=complex),
                           np.zeros(4, dtype=complex))
        assert LinkResult(*args) != other

    def test_a_link_result_mse_of_none_differs_from_an_array(self):
        from uacpy.comms.link import LinkResult
        args = (0.1, 0.2, 'qpsk', 5.0, np.ones(4, dtype=complex),
                np.ones(4, dtype=complex))
        assert LinkResult(*args, mse=None) != LinkResult(*args,
                                                         mse=np.zeros(4))
        assert (LinkResult(*args, mse=np.zeros(4))
                == LinkResult(*args, mse=np.zeros(4)))

    @pytest.mark.parametrize('cls_and_args', ['packet', 'link'])
    def test_neither_is_hashable(self, cls_and_args):
        """Both hold mutable ndarrays, so neither may be a dict key or a set
        member: a hash that changes when ``app_data`` is written to silently
        loses the entry.

        Python gives this for free — a class defining ``__eq__`` in its body
        gets ``__hash__ = None`` — so this pins the *contract*, not the
        mechanism. It bites on the two ways the contract can be taken away:
        an explicit ``__hash__`` added to the class, or ``__eq__`` moved out
        of the body."""
        from uacpy.comms.link import LinkResult
        obj = (comms.JanusPacket() if cls_and_args == 'packet'
               else LinkResult(0.1, 0.2, 'qpsk', 5.0,
                               np.ones(4, dtype=complex),
                               np.ones(4, dtype=complex)))
        with pytest.raises(TypeError, match='unhashable'):
            hash(obj)


class TestTheTwoViterbiDecodersAgree:
    """``janus.janus_decode`` reaches the packet bits through
    ``coding.viterbi_decode``, and these pin the parameters that make that
    the right decoder for the JANUS code.

    They were written when ``janus`` carried a specialised K=9 twin with its
    own precomputed trellis, and the two implementations agreed bit-for-bit
    here; that agreement is why the twin could be replaced by a call. What is
    left to pin is the wiring, and it is a real constraint rather than a
    tautology: the CMRE reference applies its generators in *reversed*
    register bit-order, so it is the reversed pair — not ``(0o657, 0o435)`` —
    that lines the generic trellis up with JANUS, and the companion test below
    shows the forward pair decoding to different bits.
    """

    @staticmethod
    def _generic_decode(symbols144):
        from uacpy.comms.janus import (_CONV_K, _G_HI, _G_LO, _N_CODED,
                                       _interleave_perm)
        perm = _interleave_perm()
        deinterleaved = np.empty(_N_CODED, dtype=int)
        deinterleaved[perm] = np.asarray(symbols144, dtype=int).ravel()
        return comms.viterbi_decode(deinterleaved, [_G_HI, _G_LO], _CONV_K)

    @staticmethod
    def _generic_encode(bits64, polys=None):
        from uacpy.comms.janus import (_CONV_K, _G_HI, _G_LO,
                                       _interleave_perm)
        if polys is None:
            polys = (_G_HI, _G_LO)
        return comms.conv_encode(np.asarray(bits64, dtype=int).ravel(),
                                 polys, _CONV_K)[_interleave_perm()]

    def test_the_generic_encoder_matches_janus_encode(self):
        """The encode side of the same wiring. ``janus_encode`` is
        ``conv_encode`` at K=9 with the reversed generators, followed by the
        depth-13 JANUS interleaver; nothing pinned that before, and the
        interleaver is the one piece JANUS does not share."""
        rng = np.random.default_rng(4242)
        for _ in range(50):
            bits = rng.integers(0, 2, 64)
            np.testing.assert_array_equal(comms.janus_encode(bits),
                                          self._generic_encode(bits))

    def test_the_forward_generators_do_not_reproduce_janus_encode(self):
        """Negative control for the encode side: the bit-order convention is
        load-bearing, so the forward CMRE pair must NOT agree."""
        bits = np.random.default_rng(5).integers(0, 2, 64)
        forward = self._generic_encode(bits, polys=(0o657, 0o435))
        assert not np.array_equal(comms.janus_encode(bits), forward)

    def test_the_interleaver_is_load_bearing_on_the_encode_side(self):
        """Without the depth-13 permutation the coded stream is a different
        144-symbol word, so the agreement above is not an artefact of the
        interleaver being a no-op."""
        from uacpy.comms.janus import _CONV_K, _G_HI, _G_LO
        bits = np.random.default_rng(6).integers(0, 2, 64)
        unpermuted = comms.conv_encode(bits, (_G_HI, _G_LO), _CONV_K)
        assert not np.array_equal(comms.janus_encode(bits), unpermuted)

    @pytest.mark.parametrize('n_errors', [0, 1, 3, 6, 10, 18])
    def test_the_generic_decoder_matches_janus_decode(self, n_errors):
        rng = np.random.default_rng(1000 + n_errors)
        for _ in range(25):
            bits = rng.integers(0, 2, 64)
            symbols = comms.janus_encode(bits)
            if n_errors:
                idx = rng.choice(symbols.size, size=n_errors, replace=False)
                symbols = symbols.copy()
                symbols[idx] ^= 1
            specialised = comms.janus_decode(symbols)
            generic = self._generic_decode(symbols)[:64]
            np.testing.assert_array_equal(generic, specialised)

    def test_they_agree_even_where_both_are_wrong(self):
        """18 errors in 144 symbols is past the code's correction capability,
        so this pins that the two make the *same* mistake — which is what a
        mirror obligation is for."""
        rng = np.random.default_rng(99)
        bits = rng.integers(0, 2, 64)
        symbols = comms.janus_encode(bits).copy()
        symbols[rng.choice(symbols.size, size=18, replace=False)] ^= 1
        specialised = comms.janus_decode(symbols)
        assert not np.array_equal(specialised, bits)     # both are wrong
        np.testing.assert_array_equal(self._generic_decode(symbols)[:64],
                                      specialised)

    def test_the_generators_the_equivalence_needs_are_the_reversed_ones(self):
        """The negative control: the equivalence is specific to the reversed
        masks, so feeding the generic decoder the forward generators must
        *not* reproduce janus_decode."""
        rng = np.random.default_rng(7)
        bits = rng.integers(0, 2, 64)
        symbols = comms.janus_encode(bits)
        from uacpy.comms.janus import _CONV_K, _N_CODED, _interleave_perm
        perm = _interleave_perm()
        deinterleaved = np.empty(_N_CODED, dtype=int)
        deinterleaved[perm] = symbols
        forward = comms.viterbi_decode(deinterleaved, [0o657, 0o435],
                                       _CONV_K)[:64]
        assert not np.array_equal(forward, bits)


class TestTheDefaultReceiverRecoversPhaseGainAndTiming:
    """Without an equaliser the known preamble still fixes carrier phase and
    gain, and the timing loop pulls in within the preamble: a record delayed
    by a fraction of a sample at 2.5x amplitude decoded 16-QAM at BER 0.44 /
    0.25 with the preamble detected and no warning."""

    FS, FC, SPS = 96000.0, 24000.0, 8

    def _roundtrip(self, delay_samples, amplitude, modulation='16qam', n_bits=4 * 400):
        from uacpy.acoustic_signal.channel import fractional_delay_taps
        rng = np.random.default_rng(3)
        bits = rng.integers(0, 2, n_bits)
        tx = comms.Transmitter(modulation, preamble=64)
        wav = tx.transmit_passband(bits, sample_rate=self.FS, fc=self.FC, sps=self.SPS)
        whole, frac = int(np.floor(delay_samples)), delay_samples - int(np.floor(delay_samples))
        rxsig = amplitude * np.convolve(np.concatenate([np.zeros(whole), wav]),
                                        fractional_delay_taps(frac))
        rx = comms.CommsReceiver(modulation, preamble=64)
        out = rx.receive_passband(rxsig, self.FS, self.FC, sps=self.SPS)
        n = min(out.size, bits.size)
        return float(np.mean(out[:n] != bits[:n]))

    def test_a_fractional_sample_delay_and_a_gain_decode_cleanly(self):
        assert self._roundtrip(0.7, 2.5) == 0.0
        assert self._roundtrip(0.7, 0.5, modulation='qpsk') == 0.0

    def test_the_timing_loop_pulls_in_from_a_quarter_symbol_within_the_preamble(self):
        """Measured on the loop itself: 16-QAM symbols pulse-shaped, shifted a
        quarter symbol (2 of 8 samples), matched-filtered and re-synchronised.
        The loop constants are per symbol; applying the correction in samples
        unscaled left the gain sps times too small, and pull-in took ~380
        symbols — far past a 64-symbol preamble. Scaled, ~50."""
        from uacpy.comms.phy import pulse_shape, rrc_matched_filter
        from uacpy.comms.sync import symbol_sync
        from uacpy.comms.constellations import slicer
        rng = np.random.default_rng(7)
        mod = comms.Modulator('16qam')
        bits = rng.integers(0, 2, 4 * 600)
        symbols = mod.modulate(bits)
        sps, span = 8, 8
        bb = pulse_shape(symbols, sps, 0.25, span)
        bb = np.concatenate([np.zeros(2, dtype=complex), bb])       # quarter-symbol late
        mf = rrc_matched_filter(bb, sps, 0.25, span)
        rec = symbol_sync(mf, sps, loop_bw=0.005, start=span * sps)
        n = min(rec.size, symbols.size)
        gain = np.vdot(symbols[300:n], rec[300:n]) / np.vdot(symbols[300:n], symbols[300:n])
        wrong = slicer(rec[:n] / gain, mod.constellation) != symbols[:n]
        settled = int(np.flatnonzero(wrong).max()) + 1 if wrong.any() else 0
        assert settled < 100, f"loop still wrong at symbol {settled}"

    def test_the_locked_loop_sits_a_fraction_of_a_sample_late(self):
        """The docstring's steady-state claim, measured. The Gardner detector
        driving a 2-point linear interpolator settles slightly LATE — about
        0.06-0.11 sample at sps=8 — and this is there even when the loop
        starts exactly on the symbol grid, so it is not a pull-in residual.
        The docstring states where the loop comes to rest, not only a
        pull-in figure."""
        import uacpy.comms.sync as sync_module
        from uacpy.comms.phy import pulse_shape, rrc_matched_filter
        from uacpy.comms.sync import symbol_sync
        sps, span, rolloff = 8, 8, 0.25
        rng = np.random.default_rng(7)
        mod = comms.Modulator('16qam')
        symbols = mod.modulate(rng.integers(0, 2, 4 * 1500))
        mf = rrc_matched_filter(pulse_shape(symbols, sps, rolloff, span),
                                sps, rolloff, span)

        # Record the on-time interpolation instant of every symbol. The loop
        # calls _interp twice per symbol, on-time first then mid-symbol.
        positions, call = [], [0]
        real_interp = sync_module._interp

        def spy(x, idx):
            if call[0] % 2 == 0:
                positions.append(float(idx))
            call[0] += 1
            return real_interp(x, idx)

        sync_module._interp = spy
        try:
            symbol_sync(mf, sps, loop_bw=0.005, start=span * sps)
        finally:
            sync_module._interp = real_interp
        assert positions, "the loop does not route through sync._interp"

        pos = np.asarray(positions)
        residual = pos - (span * sps + np.arange(pos.size) * sps)
        assert abs(residual[0]) < 1e-12          # started on the grid
        tail = residual[1000:1400]
        assert 0.02 < tail.mean() < 0.25, (
            f"steady-state timing offset is {tail.mean():+.4f} sample; the "
            f"docstring states the locked loop sits ~0.06-0.11 sample late")
        assert tail.std() < 0.15, (
            f"steady-state jitter is {tail.std():.4f} sample rms; the "
            f"docstring states ~0.07")

    def test_an_lms_equalizer_with_a_short_preamble_is_announced(self):
        with recorded_warnings() as rec:
            comms.CommsReceiver('16qam', equalizer=comms.DFE(n_ff=12, n_fb=6), preamble=64)
        msgs = [str(w.message) for w in rec if 'training symbols' in str(w.message)]
        assert len(msgs) == 1 and '360' in msgs[0], msgs
        with recorded_warnings() as rec:
            comms.CommsReceiver('16qam', equalizer=comms.DFE(n_ff=12, n_fb=6, forget=0.997),
                                preamble=64)
        assert not [w for w in rec if 'training symbols' in str(w.message)]


def test_default_preamble_and_ofdm_pilot_come_from_their_fixed_seeds():
    # The seeds are the contract between the two ends of a link: each end
    # regenerates the preamble (0xC0FFEE) and the pilot (0xACE0FDA) from the
    # seed and correlates against exactly these symbols. The preamble is in
    # the link's own constellation; the OFDM pilot is QPSK for every data
    # constellation, constant-modulus so no subcarrier's estimate is noisier.
    from uacpy.comms.constellations import Modulator
    from uacpy.comms.transceiver import (
        CommsReceiver, OFDMReceiver, OFDMTransmitter, Transmitter,
    )
    cases = [
        ("qpsk", 64, 0xC0FFEE, Transmitter("qpsk").preamble),
        ("8psk", 32, 0xC0FFEE, CommsReceiver("8psk", preamble=32).preamble),
        ("qpsk", 64, 0xACE0FDA,
         OFDMTransmitter("16qam", n_subcarriers=64, cp_len=8).pilot_values),
        ("qpsk", 128, 0xACE0FDA,
         OFDMReceiver("qpsk", n_subcarriers=128, cp_len=8).pilot_values),
    ]
    for scheme, n, seed, got in cases:
        mod = Modulator(scheme)
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, n * mod.bits_per_symbol)
        assert np.array_equal(got, mod.modulate(bits))


class TestChannelTapsDriveTheLinkHarness:
    """A ``ChannelTaps`` from ``Arrivals.channel_taps`` is a ``channel=``."""

    @staticmethod
    def _arrivals():
        from uacpy.core.results import Arrivals
        return Arrivals(
            arrivals=[{'delay': 0.5, 'amplitude': 1.0, 'phase': 0.0},
                      {'delay': 0.5 + 2e-3, 'amplitude': 0.5, 'phase': np.pi}],
            receiver_depths=[50.0], receiver_ranges=[1000.0],
            model='Test', frequencies=1000.0)

    @pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
    def test_simulate_link_aligns_the_tuple_on_its_zero_delay_tap(self,
                                                                  scheme):
        """The raised-cosine taps open ``span/2`` symbols before the arrival
        (``delays[0] = -span/(2 symbol_rate)``). A ChannelTaps carries that
        origin, so a single arrival decodes without error and without an
        equalizer; the bare tap array carries no origin, so the caller's
        alignment stands and the same taps land ``span/2`` symbols off."""
        from uacpy.core.results import Arrivals
        one = Arrivals(
            arrivals=[{'delay': 0.5, 'amplitude': 1.0, 'phase': 0.0}],
            receiver_depths=[50.0], receiver_ranges=[1000.0],
            model='Test', frequencies=1000.0)
        ct = one.channel_taps(1000.0, fc=1000.0)
        assert ct.delays[0] == pytest.approx(-4e-3)
        aligned = comms.simulate_link(scheme, 60.0, 4000, channel=ct,
                                      rng=np.random.default_rng(7))
        bare = comms.simulate_link(scheme, 60.0, 4000, channel=ct.taps,
                                   rng=np.random.default_rng(7))
        assert aligned.ber == 0.0
        assert bare.ber > 0.3

    def test_simulate_link_feels_the_two_path_channel(self):
        ct = self._arrivals().channel_taps(1000.0, fc=1000.0)
        a = comms.simulate_link('qpsk', 12.0, 4000, channel=ct,
                                rng=np.random.default_rng(7))
        # The half-amplitude echo two symbols late costs bits, but the
        # decisions are aligned with the symbols they decide.
        assert 0.0 < a.ber < 0.1

    @pytest.mark.parametrize("scheme, channel", [
        ("16qam", [0.5]),
        ("16qam", [0.3 * np.exp(1j)]),
        ("64qam", [2.0]),
        ("bpsk", [0.5j]),
    ])
    def test_without_an_equalizer_a_flat_channel_gain_is_removed(
            self, scheme, channel):
        """A QAM slicer needs the constellation's own scale and a PSK one its
        own phase; a flat channel moves both, and the known training symbols
        give its least-squares complex gain back."""
        r = comms.simulate_link(scheme, 20.0, 8000, channel=channel,
                                rng=np.random.default_rng(1))
        assert r.ber == 0.0

    def test_without_an_equalizer_a_carrier_phase_off_the_cycle_is_removed(
            self):
        """One arrival at 0.500013 s on a 12 kHz carrier: fc·τ = 6000.156, so
        the baseband tap carries a -56° rotation that an integer fc·τ (as in
        the fixtures above) would hide."""
        from uacpy.core.results import Arrivals
        one = Arrivals(
            arrivals=[{'delay': 0.500013, 'amplitude': 0.3, 'phase': 0.0}],
            receiver_depths=[50.0], receiver_ranges=[1000.0],
            model='Test', frequencies=12000.0)
        ct = one.channel_taps(1000.0, fc=12000.0)
        k = int(np.argmin(np.abs(ct.delays)))
        assert abs(np.angle(ct.taps[k], deg=True) + 56.2) < 0.5
        r = comms.simulate_link('16qam', 20.0, 8000, channel=ct,
                                rng=np.random.default_rng(1))
        assert r.ber == 0.0

    def test_with_no_channel_the_symbols_are_sliced_as_received(self):
        """The AWGN baseline is the transmitted symbols plus the drawn noise,
        with no gain fitted where no channel was applied."""
        a = comms.simulate_link('16qam', 8.0, 8000,
                                rng=np.random.default_rng(4))
        rng = np.random.default_rng(4)
        tx = comms.Modulator('16qam').modulate(rng.integers(0, 2, 8000))
        snr_dB = comms.ebn0_to_snr_dB(8.0, bits_per_symbol=4,
                                      symbol_rate=1.0, sample_rate=1.0)
        np.testing.assert_array_equal(a.rx_symbols,
                                      comms.awgn(tx, snr_dB, rng=rng))

    @staticmethod
    def _hand_built_taps():
        from uacpy.comms.channel import ChannelTaps
        return ChannelTaps(taps=np.array([0.1, 1.0, 0.3 + 0.2j]),
                           delays=np.array([-1e-3, 0.0, 1e-3]),
                           symbol_rate=1000.0, fc=12000.0, sps=1,
                           first_arrival=1.0)

    def test_the_repr_is_a_one_line_summary(self):
        text = repr(self._hand_built_taps())
        assert text == ("ChannelTaps(taps 3 complex, delays [-0.001, 0, "
                        "0.001] s, symbol_rate=1000 Hz, fc=12000 Hz, sps=1, "
                        "first_arrival=1 s)")
        assert '\n' not in text and 'array' not in text

    def test_every_channel_consumer_takes_the_whole_tuple(self):
        """``apply_channel``, ``subcarrier_response``, ``ofdm_demodulate``
        and ``mmse_equalizer`` read a ``ChannelTaps`` as its ``.taps``."""
        ct = self._hand_built_taps()
        x = np.random.default_rng(2).standard_normal(64) + 0j
        np.testing.assert_array_equal(comms.apply_channel(x, ct),
                                      comms.apply_channel(x, ct.taps))
        np.testing.assert_array_equal(comms.subcarrier_response(ct, 64),
                                      comms.subcarrier_response(ct.taps, 64))
        np.testing.assert_array_equal(mmse_equalizer(x, ct, 10.0),
                                      mmse_equalizer(x, ct.taps, 10.0))

    def test_ofdm_decodes_16qam_through_the_tuple(self):
        ct = self._hand_built_taps()
        nsc, cp = 64, 8
        mod = comms.Modulator('16qam')
        bits = np.random.default_rng(3).integers(0, 2, 4 * nsc * 4)
        sym = mod.modulate(bits)
        tx = ofdm_modulate(sym, nsc, cp)
        rx = comms.apply_channel(tx, ct)[: tx.size]
        out = ofdm_demodulate(rx, nsc, cp, channel=ct)
        np.testing.assert_allclose(out, sym, atol=1e-9)
        np.testing.assert_array_equal(mod.demodulate(out), bits)

    def test_simulate_link_refuses_taps_spaced_finer_than_a_symbol(self):
        arr = self._arrivals()
        two = arr.channel_taps(1000.0, fc=1000.0, sps=2)
        one = arr.channel_taps(1000.0, fc=1000.0, sps=1)
        with pytest.raises(ConfigurationError, match="sps=2"):
            comms.simulate_link('qpsk', 12.0, 400, channel=two)
        comms.simulate_link('qpsk', 12.0, 400, channel=one)

    def test_rrc_pulse_on_the_grid_is_rrc_filter_before_normalisation(self):
        from uacpy.comms.phy import rrc_pulse, rrc_filter
        for sps, rolloff, span in [(4, 0.25, 8), (8, 0.0, 6), (2, 1.0, 4),
                                   (5, 0.5, 3)]:
            n = span * sps
            g = rrc_pulse((np.arange(n + 1) - n / 2) / sps, rolloff)
            assert np.allclose(g / np.sqrt(np.sum(g ** 2)),
                               rrc_filter(sps, rolloff, span), atol=1e-14)
        # The removable singularity at |t| = 1/(4 beta) takes its limit, not
        # a division by zero, off the grid too.
        assert np.isfinite(rrc_pulse(1 / (4 * 0.25), 0.25))
        assert np.isfinite(rrc_pulse(1 / (4 * 0.25) + 1e-9, 0.25))
        assert rrc_pulse(0.0, 0.25) == pytest.approx(
            1 - 0.25 + 4 * 0.25 / np.pi)

    def test_rc_pulse_is_nyquist_with_a_finite_pole(self):
        from uacpy.comms.phy import rc_pulse, rrc_filter
        assert rc_pulse(0.0, 0.25) == 1.0
        assert np.allclose(rc_pulse(np.arange(1, 6), 0.25), 0.0, atol=1e-15)
        assert np.allclose(rc_pulse(-np.arange(1, 6), 0.35), 0.0, atol=1e-15)
        pole = 1 / (2 * 0.25)
        assert rc_pulse(pole, 0.25) == pytest.approx(
            (np.pi / 4) * np.sinc(pole))
        assert np.isfinite(rc_pulse(pole + 1e-9, 0.25))
        assert rc_pulse(0.5, 0.0) == pytest.approx(np.sinc(0.5))
        # It is the root-raised-cosine convolved with itself, sampled.
        sps, span = 16, 8
        g = rrc_filter(sps, 0.25, span)
        full = np.convolve(g, g)
        centre = span * sps
        t = np.arange(-3, 4) * 0.5
        assert np.allclose(full[centre + (t * sps).astype(int)],
                           rc_pulse(t, 0.25), atol=2e-3)
        with pytest.raises(ConfigurationError, match="rolloff"):
            rc_pulse(0.3, 1.5)

    @pytest.mark.requires_binary
    def test_the_carrier_rotation_matches_the_passband_synthesis(self):
        """The tap rotation ``exp(-i 2 pi f_c tau)`` is the one the
        package's own time-domain synthesis (``delayandsum``, analytic
        signal, ``exp(+i omega t)``) produces once its passband output is
        mixed down with the same carrier. The geometry puts the bounce
        cluster at ``frac(2 f_c dtau) ~ 0.5``, so the conjugate rotation
        turns the bounce taps by ~pi and the correlation with the passband
        route falls to ~0.5 at ~-100 deg; the pins below then fail."""
        import warnings
        from uacpy.models import Bellhop
        from uacpy.core.run_settings import RunMode
        from uacpy.acoustic_signal import delayandsum
        from uacpy.core import Environment, Source, Receiver
        fc = 10036.0    # 2 fc (sqrt(500^2 + 100^2) - 500) / 1500 = 132.5
        env = Environment(name="taps_sign", bathymetry=100.0, ssp=1500.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            arr = Bellhop(verbose=False, n_beams=801, launch_angles_deg=(-20.0, 20.0)).run(
                env=env, source=Source(depths=50.0, frequencies=fc),
                receiver=Receiver(depths=[50.0], ranges=[500.0]),
                run_mode=RunMode.ARRIVALS)
        kinds = {a['kind'] for a in arr}
        assert {'direct', 'surface'} <= kinds
        rate, sps = 1000.0, 32
        fs = rate * sps
        rng = np.random.default_rng(3)
        symbols = 2.0 * rng.integers(0, 2, 64) - 1.0
        baseband = pulse_shape(symbols, sps, 0.25, 8)
        passband = comms.upconvert(baseband, fs, fc)

        # Route A: the passband burst through the arrivals in the time
        # domain, mixed down with the carrier referenced to the record start.
        first, last = float(arr.delays.min()), float(arr.delays.max())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            t, rts = delayandsum(arr.by_receiver[0][0][0],
                                 source_waveform=passband, sample_rate=fs,
                                 trace_frequency=fc, t_start=first,
                                 output_duration=(last - first)
                                              + baseband.size / fs + 0.02)
        mixed = (comms.downconvert(rts, fs, fc)
                 * np.exp(-2j * np.pi * fc * t[0]))
        via_passband = comms.rrc_matched_filter(mixed, sps, 0.25, 8)

        # Route B: the same symbols through the baseband taps.
        ct = arr.channel_taps(rate, fc=fc, sps=sps, pulse='rrc',
                              rolloff=0.25, span=8)
        up = np.zeros(symbols.size * sps, complex)
        up[::sps] = symbols
        via_taps = comms.rrc_matched_filter(comms.apply_channel(up, ct.taps),
                                            sps, 0.25, 8)

        n = max(via_passband.size, via_taps.size)
        a = np.pad(via_passband, (0, n - via_passband.size))
        b = np.pad(via_taps, (0, n - via_taps.size))
        xc = np.fft.ifft(np.fft.fft(a, 2 * n) * np.conj(np.fft.fft(b, 2 * n)))
        peak = xc[np.argmax(np.abs(xc))]
        rho = peak / np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
        assert abs(rho) > 0.999
        assert abs(np.degrees(np.angle(rho))) < 1.0

        # The surface bounce tap: Bellhop's pi reflection phase times the
        # carrier rotation of its extra delay, relative to the direct tap.
        direct = arr.filter_by_bounces(kind='direct')
        surface = arr.filter_by_bounces(kind='surface')
        h_d = direct.channel_taps(rate, fc=fc, sps=sps,
                                  pulse='nearest').taps
        h_s = surface.channel_taps(rate, fc=fc, sps=sps,
                                   pulse='nearest').taps
        tap_d = h_d[np.argmax(np.abs(h_d))]
        tap_s = h_s[np.argmax(np.abs(h_s))]
        dtau = float(surface.delays.min()) - float(direct.delays.min())
        expect = np.angle(np.exp(1j * (np.pi - 2 * np.pi * fc * dtau)))
        got = np.angle(tap_s / tap_d)
        assert abs(np.degrees(np.angle(np.exp(1j * (got - expect))))) < 5.0


class TestSubcarrierResponseIsObtainableWithoutDrawingIt:
    """``H`` on the OFDM subcarrier grid is a public call, not a private step.

    ``subcarrier_response`` is the ``np.fft.fft(h, nsc)`` that
    ``ofdm_demodulate``'s equalizer divides by and ``plot_subcarriers``
    draws, so a user reads which subcarriers a channel nulls as numbers and
    can equalize with ``H`` without the demodulator.
    """

    NSC = 64

    @staticmethod
    def _channel():
        return np.array([1.0, 0.0, 0.4j, -0.2])

    def test_it_returns_the_grid_the_demodulator_equalizes_against(self):
        H = comms.subcarrier_response(self._channel(), self.NSC)
        assert H.shape == (self.NSC,)
        assert np.iscomplexobj(H)

    def test_index_k_is_the_subcarrier_ofdm_modulate_addresses_as_k(self):
        """Unshifted. A single non-zero subcarrier round-trips to itself.

        This is the property that separates it from
        ``acoustic_signal.channel_response``, which centres its grid on 0 Hz:
        there, bin ``k`` is a frequency, not a subcarrier number.
        """
        for k in (0, 1, 7, self.NSC - 1):
            freq = np.zeros(self.NSC, dtype=complex)
            freq[k] = 1.0
            # ofdm_symbol's IFFT of that spectrum, stripped of its prefix, is
            # a channel whose subcarrier response is non-zero only at k.
            h = np.fft.ifft(freq)
            H = comms.subcarrier_response(h, self.NSC)
            assert int(np.argmax(np.abs(H))) == k
            assert np.abs(H[k]) == pytest.approx(1.0)

    def test_it_is_what_the_equalizer_divides_by(self):
        """Measured against ofdm_demodulate, not asserted of it: equalizing
        through the public call reproduces the demodulator's own symbols."""
        rng = np.random.default_rng(3)
        mod = comms.Modulator('qpsk')
        symbols = mod.modulate(rng.integers(0, 2, 2 * self.NSC))
        cp, h = 16, self._channel()
        tx = comms.ofdm_modulate(symbols, self.NSC, cp)
        rx = np.convolve(tx, h)[:tx.size]
        internal = comms.ofdm_demodulate(rx, self.NSC, cp, channel=h)
        raw = comms.ofdm_demodulate(rx, self.NSC, cp)
        external = comms.equalize_subcarriers(
            raw.reshape(-1, self.NSC),
            comms.subcarrier_response(h, self.NSC)).ravel()
        assert np.allclose(internal, external, atol=1e-12)

    def test_a_channel_longer_than_the_grid_is_refused_not_aliased(self):
        with pytest.raises(ConfigurationError, match='alias the tail'):
            comms.subcarrier_response(np.ones(80), self.NSC)

    def test_an_empty_channel_is_refused(self):
        with pytest.raises(ConfigurationError, match='channel is empty'):
            comms.subcarrier_response([], self.NSC)


class TestOfdmDemodulateTakesTapsOrAResponse:
    """``channel=`` is the impulse response (taps); ``channel_response=`` is
    the per-subcarrier H that ``estimate_channel`` returns. Handing H to
    ``channel=`` transformed it twice: SER 0.66 on a clean 4-tap link."""

    NSC, CP = 64, 16
    TAPS = np.array([1.0, 0.5j, 0.3, -0.2])

    def _link(self):
        rng = np.random.default_rng(5)
        syms = (rng.choice([-3, -1, 1, 3], 64 * 20)
                + 1j * rng.choice([-3, -1, 1, 3], 64 * 20)) / np.sqrt(10)
        tx = comms.ofdm_modulate(syms, self.NSC, self.CP)
        rx = np.convolve(tx, self.TAPS)[: tx.size]
        return syms, rx

    def test_an_snr_with_no_channel_to_equalize_gets_a_notice(self):
        """``snr_linear`` picks the MMSE weight of the equalizer; with no
        channel nothing is equalized, so a given one is named in a
        FallbackWarning and the symbols are the unequalized ones."""
        from uacpy.core.exceptions import FallbackWarning
        _, rx = self._link()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            plain = comms.ofdm_demodulate(rx, self.NSC, self.CP)
            comms.ofdm_demodulate(rx, self.NSC, self.CP, channel=self.TAPS,
                                  snr_linear=100.0)
        with pytest.warns(FallbackWarning,
                          match=r"^ofdm_demodulate: snr_linear=100\.0 selects "
                                r"the MMSE weight"):
            got = comms.ofdm_demodulate(rx, self.NSC, self.CP,
                                        snr_linear=100.0)
        np.testing.assert_array_equal(got, plain)

    def test_taps_and_the_response_equalize_alike(self):
        syms, rx = self._link()
        H = np.fft.fft(self.TAPS, self.NSC)
        by_taps = comms.ofdm_demodulate(rx, self.NSC, self.CP,
                                        channel=self.TAPS)
        by_response = comms.ofdm_demodulate(rx, self.NSC, self.CP,
                                            channel_response=H)
        np.testing.assert_allclose(by_response, by_taps, atol=1e-10)
        np.testing.assert_allclose(by_taps, syms, atol=1e-10)

    def test_both_is_refused(self):
        _, rx = self._link()
        with pytest.raises(ConfigurationError, match="not both"):
            comms.ofdm_demodulate(rx, self.NSC, self.CP, channel=self.TAPS,
                                  channel_response=np.ones(self.NSC))

    def test_a_response_passed_as_taps_is_named_in_the_warning(self):
        _, rx = self._link()
        with pytest.warns(UserWarning, match="channel_response="):
            comms.ofdm_demodulate(rx, self.NSC, self.CP,
                                  channel=np.fft.fft(self.TAPS, self.NSC))


class TestComplexGain:
    """``complex_gain`` is the one least-squares complex gain the link
    harness and the single-carrier receiver divide by."""

    def test_it_recovers_the_gain_of_a_known_sequence(self):
        rng = np.random.default_rng(4)
        ref = rng.standard_normal(64) + 1j * rng.standard_normal(64)
        g = 0.3 - 0.7j
        assert comms.complex_gain(ref, g * ref) == pytest.approx(g, rel=1e-12)

    def test_a_reference_with_no_energy_has_no_gain(self):
        assert np.isnan(comms.complex_gain(np.zeros(8), np.ones(8)))


class TestOneSchemeTable:
    """``SCHEMES`` is the one table the constellations, the modulator and
    the theoretical BER read, so a scheme cannot exist for one of them and
    not the others."""

    @pytest.mark.parametrize('scheme', list(comms.SCHEMES))
    def test_every_consumer_reads_the_table(self, scheme):
        family, order = comms.SCHEMES[scheme]
        assert family in ('psk', 'qam')
        assert comms.constellation(scheme).size == order
        assert comms.Modulator(scheme).bits_per_symbol == int(np.log2(order))
        assert np.isfinite(comms.ber_theory(scheme, 10.0))

    @pytest.mark.parametrize('who', ['simulate_link', 'ber_sweep'])
    @pytest.mark.parametrize('scheme', ['ofdm', '32qam'])
    def test_the_link_harness_names_itself_and_the_ofdm_pair(self, who,
                                                             scheme):
        """The link harness refuses a scheme it cannot run under its own
        name (not ``constellation``'s), listing its single-carrier schemes
        and pointing a multicarrier link at the OFDM pair."""
        with pytest.raises(ConfigurationError,
                           match=rf"^{who}: unknown scheme '{scheme}'; this "
                                 r"harness runs the single-carrier") as e:
            getattr(comms, who)(scheme, 10.0, 200)
        assert 'OFDMTransmitter / OFDMReceiver' in str(e.value)

    def test_a_scheme_outside_the_table_is_refused_by_both(self):
        with pytest.raises(ConfigurationError, match='unknown scheme'):
            comms.constellation('32qam')
        with pytest.raises(ConfigurationError, match='unsupported scheme'):
            comms.ber_theory('32qam', 10.0)


class TestJanusReadsALongRecordInBoundedMemory:
    """The chips-alignment bank runs block by block, and after the Doppler
    resample the preamble is re-detected near where it moved rather than
    over the whole recording again."""

    FS = 48000.0

    @staticmethod
    def _recording(fs, seconds, at):
        pkt = comms.JanusPacket(class_id=16, app_type=0)
        wav = comms.janus_transmit(pkt, sample_rate=fs)
        rng = np.random.default_rng(9)
        x = 0.05 * rng.standard_normal(int(seconds * fs))
        i = int(at * fs)
        x[i:i + wav.size] += wav
        return x

    def test_the_blocked_statistic_is_the_whole_bank_statistic(self,
                                                                monkeypatch):
        from uacpy.comms import janus
        x = self._recording(self.FS, 3.0, 1.0)
        fmin, fsw = janus._band_params(janus.FC_INITIAL, janus.BW_INITIAL)
        _, fs_c = janus._canonical_fs(1.0 / fsw, self.FS)
        xc = janus._resample(x, fs_c / self.FS)
        args = (xc, fs_c, fmin, fsw, janus.FH_SEQUENCE, 1.0 / fsw, 5.0)
        whole, _ = janus._chips_alignment(*args)
        monkeypatch.setattr(janus, '_ALIGN_BLOCK_SAMPLES', 10_000)
        blocked, _ = janus._chips_alignment(*args)
        np.testing.assert_allclose(blocked, whole, rtol=1e-12)

    def test_the_post_doppler_detection_reads_only_the_packets_neighbourhood(
            self, monkeypatch):
        from uacpy.comms import janus
        x = self._recording(self.FS, 12.0, 5.0)
        sizes = []
        real = janus._detect

        def spy(xx, *args):
            sizes.append(np.size(xx))
            return real(xx, *args)

        monkeypatch.setattr(janus, '_detect', spy)
        out, ok = comms.janus_demodulate(x, self.FS)
        assert ok
        assert len(sizes) == 2 and sizes[1] < sizes[0] / 3

    def test_no_bank_product_holds_more_than_one_block_of_frames(
            self, monkeypatch):
        from uacpy.comms import janus
        seen = []

        class Frames(np.ndarray):
            def __matmul__(self, other):
                seen.append(self.shape)
                return np.asarray(self) @ other

        real = janus.sliding_window_view
        monkeypatch.setattr(janus, 'sliding_window_view',
                            lambda *a, **k: real(*a, **k).view(Frames))
        monkeypatch.setattr(janus, '_ALIGN_BLOCK_SAMPLES', 10_000)
        comms.janus_detect(self._recording(self.FS, 3.0, 1.0), self.FS)
        assert len(seen) > 1
        assert max(rows * width for rows, width in seen) <= 10_000

    def test_the_doppler_resample_covers_only_the_packets_stretch(
            self, monkeypatch):
        """A 2 m/s packet in a 12 s record: the Doppler stage interpolates
        the stretch the re-detection and the frame read, not the record."""
        from uacpy.comms import janus
        wav = comms.janus_transmit(comms.JanusPacket(class_id=16, app_type=0),
                                   sample_rate=self.FS)
        n = int(round(wav.size / (1.0 + comms.doppler_from_speed(2.0))))
        wav = np.interp(np.linspace(0, wav.size - 1, n), np.arange(wav.size),
                        wav)
        x = 0.05 * np.random.default_rng(9).standard_normal(int(12 * self.FS))
        x[int(5 * self.FS):int(5 * self.FS) + wav.size] += wav
        sizes = []
        real = janus.np.interp
        monkeypatch.setattr(janus.np, 'interp',
                            lambda q, *a: (sizes.append(np.size(q)),
                                           real(q, *a))[1])
        reception = comms.janus_demodulate(x, self.FS)
        assert reception.crc_ok and reception.doppler_scale != 0.0
        assert sizes and max(sizes) < x.size / 3

    @pytest.mark.parametrize('lo, hi', [(0, 500), (1234, 5678),
                                        (9000, 10_011), (0, 10_011)])
    @pytest.mark.parametrize('scale', [1.0011, 0.9987])
    def test_a_resampled_stretch_is_the_whole_resample_sliced(self, lo, hi,
                                                              scale):
        from uacpy.comms import janus
        x = np.random.default_rng(3).standard_normal(10_000)
        hi = min(hi, janus._resampled_size(x.size, scale))
        np.testing.assert_array_equal(
            janus._resample_stretch(x, scale, lo, hi),
            janus._resample(x, scale)[lo:hi])


class TestJanusAndPhyInputGuards:
    """Flags and app-data bits are checked where the packet is built into
    bits; the sample rate is a positive finite number; every emitted tone,
    and a mixer's carrier, sits strictly below Nyquist."""

    @pytest.mark.parametrize('field, value, refused', [
        ('mobility', 2, True), ('tx_rx', 3, True), ('forward', -1, True),
        ('mobility', 1, False), ('schedule', 0, False)])
    def test_a_flag_holds_one_bit(self, field, value, refused):
        pkt = comms.JanusPacket(**{field: value})
        if refused:
            with pytest.raises(ConfigurationError,
                               match=f'{field} is a one-bit flag'):
                pkt.to_bits()
        else:
            assert pkt.to_bits().size == 64

    def test_app_data_holds_bits(self):
        with pytest.raises(ConfigurationError,
                           match='app_data must hold bits'):
            comms.JanusPacket(app_data=np.full(34, 2)).to_bits()

    @pytest.mark.parametrize('rate', [np.nan, 0.0, -48000.0])
    def test_a_rate_that_is_not_positive_and_finite_is_refused(self, rate):
        bits = comms.JanusPacket().to_bits()
        with pytest.raises(ConfigurationError,
                           match='janus_modulate: sample_rate must be > 0'):
            comms.janus_modulate(bits, sample_rate=rate)

    @pytest.mark.parametrize('kwargs, match', [
        ({'chip_duration': 0.0}, r'chip_duration must be > 0 s'),
        ({'chip_duration': -0.00625}, r'chip_duration must be > 0 s'),
        ({'chip_duration': np.inf}, r'chip_duration must be > 0 s'),
        ({'bandwidth': -4160.0}, r'bandwidth must be > 0 Hz'),
        ({'bandwidth': 0.0}, r'bandwidth must be > 0 Hz'),
        ({'fc': -11520.0}, r'fc must be > 0 Hz'),
        ({'fc': 2080.0}, r'a 4160 Hz band centred on 2080 Hz starts at 0 Hz, '
                         r'at or below 0 Hz'),
    ])
    @pytest.mark.parametrize('who', ['janus_modulate', 'janus_detect',
                                     'janus_demodulate'])
    def test_a_band_or_chip_that_carries_no_packet_is_refused(self, who,
                                                              kwargs, match):
        """A zero or negative chip, a non-positive band or carrier, or a
        band reaching 0 Hz (fc = bw/2) is refused by name at all three entry
        points — the modulator built an empty waveform from them and the
        receivers died in numpy. The edge case just inside (fc a hertz
        above bw/2) runs."""
        bits = comms.JanusPacket().to_bits()
        if who == 'janus_modulate':
            call = lambda **kw: comms.janus_modulate(bits, sample_rate=48000.0,
                                                     **kw)
        else:
            wav = comms.janus_modulate(bits, sample_rate=48000.0)
            call = lambda **kw: getattr(comms, who)(wav, 48000.0, **kw)
        with pytest.raises(ConfigurationError, match=rf'^{who}: {match}'):
            call(**kwargs)
        if who == 'janus_modulate':
            assert call(fc=2081.0).size > 0

    @pytest.mark.parametrize('wakeup, refused', [(True, True), (False, False)])
    def test_the_wakeup_tone_may_not_sit_on_nyquist(self, wakeup, refused):
        """At sample_rate = 2·(fc + bw/2) the top wake-up tone is exactly
        Nyquist; the data tones all sit below it."""
        from uacpy.comms import janus
        bits = comms.JanusPacket().to_bits()
        edge = 2 * (janus.FC_INITIAL + janus.BW_INITIAL / 2)
        if refused:
            with pytest.raises(ConfigurationError,
                               match='top wake-up tone .* at or above'):
                comms.janus_modulate(bits, sample_rate=edge, wakeup=wakeup)
        else:
            assert comms.janus_modulate(bits, sample_rate=edge,
                                        wakeup=wakeup).size > 0
        assert comms.janus_modulate(bits, sample_rate=edge + 2.0,
                                    wakeup=True).size > 0

    @pytest.mark.parametrize('fc, refused', [(900.0, True), (500.0, True),
                                             (400.0, False)])
    def test_a_mixer_carrier_must_sit_below_nyquist(self, fc, refused):
        x = np.ones(16, dtype=complex)
        if refused:
            with pytest.raises(ConfigurationError,
                               match='upconvert: the carrier fc'):
                comms.upconvert(x, 1000.0, fc)
        else:
            assert comms.upconvert(x, 1000.0, fc).size == 16

    def test_downconvert_refuses_a_complex_record(self):
        with pytest.raises(ConfigurationError,
                           match='downconvert: passband must be real'):
            comms.downconvert(np.ones(16, dtype=complex), 1000.0, 200.0)


class TestTheDopplerScanReadsTheProbesNeighbourhood:
    """A default Doppler scan of a long capture reads the stretch around the
    probe — 1/grid_step samples, past which the scan resolves no more — and
    picks the scale the whole capture gives."""

    FS = 12000.0

    def _capture(self, a_true, seconds=8.0, at=5.0, seed=3):
        dur = 0.45
        t = np.arange(int(dur * self.FS)) / self.FS
        template = np.sin(2 * np.pi * (2000 * t + 3000 / dur * t ** 2 / 2))
        n_rx = int(round(template.size / (1.0 + a_true)))
        sig = np.interp(np.linspace(0, template.size - 1, n_rx),
                        np.arange(template.size), template)
        rng = np.random.default_rng(seed)
        x = 0.3 * rng.standard_normal(int(seconds * self.FS))
        i = int(at * self.FS)
        x[i:i + sig.size] += sig
        return x, template

    def test_a_short_record_is_scanned_whole(self):
        from uacpy.comms.sync import _doppler_scan_stretch
        x, template = self._capture(0.0, seconds=4.0, at=1.0)
        assert _doppler_scan_stretch(x, template).size == x.size

    @pytest.mark.parametrize('a_true', [-2e-3, 0.0, 1.3e-3])
    def test_the_stretch_estimates_the_scale_as_well_as_the_capture(
            self, a_true):
        """The LFM metric is flat to a few dB across the grid, so the two
        need not pick the same candidate; both land within 1e-4 (0.15 m/s)
        of the truth (measured over 7 scales x 3 seeds: mean error 3.3e-5 on
        the stretch, 3.8e-5 on the whole capture)."""
        from uacpy.comms.sync import _doppler_scan_stretch
        x, template = self._capture(a_true)
        stretch = _doppler_scan_stretch(x, template)
        assert stretch.size == 60000 < x.size
        grid = np.linspace(-5e-3, 5e-3, 601)
        k = int(np.argmin(np.abs(grid - a_true)))
        near = grid[max(0, k - 12):k + 13]
        for record in (x, stretch):
            best, _, _ = comms.estimate_doppler_scale(record, template,
                                                      scales=near)
            assert best == pytest.approx(a_true, abs=1e-4)

    def test_from_passband_scans_only_the_stretch(self, monkeypatch):
        from uacpy.comms import transceiver
        seen = []
        real = transceiver.estimate_doppler_scale

        def spy(received, template, scales=None):
            seen.append(np.size(received))
            return real(received, template, scales=np.array([0.0]))

        monkeypatch.setattr(transceiver, 'estimate_doppler_scale', spy)
        rng = np.random.default_rng(12)
        tx = comms.OFDMTransmitter("qpsk", 64, 16)
        rx = comms.OFDMReceiver("qpsk", 64, 16)
        pb = tx.transmit_passband(rng.integers(0, 2, 256), sample_rate=48000.0, fc=12000.0,
                                  oversample=4)
        capture = np.concatenate([0.01 * rng.standard_normal(200_000), pb,
                                  0.01 * rng.standard_normal(200_000)])
        rx.from_passband(capture, 48000.0, 12000.0)
        assert seen and seen[0] < capture.size / 4

    def test_a_given_doppler_scale_with_a_scan_grid_is_refused(self):
        """``scales`` is the grid an estimate of the Doppler scale searches;
        a given ``doppler_scale`` is not estimated, so the pair is refused
        naming both rather than the grid dropped."""
        rx = comms.OFDMReceiver("qpsk", 64, 16)
        with pytest.raises(ConfigurationError,
                           match=r"^OFDMReceiver\.from_passband: "
                                 r"doppler_scale=0\.001 states the Doppler "
                                 r"scale, and scales= is the grid"):
            rx.from_passband(np.zeros(4096), 48000.0, 12000.0,
                             doppler_scale=1e-3, scales=np.array([0.0]))
        assert rx.from_passband(np.zeros(4096), 48000.0, 12000.0,
                                doppler_scale=1e-3).size > 0


@pytest.mark.parametrize('call', [
    lambda rng: comms.awgn(np.ones(16, dtype=complex), 10.0, rng=rng),
    lambda rng: comms.fading_taps(2, 64, 1.0, sample_rate=1000.0, rng=rng),
    lambda rng: comms.simulate_link('bpsk', 10.0, 200, rng=rng),
    lambda rng: comms.ber_sweep('bpsk', [10.0], 200, rng=rng),
    lambda rng: schmidl_cox_preamble(64, 16, rng=rng)])
def test_rng_takes_a_generator_and_refuses_a_seed(call):
    call(np.random.default_rng(0))
    with pytest.raises(ConfigurationError,
                       match=r'rng must be a numpy.random.Generator or None; '
                             r'got int\.') as info:
        call(0)
    assert 'np.random.default_rng(seed)' in info.value.remediation


class TestJanusChipEnvelopeAndRate:
    """The chip envelope defaults to the standard's nominal square chip
    (Potter et al. 2014, §II.I), and every JANUS function takes the
    recording's sample rate from the caller."""

    @staticmethod
    def _bits():
        return comms.JanusPacket(class_id=16, app_type=0).to_bits()

    @pytest.mark.parametrize('fs', [48000.0, 44100.0])
    def test_a_tukey_chip_is_the_standard_tukey_window(self, fs):
        """``window='tukey'`` tapers each chip by the Tukey window of ratio
        0.05 (2.5 % at each end) as the CMRE reference writes it,
        external:utils/tukey_window.c — re-derived here from that file, not
        from scipy: ``w[i] = (1 + cos(pi*(2*i/((n-1)*r) - 1)))/2`` for
        ``i < floor(r*(n-1)/2) + 1``, mirrored. 44.1 kHz gives chips whose
        taper length is not a whole number of samples, where a taper
        normalised to its own floor differs by up to 0.08."""
        def janus_c(n, r):
            w = np.ones(n)
            i = np.arange(int(r * (n - 1) / 2) + 1)
            w[i] = (1 + np.cos(np.pi * (2.0 * i / ((n - 1) * r) - 1))) / 2.0
            w[n - 1 - i] = w[i]
            return w
        square = comms.janus_modulate(self._bits(), sample_rate=fs)
        tapered = comms.janus_modulate(self._bits(), sample_rate=fs,
                                       window='tukey')
        n = int(round(fs * 26.0 / janus.BW_INITIAL))    # one 6.25 ms chip
        np.testing.assert_allclose(tapered[:n], square[:n] * janus_c(n, 0.05),
                                   rtol=0, atol=1e-12)

    def test_the_default_chip_is_the_nominal_square_one(self):
        """No taper is spelled 'boxcar', the signature default; None
        derives that default."""
        import inspect
        assert inspect.signature(comms.janus_modulate).parameters[
            'window'].default == 'boxcar'
        fs = 48000.0
        default = comms.janus_modulate(self._bits(), sample_rate=fs)
        for window in ('boxcar', None):
            np.testing.assert_array_equal(
                comms.janus_modulate(self._bits(), sample_rate=fs,
                                     window=window), default)
        # The first chip is an untapered cosine: it starts at full amplitude.
        assert default[0] == pytest.approx(1.0)
        tukey = comms.janus_modulate(self._bits(), sample_rate=fs,
                                     window='tukey')
        assert tukey[0] == pytest.approx(0.0, abs=1e-12)
        with pytest.raises(ConfigurationError,
                           match="window must be 'boxcar' .*None derives it"):
            comms.janus_modulate(self._bits(), sample_rate=fs, window='hann')

    @pytest.mark.parametrize('call', [
        lambda: comms.janus_modulate(
            comms.JanusPacket(class_id=16, app_type=0).to_bits()),
        lambda: comms.janus_transmit(comms.JanusPacket(class_id=16,
                                                       app_type=0)),
        lambda: comms.janus_detect(np.zeros(48000)),
        lambda: comms.janus_demodulate(np.zeros(48000)),
        lambda: comms.janus_receive(np.zeros(48000)),
    ])
    def test_every_janus_function_needs_the_sample_rate(self, call):
        with pytest.raises(TypeError, match="sample_rate"):
            call()


def test_one_preamble_threshold_for_the_receiver_and_the_detectors():
    """``CommsReceiver.receive``, ``detect_preamble`` and ``detect_frames``
    read one default on the one metric."""
    import inspect
    from uacpy.comms.sync import PREAMBLE_THRESHOLD
    assert PREAMBLE_THRESHOLD == 0.5
    for fn in (comms.CommsReceiver.receive, comms.detect_preamble,
               comms.detect_frames):
        assert inspect.signature(fn).parameters[
            'threshold'].default == PREAMBLE_THRESHOLD, fn.__name__


class TestThePskQamMappingIsAPlainFunction:
    """``psk_qam_modulate`` / ``psk_qam_demodulate`` are the mapping;
    ``Modulator`` wraps them for one scheme."""

    @pytest.mark.parametrize('scheme', sorted(comms.SCHEMES))
    def test_the_functions_round_trip_and_match_the_modulator(self, scheme):
        rng = np.random.default_rng(1)
        k = int(np.log2(comms.SCHEMES[scheme][1]))
        bits = rng.integers(0, 2, 12 * k)
        symbols = comms.psk_qam_modulate(bits, scheme)
        np.testing.assert_array_equal(
            symbols, comms.constellation(scheme)[
                bits.reshape(-1, k) @ (1 << np.arange(k - 1, -1, -1))])
        np.testing.assert_array_equal(
            comms.psk_qam_demodulate(symbols, scheme), bits)
        mod = comms.Modulator(scheme)
        np.testing.assert_array_equal(mod.modulate(bits), symbols)
        np.testing.assert_array_equal(mod.demodulate(symbols), bits)

    def test_a_refusal_names_the_function_called(self):
        with pytest.raises(ConfigurationError, match='^psk_qam_modulate'):
            comms.psk_qam_modulate(np.array([0, 2, 1]), 'qpsk')
        with pytest.raises(ConfigurationError, match='^Modulator.modulate'):
            comms.Modulator('qpsk').modulate(np.array([0, 2, 1]))


def test_viterbi_from_branch_metrics_is_the_decoders_core():
    """``viterbi_decode`` is this add-compare-select and traceback over its
    Hamming branch metrics."""
    rng = np.random.default_rng(2)
    info = rng.integers(0, 2, 60)
    coded = comms.conv_encode(info)
    decoded = comms.viterbi_decode(coded)
    np.testing.assert_array_equal(decoded, info)
    assert callable(comms.viterbi_from_branch_metrics)
    assert not hasattr(comms, 'viterbi_hard')


# ── ReceiverDiagnostics ───────────────────────────────────────────────────

def _diagnostics(mse=True, channel=True):
    return ReceiverDiagnostics(
        bits=np.array([1, 0, 1, 1]), symbols=np.array([1 + 1j, -1 - 1j]),
        mse=np.array([0.1, 0.05]) if mse else None,
        sync_metric=np.array([0.0, 0.4, 1.0]), start=1,
        channel_estimate=(np.array([1.0 + 0.5j, 0.8 - 0.2j, 0.3j])
                          if channel else None))


def _same_records(a, b, fields):
    assert type(a) is type(b)
    for name in fields:
        x, y = getattr(a, name), getattr(b, name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=name)
        else:
            assert x == y, name


_DIAGNOSTIC_FIELDS = ('bits', 'symbols', 'mse', 'sync_metric', 'start',
                      'channel_estimate')


class TestReceiverDiagnosticsIsAnExportRecord:
    """Every save form reads back the record it saved."""

    def test_it_is_on_the_protocol(self):
        assert issubclass(ReceiverDiagnostics, ExportRecord)

    @pytest.mark.parametrize('mse', [True, False])
    def test_from_dict_of_to_dict_is_the_record(self, mse):
        d = _diagnostics(mse, channel=mse)
        _same_records(d, ReceiverDiagnostics.from_dict(d.to_dict()),
                      _DIAGNOSTIC_FIELDS)

    def test_the_npz_round_trip_is_the_record(self, tmp_path):
        d = _diagnostics()
        np.savez(tmp_path / 'd.npz', **d.to_dict())
        with np.load(tmp_path / 'd.npz', allow_pickle=True) as f:
            back = ReceiverDiagnostics.from_dict(dict(f))
        _same_records(d, back, _DIAGNOSTIC_FIELDS)

    def test_from_xarray_of_to_xarray_is_the_record(self):
        pytest.importorskip('xarray')
        d = _diagnostics()
        _same_records(d, ReceiverDiagnostics.from_xarray(d.to_xarray()),
                      _DIAGNOSTIC_FIELDS)

    def test_the_netcdf_round_trip_is_the_record(self, tmp_path):
        xr = pytest.importorskip('xarray')
        pytest.importorskip('h5netcdf')
        pytest.importorskip('h5py')
        d = _diagnostics()
        d.to_netcdf(tmp_path / 'd.nc')
        with xr.open_dataset(tmp_path / 'd.nc', engine='h5netcdf') as ds:
            back = ReceiverDiagnostics.from_xarray(ds.load())
        _same_records(d, back, _DIAGNOSTIC_FIELDS)

    def test_its_arrays_are_read_only(self):
        d = _diagnostics()
        with pytest.raises(ValueError, match='read-only'):
            d.bits[0] = 0


# ── JanusPacket ───────────────────────────────────────────────────────────

def _packet():
    return JanusPacket(class_id=16, app_type=3,
                       app_data=np.arange(34) % 2, mobility=1, forward=1)


class TestJanusPacketIsACarrier:
    """Every save form reads back the packet it saved."""

    def test_it_is_on_the_protocol(self):
        assert issubclass(JanusPacket, CarrierExport)

    def test_from_dict_of_to_dict_is_the_packet(self):
        p = _packet()
        assert JanusPacket.from_dict(p.to_dict()) == p

    def test_the_npz_round_trip_is_the_packet(self, tmp_path):
        p = _packet()
        np.savez(tmp_path / 'p.npz', **p.to_dict())
        with np.load(tmp_path / 'p.npz', allow_pickle=True) as f:
            back = JanusPacket.from_dict(dict(f))
        assert back == p
        assert back.to_bits().tolist() == p.to_bits().tolist()

    def test_from_xarray_of_to_xarray_is_the_packet(self):
        pytest.importorskip('xarray')
        p = _packet()
        assert JanusPacket.from_xarray(p.to_xarray()) == p

    def test_the_netcdf_round_trip_is_the_packet(self, tmp_path):
        xr = pytest.importorskip('xarray')
        pytest.importorskip('h5netcdf')
        pytest.importorskip('h5py')
        p = _packet()
        p.to_netcdf(tmp_path / 'p.nc')
        with xr.open_dataset(tmp_path / 'p.nc', engine='h5netcdf') as ds:
            assert JanusPacket.from_xarray(ds.load()) == p
