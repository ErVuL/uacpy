"""``schmidl_cox_sync`` finds the frame when a burst that changes level
shares the record.

The timing metric of Schmidl & Cox divides the correlation of a window's two
halves by the energy of the second half alone. A stretch whose level falls
across the window — a tone burst ramping down, a decaying tone — therefore
reads above the plateau of a preamble, and the maximum of the metric lands on
it. The search first ranks the stretches of the record by a statistic a
change of level cannot raise, in either direction, then reads the metric on
the best one. A burst whose level rises is ranked as the metric ranks it, and
on a record that holds only a frame the search returns what a plain search of
the metric returns. The public metric is the committed computation, bit for
bit.
"""

import numpy as np
import pytest

from uacpy import comms

NSC, CP = 256, 32
BITS = 2048


def _frame(seed=0):
    bits = np.random.default_rng(seed).integers(0, 2, BITS)
    return bits, comms.OFDMTransmitter("qpsk", NSC, CP).transmit(bits)


def _fading_tone(n=700, fade=200, amplitude=0.3, cycles_per_sample=0.11):
    """A tone burst whose last ``fade`` samples ramp down to nothing."""
    k = np.arange(n)
    return (amplitude * np.exp(2j * np.pi * cycles_per_sample * k)
            * np.minimum(1.0, (n - k) / fade))


def _record(lead, tail, burst_at, seed, burst=None):
    """``(bits, record, frame_start)``: a frame after ``lead`` samples of
    silence, a fading burst starting at ``burst_at``, and white noise 20 dB
    below the frame."""
    bits, frame = _frame()
    record = np.concatenate([np.zeros(lead, complex), frame,
                             np.zeros(tail, complex)])
    burst = _fading_tone() if burst is None else burst
    record[burst_at:burst_at + burst.size] += burst
    noisy = comms.awgn(record, 20.0, reference_power=1.0,
                       rng=np.random.default_rng(seed))
    return bits, noisy, lead


def _plain_search(record, nsc, threshold=0.5):
    """The frame start a search of the public metric alone gives: its
    maximum, then left to where it falls to 90 % of that."""
    metric = comms.schmidl_cox_metric(record, nsc)
    peak = int(np.argmax(metric))
    if metric[peak] < threshold:
        return None
    start = peak
    while start > 0 and metric[start - 1] >= 0.9 * metric[peak]:
        start -= 1
    return start


class TestAFadingBurstDoesNotTakeTheSync:

    @pytest.mark.parametrize("seed", [3, 4, 5])
    def test_a_burst_that_ramps_down_after_the_frame(self, seed):
        bits, record, at = _record(600, 1500, 600 + 2016 + 300, seed)
        # The metric itself reads highest on the burst's fading end.
        metric = comms.schmidl_cox_metric(record, NSC)
        assert int(np.argmax(metric)) > at + 2016 and metric.max() > 1.2
        start, _ = comms.schmidl_cox_sync(record, NSC)
        assert start is not None and at - CP <= start <= at
        got = comms.OFDMReceiver("qpsk", NSC, CP).receive(record)
        assert np.array_equal(got[:BITS], bits)

    @pytest.mark.parametrize("seed", [3, 4, 5])
    def test_a_burst_that_ramps_down_ahead_of_the_frame(self, seed):
        bits, record, at = _record(1600, 400, 300, seed)
        metric = comms.schmidl_cox_metric(record, NSC)
        assert int(np.argmax(metric)) < at - 400 and metric.max() > 1.2
        start, _ = comms.schmidl_cox_sync(record, NSC)
        assert start is not None and at - CP <= start <= at
        got = comms.OFDMReceiver("qpsk", NSC, CP).receive(record)
        assert np.array_equal(got[:BITS], bits)

    @pytest.mark.parametrize("time_constant", [150.0, 300.0, 600.0])
    def test_a_decaying_tone_after_the_frame(self, time_constant):
        n = np.arange(900)
        tone = 0.5 * np.exp(2j * np.pi * n / 8.0) * np.exp(-n / time_constant)
        bits, record, at = _record(600, 1500, 600 + 2016 + 200, 7, burst=tone)
        start, _ = comms.schmidl_cox_sync(record, NSC)
        assert start is not None and at - CP <= start <= at
        got = comms.OFDMReceiver("qpsk", NSC, CP).receive(record)
        assert np.array_equal(got[:BITS], bits)


AMPLITUDES = [0.3, 0.5, 1.0, 2.0]


def _tone(n, cycles_per_sample=0.11):
    return np.exp(2j * np.pi * cycles_per_sample * np.arange(n))


def _ramp_down(amplitude, n=700):
    return amplitude * _tone(n) * (n - np.arange(n)) / n


def _ramp_up(amplitude, n=700):
    return amplitude * _tone(n) * np.arange(n) / n


def _decay(amplitude, n=900, time_constant=300.0):
    return amplitude * _tone(n, 1.0 / 8.0) * np.exp(-np.arange(n)
                                                    / time_constant)


def _growth(amplitude, n=900, time_constant=300.0):
    return amplitude * _tone(n, 1.0 / 8.0) * np.exp((np.arange(n) - n)
                                                    / time_constant)


class TestABurstOfAnyLevelThatFallsOrRises:
    """Bursts whose level changes from end to end, from 10 dB below the
    frame to 6 dB above it. Falling, they take the plain search of the
    metric at every amplitude; rising, they do not, and must not take the
    ranked search either: a ranking that reads a rise as it reads a fall
    put a rising tone 6 dB above the frame first (start 3280, true 600)."""

    @pytest.mark.parametrize("amplitude", AMPLITUDES)
    @pytest.mark.parametrize("shape", [_ramp_down, _decay])
    def test_a_falling_burst_after_the_frame(self, shape, amplitude):
        for seed in (3, 4, 5):
            bits, record, at = _record(600, 2500, 2916, seed,
                                       burst=shape(amplitude))
            plain = _plain_search(record, NSC)
            assert plain is not None and plain > at + 2016, (seed, plain)
            start, _ = comms.schmidl_cox_sync(record, NSC)
            assert start is not None and at - CP <= start <= at, (seed, start)
            got = comms.OFDMReceiver("qpsk", NSC, CP).receive(record)
            assert np.array_equal(got[:BITS], bits)

    @pytest.mark.parametrize("amplitude", AMPLITUDES)
    @pytest.mark.parametrize("shape", [_ramp_up, _growth])
    def test_a_rising_burst_after_the_frame(self, shape, amplitude):
        for seed in (3, 4, 5):
            bits, record, at = _record(600, 2500, 2916, seed,
                                       burst=shape(amplitude))
            start, _ = comms.schmidl_cox_sync(record, NSC)
            assert start == _plain_search(record, NSC), seed
            assert at - CP <= start <= at, (seed, start)
            got = comms.OFDMReceiver("qpsk", NSC, CP).receive(record)
            assert np.array_equal(got[:BITS], bits)

    @pytest.mark.parametrize("seed", [3, 4, 5])
    def test_a_rising_tone_6_dB_above_a_frame_at_10_dB(self, seed):
        bits, frame = _frame()
        record = np.concatenate([np.zeros(600, complex), frame,
                                 np.zeros(2500, complex)])
        record[2916:2916 + 700] += _ramp_up(2.0)
        record = comms.awgn(record, 10.0, reference_power=1.0,
                            rng=np.random.default_rng(seed))
        start, _ = comms.schmidl_cox_sync(record, NSC)
        assert start == _plain_search(record, NSC)
        assert 600 - CP <= start <= 600

    @pytest.mark.parametrize("n", [1200, 2000])
    def test_a_long_rising_tone_6_dB_above_the_frame(self, n):
        for seed in (3, 4):
            _, record, at = _record(600, 2500, 2916, seed,
                                    burst=_ramp_up(2.0, n))
            start, _ = comms.schmidl_cox_sync(record, NSC)
            assert start == _plain_search(record, NSC)
            assert at - CP <= start <= at


class TestAnOrdinaryFrameSyncsWhereThePlainSearchPutsIt:
    """With nothing but the frame and noise in the record, the search
    returns the start a search of the metric alone returns, sample for
    sample: the same frames found at the default threshold, at the same
    indices."""

    @staticmethod
    def _noisy_frame(snr_dB, seed, nsc=NSC, cp=CP, channel=None, cfo=0.0):
        rng = np.random.default_rng(1000 + seed)
        pre = comms.schmidl_cox_preamble(nsc, cp)
        data = comms.ofdm_modulate(
            comms.Modulator("qpsk").modulate(rng.integers(0, 2, 8 * nsc)),
            nsc, cp)
        x = np.concatenate([np.zeros(300, complex), pre, data,
                            np.zeros(300, complex)])
        if channel is not None:
            x = np.convolve(x, channel)
        if cfo:
            x = comms.remove_cfo(x, -cfo)
        return comms.awgn(x, snr_dB,
                          reference_power=float(np.mean(np.abs(pre) ** 2)),
                          rng=rng)

    @pytest.mark.parametrize("snr_dB", [2.0, 3.0, 4.0, 6.0, 10.0, 20.0])
    def test_in_white_noise(self, snr_dB):
        for seed in range(30):
            record = self._noisy_frame(snr_dB, seed)
            assert (comms.schmidl_cox_sync(record, NSC)[0]
                    == _plain_search(record, NSC)), (snr_dB, seed)

    @pytest.mark.parametrize("nsc, cp", [(64, 16), (256, 32), (1024, 64)])
    def test_through_multipath_with_a_carrier_offset(self, nsc, cp):
        for seed in range(12):
            record = self._noisy_frame(
                8.0, seed, nsc, cp, channel=[1.0, 0, 0, 0.5, 0, 0.3j],
                cfo=3e-4)
            assert (comms.schmidl_cox_sync(record, nsc)[0]
                    == _plain_search(record, nsc)), (nsc, seed)

    def test_a_record_of_noise_holds_no_frame_either_way(self):
        rng = np.random.default_rng(11)
        noise = (rng.standard_normal(4000)
                 + 1j * rng.standard_normal(4000)) / np.sqrt(2)
        assert _plain_search(noise, NSC) is None
        assert comms.schmidl_cox_sync(noise, NSC) == (None, 0.0)


def _committed_window_sums(x, L, n):
    """The sliding sums of the committed metric: per-block running sums,
    a window being a block's total less its head plus the next block's
    head."""
    n_blocks = (n - 1) // L + 2
    padded = np.zeros(n_blocks * L, dtype=x.dtype)
    m = min(x.size, padded.size)
    padded[:m] = x[:m]
    prefix = np.zeros((n_blocks, L + 1), dtype=x.dtype)
    np.cumsum(padded.reshape(n_blocks, L), axis=1, out=prefix[:, 1:])
    block, j = np.divmod(np.arange(n), L)
    return (prefix[block, L] - prefix[block, j]) + prefix[block + 1, j]


def _committed_metric(received, nsc):
    """``schmidl_cox_metric`` as committed, operation for operation:
    ``|P|²/R²`` where the second half holds at least a quarter of the
    first half's energy, 0 elsewhere."""
    r = np.asarray(received, dtype=complex).ravel()
    L = nsc // 2
    n = r.size - 2 * L
    energy = np.abs(r) ** 2
    p = _committed_window_sums(np.conj(r[:-L]) * r[L:], L, n)
    first = _committed_window_sums(energy, L, n)
    rr = _committed_window_sums(energy[L:], L, n)
    metric = np.zeros(n)
    balanced = (rr > 0.0) & (rr >= 0.25 * first)
    metric[balanced] = np.abs(p[balanced]) ** 2 / rr[balanced] ** 2
    return metric


class TestThePublicMetricIsTheCommittedComputation:
    """Equal to the committed algorithm in every bit, on frames in noise,
    on noise, through multipath, and beside a burst 160 dB louder, where
    the sums' rounding shows."""

    def _records(self):
        rng = np.random.default_rng(0)
        _, frame = _frame()
        padded = np.concatenate([np.zeros(600, complex), frame,
                                 np.zeros(600, complex)])
        for snr_dB in (3.0, 20.0, 60.0):
            yield NSC, comms.awgn(padded, snr_dB, reference_power=1.0,
                                  rng=rng)
        yield NSC, padded
        yield NSC, 1e-6 * comms.awgn(padded, 12.0, reference_power=1.0,
                                     rng=rng)
        yield NSC, (rng.standard_normal(5000)
                    + 1j * rng.standard_normal(5000))
        yield NSC, _record(600, 1500, 2916, 3)[1]
        for nsc, cp in ((64, 16), (1024, 64)):
            pre = comms.schmidl_cox_preamble(nsc, cp)
            x = np.convolve(np.concatenate([np.zeros(211, complex), pre,
                                            np.zeros(3 * nsc, complex)]),
                            [1.0, 0, 0.5, 0.3j])
            yield nsc, comms.awgn(x, 12.0, rng=rng)
        for floor_dB in (-100.0, -160.0):
            x = 10.0 ** (floor_dB / 20.0) * _tone(4000, 1.0 / 8.0)
            x[1000:1500] += (rng.standard_normal(500)
                             + 1j * rng.standard_normal(500))
            yield NSC, x

    def test_every_value_is_the_committed_one(self):
        count = 0
        for nsc, record in self._records():
            assert np.array_equal(comms.schmidl_cox_metric(record, nsc),
                                  _committed_metric(record, nsc))
            count += 1
        assert count == 11


class TestThePublicMetricIsThePublishedRatio:

    def test_a_decaying_tone_reads_the_ratio_of_its_half_energies(self):
        """``|P|²/R²`` of ``exp(-n/τ)`` is ``exp(2L/τ)``, the first half's
        energy over the second's: 2.35 at 256 subcarriers and τ = 300."""
        n = np.arange(4000)
        x = np.exp(2j * np.pi * n / 8.0) * np.exp(-n / 300.0)
        metric = comms.schmidl_cox_metric(x, NSC)
        assert metric.max() == pytest.approx(np.exp(NSC / 300.0), rel=1e-6)
