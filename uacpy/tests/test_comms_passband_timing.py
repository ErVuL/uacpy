"""The single-carrier passband receiver decodes a frame wherever it sits on
the sampling grid.

A frame arrives at an arbitrary sample offset, so the symbol instants fall
anywhere within a symbol period of the receiver's own grid. The receiver
takes its sampling phase from the known preamble at sample resolution and
starts the timing loop there; these tests hold that with the default
64-symbol preamble at every arrival phase, with and without noise, and for
every frame of a record that holds several. A record in which no preamble
scores as one is read as it always was: one loop from the matched filter's
group delay.
"""

import numpy as np
import pytest

from uacpy import comms

FS, FC, SPS = 96000.0, 24000.0, 8


def _frame_errors(scheme, lead, *, ebn0=None, seed=0, n_bits=8000,
                  return_start=False, sps=SPS):
    """Bit errors of one default-preamble frame received ``lead`` samples
    into the record (noise over the whole record when ``ebn0`` is given)."""
    rng = np.random.default_rng(seed)
    tx = comms.Transmitter(scheme)
    rx = comms.CommsReceiver(scheme)
    bits = rng.integers(0, 2, n_bits)
    wav = tx.transmit_passband(bits, sample_rate=FS, fc=FC, sps=sps)
    record = np.concatenate([np.zeros(lead), wav, np.zeros(64)])
    if ebn0 is not None:
        snr = comms.ebn0_to_snr_dB(
            ebn0, bits_per_symbol=tx.modulator.bits_per_symbol,
            symbol_rate=FS / sps, sample_rate=FS, real=True)
        record = comms.awgn(record, snr, reference_power=np.mean(wav ** 2),
                            rng=rng)
    diag = rx.receive_passband(record, FS, FC, sps=sps,
                               return_diagnostics=True)
    out = diag.bits[:n_bits]
    errors = int(np.count_nonzero(out != bits[:out.size])) + n_bits - out.size
    return (errors, diag.start) if return_start else errors


class TestEveryArrivalPhaseDecodes:

    def test_the_default_preamble_is_64_symbols(self):
        # The cases below are about the default; a longer one would hide a
        # timing loop that needs its pull-in.
        assert comms.Transmitter("qpsk").preamble.size == 64
        assert comms.CommsReceiver("qpsk").preamble.size == 64

    @pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
    @pytest.mark.parametrize("lead", range(SPS))
    def test_noise_free_frame_has_no_bit_error(self, scheme, lead):
        assert _frame_errors(scheme, lead) == 0

    @pytest.mark.parametrize("sps", [4, 6, 16])
    def test_other_even_samples_per_symbol_at_every_arrival_phase(self,
                                                                  sps):
        for scheme in ("qpsk", "16qam"):
            for lead in range(sps):
                assert _frame_errors(scheme, lead, sps=sps,
                                     n_bits=4000) == 0, (scheme, lead)

    @pytest.mark.parametrize("lead", range(SPS))
    def test_qpsk_at_7dB_is_within_a_factor_two_of_theory(self, lead):
        n_frames, n_bits = 4, 8000
        errors = sum(_frame_errors("qpsk", lead, ebn0=7.0, seed=100 + s,
                                   n_bits=n_bits) for s in range(n_frames))
        ber = errors / (n_frames * n_bits)
        theory = float(comms.ber_theory("qpsk", 7.0))
        assert 0.5 * theory < ber < 2.0 * theory, (lead, ber, theory)

    @pytest.mark.parametrize("lead_symbols, lead_fraction",
                             [(5, 3), (40, 4), (1500, 4), (1500, 7)])
    def test_a_noisy_stretch_ahead_of_the_frame_does_not_move_the_sampling(
            self, lead_symbols, lead_fraction):
        """The loop starts on the frame, so noise ahead of it — however
        long — cannot walk the sampling phase off before the preamble."""
        lead = lead_symbols * SPS + lead_fraction
        n_frames, n_bits = 4, 8000
        errors = sum(_frame_errors("qpsk", lead, ebn0=7.0, seed=200 + s,
                                   n_bits=n_bits) for s in range(n_frames))
        ber = errors / (n_frames * n_bits)
        assert ber < 2.0 * float(comms.ber_theory("qpsk", 7.0)), (lead, ber)

    @pytest.mark.parametrize("lead", [0, 3, 8 * 5, 8 * 5 + 3, 8 * 5 + 4,
                                      8 * 21 + 7])
    def test_the_reported_start_counts_the_symbols_ahead_of_the_frame(
            self, lead):
        """The stretch ahead of the frame is read one symbol per ``sps``
        samples from the group delay, a last partial one included."""
        errors, start = _frame_errors("qpsk", lead, return_start=True)
        assert errors == 0
        assert start == -(-lead // SPS)


def _committed_symbols(record, sps=SPS, rolloff=0.25, span=8, loop_bw=0.005):
    """The symbols the receiver reads without a preamble to go by: one
    timing loop from the matched filter's group delay."""
    from uacpy.comms.phy import downconvert, rrc_matched_filter
    mf = rrc_matched_filter(downconvert(np.asarray(record, dtype=float),
                                        FS, FC), sps, rolloff, span)
    return comms.symbol_sync(mf, sps, loop_bw=loop_bw, start=span * sps)


def _bit_errors(bits, symbols, scheme="qpsk"):
    """Bit errors of the frame ``receive`` finds in a symbol stream."""
    got = comms.CommsReceiver(scheme).receive(symbols)[:bits.size]
    return int(np.count_nonzero(got != bits[:got.size])) + bits.size - got.size


class TestTheSamplingPhaseIsTakenOnceFromTheFirstPreamble:
    """The loop is started once, on the earliest alignment the preamble
    scores as a detection on, and tracks to the end of the record. A later
    alignment that scores as well is as likely an echo of the frame as
    another frame — an echo can be the stronger arrival — and restarting
    the loop on it, a sample off the grid the loop has kept, put one symbol
    too many into the stream (2031 bit errors of 4000 for an echo 80
    symbols late at half the level)."""

    N_BITS = 4000

    def _echo_record(self, delay, gain, lead=0, seed=0):
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, self.N_BITS)
        wav = comms.Transmitter("qpsk").transmit_passband(
            bits, sample_rate=FS, fc=FC, sps=SPS)
        channel = np.zeros(delay + 1)
        channel[0], channel[delay] = 1.0, gain
        return bits, np.concatenate([np.zeros(lead),
                                     np.convolve(wav, channel), np.zeros(64)])

    @pytest.mark.parametrize("gain", [0.3, 0.6, 0.9, 1.2])
    @pytest.mark.parametrize("delay_symbols", [20, 80, 1000])
    @pytest.mark.parametrize("extra", [0, 1, 3, 4])
    def test_an_echo_changes_nothing_of_a_frame_on_the_grid(
            self, extra, delay_symbols, gain):
        """A frame at the head of the record is on the loop's own grid:
        with an echo of any strength the symbols are those of the one loop
        from the group delay, in number and in value."""
        _, record = self._echo_record(delay_symbols * SPS + extra, gain)
        symbols = comms.CommsReceiver("qpsk").from_passband(record, FS, FC,
                                                            sps=SPS)
        assert np.array_equal(symbols, _committed_symbols(record))

    @pytest.mark.parametrize("gain", [0.3, 0.6, 0.9, 1.2])
    @pytest.mark.parametrize("delay_symbols", [20, 80, 1000])
    @pytest.mark.parametrize("extra", [0, 3])
    def test_an_echo_costs_a_frame_off_the_grid_what_it_costs_one_on_it(
            self, extra, delay_symbols, gain):
        """Where the frame sits on the sampling grid does not enter: three
        or four samples into the record it loses the bits the same frame
        loses at the head of the record, where the loop from the group
        delay is on its grid — none to an echo at 0.3, and what an
        unequalised receiver loses to a stronger one."""
        delay = delay_symbols * SPS + extra
        bits, on_grid = self._echo_record(delay, gain)
        reference = _bit_errors(bits, _committed_symbols(on_grid))
        if gain == 0.3:
            assert reference == 0
        rx = comms.CommsReceiver("qpsk")
        for lead in (3, 4):
            _, record = self._echo_record(delay, gain, lead=lead)
            symbols = rx.from_passband(record, FS, FC, sps=SPS)
            assert _bit_errors(bits, symbols) == reference, lead

    def _frames(self, gains, gaps, seed, snr_dB=12.0):
        """``(bits, record)``: one frame per gain, ``gaps[i]`` silent
        samples ahead of frame ``i``, and noise ``snr_dB`` below the
        first frame."""
        rng = np.random.default_rng(seed)
        tx = comms.Transmitter("qpsk")
        bits, pieces, reference = [], [], None
        for gain, gap in zip(gains, gaps):
            b = rng.integers(0, 2, self.N_BITS)
            wav = tx.transmit_passband(b, sample_rate=FS, fc=FC, sps=SPS)
            reference = np.mean(wav ** 2) if reference is None else reference
            bits.append(b)
            pieces += [np.zeros(gap), gain * wav]
        record = np.concatenate(pieces + [np.zeros(64)])
        return bits, comms.awgn(record, snr_dB, reference_power=reference,
                                rng=np.random.default_rng(100 + seed))

    def _first_frame_errors(self, bits, record):
        rx = comms.CommsReceiver("qpsk")
        symbols = rx.from_passband(record, FS, FC, sps=SPS)
        starts, _ = comms.detect_frames(symbols, rx.preamble)
        first = starts[0]
        got = rx.receive(symbols[first:first + rx.preamble.size
                                 + self.N_BITS // 2])
        return int(np.count_nonzero(got[:self.N_BITS] != bits[0]))

    @pytest.mark.parametrize("lead", range(SPS))
    @pytest.mark.parametrize("gains, gaps", [
        ((1.0, 2.0), (0, 500 * SPS + 4)),
        ((1.0, 2.0, 0.7), (0, 500 * SPS + 4, 311 * SPS + 6))])
    def test_the_first_frame_of_several_decodes_at_any_offset(
            self, gains, gaps, lead):
        """A stronger frame half a symbol off the first one's grid follows
        it: the first is read on its own phase, not on the stronger
        frame's."""
        bits, record = self._frames(gains, (lead,) + gaps[1:], seed=lead)
        assert self._first_frame_errors(bits, record) == 0

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("gains, gaps", [
        ((1.0, 2.0), (0, 500 * SPS + 4)),
        ((1.0, 2.0, 0.7), (0, 500 * SPS + 4, 311 * SPS + 6)),
        ((1.0, 0.05, 1.0), (0, 300 * SPS + 4, 300 * SPS + 4))])
    def test_later_frames_are_read_as_one_loop_from_the_group_delay_reads_them(
            self, gains, gaps, seed):
        """With the first frame on the grid nothing restarts the loop, so
        every later frame is sample for sample what the one loop gives."""
        _, record = self._frames(gains, gaps, seed)
        symbols = comms.CommsReceiver("qpsk").from_passband(record, FS, FC,
                                                            sps=SPS)
        assert np.array_equal(symbols, _committed_symbols(record))


class TestARecordWithNoPreambleIsReadAsOneLoop:
    """The sample-resolution alignment is used only where the preamble
    scores as a detection (0.5, the receiver's own threshold). Below it
    the best alignment is the best of ``sps`` times as many chances in
    noise, and reading the record on it biases what follows."""

    def test_a_record_cut_inside_the_payload(self):
        rng = np.random.default_rng(5)
        tx = comms.Transmitter("qpsk")
        wav = tx.transmit_passband(rng.integers(0, 2, 6000), sample_rate=FS,
                                   fc=FC, sps=SPS)
        rx = comms.CommsReceiver("qpsk")
        for cut_symbols, offset in ((100, 0), (100, 4), (1000, 0)):
            record = wav[cut_symbols * SPS + offset:]
            assert np.array_equal(rx.from_passband(record, FS, FC, sps=SPS),
                                  _committed_symbols(record))

    @pytest.mark.parametrize("n_symbols", [370, 3000])
    def test_a_record_of_noise(self, n_symbols):
        rx = comms.CommsReceiver("qpsk")
        for seed in range(12):
            record = np.random.default_rng(seed).standard_normal(
                n_symbols * SPS)
            assert np.array_equal(rx.from_passband(record, FS, FC, sps=SPS),
                                  _committed_symbols(record)), seed

    def test_a_frame_found_ahead_of_a_cut_one_leaves_the_rest_tracked(self):
        """A frame, then a record cut inside a second one's payload would
        hold no second preamble: the loop started on the first frame runs
        on through the rest."""
        bits = np.random.default_rng(2).integers(0, 2, 4000)
        tx = comms.Transmitter("qpsk")
        wav = tx.transmit_passband(bits, sample_rate=FS, fc=FC, sps=SPS)
        record = np.concatenate([np.zeros(5), wav, np.zeros(803),
                                 wav[300 * SPS:]])
        rx = comms.CommsReceiver("qpsk")
        got = rx.receive_passband(record, FS, FC, sps=SPS)
        assert np.array_equal(got[:bits.size], bits)


class TestAnOddNumberOfSamplesPerSymbol:
    """Half a symbol is not a whole number of samples when ``sps`` is odd.
    The timing-error detector reads the waveform midway between two
    symbol instants; read a half-sample off that midpoint, it sees a
    constant error larger than its own slope can cancel, and the loop
    slips symbols for the whole frame."""

    @pytest.mark.parametrize("sps", [3, 5, 7])
    def test_qpsk_decodes_noise_free_at_every_arrival_phase(self, sps):
        for lead in range(sps):
            assert _frame_errors("qpsk", lead, sps=sps) == 0, (sps, lead)

    @pytest.mark.parametrize("sps", [3, 5, 7])
    def test_the_loop_holds_the_symbol_grid(self, sps):
        """Started on the grid, the loop stays within a fifth of a sample
        of it over 3000 symbols; reading the midpoint a half-sample off,
        it drifted 14 to 20 symbols over 2000."""
        import uacpy.comms.sync as sync_module
        from uacpy.comms.phy import pulse_shape, rrc_matched_filter
        span, rolloff = 8, 0.25
        rng = np.random.default_rng(7)
        symbols = comms.Modulator("qpsk").modulate(rng.integers(0, 2, 6000))
        mf = rrc_matched_filter(pulse_shape(symbols, sps, rolloff, span),
                                sps, rolloff, span)
        positions, call = [], [0]
        real_interp = sync_module._interp

        def spy(x, idx):
            # The loop reads the on-time sample, then the midpoint one.
            if call[0] % 2 == 0:
                positions.append(float(idx))
            call[0] += 1
            return real_interp(x, idx)

        sync_module._interp = spy
        try:
            sync_module.symbol_sync(mf, sps, loop_bw=0.005, start=span * sps)
        finally:
            sync_module._interp = real_interp
        pos = np.asarray(positions)
        residual = pos - (span * sps + np.arange(pos.size) * sps)
        assert pos.size >= 3000
        assert np.abs(residual[:3000]).max() < 0.2 * sps / 3.0

    @pytest.mark.parametrize("sps", [3, 5, 7])
    def test_qpsk_at_7dB_is_within_a_factor_two_of_theory(self, sps):
        n_frames, n_bits = 6, 8000
        errors = sum(
            _frame_errors("qpsk", lead, ebn0=7.0, seed=300 + lead,
                          n_bits=n_bits, sps=sps)
            for lead in range(n_frames))
        ber = errors / (n_frames * n_bits)
        assert ber < 2.0 * float(comms.ber_theory("qpsk", 7.0)), (sps, ber)


class TestRecordsWithoutAFrame:
    """With no preamble to take the phase from, the symbols are still one
    per ``sps`` samples from the matched filter's group delay."""

    def test_a_silent_record_gives_one_symbol_per_sps_samples(self):
        rx = comms.CommsReceiver("qpsk")
        span = 8
        n = 4096
        sym = rx.from_passband(np.zeros(n), FS, FC, sps=SPS, span=span)
        assert not np.any(sym)
        # Matched-filter output is n + span*sps samples; the loop runs from
        # span*sps to two samples short of the end.
        assert sym.size == -(-(n - 2) // SPS)

    def test_a_record_shorter_than_the_preamble_is_not_refused(self):
        rx = comms.CommsReceiver("qpsk")
        sym = rx.from_passband(np.zeros(100), FS, FC, sps=SPS)
        assert sym.size == -(-(100 - 2) // SPS)
