"""The JANUS receiver decodes on what each chip measured, not on a sliced
bit: the Viterbi decoder is given every chip's two tone energies, so a chip
that barely favours one tone counts for little and a chip that measured
nothing counts for nothing.

The packet-success figures are held against the hard-decision receiver's on
the same channels: 0.305 in white noise at -10 dB in-band SNR and 0.58 on a
two-path channel half a chip apart at 0 dB, where the chip energies decode
0.75 and 0.98 (the 200 packets of each test below, known start).
"""

import warnings

import numpy as np
import pytest

from uacpy import comms

FS = 48000.0
BANDWIDTH = 4160.0
LEAD = 2400


def _packet_success(snr_dB, paths, n_packets, seed):
    """Fraction of random packets decoded bit-exactly from a known start.

    ``paths`` are ``(delay_s, gain)`` arrivals of the transmit waveform;
    white noise sets ``snr_dB`` over the JANUS band against the direct path.
    """
    rng = np.random.default_rng(seed)
    noise_std = np.sqrt(0.5 / 10.0 ** (snr_dB / 10.0) * (FS / 2.0) / BANDWIDTH)
    decoded = 0
    for _ in range(n_packets):
        bits = rng.integers(0, 2, 64)
        wav = comms.janus_modulate(bits, sample_rate=FS)
        x = np.zeros(LEAD + wav.size + 4800)
        for delay, gain in paths:
            k = LEAD + int(round(delay * FS))
            x[k:k + wav.size] += gain * wav
        x += rng.normal(0.0, noise_std, x.size)
        got = comms.janus_demodulate(x, FS, start=LEAD).bits
        decoded += int(np.array_equal(got, bits))
    return decoded / n_packets


class TestPacketSuccessIsTheSoftDecisionOne:

    def test_white_noise_at_minus_10_dB(self):
        # 200 packets: one standard deviation is 0.03 at 0.78, and the
        # hard-decision receiver's 0.32 sits eleven of them below the bound.
        assert _packet_success(-10.0, [(0.0, 1.0)], 200, seed=31) >= 0.66

    def test_two_paths_half_a_chip_apart_at_0_dB(self):
        # Half a chip (3.125 ms) puts the echo's previous chip over half of
        # every chip; 0.98 soft against 0.67 hard, one deviation 0.01.
        paths = [(0.0, 1.0), (0.003125, 1.0)]
        assert _packet_success(0.0, paths, 200, seed=32) >= 0.93

    def test_a_clean_packet_decodes_exactly(self):
        rng = np.random.default_rng(5)
        for _ in range(8):
            bits = rng.integers(0, 2, 64)
            wav = comms.janus_modulate(bits, sample_rate=FS)
            got = comms.janus_demodulate(wav, FS, start=0).bits
            assert np.array_equal(got, bits)


class TestTheSoftDecoderOnHardSymbols:

    def test_symbols_at_full_confidence_decode_as_the_hard_decoder_does(
            self):
        """On +/-1 symbols the correlation cost is the Hamming distance,
        scaled and shifted, so both decoders select the same path, with
        channel errors past what the code corrects included."""
        from uacpy.comms.janus import _decode_soft
        rng = np.random.default_rng(9)
        for n_errors in (0, 3, 8, 20, 40):
            symbols = comms.janus_encode(rng.integers(0, 2, 64))
            flipped = rng.choice(symbols.size, n_errors, replace=False)
            symbols[flipped] ^= 1
            assert np.array_equal(_decode_soft(2.0 * symbols - 1.0),
                                  comms.janus_decode(symbols))


class TestChipsThatMeasuredNothing:

    @staticmethod
    def _packet_bits():
        return comms.JanusPacket(class_id=77, app_type=3,
                                 app_data=np.ones(34, dtype=int)).to_bits()

    def test_silent_chips_are_erasures_not_zeros(self):
        """Blanking 30 of the 144 data chips leaves them without a vote: the
        code recovers the packet from the rest. Sliced, each blank chip is a
        0, and those 30 carry about 15 wrong symbols into the decoder."""
        bits = self._packet_bits()
        wav = comms.janus_modulate(bits, sample_rate=FS)
        chip = 300
        blank = np.random.default_rng(2).choice(144, 30, replace=False)
        for i in blank:
            wav[(32 + i) * chip:(33 + i) * chip] = 0.0
        got, ok = comms.janus_demodulate(wav, FS, start=0)
        assert ok and np.array_equal(got, bits)

    def test_a_silent_record_holds_no_packet(self):
        packet, reception = comms.janus_receive(np.zeros(96000), FS)
        assert packet is None
        assert reception.bits is None and reception.crc_ok is False

    def test_a_silent_frame_at_a_given_start_holds_no_packet(self):
        bits, ok = comms.janus_demodulate(np.zeros(96000), FS, start=1000)
        assert bits is None and ok is False

    def test_a_click_in_silence_holds_no_packet(self):
        """One non-zero sample puts the same energy on both tones of the
        chip it falls in: energy, and still no vote."""
        x = np.zeros(96000)
        x[30000] = 1.0
        bits, ok = comms.janus_demodulate(x, FS, start=1000)
        assert bits is None and ok is False

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_a_record_of_non_finite_samples_holds_no_packet(self, bad):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bits, ok = comms.janus_demodulate(np.full(96000, bad), FS,
                                              start=1000)
        assert bits is None and ok is False

    def test_silence_with_a_few_non_finite_samples_holds_no_packet(self):
        x = np.zeros(96000)
        x[40000:40010] = np.nan
        x[50000] = np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bits, ok = comms.janus_demodulate(x, FS, start=1000)
        assert bits is None and ok is False

    def test_a_chip_holding_a_non_finite_sample_is_an_erasure(self):
        """A NaN or an infinity in a chip leaves it without a vote; the
        packet is decoded from the other chips."""
        bits = self._packet_bits()
        wav = comms.janus_modulate(bits, sample_rate=FS)
        chip = 300
        hit = np.random.default_rng(4).choice(144, 12, replace=False)
        for n, i in enumerate(hit):
            wav[(32 + i) * chip + 17] = (np.nan, np.inf, -np.inf)[n % 3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got, ok = comms.janus_demodulate(wav, FS, start=0)
        assert ok and np.array_equal(got, bits)

    def test_silence_after_the_tail_of_a_packet_holds_no_packet(self):
        """A noiseless record that begins 72 chips into a packet: whatever
        the detector settles on, no all-zero packet with a valid CRC comes
        out of the silence that follows."""
        wav = comms.janus_modulate(self._packet_bits(), sample_rate=FS)
        x = np.concatenate([wav[72 * 300:], np.zeros(int(1.5 * FS))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, reception = comms.janus_receive(x, FS)
        assert reception.crc_ok is False
