"""The transfer function a pulse of a given length sees.

``H(f)`` as a model returns it is the continuous-wave answer: every path
present at once, interfering. A pulse of duration ``T`` does not meet that
channel — two copies of it interfere only where they overlap, so arrivals
further apart than ``T`` arrive as separate echoes and do not add. Two
routes to the pulse's own ``H``:

* :meth:`Arrivals.transfer_function` on a delay-windowed arrival set, which
  is exact but needs paths, so it is Bellhop's alone;
* :meth:`Field.truncate_response`, which cuts the impulse response of any
  broadband ``H(f)`` and therefore works for a wave model too.

The pair of them is the point, so the two are checked against each other on
the same arrivals as well as separately against closed forms.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Arrivals, Field
from uacpy.acoustic_signal import lfm_chirp, tone_burst
from uacpy.tests.conftest import recorded_warnings

DF, N_FREQ, F0 = 5.0, 128, 1000.0
FREQS = F0 + DF * np.arange(N_FREQ)
RECORD = 1.0 / DF                       # 200 ms
SPEED = 1500.0                          # the moved synthesis tests' reference speed
RATE = 8000.0                           # and their waveform rate
DT = RECORD / N_FREQ                    # 1.5625 ms, the band's resolution
GAP = 26 * DT                           # 40.625 ms, on a sample instant
AMPS = (1.0, 0.5)


def _two_path_field(gap=GAP, amps=AMPS, freqs=FREQS):
    """``H(f)`` of two paths, the second ``gap`` later and quieter.

    Both delays sit on sample instants of the ``1/df`` record, so the band's
    own resolution kernel is a delta and the test measures the cut rather
    than the leakage around it.
    """
    delays = np.array([1 * DT, 1 * DT + gap])
    H = (np.asarray(amps)[:, None]
         * np.exp(-2j * np.pi * np.outer(delays, freqs))).sum(0)
    return Field(data=H.reshape(1, 1, freqs.size),
                 coords={'depth': np.array([10.0]),
                         'range': np.array([100.0]),
                         'frequency': np.asarray(freqs, dtype=float)})


def _ripple_dB(field):
    mag = np.abs(np.asarray(field.data).ravel())
    return float(20.0 * np.log10(mag.max() / mag.min()))


def _two_path_arrivals(gap=GAP, amps=AMPS):
    """The same two paths as an ``Arrivals``, for the cross-check."""
    return Arrivals(
        arrivals=[{'delay': 1 * DT, 'amplitude': amps[0], 'phase': 0.0,
                   'delay_imag': 0.0},
                  {'delay': 1 * DT + gap, 'amplitude': amps[1], 'phase': 0.0,
                   'delay_imag': 0.0}],
        receiver_depths=[10.0], receiver_ranges=[100.0],
        model='Test', frequencies=F0)


class TestTheFoldWarningIsPinnedOnBothSides:
    """The far-half fold warning, held at both bounds and across windows.

    The negative control carries far-half energy (~0.001 of the total), so a
    threshold set far below 0.02 fires on it; a control with none would pass
    for any positive threshold. The ``window='hann'`` case pins the window
    centre, which re-deriving from the taper (a boxcar's LEFT EDGE) would
    misplace.
    """

    @staticmethod
    def two_paths(df, gap, amplitude=1.0, first=0.010):
        f = np.arange(25.0, 4000.0, df)
        h = (np.exp(-2j * np.pi * f * first)
             + amplitude * np.exp(-2j * np.pi * f * (first + gap)))
        return Field(data=h.reshape(1, 1, -1),
                     coords={'depth': [0.0], 'range': [1.0], 'frequency': f},
                     frequencies=f)

    @staticmethod
    def warned(field, duration=0.005, **kw):
        with recorded_warnings() as caught:
            field.truncate_response(duration, **kw)
        return any('furthest from the window' in str(w.message)
                   for w in caught)

    def test_a_channel_that_cannot_fold_is_not_accused_of_folding(self):
        """The LOW bound, and the side that actually bit.

        Two equal paths 100 ms apart in a 500 ms record: the spread is a
        fifth of the record, so nothing can have wrapped. It carries real
        far-half energy (~0.001 of the total), so a threshold set much
        below 0.02 fires on it — which is what makes this pin the bound
        rather than merely pass.
        """
        assert not self.warned(self.two_paths(2.0, 0.100))
        assert not self.warned(self.two_paths(2.0, 0.100, amplitude=0.7))

    def test_a_folded_path_is_named(self):
        """The HIGH bound: a 100 ms gap in a 50 ms record must wrap."""
        assert self.warned(self.two_paths(20.0, 0.100))
        assert self.warned(self.two_paths(20.0, 0.300))

    def test_the_verdict_does_not_depend_on_the_window_shape(self):
        """The window centre comes from the caller, not from ``argmax``.

        ``argmax`` on a boxcar returns its left edge, so a centre re-derived
        inside the warning rotates the far-half mask by the window's
        half-width for None and not at all for 'hann' — the same
        channel and cut then disagree by window shape.
        """
        # The first two are comfortably either side and would agree even
        # with a rotated mask — they are here as controls. The THIRD sits
        # where the rotation matters: under a centre taken from
        # ``argmax(taper)`` it reads none=False, hann=True, and it was
        # found by sweeping for a split rather than guessed.
        for field, cut in ((self.two_paths(2.0, 0.100), 0.005),
                           (self.two_paths(20.0, 0.100), 0.005),
                           (self.two_paths(5.0, 0.150, amplitude=0.5), 0.020)):
            assert (self.warned(field, window=None, duration=cut)
                    == self.warned(field, window='hann', duration=cut))


class TestAPulseOnlyInterferesWithWhatItOverlaps:
    """``Field.truncate_response`` is the separability criterion applied."""

    def test_a_path_beyond_the_pulse_leaves_the_response(self):
        """The whole point. Two paths 40.6 ms apart ripple by
        ``20log10((a+b)/(a-b))`` under a continuous wave; a 20 ms pulse
        cannot overlap them, so its channel is the first path alone — flat,
        at that path's own amplitude."""
        field = _two_path_field()
        assert _ripple_dB(field) == pytest.approx(
            20 * np.log10(sum(AMPS) / (AMPS[0] - AMPS[1])), abs=1e-6)
        cut = np.abs(np.asarray(
            field.truncate_response(0.020).data).ravel())
        assert cut.max() - cut.min() == pytest.approx(0.0, abs=1e-9), (
            f'the cut channel still ripples by {cut.max() - cut.min():g}')
        assert cut.mean() == pytest.approx(AMPS[0], abs=1e-9)

    def test_a_path_within_the_pulse_interferes_as_under_a_tone(self):
        """A longer pulse overlaps both, and then the cut must give the
        continuous-wave answer back — otherwise it is removing energy on its
        own account rather than applying a criterion."""
        field = _two_path_field()
        cut = field.truncate_response(0.050)
        assert _ripple_dB(cut) == pytest.approx(_ripple_dB(field), abs=1e-6)

    def test_an_unsolved_bin_makes_its_cell_no_data_and_says_so(self):
        """A NaN bin is a frequency the model did not solve: the cell's cut
        H is NaN throughout (no data), and the notice every synthesis gives
        names the bin."""
        field = _two_path_field()
        holed = np.array(field.data)
        holed[..., 7] = np.nan
        with recorded_warnings() as record:
            cut = field.replace(data=holed).truncate_response(0.020)
        assert np.all(np.isnan(np.asarray(cut.data)))
        said = [str(w.message) for w in record]
        assert any(m.startswith('Field.truncate_response: 1 of 1 cell(s) of '
                                'H(f) hold bins the model did not solve')
                   and f'{FREQS[7]:g}' in m for m in said), said
        with recorded_warnings() as record:
            field.truncate_response(0.020)
        assert not [w for w in record if 'did not solve' in str(w.message)]

    @pytest.mark.parametrize('fraction,keeps', [(0.98, False), (1.02, True)])
    def test_the_window_reaches_one_pulse_length_either_side(self, fraction,
                                                             keeps):
        """Both sides of the threshold. Overlap needs ``|dtau| < T``, so a
        pulse just shorter than the gap must drop the far path and one just
        longer must keep it — a half-width convention fails the first of
        these and a two-pulse one fails the second."""
        cut = _two_path_field().truncate_response(GAP * fraction)
        rippled = _ripple_dB(cut) > 1.0
        assert rippled is keeps, (
            f'pulse {fraction:g} x the {GAP * 1e3:.1f} ms gap gave '
            f'{_ripple_dB(cut):.3f} dB of ripple')

    def test_the_window_reaches_round_the_end_of_the_record(self):
        """The record is one period, so a window centred near its start
        reaches back round to its end — and a path that arrives just before
        the origin sits there. Measuring the offset without that wrap
        silently drops it, and every fixture whose paths all follow the
        origin passes anyway."""
        # Second path 5 ms BEFORE the first, which on a 200 ms record lands
        # at 195 ms: circularly 5 ms away, linearly 190 ms away.
        delays = np.array([1 * DT, 1 * DT - 3 * DT + RECORD])
        H = (np.asarray(AMPS)[:, None]
             * np.exp(-2j * np.pi * np.outer(delays, FREQS))).sum(0)
        field = Field(data=H.reshape(1, 1, FREQS.size),
                      coords={'depth': np.array([10.0]),
                              'range': np.array([100.0]),
                              'frequency': FREQS})
        cut = field.truncate_response(0.020)
        assert _ripple_dB(cut) == pytest.approx(_ripple_dB(field), abs=1e-6), (
            f'a path {3 * DT * 1e3:.2f} ms before the origin was dropped by a '
            f'{20:g} ms pulse: ripple fell from {_ripple_dB(field):.3f} to '
            f'{_ripple_dB(cut):.3f} dB')

    def test_a_response_reaching_the_far_half_is_named(self):
        """Energy where a well-sized record would be empty is named.

        The measure is the FAR HALF of the record from the window, not the
        whole complement of it — energy just outside the window is what a
        cut exists to remove. What lands in the far half is ambiguous: this
        fixture's second path sits at 0.451 of a 70 ms record and has NOT
        folded, and the warning says so, offering both readings rather than
        asserting one. Matching on the far-half phrase rather than on
        'folded' is deliberate: the old name and the old match both claimed
        a fold this fixture does not contain.
        """
        coarse = np.linspace(F0, F0 + 100.0, 8)          # record 70 ms
        field = _two_path_field(gap=0.030, amps=(1.0, 1.0), freqs=coarse)
        with pytest.warns(UserWarning, match='furthest from the window'):
            field.truncate_response(0.002)

    def test_a_decayed_response_is_not_named(self):
        """The complement: the warning must stay silent when the record does
        hold the response, or it says nothing about the case it exists for."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _two_path_field().truncate_response(0.020)

    def test_the_tapered_cut_removes_the_same_path_with_a_lower_skirt(self):
        """``window='hann'`` is the same criterion, softened. It must still
        drop the far path, and its own skirt on H must be below the
        rectangle's."""
        field = _two_path_field()
        box = np.abs(np.asarray(field.truncate_response(0.020).data).ravel())
        han = np.abs(np.asarray(
            field.truncate_response(0.020, window='hann').data).ravel())
        assert box.mean() == pytest.approx(AMPS[0], abs=1e-9)
        assert han.mean() == pytest.approx(AMPS[0], abs=1e-3)
        assert han.max() - han.min() <= box.max() - box.min() + 1e-9

    def test_every_cell_is_cut_on_its_own_arrival(self):
        """``origin='peak'`` is per cell. A field whose two cells arrive at
        different times must keep both, which a single shared origin cannot
        do."""
        early = _two_path_field()
        # A whole number of samples of delay, so this cell's paths land on
        # sample instants too and the test still measures the cut.
        late = Field(data=np.asarray(early.data)
                     * np.exp(-2j * np.pi * FREQS * (38 * DT)),
                     coords=dict(early.coords))
        stacked = Field(
            data=np.concatenate([early.data, late.data], axis=0),
            coords={'depth': np.array([10.0, 20.0]),
                    'range': np.array([100.0]), 'frequency': FREQS})
        cut = np.abs(np.asarray(stacked.truncate_response(0.020).data))
        for cell in (0, 1):
            row = cut[cell, 0]
            assert row.mean() == pytest.approx(AMPS[0], abs=1e-9), (
                f'cell {cell} kept {row.mean():g}, not the {AMPS[0]:g} its '
                f'own first arrival delivers')

    @pytest.mark.parametrize('kwargs,message', [
        ({'duration': 0.0}, 'positive'),
        ({'duration': RECORD}, 'no-op'),
        ({'duration': 0.02, 'window': 'blackman'}, "must be 'boxcar'"),
        ({'duration': 0.02, 'origin': 'first'}, 'origin'),
        ({'duration': 0.02, 'origin': 5.0}, 'outside'),
    ])
    def test_it_refuses_what_it_cannot_answer(self, kwargs, message):
        with pytest.raises(ConfigurationError, match=message):
            _two_path_field().truncate_response(**kwargs)

    def test_it_refuses_a_field_with_no_phase(self):
        """A dB or TL field has no impulse response to cut."""
        field = _two_path_field().to_dB()
        with pytest.raises(ConfigurationError, match='complex'):
            field.truncate_response(0.020)

    def test_it_refuses_a_field_with_no_frequency_axis(self):
        field = Field(data=np.ones((1, 3)) + 0j,
                      coords={'depth': np.array([1.0]),
                              'time': np.arange(3.0)})
        with pytest.raises(ConfigurationError, match='frequency axis'):
            field.truncate_response(0.020)


class TestArrivalsAnswerForTheirOwnPaths:
    """``Arrivals.transfer_function`` sums the paths it is left holding."""

    def test_it_is_the_sum_over_paths_of_their_phase_terms(self):
        H = np.asarray(
            _two_path_arrivals().transfer_function(FREQS).data).ravel()
        expected = np.asarray(_two_path_field().data).ravel()
        assert np.allclose(H, expected, atol=1e-12)

    def test_the_absorption_in_im_tau_is_applied_at_each_frequency(self):
        """Bellhop keeps volume absorption in ``Im tau``, so the amplitude a
        path delivers is a function of frequency — ``A exp(2 pi f Im tau)``.
        Freezing it at the result's own frequency hands back a band with no
        absorption slope across it, which a fixture with ``delay_imag = 0``
        cannot tell from the right answer."""
        im_tau = -1e-5
        arr = Arrivals(
            arrivals=[{'delay': 1 * DT, 'amplitude': 1.0, 'phase': 0.0,
                       'delay_imag': im_tau}],
            receiver_depths=[10.0], receiver_ranges=[100.0],
            model='Test', frequencies=F0)
        mag = np.abs(np.asarray(
            arr.transfer_function(FREQS).data).ravel())
        expected = np.exp(2.0 * np.pi * FREQS * im_tau)
        assert np.allclose(mag, expected, rtol=1e-12), (
            f'band tilt is {20 * np.log10(mag[-1] / mag[0]):.4f} dB; '
            f'exp(2 pi f Im tau) gives '
            f'{20 * np.log10(expected[-1] / expected[0]):.4f} dB')
        # And it is a tilt worth having: a frozen amplitude would be flat.
        assert 20 * np.log10(mag[0] / mag[-1]) > 0.3

    def test_it_places_the_answer_on_the_cell_it_came_from(self):
        field = _two_path_arrivals().transfer_function(FREQS)
        assert list(field.coords) == ['depth', 'range', 'frequency']
        assert field.coords['depth'][0] == pytest.approx(10.0)
        assert field.coords['range'][0] == pytest.approx(100.0)

    def test_a_delay_window_is_what_makes_it_a_pulse_s_channel(self):
        """Dropping the far path by hand gives the first path alone — the
        path-domain statement of the same criterion."""
        arr = _two_path_arrivals()
        near = arr.window(delay=(None, 1 * DT + 0.020))
        assert len(near) == 1
        H = np.abs(np.asarray(near.transfer_function(FREQS).data).ravel())
        assert H.max() - H.min() == pytest.approx(0.0, abs=1e-12)
        assert H.mean() == pytest.approx(AMPS[0], abs=1e-12)

    @pytest.mark.parametrize('frequencies,message', [
        ([], 'empty'),
        ([1000.0, np.nan], 'finite'),
        ([-10.0, 1000.0], 'non-negative'),
    ])
    def test_it_refuses_a_grid_it_cannot_evaluate_on(self, frequencies,
                                                     message):
        with pytest.raises(ConfigurationError, match=message):
            _two_path_arrivals().transfer_function(frequencies)


class TestTheTwoRoutesToAPulseChannelAgree:
    """The cross-check that licenses the model-independent route.

    ``window(delay=...).transfer_function(...)`` knows the paths and drops
    them exactly. ``transfer_function(...).truncate_response(...)`` sees only
    ``H(f)`` and has to find them in the response. On a set where both apply,
    they must land on the same channel — that is what says the second may be
    used on a wave model, which has no paths to drop.
    """

    def test_windowing_the_paths_and_cutting_the_response_agree(self):
        arr = _two_path_arrivals()
        pulse = 0.020
        by_path = np.asarray(
            arr.window(delay=(None, 1 * DT + pulse))
            .transfer_function(FREQS).data).ravel()
        by_response = np.asarray(
            arr.transfer_function(FREQS).truncate_response(pulse).data
        ).ravel()
        worst = float(np.abs(by_response - by_path).max())
        assert worst < 1e-9, (
            f'the two routes differ by {worst:g}; by-path |H| = '
            f'{np.abs(by_path).mean():g}, by-response '
            f'{np.abs(by_response).mean():g}')

    def test_they_agree_when_the_pulse_keeps_both_paths_too(self):
        """Agreement on the flat case alone would pass for a cut that always
        returns one path. This is the same comparison where the answer is
        the two-path interference."""
        arr = _two_path_arrivals()
        by_path = np.asarray(arr.transfer_function(FREQS).data).ravel()
        by_response = np.asarray(
            arr.transfer_function(FREQS).truncate_response(0.050).data
        ).ravel()
        assert np.abs(by_response - by_path).max() < 1e-9


@pytest.mark.requires_binary
class TestTheSumOverPathsIsTheModelsOwnBroadbandRun:
    """``Arrivals.transfer_function`` against ``RunMode.BROADBAND``.

    The closed forms above pin the expression; this pins that the expression
    is the one the model evaluates. It matters because a caller who trusts
    the agreement stops launching the second run — as
    ``bellhop_bottom_com/symbol_channel.py`` does, on a grid of tens of
    thousands of points that is free as a sum over paths and is not free as a
    model launch.
    """

    RANGE_M, DEPTH_M, FC = 4000.0, 36.0, 50.0

    @classmethod
    def _run(cls):
        from uacpy.core.receiver import Receiver
        from uacpy.core.source import Source
        from uacpy.models import Bellhop, RunMode
        from uacpy.tests.conftest import make_pekeris
        env = make_pekeris(name='pekeris-transfer-function', density=1.7)
        rcv = Receiver(depths=np.array([cls.DEPTH_M]),
                       ranges=np.array([cls.RANGE_M]))
        grid = np.linspace(cls.FC - 25.0, cls.FC + 25.0, 51)
        arrivals = Bellhop(verbose=False).run(
            env, Source(depths=cls.DEPTH_M, frequencies=cls.FC), rcv,
            run_mode=RunMode.ARRIVALS)
        broadband = Bellhop(verbose=False).run(
            env, Source(depths=cls.DEPTH_M, frequencies=grid), rcv,
            run_mode=RunMode.BROADBAND, frequencies=grid)
        return arrivals, broadband, grid

    def test_it_reproduces_the_broadband_run_to_floating_point(self):
        arrivals, broadband, grid = self._run()
        # A one-path cell agrees under any phase convention; this guide has
        # dozens of distinct paths at the cell (78 with the default hat
        # beams), so their sum is what is being compared.
        assert len(arrivals) > 30, len(arrivals)
        mine = np.asarray(arrivals.transfer_function(grid).data).ravel()
        theirs = np.asarray(broadband.data).ravel()
        level = float(np.abs(
            20.0 * np.log10(np.abs(mine) / np.abs(theirs))).max())
        phase = float(np.abs(np.angle(mine / theirs)).max())
        assert level < 1e-6, f'levels differ by up to {level:g} dB'
        assert phase < 1e-6, f'phases differ by up to {phase:g} rad'

    def test_it_lands_on_the_cell_the_run_asked_for(self):
        arrivals, broadband, grid = self._run()
        field = arrivals.transfer_function(grid)
        assert field.coords['depth'][0] == pytest.approx(
            broadband.coords['depth'][0])
        assert field.coords['range'][0] == pytest.approx(
            broadband.coords['range'][0])


class TestABandStartingOnTheRoundingBoundaryIsPlacedWhole:
    """The band is placed on the DFT lattice from its first sample, bin
    ``round(f[0]/df) + k`` for sample ``k``, and de-rotated by ONE common
    offset. A band whose ``freqs[0]/df`` sits on the .5 rounding boundary is
    therefore placed whole like any other; rounding each sample on its own
    would put part of it a whole bin out (a two-path SEL of 52.34 dB against
    a true 54.01 on 25 Hz-4 kHz at ``df`` = 2/3).
    """

    @staticmethod
    def two_paths(df):
        f = np.arange(25.0, 4000.0, df)
        h = (np.exp(-2j * np.pi * f * 0.100)
             + 0.6 * np.exp(-2j * np.pi * f * 0.130)) / 100.0
        return Field(data=h.reshape(1, 1, -1),
                     coords={'depth': [10.0], 'range': [100.0],
                             'frequency': f}, frequencies=f)

    def level(self, df):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return float(self.two_paths(df).sound_exposure_level(source_waveform=tone_burst(500.0, 5, sample_rate=RATE)[1],
                                                                 sample_rate=RATE).dB[0, 0])

    def test_a_grid_on_the_rounding_boundary_gives_its_neighbours_level(self):
        for df in (2.0 / 3.0, 25.0 / 40.5):       # freqs[0]/df = 37.5, 40.5
            assert (25.0 / df) % 1 == pytest.approx(0.5), df
            assert self.level(df) == pytest.approx(54.0108, abs=1e-3), df

    def test_grids_either_side_of_it_agree_exactly(self):
        for df in (0.665, 0.670, 1.0, 5.0, 25.0):
            assert self.level(df) == pytest.approx(54.0108, abs=1e-3), df

    def test_a_synthesis_band_grid_on_the_boundary_is_the_direct_sum(self):
        # synthesis_band's grid for centre = bandwidth = 100 Hz and a 0.12 s
        # record is linspace(50, 150, 14): f[0]/df = 6.4999999999999.
        from uacpy.acoustic_signal import synthesis_band
        f = synthesis_band(np.array([0.0]), np.array([1.0]), bandwidth=100.0,
                           fc=100.0, output_duration=0.1202, margin=1.0)
        df = f[1] - f[0]
        assert f.size == 14 and (f[0] / df) % 1 == pytest.approx(0.5)
        h = np.exp(-2j * np.pi * f * 0.03)
        trace = Field(data=h.reshape(1, 1, -1),
                      coords={'depth': [10.0], 'range': [100.0],
                              'frequency': f}, frequencies=f).to_time_trace(
            sample_rate=1000.0, t_start=0.0)
        t = trace.coords['time']
        direct = 2.0 * np.real(
            (h[None, :] * np.exp(2j * np.pi * f[None, :] * t[:, None])).sum(1)
            * df)
        np.testing.assert_allclose(trace.data.ravel(), direct,
                                   atol=1e-12 * np.abs(direct).max())

    @pytest.mark.parametrize('freqs', [
        [100.0, 110.0, 130.0, 140.0],       # a gap: 130 Hz is not bin 12
        [140.0, 130.0, 120.0, 110.0],       # uniform but descending
    ])
    def test_an_axis_the_lattice_cannot_hold_is_refused(self, freqs):
        # Placing sample k on bin round(f[0]/df) + k holds only on a uniform
        # ascending axis; with no source waveform the synthesis grid's own
        # check is the one that refuses any other.
        f = np.asarray(freqs)
        field = Field(data=np.ones((1, 1, f.size), dtype=complex),
                      coords={'depth': [10.0], 'range': [100.0],
                              'frequency': f})
        with pytest.raises(ConfigurationError,
                           match='uniformly spaced and ascending'):
            field.to_time_trace(sample_rate=1000.0, t_start=0.0)


class TestOneSignalAtOneReceiver:
    """``to_time_trace(source_waveform=...)`` — the received signal at a position.

    ``synthesize_time_series`` convolves every cell; this is the one-receiver
    form, which takes the waveform itself and evaluates its exact spectrum on
    the field's axis.
    """

    RATE = 8000.0

    @staticmethod
    def spreading_field():
        f = np.arange(25.0, 4000.0, 25.0)
        d = np.array([10.0, 50.0])
        r = np.array([100.0, 500.0])
        rr = r[None, :, None]
        h = (np.exp(-2j * np.pi * f[None, None, :] * rr / SPEED) / rr)
        return Field(data=h * np.ones((d.size, 1, 1)),
                     coords={'depth': d, 'range': r, 'frequency': f},
                     frequencies=f)

    def trace(self, field, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return field.to_time_trace(window=None, **kw)

    def test_the_pulse_arrives_at_the_geometric_travel_time(self):
        field = self.spreading_field()
        waveform = lfm_chirp(300.0, 900.0, 0.020, sample_rate=self.RATE)[1]
        out = self.trace(field, depth=50.0, range=500.0,
                         source_waveform=waveform, sample_rate=self.RATE)
        pressure = np.asarray(out.data).real
        times = np.asarray(out.coords['time'])
        power = pressure ** 2
        # The CENTROID, not the peak: an LFM's envelope is flat, so which
        # sample peaks is arbitrary within the pulse, and a peak test on a
        # record barely longer than the pulse passes for any placement at
        # all — including a time-advanced field. The centroid of a T-long
        # pulse starting at tau sits at tau + T/2.
        centroid = float(np.sum(times * power) / power.sum())
        expected = 500.0 / SPEED + 0.5 * waveform.size / self.RATE
        assert centroid == pytest.approx(expected, abs=3.0e-3)

    def test_the_amplitude_follows_one_over_range(self):
        field = self.spreading_field()
        waveform = tone_burst(500.0, 5, sample_rate=self.RATE)[1]
        near = self.trace(field, depth=50.0, range=100.0,
                          source_waveform=waveform, sample_rate=self.RATE)
        far = self.trace(field, depth=50.0, range=500.0,
                         source_waveform=waveform, sample_rate=self.RATE)
        ratio = (np.abs(np.asarray(near.data).real).max()
                 / np.abs(np.asarray(far.data).real).max())
        assert ratio == pytest.approx(5.0, rel=0.05)

    def test_the_cell_it_used_is_recorded(self):
        field = self.spreading_field()
        out = self.trace(field, depth=50.0, range=500.0,
                         source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE)[1],
                         sample_rate=self.RATE)
        assert out.pinned['depth'] == 50.0
        assert out.pinned['range'] == 500.0

    def test_a_receiver_off_the_grid_says_so(self):
        """The failure this guards is silent, not loud.

        The match is to the nearest stored coordinate, so asking for 5 km on
        a grid ending at 500 m returns a perfectly ordinary trace — of the
        wrong place.
        """
        field = self.spreading_field()
        with pytest.warns(UserWarning, match="lies outside the 'range' axis"):
            out = field.to_time_trace(
                depth=50.0, range=5000.0, window=None,
                source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE)[1],
                sample_rate=self.RATE)
        assert out.pinned['range'] == 500.0

    def test_a_receiver_on_the_grid_is_quiet(self):
        field = self.spreading_field()
        # Only this warning is asserted on: the synthesis raises its own
        # unrelated ones (no stamped sound speed on a hand-built Field), and
        # an 'error' filter over all UserWarnings would pass for the wrong
        # reason. 300 m is BETWEEN stored ranges, which is a snap and not an
        # off-grid request.
        with recorded_warnings() as caught:
            field.to_time_trace(
                depth=50.0, range=300.0, window=None,
                source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE)[1],
                sample_rate=self.RATE)
        assert not [w for w in caught
                    if 'lies outside' in str(w.message)]

    def off_grid_notices(self, field, range_m):
        with recorded_warnings() as caught:
            field.to_time_trace(
                depth=50.0, range=range_m, window=None,
                source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE)[1],
                sample_rate=self.RATE)
        return [w for w in caught if 'lies outside' in str(w.message)]

    @pytest.mark.parametrize('range_m,outside', [
        # The cell is taken as by Field.at: a label more than half the edge
        # step (200 m on the 100-500 m axis) past either end is off it.
        (500.0 + 199.0, False), (500.0 + 201.0, True),
        (100.0 - 199.0, False), (100.0 - 201.0, True),
    ])
    def test_the_grid_edge_is_half_a_sample_step_as_at_takes_it(
            self, range_m, outside):
        assert bool(self.off_grid_notices(self.spreading_field(),
                                          range_m)) is outside

    def test_a_range_read_back_through_a_deck_is_on_its_own_grid(self):
        """The defect this guards: Bellhop's deck stored 4975.879396984925 m
        as 4975.879 m, and asking for the Receiver's own range drew "range=
        4975.88 is outside the grid (4975.88 to 4975.88)"."""
        f = np.arange(25.0, 4000.0, 25.0)
        field = Field(data=np.ones((2, 1, f.size), dtype=complex),
                      coords={'depth': np.array([10.0, 50.0]),
                              'range': np.array([4975.879]),
                              'frequency': f},
                      frequencies=f)
        assert self.off_grid_notices(field, 4975.879396984925) == []

    def test_a_waveform_without_a_sample_rate_is_refused(self):
        field = self.spreading_field()
        with pytest.raises(TypeError, match="sample_rate"):
            field.to_time_trace(
                depth=50.0, range=500.0,
                source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE)[1])

    def test_the_generators_time_signal_pair_is_refused(self):
        field = self.spreading_field()
        with pytest.raises(ConfigurationError, match="1-D signal"):
            field.to_time_trace(depth=50.0, range=500.0,
                                source_waveform=tone_burst(500.0, 5, sample_rate=self.RATE),
                                sample_rate=self.RATE)


# ── A channel statistic is one receiver's, like the channel itself ──────────

def _two_cell_arrivals():
    from uacpy.core.results import Arrivals
    recs = []
    for r_idx, (t0, rng) in enumerate(((0.667, 1000.0), (3.667, 10000.0))):
        for k, (dt, a) in enumerate(((0.0, 1.0), (1e-3, 0.5))):
            recs.append({'delay': t0 + dt, 'amplitude': a, 'phase': 0.0,
                         'src_idx': 0, 'depth_idx': 0, 'range_idx': r_idx})
    return Arrivals(arrivals=recs, receiver_depths=[50.0],
                    receiver_ranges=[1000.0, 10000.0], model='two-cell',
                    frequencies=1000.0)


class TestChannelStatisticsAreOneReceivers:
    """Pooled, the 1 km and 10 km cells read a 3 s "delay spread" where each
    receiver's channel is 0.4 ms wide."""

    @pytest.mark.parametrize('call', [
        lambda a, **kw: a.rms_delay_spread(**kw),
        lambda a, **kw: a.energy_support(**kw),
        lambda a, **kw: a.coherence_bandwidth(**kw),
        lambda a, **kw: a.channel_regime(1000.0, **kw),
    ])
    def test_several_cells_need_a_receiver(self, call):
        with pytest.raises(ConfigurationError, match="receiver"):
            call(_two_cell_arrivals())

    def test_a_chosen_cell_is_that_receivers_channel(self):
        arr = _two_cell_arrivals()
        spread = arr.rms_delay_spread(receiver=(50.0, 10000.0))
        # Two paths 1 ms apart, powers 1 and 0.25: sqrt(0.2)*1 ms = 0.4 ms.
        assert spread == pytest.approx(0.4e-3, rel=1e-6)
        assert arr.coherence_bandwidth(receiver=(50.0, 1000.0)) == \
            pytest.approx(1.0 / 0.4e-3, rel=1e-6)

    def test_the_synthesis_band_holds_every_cell(self):
        """``synthesis_band`` (``t_start=None``) sizes ONE record shared by
        the whole grid, so it has to span the cells: pooled on purpose."""
        arr = _two_cell_arrivals()
        f = arr.synthesis_band(bandwidth=200.0, fc=1000.0)
        assert 1.0 / (f[1] - f[0]) > 3.0


def _range_grid_arrivals():
    """Ten ranges 1-10 km, three equal paths per cell at r/1500 + 0, 10 and
    30 ms: a 6 s travel-time spread across the section, 30 ms of
    dispersion at each range."""
    ranges = np.arange(1, 11) * 1000.0
    zeros = np.zeros(3)

    def cell(r):
        return dict(n_arrivals=3, amplitudes=np.full(3, 1e3 / r),
                    delays=r / 1500.0 + np.array([0.0, 0.010, 0.030]),
                    delays_imag=zeros, phases=zeros,
                    n_top_bounces=zeros.astype(int),
                    n_bot_bounces=zeros.astype(int),
                    source_angles_deg=zeros, receiver_angles_deg=zeros)

    return Arrivals(by_receiver=[[[cell(r) for r in ranges]]],
                    receiver_depths=[50.0], receiver_ranges=ranges,
                    frequencies=[1000.0])


class TestTheReducedSynthesisBandHoldsTheDispersion:
    """``synthesis_band(t_start='reduced', reduction_speed=c)`` budgets the
    running window of Jensen et al. sect. 8.2.1.3 (each range its own record
    on t − |r|/c, eq. 8.15): the reduced delays and the lead the record
    opens before |r|/c, not the travel time across the section."""

    def test_the_reduced_band_is_the_dispersions_not_the_sections(self):
        arr = _range_grid_arrivals()
        pooled = arr.synthesis_band(bandwidth=200.0, fc=1000.0)
        reduced = arr.synthesis_band(bandwidth=200.0, fc=1000.0,
                                     t_start='reduced', reduction_speed=1500.0)
        assert pooled.size == 1449
        # Span 30 ms x 1.2 = 36 ms; the lead max(0.1 T, 4/200 Hz) makes
        # T = max(36/0.9, 36 + 20) = 56 ms: ceil(200 * 0.056) + 1 = 13.
        assert reduced.size == 13
        assert reduced[0] == 900.0 and reduced[-1] == 1100.0

    def test_its_record_holds_every_paths_reduced_delay(self):
        """On the 13-frequency grid the reduced impulse response of the
        10 km cell has its 30 ms path at reduced 30 ms, and nothing folded
        to its head (a budget without the lead folds it to -10 ms)."""
        from scipy.signal import hilbert
        arr = _range_grid_arrivals()
        f = arr.synthesis_band(bandwidth=200.0, fc=1000.0,
                               t_start='reduced', reduction_speed=1500.0)
        ir = arr.transfer_function(f).impulse_response(sample_rate=8000.0)
        assert ir.reduction_speed == 1500.0
        t = ir.times
        assert t[-1] > 0.032
        envelope = np.abs(hilbert(np.asarray(ir.data)[0, 9]))
        peak = envelope.max()
        late = envelope[(t > 0.029) & (t < 0.031)].max()
        folded = envelope[(t > -0.011) & (t < -0.009)].max()
        # Three equal paths: each peak at the envelope's maximum; at -10 ms
        # only a band-limited skirt (0.22 measured; 1.0 folded).
        assert late > 0.95 * peak
        assert folded < 0.4 * peak

    def test_the_window_opens_at_the_reduced_origin(self):
        """Reduced by a speed faster than every path, the 10 km paths sit
        44-74 ms after |r|/c: the record opens at |r|/c, so it holds that
        offset too, not only the 30 ms between the paths."""
        arr = _range_grid_arrivals().filter(lambda a: a['range_idx'] == 9)
        f = arr.synthesis_band(bandwidth=200.0, fc=1000.0,
                               t_start='reduced', reduction_speed=1510.0)
        # 1.2 x (10 km (1/1500 - 1/1510) + 30 ms) = 89.0 ms; plus the 20 ms
        # lead: 109.0 ms, ceil(200 * 0.109) + 1 = 23.
        assert f.size == 23
        assert arr.synthesis_band(bandwidth=200.0, fc=1000.0,
                                  t_start='reduced',
                                  reduction_speed=1500.0).size == 13

    def test_the_reduced_band_needs_its_speed_and_an_unused_one_is_said(self):
        arr = _range_grid_arrivals()
        with pytest.raises(ConfigurationError, match='reduction_speed='):
            arr.synthesis_band(bandwidth=200.0, fc=1000.0, t_start='reduced')
        with pytest.raises(ConfigurationError, match='reduction_speed'):
            arr.synthesis_band(bandwidth=200.0, fc=1000.0, t_start='reduced',
                               reduction_speed=0.0)
        with pytest.raises(ConfigurationError, match="None .*'reduced'"):
            arr.synthesis_band(bandwidth=200.0, fc=1000.0, t_start=0.5)
        with pytest.warns(UserWarning, match="reduction_speed=1500.0 is for "
                                             "t_start='reduced'"):
            unused = arr.synthesis_band(bandwidth=200.0, fc=1000.0,
                                        reduction_speed=1500.0)
        assert unused.size == 1449


@pytest.mark.parametrize('gap, none, hann', [
    (5e-3, -4.049, -3.527), (10e-3, -3.407, -1.680),
    (15e-3, -2.650, -0.260), (30e-3, 0.001, 0.001)])
def test_the_truncate_response_table_reproduces(gap, none, hann):
    """The table in ``Field.truncate_response``'s docstring, under the
    configuration it records: two paths (1, 0.7), 25 Hz-4 kHz at 1 Hz, a
    rectangular 20-cycle 1 kHz burst, the gate centred on the first path."""
    fs = 48000.0
    _, burst = tone_burst(1000.0, 20, sample_rate=fs, window='boxcar')
    duration = burst.size / fs
    f = np.arange(25.0, 4000.0, 1.0)
    H = np.exp(-2j * np.pi * f * 0.1) + 0.7 * np.exp(-2j * np.pi * f * (0.1 + gap))
    field = Field(data=H.reshape(1, 1, -1),
                  coords={'depth': [10.0], 'range': [150.0], 'frequency': f},
                  frequencies=f)

    def loss(x):
        return float(x.broadband_loss(source_waveform=burst,
                                      sample_rate=fs).data[0, 0])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got_none = loss(field.truncate_response(duration, origin=0.1,
                                                window=None))
        got_hann = loss(field.truncate_response(duration, origin=0.1,
                                                window='hann'))
    assert got_none == pytest.approx(none, abs=1e-3)
    assert got_hann == pytest.approx(hann, abs=1e-3)
