"""Where a synthesised record sits when the receiver is far above or below
the source.

The first arrival travels the source–receiver distance, not the horizontal
range: 4000 m below the source and 100 m away it comes after 2.66 s, where
the range alone says 0.07 s. The one shared record uacpy places itself
(``t_start=None``) opens ahead of that arrival, so the time axis labels it
at its travel time. The reduced-time records (``t_start='reduced'``) keep
their definition — each range's record opens a lead before ``|r|/c``,
whatever the depths — and say when a cell's arrival cannot lie inside
them. A response built from arrivals is placed by its ranges throughout:
the speed it states bounds the range, not the distance.
"""

import warnings

import numpy as np
import pytest

from uacpy.core.exceptions import NumericsWarning
from uacpy.core.results import Field, PhaseReference
from uacpy.core.results.speeds import SoundSpeeds

FS = 8000.0
C = 1500.0
SOURCE_DEPTH = 10.0
FREQS = np.arange(600.0, 1400.0 + 1e-9, 2.0)        # a 0.5 s record
RECORD = 0.5
LEAD = 0.05                                          # a tenth of the record
N_PULSE = 400
PULSE = np.hanning(N_PULSE) * np.cos(2 * np.pi * 1000.0 * np.arange(N_PULSE)
                                     / FS)
PULSE_CENTRE = (N_PULSE - 1) / 2.0 / FS
MEDIUM = SoundSpeeds(water_max=C, surface=C)


def _free_field(depths, ranges, *, source_depths=(SOURCE_DEPTH,),
                source_depth=SOURCE_DEPTH, speeds=MEDIUM):
    """``(field, distances)``: the free-field transfer function
    ``exp(-2πi f R/c)/R`` of a point source at ``source_depth`` on a
    (depth, range, frequency) grid, and the distances ``R`` (m)."""
    depths = np.atleast_1d(np.asarray(depths, dtype=float))
    ranges = np.atleast_1d(np.asarray(ranges, dtype=float))
    R = np.hypot(ranges[None, :], depths[:, None] - source_depth)
    H = np.exp(-2j * np.pi * FREQS * R[:, :, None] / C) / R[:, :, None]
    field = Field(
        data=H, coords={'depth': depths, 'range': ranges, 'frequency': FREQS},
        frequencies=FREQS, phase_reference=PhaseReference.TRAVELLING_WAVE,
        speeds=speeds,
        source_depths=None if source_depths is None else list(source_depths))
    return field, R


def _arrival_times(trace):
    """Absolute time (s) of the pulse centre in every cell of ``trace``: the
    energy centroid of the record, put back on the absolute clock by
    ``|r|/c`` where the axis is reduced."""
    t = np.asarray(trace.coords['time'], dtype=float)
    power = np.asarray(trace.data) ** 2
    centroid = (power * t).sum(axis=-1) / power.sum(axis=-1)
    if trace.reduction_speed is not None:
        centroid = centroid + (np.abs(np.asarray(trace.coords['range']))
                               / trace.reduction_speed)
    return centroid


def _synthesize(field, t_start):
    return field.synthesize_time_series(source_waveform=PULSE,
                                        sample_rate=FS, t_start=t_start)


def _first_strong_sample(response, range_m):
    """Absolute time (s) of the first sample of ``response`` at or above
    half its maximum."""
    t = np.asarray(response.coords['time'], dtype=float)
    level = np.abs(np.asarray(response.data)).reshape(-1, t.size).max(axis=0)
    at = t[int(np.argmax(level >= 0.5 * level.max()))]
    if response.reduction_speed is not None:
        at += abs(range_m) / response.reduction_speed
    return float(at)


class TestTheSharedRecordIsPlacedOnTheDistance:
    """``t_start=None``: uacpy's own estimate of where the record goes."""

    def test_a_receiver_4000_m_below_and_100_m_away(self):
        field, R = _free_field([4000.0], [100.0])
        with warnings.catch_warnings():
            warnings.simplefilter('error')        # the record holds it
            trace = _synthesize(field, None)
        true = R / C + PULSE_CENTRE
        assert true[0, 0] == pytest.approx(2.6858, abs=1e-4)
        assert np.abs(_arrival_times(trace) - true).max() < 1.0 / FS

    def test_a_vertical_array_far_below_the_source(self):
        field, R = _free_field([3900.0, 3950.0, 4000.0], [100.0])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            trace = _synthesize(field, None)
        assert np.abs(_arrival_times(trace)
                      - (R / C + PULSE_CENTRE)).max() < 1.0 / FS

    def test_it_opens_a_lead_before_the_nearest_cells_arrival(self):
        field, R = _free_field([3900.0, 4000.0], [100.0])
        trace = _synthesize(field, None)
        assert float(trace.coords['time'][0]) == pytest.approx(
            R.min() / C - LEAD, abs=1e-9)

    def test_the_impulse_response_peaks_at_the_travel_time(self):
        field, R = _free_field([4000.0], [100.0])
        h = field.impulse_response(sample_rate=FS, t_start=None)
        t = np.asarray(h.coords['time'], dtype=float)
        peak = t[int(np.argmax(np.abs(np.asarray(h.data)[0, 0])))]
        assert abs(peak - R[0, 0] / C) <= 1.0 / FS


class TestReducedRecordsOpenALeadBeforeTheRangeOverTheSpeed:
    """``t_start='reduced'``: the axis is ``t − |r|/c`` from ``−lead``,
    whatever cells the Field holds."""

    RANGES = np.linspace(200.0, 2000.0, 10)

    @pytest.mark.parametrize('depths', [[20.0, 30.0, 70.0, 80.0], [20.0],
                                        [80.0], [4000.0], [50.0]])
    def test_the_axis_starts_at_minus_the_lead(self, depths):
        field, _ = _free_field(depths, self.RANGES, source_depth=50.0,
                               source_depths=[50.0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            h = field.impulse_response(sample_rate=FS)
            trace = _synthesize(field, 'reduced')
        for result in (h, trace):
            assert result.reduction_speed == C
            assert float(result.coords['time'][0]) == pytest.approx(
                -LEAD, abs=1e-12)

    def test_a_depth_slice_synthesises_the_samples_of_the_whole(self):
        """Source at 50 m, receivers 20 to 80 m off its depth: the response
        of one depth is the row of the grid's, on one time axis."""
        depths = [20.0, 30.0, 70.0, 80.0]
        field, _ = _free_field(depths, self.RANGES, source_depth=50.0,
                               source_depths=[50.0])
        whole = field.impulse_response(sample_rate=FS)
        traces = _synthesize(field, 'reduced')
        for i, depth in enumerate(depths):
            one = field.at(depth=depth)
            h = one.impulse_response(sample_rate=FS)
            assert np.array_equal(h.coords['time'], whole.coords['time'])
            assert np.array_equal(np.asarray(h.data).reshape(len(self.RANGES),
                                                             -1),
                                  np.asarray(whole.data)[i])
            trace = _synthesize(one, 'reduced')
            assert np.array_equal(trace.coords['time'],
                                  traces.coords['time'])
            assert np.array_equal(
                np.asarray(trace.data).reshape(len(self.RANGES), -1),
                np.asarray(traces.data)[i])

    def test_a_range_slice_synthesises_the_samples_of_the_whole(self):
        field, _ = _free_field([20.0, 80.0], self.RANGES, source_depth=50.0,
                               source_depths=[50.0])
        whole = field.impulse_response(sample_rate=FS)
        for j in (0, 4, 9):
            one = field.at(range=float(self.RANGES[j]))
            h = one.impulse_response(sample_rate=FS)
            assert np.array_equal(h.coords['time'], whole.coords['time'])
            assert np.array_equal(np.asarray(h.data).reshape(2, -1),
                                  np.asarray(whole.data)[:, j])

    def test_a_cell_whose_arrival_cannot_lie_in_its_record_is_said(self):
        """4000 m below and 100 m away the arrival comes 2.59 s after
        ``r/c`` and the record is 0.5 s: the warning names a longer record
        and a shared record placed on the arrival."""
        field, _ = _free_field([4000.0], [100.0])
        with pytest.warns(NumericsWarning,
                          match="folds into the record") as record:
            trace = _synthesize(field, 'reduced')
        said = str(record[0].message)
        assert "finer frequency grid" in said and "t_start=None" in said
        assert float(trace.coords['time'][0]) == pytest.approx(-LEAD,
                                                               abs=1e-12)

    def test_cells_whose_arrivals_fit_their_records_are_silent(self):
        field, R = _free_field([10.0, 300.0], [1000.0])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            trace = _synthesize(field, 'reduced')
        assert np.abs(_arrival_times(trace)
                      - (R / C + PULSE_CENTRE)).max() < 1.0 / FS


class TestFlatGeometryIsWhereItWas:
    """A receiver at the source depth: the distance is the range, and the
    records open where the range alone put them."""

    RANGES = np.array([1000.0, 1300.0])

    def test_one_shared_record_opens_a_lead_before_the_nearest_range(self):
        field, R = _free_field([SOURCE_DEPTH], self.RANGES)
        trace = _synthesize(field, None)
        assert trace.reduction_speed is None
        assert float(trace.coords['time'][0]) == pytest.approx(
            1000.0 / C - LEAD, abs=1e-12)
        assert np.abs(_arrival_times(trace)
                      - (R / C + PULSE_CENTRE)).max() < 1.0 / FS

    def test_the_reduced_axis_starts_a_lead_before_zero(self):
        field, R = _free_field([SOURCE_DEPTH], self.RANGES)
        trace = _synthesize(field, 'reduced')
        assert trace.reduction_speed == C
        assert float(trace.coords['time'][0]) == pytest.approx(-LEAD,
                                                               abs=1e-12)
        assert np.abs(_arrival_times(trace)
                      - (R / C + PULSE_CENTRE)).max() < 1.0 / FS

    def test_a_given_start_is_the_first_sample_whatever_the_depth(self):
        field, _ = _free_field([4000.0], [100.0])
        trace = _synthesize(field, 2.5)
        assert float(trace.coords['time'][0]) == 2.5
        assert trace.reduction_speed is None


class TestAFieldThatDoesNotStateBothDepthsIsPlacedByRange:

    def test_no_source_depth(self):
        field, _ = _free_field([4000.0], [100.0], source_depths=None)
        trace = _synthesize(field, None)
        assert float(trace.coords['time'][0]) == pytest.approx(
            100.0 / C - LEAD, abs=1e-12)

    def test_no_receiver_depth(self):
        field, _ = _free_field([4000.0], [100.0])
        depthless = Field(
            data=np.asarray(field.data)[0],
            coords={'range': field.coords['range'], 'frequency': FREQS},
            frequencies=FREQS,
            phase_reference=PhaseReference.TRAVELLING_WAVE,
            speeds=MEDIUM, source_depths=[SOURCE_DEPTH])
        trace = _synthesize(depthless, None)
        assert float(trace.coords['time'][0]) == pytest.approx(
            100.0 / C - LEAD, abs=1e-12)


class TestASpeedThatBoundsTheRangeIsNotAppliedToTheDistance:
    """A transfer function built from arrivals states as ``water_max`` the
    fastest ``r/τ`` of a first arrival: a horizontal speed, 37.6 m/s for
    the receiver 4000 m below and 100 m away, which puts ``r/water_max`` on
    the arrival and ``distance/water_max`` 104 s after it. A real run adds
    the waveguide's speeds from its settings beside it, never a
    ``surface`` speed."""

    @staticmethod
    def _steep_arrival():
        from uacpy.core.results import Arrivals
        distance = float(np.hypot(100.0, 4000.0 - SOURCE_DEPTH))
        cell = {'delays': np.array([distance / C]),
                'amplitudes': np.array([1.0 / distance])}
        arrivals = Arrivals(by_receiver=[[[cell]]],
                            receiver_depths=np.array([4000.0]),
                            receiver_ranges=np.array([100.0]),
                            source_depths=[SOURCE_DEPTH])
        return arrivals.transfer_function(FREQS), distance / C

    @pytest.mark.parametrize('t_start', [None, 'reduced'])
    def test_an_arrival_built_response_peaks_at_its_delay(self, t_start):
        H, delay = self._steep_arrival()
        assert H.source_depths.size == 1
        assert H.speeds.water_max == pytest.approx(100.0 / delay)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            h = H.impulse_response(sample_rate=FS, t_start=t_start)
        t = np.asarray(h.coords['time'], dtype=float)
        peak = t[int(np.argmax(np.abs(np.asarray(h.data)).ravel()))]
        if h.reduction_speed is not None:
            peak += 100.0 / h.reduction_speed
        assert abs(peak - delay) <= 1.0 / FS

    @pytest.mark.parametrize('speeds', [
        SoundSpeeds(water_max=C),
        SoundSpeeds(water_max=C, waveguide_min=1500.0, waveguide_max=1600.0),
        SoundSpeeds(water_max=C, water_min=1480.0)])
    def test_water_max_without_a_surface_speed_is_placed_by_range(self,
                                                                 speeds):
        field, _ = _free_field([4000.0], [100.0], speeds=speeds)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            trace = _synthesize(field, None)
        assert float(trace.coords['time'][0]) == pytest.approx(
            100.0 / C - LEAD, abs=1e-12)


class TestARecordThatCannotHoldEveryCellSaysSo:

    def test_shallow_and_deep_receivers_on_reduced_records(self):
        """50 m and 4000 m at the same ranges: on each range's record the
        deep arrival comes 1.3-2.6 s after the shallow one, and the record
        is 0.5 s."""
        field, R = _free_field([50.0, 4000.0], [100.0, 3000.0])
        with pytest.warns(NumericsWarning, match="folds into the record"):
            trace = _synthesize(field, 'reduced')
        # The shallow row is labelled at its travel time.
        shallow = _arrival_times(trace)[0]
        assert np.abs(shallow - (R[0] / C + PULSE_CENTRE)).max() < 1.0 / FS

    def test_shallow_and_deep_receivers_at_one_range_on_a_shared_record(
            self):
        """One range, so no range span to speak of, but 2.59 s between the
        two arrivals."""
        field, R = _free_field([50.0, 4000.0], [100.0])
        with pytest.warns(NumericsWarning, match="wrap"):
            trace = _synthesize(field, None)
        assert abs(_arrival_times(trace)[0, 0]
                   - (R[0, 0] / C + PULSE_CENTRE)) < 1.0 / FS

    def test_depths_whose_arrivals_fit_the_record_are_silent(self):
        field, _ = _free_field([10.0, 300.0], [1000.0])
        for t_start in (None, 'reduced'):
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                _synthesize(field, t_start)


@pytest.mark.requires_binary
class TestResultsOfEngineRuns:
    """The same placements on what the engines return: a response built
    from Bellhop's arrivals (``water_max = r/τ``, with the waveguide's
    speeds from the run settings beside it), Bellhop's own broadband field
    (the profile's speeds) and Scooter's (the waveguide's)."""

    @staticmethod
    def _iso(depth):
        import uacpy
        return uacpy.Environment(
            name=f"isovelocity {depth:g} m", bathymetry=depth,
            ssp=uacpy.SoundSpeedProfile.from_pairs([(0, C), (depth, C)]))

    @staticmethod
    def _steep_bellhop():
        import uacpy
        return uacpy.Bellhop(launch_angles_deg=(-89.5, 89.5), n_beams=4001)

    @pytest.mark.parametrize('bottom, source, depth, range_m, step', [
        (5000.0, 10.0, 4000.0, 100.0, 2.0),
        (5000.0, 10.0, 110.0, 100.0, 5.0),
        (200.0, 20.0, 180.0, 150.0, 5.0)])
    @pytest.mark.parametrize('t_start', [None, 'reduced'])
    def test_a_response_built_from_bellhop_arrivals(
            self, t_start, bottom, source, depth, range_m, step):
        import uacpy
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            arrivals = self._steep_bellhop().run(
                self._iso(bottom),
                uacpy.Source(depths=source, frequencies=1000.0),
                uacpy.Receiver(depths=np.array([depth]),
                               ranges=np.array([range_m])),
                run_mode=uacpy.RunMode.ARRIVALS)
            H = arrivals.transfer_function(
                np.arange(600.0, 1400.0 + 1e-9, step))
        first = float(np.min(np.asarray(arrivals.delays, dtype=float)))
        assert first == pytest.approx(np.hypot(range_m, depth - source) / C,
                                      rel=1e-3)
        assert H.speeds.surface is None and H.speeds.waveguide_max
        assert H.speeds.water_max == pytest.approx(range_m / first)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            h = H.impulse_response(sample_rate=FS, t_start=t_start)
        assert abs(_first_strong_sample(h, range_m) - first) < 1e-3

    def test_a_bellhop_broadband_field_on_a_shared_record(self):
        import uacpy
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            H = self._steep_bellhop().run(
                self._iso(5000.0),
                uacpy.Source(depths=10.0, frequencies=1000.0),
                uacpy.Receiver(depths=np.array([4000.0]),
                               ranges=np.array([100.0])),
                run_mode=uacpy.RunMode.BROADBAND, frequencies=FREQS)
        assert H.speeds.surface == C and H.speeds.water_max == C
        distance = float(np.hypot(100.0, 3990.0))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            h = H.impulse_response(sample_rate=FS, t_start=None)
        assert float(h.coords['time'][0]) == pytest.approx(
            distance / C - LEAD, abs=1e-9)
        assert abs(_first_strong_sample(h, 100.0) - distance / C) < 1e-3
        with pytest.warns(NumericsWarning, match="folds into the record"):
            reduced = H.impulse_response(sample_rate=FS)
        assert float(reduced.coords['time'][0]) == pytest.approx(
            -LEAD, abs=1e-12)

    def test_a_scooter_broadband_field(self):
        """Source 20 m, receiver 180 m at 150 m in 200 m of water: 219 m
        apart. The shared record opens a lead before that distance over
        the waveguide's fastest speed; the reduced one a lead before
        ``r/c``; both hold the direct arrival at 0.146 s."""
        import uacpy
        freqs = np.arange(300.0, 500.0 + 1e-9, 5.0)      # a 0.2 s record
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            H = uacpy.Scooter().run(
                self._iso(200.0),
                uacpy.Source(depths=20.0, frequencies=400.0),
                uacpy.Receiver(depths=np.array([180.0]),
                               ranges=np.array([150.0])),
                run_mode=uacpy.RunMode.BROADBAND, frequencies=freqs)
        fastest = H.speeds.waveguide_max
        assert H.speeds.water_max is None and fastest >= C
        distance = float(np.hypot(150.0, 160.0))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            shared = H.impulse_response(sample_rate=4000.0, t_start=None)
            reduced = H.impulse_response(sample_rate=4000.0)
        assert float(shared.coords['time'][0]) == pytest.approx(
            distance / fastest - 0.02, abs=1e-9)
        assert float(reduced.coords['time'][0]) == pytest.approx(
            -0.02, abs=1e-12)
        assert reduced.reduction_speed == fastest
        for h in (shared, reduced):
            # 200 Hz of band resolves 5 ms.
            assert abs(_first_strong_sample(h, 150.0) - distance / C) < 5e-3
