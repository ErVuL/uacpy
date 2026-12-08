"""SPARC time-domain-focused tests."""

import re
import threading
import warnings

import pytest
import numpy as np

from uacpy.core.results import Field
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning,
    UnsupportedFeatureError,
)
from uacpy.models import SPARC
from uacpy.models._band import ARRIVALS_RECORD_FACTOR
from uacpy.io.oalib_writer import write_sparc_source_time_series
from uacpy.models.sparc import _pulse as sparc_pulse
from uacpy.models.sparc._extract import (
    rts_time_matches, warn_on_truncated_window,
)
from uacpy.models.sparc._plan import (
    checked_n_mesh, profile_speed_bounds, reject_halfspace_bottom,
    default_n_time_samples, refuse_band_pass_overflow,
    reject_oversized_snapshot, resolve_n_mesh, resolve_n_time_samples,
    resolve_rmax, SPARC_C_HIGH_UNBOUNDED,
)
from uacpy.models.sparc._pulse import (
    resolve_pulse_type, short_series_notice, source_series_rows,
)
from uacpy.core.run_settings import RunMode
from uacpy.core import Environment, Source, Receiver, BoundaryProperties
from uacpy.core.environment import (
    SeabedColumn, Bottom, SedimentLayer,
)
from uacpy.tests.conftest import recorded_warnings
from uacpy.tests.conftest import make_pekeris
import uacpy

pytestmark = pytest.mark.requires_binary


class TestSPARCBasic:
    """Basic tests for SPARC model (seismo-acoustic PE)."""

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_sparc_refuses_transmission_loss(self):
        """SPARC computes no CW transmission loss: the pulse-to-CW extraction
        is not quantitative (2.4 dB median with 13 dB excursions on a
        single-mode guide, against 0.07 dB for Scooter), so the native time
        series is the only product offered."""
        from uacpy.core.exceptions import UnsupportedFeatureError
        env = Environment(
            name="sparc_test",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'),
        )
        with pytest.raises(
                UnsupportedFeatureError,
                match='does not support: pressure field computation') as ei:
            SPARC(verbose=False).compute_field(
                env=env,
                source=Source(depths=50.0, frequencies=50.0),
                receiver=Receiver(depths=np.linspace(10, 90, 5),
                                  ranges=np.linspace(100, 3000, 6)))
        # The error must name a model that does compute CW TL.
        assert 'Scooter' in str(ei.value) or 'Kraken' in str(ei.value), (
            f"refusal does not point anywhere useful: {ei.value}")

    def test_sparc_time_series_returns_time_series_field(self):
        """SPARC TIME_SERIES returns a real-valued Field."""
        env = Environment(
            name="sparc_ts",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'),
        )
        # Smoke test (type/shape/finite only). The march costs about
        # f**3 * r**2, so both stay modest; three depths against four
        # ranges tell the two axes apart.
        source = Source(depths=50.0, frequencies=30.0)
        receiver = Receiver(
            depths=np.linspace(10, 90, 3),
            ranges=np.linspace(100, 400, 4),
        )

        sparc = SPARC(verbose=False)
        result = sparc.run(
            env, source, receiver,
            run_mode=RunMode.TIME_SERIES,
        )

        assert isinstance(result, Field)
        assert result.data.shape[0] == len(receiver.depths)
        assert result.data.shape[1] == len(receiver.ranges)
        assert result.data.shape[2] > 0
        # range coord (SPARC's actual grid) length-matches the data columns
        assert result.coords['range'].shape[0] == result.data.shape[1]
        assert np.isrealobj(result.data)
        assert np.all(np.isfinite(result.data))
        assert result.times is not None and result.times.size > 0


# ---------------------------------------------------------------------
# A half-space bottom is refused, on every column of a Bottom.
# ---------------------------------------------------------------------

class TestSPARCRefusesAHalfSpaceBottom:
    """Pure-Python unit tests: do not invoke the SPARC binary."""

    def _hs_halfspace(self):
        return BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1800.0, density=1.8, attenuation=0.3,
        )

    def _layered(self, halfspace, speed=1600.0):
        return SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=speed,
                                  density=1.5, attenuation=0.2)],
            halfspace=halfspace,
        )

    def test_a_layered_bottom_over_a_half_space_is_refused(self):
        """``SeabedColumn`` has no top-level ``acoustic_type``; the
        half-space it ends in lives on its inner ``.halfspace``."""
        env = Environment(name='sparc_lb_hs', bathymetry=100.0, ssp=1500.0,
                          bottom=self._layered(self._hs_halfspace()))
        with pytest.raises(ConfigurationError, match="half-space") as exc:
            reject_halfspace_bottom(env)
        assert "acoustic_type='rigid'" in str(exc.value)
        assert 'Scooter' in str(exc.value)

    def test_a_half_space_on_one_column_of_a_bottom_is_refused(self):
        """Every per-range column is checked: a rigid first column does
        not let a half-space further out through."""
        rigid = self._layered(BoundaryProperties(acoustic_type='rigid'))
        halfspace = self._layered(self._hs_halfspace(), speed=1700.0)
        bottom = Bottom.from_columns([rigid, halfspace],
                                     ranges=np.array([0.0, 10000.0]))
        env = Environment(name='sparc_rdl_hs', bathymetry=100.0,
                          ssp=1500.0, bottom=bottom)
        with pytest.raises(ConfigurationError, match="half-space"):
            reject_halfspace_bottom(env)

    @pytest.mark.parametrize('kind', ['vacuum', 'rigid'])
    def test_a_vacuum_or_rigid_floor_passes(self, kind):
        env = Environment(
            name=f'sparc_lb_{kind}', bathymetry=100.0, ssp=1500.0,
            bottom=self._layered(BoundaryProperties(acoustic_type=kind)))
        assert reject_halfspace_bottom(env) is None

    def test_run_refuses_the_default_bottom_before_any_deck(self, tmp_path):
        """The default Environment bottom is a fluid half-space."""
        env = Environment(name='sparc_default_bottom', bathymetry=100.0,
                          ssp=1500.0)
        sparc = SPARC(verbose=False, work_dir=tmp_path, cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ConfigurationError, match="half-space"):
                sparc.run(env, Source(depths=50.0, frequencies=200.0),
                          Receiver(depths=np.array([50.0]),
                                   ranges=np.array([1000.0])))
        assert not list(tmp_path.glob('**/*.env'))

    @pytest.mark.requires_binary
    def test_layered_bottom_runs_end_to_end(self, tmp_path):
        """SPARC + SeabedColumn completes a binary run. The emitted
        ``.env`` declares ``NMedia = 1 + n_sediment_layers`` so the
        Fortran reader consumes all medium blocks before parsing the
        bottom boundary marker."""
        lb = self._layered(BoundaryProperties(acoustic_type='rigid'))
        env = Environment(
            name='sparc_lb_e2e',
            bathymetry=100.0, ssp=1500.0, bottom=lb,
        )
        sparc = SPARC(verbose=False, work_dir=tmp_path, cleanup=False)
        # A low frequency, a near receiver and a short record keep the
        # march short: the test reads only that the run completes and the
        # deck's media count.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sparc.run(
                env,
                Source(depths=50.0, frequencies=50.0),
                Receiver(depths=np.array([50.0]),
                         ranges=np.array([300.0])),
                output_duration=0.3,
            )
        # SPARC's only run mode is TIME_SERIES, so the trailing axis is time.
        assert res.data.ndim >= 2 and res.data.shape[-1] > 1
        # The emitted .env declares the correct NMedia (=2 for one layer).
        env_path = next(tmp_path.glob('**/*.env'))
        first_lines = env_path.read_text().splitlines()
        # Line 3 is NMedia (after title + frequency).
        assert int(first_lines[2].strip()) == 2, (
            f"NMedia should be 2 (water + 1 sediment layer); got "
            f"{first_lines[2]!r}"
        )


def test_sparc_rejects_geometry_outside_snapshot_mode():
    """output_mode 'R'/'D' never Hankel-transform, so they honour no geometry."""
    from uacpy.core.exceptions import UnsupportedFeatureError
    env = Environment(name='sp_rej', bathymetry=200.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    rcv = Receiver(depths=100.0, ranges=np.linspace(100, 2000, 20))
    with pytest.raises(UnsupportedFeatureError, match="source_type"):
        SPARC(output_mode='R').run(
            env, Source(depths=50, frequencies=200, source_type='line'), rcv)


def test_time_series_warns_when_the_output_grid_aliases():
    """A TIME_SERIES grid whose Nyquist is below the source band must warn.

    SPARC keeps the caller's ``n_time_samples`` for TIME_SERIES by contract:
    512 samples over the ~3.3 s auto window (fs ~153 Hz) put a 100 Hz
    source's [0, 300] Hz band well above Nyquist. The returned p(t) is
    plausible-looking and at the wrong frequency, so silence is the wrong
    behaviour; the remedy names the count an unset ``n_time_samples`` takes.
    """
    env = Environment(name='p', bathymetry=200.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=100.0, ranges=np.array([2000.0]))

    with recorded_warnings() as w:
        settings = SPARC(verbose=False, n_time_samples=512).run_settings(
            env, src, rcv, run_mode=RunMode.TIME_SERIES)
    assert settings.engine.n_time_samples == 512
    alias = [x for x in w if 'alias' in str(x.message)]
    assert alias, "aliased TIME_SERIES grid did not warn"
    n_default = default_n_time_samples(300.0, settings.engine.time_max)
    assert f'n_time_samples>={n_default} ' in str(alias[0].message), (
        "warning must name the fix")


def test_unset_n_time_samples_is_the_least_count_over_eight_per_period():
    """JKPS Sect. 8.2.1.3: "Δt = T/N < 1/(8 f max)". On the [0, time_max]
    grid the deck writes, the step is time_max/(n - 1): the default is the
    least n with that step below 1/(8 freq_max), so one sample fewer fails
    the inequality. The same call never warns of aliasing."""
    env = Environment(name='p', bathymetry=200.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    with recorded_warnings() as w:
        engine = SPARC(verbose=False).run_settings(
            env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=100.0, ranges=np.array([2000.0])),
            run_mode=RunMode.TIME_SERIES).engine
    n, t, f = engine.n_time_samples, engine.time_max, engine.freq_max
    assert t / (n - 1) < 1.0 / (8.0 * f)
    assert not t / (n - 2) < 1.0 / (8.0 * f)
    assert not [x for x in w if 'alias' in str(x.message)]
    assert default_n_time_samples(f, t) == n


@pytest.mark.parametrize('freq_max, time_max, expected', [
    (100.0, 1.0, 802), (100.0, 1.25, 1002), (37.5, 4.0, 1202),
    # the auto window at 250 m, (250/1500)·2.5 = 0.41666666666666663: at
    # 4.5 Hz, 8·f·T evaluates to 14.999999999999998, floor alone gives 16,
    # and the step T/15 is not below 1/36 in floating point
    (4.5, (250.0 / 1500.0) * 2.5, 17)])
def test_default_n_time_samples_counts_past_an_exact_multiple(
        freq_max, time_max, expected):
    """8·f·T an exact integer K: n = K + 2 gives the step T/(K + 1), strictly
    below 1/(8 f); K + 1 samples would sit exactly on it — also where the
    product rounds just under K."""
    n = default_n_time_samples(freq_max, time_max)
    assert n == expected
    assert time_max / (n - 1) < 1.0 / (8.0 * freq_max)
    assert not time_max / (n - 2) < 1.0 / (8.0 * freq_max)


def test_time_series_does_not_warn_when_adequately_sampled():
    """With enough samples for the band, no aliasing warning."""
    env = Environment(name='p', bathymetry=200.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    src = Source(depths=50.0, frequencies=20.0)
    rcv = Receiver(depths=100.0, ranges=np.array([2000.0]))
    with recorded_warnings() as w:
        SPARC(verbose=False, n_time_samples=4096).run(
            env, src, rcv, run_mode=RunMode.TIME_SERIES)
    assert not [x for x in w if 'alias' in str(x.message)]


class TestPulseTypeValidation:
    """``pulse_type`` is validated positionally against the alphabets read
    from ``Scooter/sparc.f90:126-148`` (shape) and
    ``tslib/sourceMod.f90:68-70,178`` (post-process / sign / filter); short
    strings are right-padded to 4 characters like sparcM.m does."""

    def test_short_string_is_ljust_padded_to_four(self):
        assert SPARC(pulse_type='R', verbose=False).pulse_type == 'R   '

    def test_unpinned_pulse_is_the_canned_wavelet_without_a_waveform(self):
        model = SPARC(verbose=False)
        assert model.pulse_type is None
        assert resolve_pulse_type(
            None, pulse_type=model.pulse_type)[0] == 'PN+B'
        assert resolve_pulse_type(
            np.ones(4), pulse_type=model.pulse_type)[0] == 'FN+B'

    def test_a_reassigned_pulse_type_is_checked_by_the_run(self):
        """The knobs are checked again by every run (stage 2), so a value
        assigned after construction cannot reach the deck unchecked."""
        model = SPARC(verbose=False)
        model.pulse_type = 'XN+B'
        with pytest.raises(ConfigurationError, match='position 1'):
            model.run_settings(_rigid_env(), *_point())

    @pytest.mark.parametrize('shape', ['T', 'C'])
    def test_cans_only_shapes_are_rejected(self, shape):
        """``T``/``C`` exist in tslib/cans.f90 but sparc.f90's GetPar rejects
        them with 'Unknown source type' before cans.f90 is reached."""
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='position 1'):
            SPARC(pulse_type=f'{shape}N+B', verbose=False)

    @pytest.mark.parametrize('code,pos', [
        ('PX+B', 'position 2'),
        ('PN*B', 'position 3'),
        ('PN+Z', 'position 4'),
    ])
    def test_each_position_is_checked_against_its_own_alphabet(self, code, pos):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match=pos):
            SPARC(pulse_type=code, verbose=False)

    def test_overlong_code_is_rejected(self):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='at most 4'):
            SPARC(pulse_type='PN+BN', verbose=False)

    def test_non_string_is_rejected(self):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='string'):
            SPARC(pulse_type=42, verbose=False)


class TestTheDeckFrequencyIsTheCentreOfASourceBand:
    """A Source listing several frequencies gives the deck one frequency,
    the centre of their span (``sparc._pulse.deck_frequency``,
    the ``SPARC`` docstring, ``carrier_frequency``), and the pulse band,
    their span; the result
    records the deck frequency."""

    @staticmethod
    def _rig(frequencies):
        env = Environment(
            name='freq0', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'))
        return (env, Source(depths=50.0, frequencies=frequencies),
                Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])))

    def test_deck_carries_the_centre_and_the_span(self, tmp_path):
        env, source, receiver = self._rig(np.array([30.0, 300.0]))
        deck = tmp_path / 'model.env'
        _write_deck(SPARC(verbose=False), deck, env, source, receiver)
        lines = deck.read_text().splitlines()
        # Line 2 is the deck frequency; the band line carries the span.
        assert float(lines[1]) == pytest.approx(165.0)
        assert '30.000000 300.000000' in lines, lines

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_result_records_the_pulse_band_and_the_deck_frequency(self):
        """A time-domain Field's ``frequencies`` are the bins
        that produced it; SPARC marches in time and has none, so it carries
        ``[deck_frequency]`` — the one frequency the deck reads — and the
        band it marched is ``band``, the attribute the band
        products use. The stamped settings agree, with no note of a grid
        replaced."""
        env, source, receiver = self._rig(np.array([30.0, 60.0]))
        result = SPARC(verbose=False).run(env, source, receiver,
                                          run_mode=RunMode.TIME_SERIES)
        assert np.asarray(result.frequencies) == pytest.approx([45.0])
        assert result.f0 == pytest.approx(45.0)
        assert result.band == pytest.approx((30.0, 60.0))
        assert 'fc' not in result.metadata
        assert result.run_settings.engine.deck_frequency == 45.0
        assert list(result.run_settings.frequencies) == [45.0]
        assert not [n for n in result.run_settings.notes
                    if n.startswith('frequencies')]


class TestPulseBandDefaultsToTheCannedSupport:
    """For a canned pulse, ``freq_min``/``freq_max`` default to the spectral
    support ``tslib/cans.f90`` states for its shape on the source frequency
    ``F`` — ``[0, 3F]`` for the default 'P' (:27), ``[0, 2F]`` 'R' (:32),
    ``[0, 2.5F]`` 'A' (:38), ``[0, 3F]`` 'N' (:57 "[0,3F] OK") — and to the
    toolbox decks' ``[0, 3F]`` for a shape stated unbounded; the deck's band
    line sits directly after the quoted pulse-type line."""

    @staticmethod
    def _deck_lines(tmp_path, **kw):
        env = Environment(
            name='band', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'))
        deck = tmp_path / 'model.env'
        _write_deck(
            SPARC(verbose=False, **kw), deck, env,
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])))
        return deck.read_text().splitlines()

    def test_default_band_is_zero_to_three_times_the_frequency(self, tmp_path):
        lines = self._deck_lines(tmp_path)
        i = lines.index("'PN+B'")
        assert lines[i + 1] == '0.000000 300.000000'

    @pytest.mark.parametrize('pulse, band', [
        ('PN+B', '0.000000 300.000000'), ('RN+B', '0.000000 200.000000'),
        ('AN+B', '0.000000 250.000000'), ('NN+B', '0.000000 300.000000'),
        ('SN+B', '0.000000 300.000000'), ('GN+B', '0.000000 300.000000')])
    def test_a_pinned_canned_shape_takes_its_stated_support(
            self, tmp_path, pulse, band):
        lines = self._deck_lines(tmp_path, pulse_type=pulse)
        assert lines[lines.index(repr(pulse)) + 1] == band

    def test_the_settings_name_the_support_they_came_from(self):
        settings = SPARC(verbose=False).run_settings(
            _rigid_env(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0])).engine
        assert (settings.freq_min, settings.freq_max) == (0.0, 300.0)
        assert settings.freq_max_origin == (
            "[0, 3 × source.frequencies[0]], the canned 'P' pulse's spectral "
            "support (tslib/cans.f90)")
        unstated = SPARC(verbose=False, pulse_type='SN+B').run_settings(
            _rigid_env(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0])).engine
        assert 'toolbox' in unstated.freq_min_origin
        assert '[0, infinity]' in unstated.freq_min_origin

    def test_explicit_band_wins(self, tmp_path):
        lines = self._deck_lines(tmp_path, freq_min=40.0, freq_max=90.0)
        i = lines.index("'PN+B'")
        assert lines[i + 1] == '40.000000 90.000000'


class TestThePulseBandComesFromTheBaseBandResolver:
    """A waveform SPARC marches is marched over the band
    every synthesising engine resolves from it for the same pulse and record
    (:func:`~uacpy.models._band._time_series_grid`, the pulse padded to
    SPARC's own ``time_max``), not over one octave around
    ``source.frequencies[0]``; a Source listing several frequencies sets the
    band from their span; pinned ``freq_min`` / ``freq_max`` win over both.
    Measured on a 100 m rigid guide, r = 250 m, a 100 Hz Ricker: the legacy
    octave gave -9.61 / -6.26 / -6.03 dB against the exact image sum for
    ``Source(frequencies=)`` 50 / 100 / 200 Hz; the waveform band (10-270 Hz)
    gives -0.06 dB for all three. The result's ``frequencies`` is
    ``[deck_frequency]``; the band is ``engine.freq_min`` / ``freq_max``."""

    @staticmethod
    def _call(source_frequency=100.0):
        fs = 4000.0
        t = np.arange(400) / fs
        a = (np.pi * 100.0 * (t - 0.02)) ** 2
        waveform = (1.0 - 2.0 * a) * np.exp(-a)
        return (_rigid_env(), Source(depths=50.0, frequencies=source_frequency),
                Receiver(depths=[50.0], ranges=[250.0]),
                dict(source_waveform=waveform, sample_rate=fs))

    @staticmethod
    def _band(settings):
        return settings.engine.freq_min, settings.engine.freq_max

    def test_a_marched_waveform_takes_the_band_the_synthesising_engines_use(
            self):
        """Same pulse, same record (Scooter's ``output_duration`` = SPARC's
        ``time_max``): same band."""
        from uacpy.models import Scooter
        env, source, receiver, kw = self._call()
        sparc = SPARC(verbose=False).run_settings(env, source, receiver, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            scooter = Scooter(verbose=False).run_settings(
                env, source, receiver, RunMode.TIME_SERIES,
                output_duration=sparc.engine.time_max, **kw)
        assert sparc.engine.pulse_type == 'FN+B'
        assert self._band(sparc) == (scooter.frequencies[0],
                                     scooter.frequencies[-1])
        assert list(sparc.frequencies) == [100.0]
        assert "source_waveform" in sparc.engine.freq_max_origin
        assert f"{sparc.engine.time_max:g} s record" in sparc.engine.freq_max_origin

    def test_the_band_of_a_marched_waveform_ignores_the_source_frequency(
            self):
        bands = []
        for f in (50.0, 100.0, 200.0):
            env, source, receiver, kw = self._call(f)
            bands.append(self._band(SPARC(verbose=False)
                                    .run_settings(env, source, receiver,
                                                  output_duration=0.3,
                                                  **kw)))
        assert len(set(bands)) == 1, bands

    def test_a_source_band_sets_the_band_and_is_not_ignored(self):
        env, source, receiver, _kw = self._call([80.0, 100.0, 120.0])
        with recorded_warnings() as caught:
            settings = SPARC(verbose=False).run_settings(
                env, source, receiver)
        assert self._band(settings) == (80.0, 120.0)
        assert (settings.engine.freq_min_origin
                == "the span of the Source's frequencies")
        assert not [w for w in caught if 'ignoring' in str(w.message)]

    def test_a_source_band_is_said_to_set_the_band_edges_only(self):
        """SPARC marches one pulse: the three values set the band, and the
        result's frequency axis is the deck frequency, the centre of their
        span (105 Hz here, neither the first value nor the middle one)."""
        env, source, receiver, _kw = self._call([80.0, 100.0, 130.0])
        with recorded_warnings() as caught:
            SPARC(verbose=False).run_settings(env, source, receiver)
        said = [str(w.message) for w in caught
                if 'set only the pulse band' in str(w.message)]
        assert len(said) == 1, said
        assert 'the deck frequency 105 Hz, the centre' in said[0]

    def test_a_band_from_the_waveform_is_not_said_to_come_from_the_source(
            self):
        env, source, receiver, kw = self._call()
        with recorded_warnings() as caught:
            SPARC(verbose=False).run_settings(env, source, receiver, **kw)
        assert not [w for w in caught
                    if 'set only the pulse band' in str(w.message)]

    def test_a_source_band_beside_both_pinned_edges_is_refused(self):
        env, source, receiver, kw = self._call([80.0, 120.0])
        with pytest.raises(ConfigurationError) as exc:
            SPARC(verbose=False, freq_min=20.0, freq_max=150.0
                  ).run_settings(env, source, receiver, **kw)
        assert exc.value.code == 'band_knob.beside_source_band'
        assert exc.value.parameter == 'freq_min'
        assert 'SPARC(freq_min=20, freq_max=150)' in str(exc.value)

    def test_a_source_band_beside_one_pinned_edge_is_refused(self):
        """The Source's frequencies are the band: one pinned edge would
        replace an edge of their span with nothing said."""
        env, source, receiver, kw = self._call([80.0, 120.0])
        with pytest.raises(ConfigurationError) as exc:
            SPARC(verbose=False, freq_max=300.0).run_settings(
                env, source, receiver, **kw)
        assert exc.value.code == 'band_knob.beside_source_band'
        assert exc.value.parameter == 'freq_max'

    def test_one_pinned_edge_keeps_the_other_derived(self):
        env, source, receiver, kw = self._call()
        derived = self._band(SPARC(verbose=False).run_settings(
            env, source, receiver, **kw))
        settings = SPARC(verbose=False, freq_max=300.0).run_settings(
            env, source, receiver, **kw)
        assert self._band(settings) == (derived[0], 300.0)
        assert 'source_waveform' in settings.engine.freq_min_origin

    def test_one_pinned_edge_past_the_derived_one_is_refused(self):
        """The rule of two pinned edges (``freq_min.not_below_freq_max``),
        on the band a pinned edge makes with the derived one; the pinned
        edge is the one named."""
        env, source, receiver, kw = self._call()
        derived = self._band(SPARC(verbose=False).run_settings(
            env, source, receiver, **kw))
        with pytest.raises(ConfigurationError) as exc:
            SPARC(verbose=False, freq_min=2.0 * derived[1]).validate_inputs(
                env, source, receiver, **kw)
        assert exc.value.code == 'freq_min.not_below_freq_max'
        assert exc.value.parameter == 'freq_min'

    def test_the_padding_of_output_duration_reaches_the_band_not_stsfil(
            self):
        """``output_duration`` is SPARC's record end (``time_max``); the band is
        derived from the pulse padded to it, as on the synthesising engines,
        while STSFIL carries the pulse as given."""
        from uacpy.models import Scooter
        env, source, receiver, kw = self._call()
        settings = SPARC(verbose=False).run_settings(
            env, source, receiver, output_duration=0.5, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            scooter = Scooter(verbose=False).run_settings(
                env, source, receiver, RunMode.TIME_SERIES,
                output_duration=0.5, **kw)
        assert self._band(settings) == (scooter.frequencies[0],
                                        scooter.frequencies[-1])
        assert settings.engine.time_max == 0.5
        assert settings.engine.sts_samples == 400
        assert settings.time.source_waveform.size == 400

    @staticmethod
    def _burst(n_cycles, fs=2000.0, f0=80.0):
        n = int(round(n_cycles / f0 * fs))
        return np.sin(2.0 * np.pi * f0 * np.arange(n) / fs), fs

    def test_an_integer_cycle_burst_keeps_its_main_lobe(self):
        """A 4.0-cycle rectangular 80 Hz burst: its unpadded DFT is one line,
        which gave the band [80, 100] Hz (-1.10 dB, corr 0.90 against the
        image sum). Measured on the pulse padded to the record the band
        holds the main lobe (60-100 Hz) and its skirts."""
        wave, fs = self._burst(4.0)
        env, source, receiver, _kw = self._call(80.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings = SPARC(verbose=False).run_settings(
                env, source, receiver, source_waveform=wave,
                sample_rate=fs, output_duration=0.6)
        freq_min, freq_max = self._band(settings)
        assert freq_min < 20.0 and 200.0 < freq_max < 260.0

    def test_a_hard_edged_burst_is_limited_with_a_notice(self):
        """A 4.2-cycle rectangular burst ends on a jump: its -40 dB support
        reaches 990 Hz, which cost 208.6 s against 0.92 s. The band stops
        one -20 dB band-width beyond the -20 dB band (253 Hz: -0.17 dB, corr
        0.992, 3.96 s against the image sum), the origin says so, and one
        notice states the energy left out and the cost of the full band."""
        wave, fs = self._burst(4.2)
        env, source, receiver, _kw = self._call(80.0)
        model = SPARC(verbose=False)
        with recorded_warnings() as caught:
            settings = model.run_settings(env, source, receiver,
                                          source_waveform=wave,
                                          sample_rate=fs,
                                          output_duration=0.6)
        freq_min, freq_max = self._band(settings)
        assert 240.0 < freq_max < 270.0
        assert settings.engine.freq_max_origin.startswith('the -20 dB band')
        said = [str(w.message) for w in caught if 'falls slowly' in
                str(w.message)]
        assert len(said) == 1
        assert '990 Hz' in said[0] and '% of the pulse' in said[0]
        assert [x.message for x in settings.engine.notices].count(said[0]) == 1

    def test_a_smooth_pulse_is_not_limited(self):
        """The Ricker's -40 dB support lies inside the limit: no notice, both
        edges from the support."""
        env, source, receiver, kw = self._call()
        with recorded_warnings() as caught:
            settings = SPARC(verbose=False).run_settings(
                env, source, receiver, **kw)
        assert not [w for w in caught if 'falls slowly' in str(w.message)]
        assert settings.engine.freq_max_origin.startswith('the -40 dB support')


class TestOutputTimeGridContract:
    """The output grid is ``n_time_samples`` samples over ``[0, time_max]``; ``march_start``
    only sets where the integration begins
    (reference/models/sparc.md §Gotchas "moves no output time")."""

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_time_axis_spans_zero_to_time_max_with_shifted_march_start(self):
        env = Environment(
            name='window', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'))
        result = SPARC(march_start=-0.4, verbose=False).run(
            env, Source(depths=50.0, frequencies=50.0),
            Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])),
            run_mode=RunMode.TIME_SERIES, output_duration=1.0)
        times = np.asarray(result.coords['time'], dtype=float)
        # floor(8 × 150 Hz × 1.0 s) + 2: the canned band's top is 3 × 50 Hz.
        assert times.size == 1202
        assert times[0] == pytest.approx(0.0, abs=1e-6)
        assert times[-1] == pytest.approx(1.0, rel=1e-4)

    @pytest.mark.requires_binary
    def test_time_axis_is_uniform_so_the_transfer_function_bridge_runs(self):
        """The .rts labels carry six significant digits (sparc.f90:294), so
        read verbatim their steps spread by 0.08 % here; the coordinate is
        the deck's own uniform grid."""
        env = _rigid_env()
        result = SPARC(verbose=False).run(
            env, Source(depths=50.0, frequencies=25.0),
            Receiver(depths=np.array([50.0]), ranges=np.array([500.0])),
            run_mode=RunMode.TIME_SERIES)
        times = np.asarray(result.coords['time'], dtype=float)
        steps = np.diff(times)
        np.testing.assert_allclose(steps, steps[0], rtol=1e-12)
        result.to_transfer_function()

    @pytest.mark.parametrize('t, offset_in_half_digits, matches', [
        (1.66667, 0.9, True), (1.66667, 1.5, False),
        (0.00326, 0.9, True), (0.00326, 1.5, False),
        (0.0, 0.0, True),
    ])
    def test_rts_labels_match_the_deck_to_half_their_last_digit(
            self, t, offset_in_half_digits, matches):
        deck = np.array([0.0, t]) if t else np.array([0.0, 0.0])
        half_digit = (0.5 * 10.0 ** (np.floor(np.log10(t)) - 5)) if t else 0.0
        parsed = deck + np.array([0.0, offset_in_half_digits * half_digit])
        assert rts_time_matches(parsed, deck) is matches


class TestSPARCLevelIsIndependentOfWaterDensity:
    """A unit source at 1 m has one field whatever the density of a uniform
    medium between rigid/vacuum boundaries — Scooter and Kraken move by less
    than 1e-6 dB when ``water_density`` goes from 1.0 to 1.027. SPARC's
    march returns rho(z_s)/2 times that field (sparc.f90:434-456 vs
    :529-535), which the wrapper scales out. The raw march moved by +0.2302 dB, which
    is 20*log10(1.027) = 0.2314 dB less a 0.0012 dB residual the division
    leaves; the bound sits well under the 0.23 dB it removes."""

    @pytest.mark.requires_binary
    def test_peak_level_moves_less_than_0_01_dB_with_water_density(self):
        src = Source(depths=50.0, frequencies=25.0)
        rcv = Receiver(depths=np.array([30.0, 70.0]),
                       ranges=np.array([500.0]))
        peaks = []
        for rho in (1.0, 1.027):
            env = Environment(name='rho', bathymetry=100.0, ssp=1500.0,
                              water_density=rho,
                              bottom=BoundaryProperties(acoustic_type='rigid'))
            result = SPARC(verbose=False).run(env, src, rcv,
                                              run_mode=RunMode.TIME_SERIES)
            peaks.append(np.nanmax(np.abs(np.asarray(result.data))))
        assert abs(20.0 * np.log10(peaks[1] / peaks[0])) < 0.01


@pytest.mark.requires_binary
@pytest.mark.slow
def test_ricker_arrival_peaks_at_travel_time_plus_5_over_2pi_f():
    """``tslib/cans.f90:31-35`` defines the ``'R'`` pulse on ``U = ω·T − 5``,
    so it peaks at ``T = 5/(2πF)`` after the pulse origin and the direct
    arrival at range r peaks at ``r/c + 5/(2πF)``, not at ``r/c``. Deep
    isovelocity water keeps the boundary bounces (path 1077 m, 0.72 s) out of
    the 0.5 s window so the direct arrival is the only one in it."""
    env = Environment(
        name='ricker', bathymetry=1000.0, ssp=1500.0,
        bottom=BoundaryProperties(acoustic_type='rigid'))
    freq = 25.0
    # rmax_factor=10 refines Δk (Nk ≈ 140) so the direct arrival is
    # clean; the r = RMax replica then sits at 4 km / 2.7 s, out of window.
    result = SPARC(pulse_type='RN+N', rmax_factor=10.0,
                   verbose=False).run(
        env, Source(depths=500.0, frequencies=freq),
        Receiver(depths=np.array([500.0]), ranges=np.array([400.0])),
        run_mode=RunMode.TIME_SERIES, output_duration=0.5)
    times = np.asarray(result.coords['time'], dtype=float)
    trace = np.abs(np.asarray(result.data, dtype=float)[0, 0])
    peak_t = float(times[np.argmax(trace)])
    travel = 400.0 / 1500.0
    offset = 5.0 / (2.0 * np.pi * freq)
    assert peak_t == pytest.approx(travel + offset, abs=0.010), (
        f"peak at {peak_t:.4f} s, expected {travel + offset:.4f} s "
        f"(= r/c {travel:.4f} + Ricker offset {offset:.4f})")
    # The offset itself: a peak at the bare travel time is a failure.
    assert peak_t - travel > offset / 2.0


class TestSPARCReceiverDepthAxis:
    """Same below-domain policy as Scooter and the Kraken family: the caller's
    depth axis comes back intact, with the depths the finite-difference mesh
    cannot resolve marked no-data rather than clamped onto the deepest
    interface."""

    @staticmethod
    def _env():
        from uacpy.core.boundary import SedimentLayer
        from uacpy.core.bottom import Bottom, SeabedColumn
        column = SeabedColumn(
            layers=[SedimentLayer(thickness=20.0, sound_speed=1600.0,
                                  density=1.8, attenuation=0.5)],
            halfspace=BoundaryProperties(acoustic_type='rigid'))
        return Environment(name='media', bathymetry=200.0, ssp=1500.0,
                           bottom=Bottom(columns=[column]))

    def test_requested_depths_are_returned_with_below_mesh_as_nan(self):
        # Two depths in the water, one below the 220 m mesh. The march costs
        # about f**3 * r**2 and the test reads only the depth axis and which
        # rows are finite, so 25 Hz and ranges to 500 m suffice.
        receiver = Receiver(depths=np.array([50.0, 150.0, 300.0]),
                            ranges=np.array([250.0, 500.0]))
        result = SPARC(verbose=False).run(
            self._env(), Source(depths=50.0, frequencies=25.0), receiver,
            run_mode=RunMode.TIME_SERIES)
        assert np.asarray(result.coords['depth']) == pytest.approx(
            receiver.depths)
        data = np.asarray(result.data)
        assert data.shape[0] == receiver.depths.size
        assert np.all(np.isfinite(data[:2]))
        assert np.all(np.isnan(data[2]))


class TestSPARCZeroRangeAgreesAcrossOutputModes:
    """A receiver on the source axis must be no-data in all three modes.

    ``Scooter/sparc.f90:622`` weights ``'R'`` by ``SQRT( rkT / Pos%Rr )`` and
    ``:292`` scales ``'D'`` by ``1 / SQRT( pi * Pos%Rr( 1 ) )``. Both divide by
    ``Rr``, so each blows up at ``r = 0`` in its own way — ``'D'`` to ``+Inf``,
    ``'R'`` to ``NaN`` mixed with exact zeros — while ``'S'``, whose Hankel
    transform runs in-tree, yields NaN. Without an explicit mask one model
    reports three different answers for one cell.
    """

    @staticmethod
    def _rig():
        env = Environment(
            name='zero_range', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'),
        )
        return (env, Source(depths=25.0, frequencies=25.0),
                Receiver(depths=np.array([30.0, 60.0]),
                         ranges=np.array([0.0, 250.0, 500.0])))

    @pytest.mark.requires_binary
    @pytest.mark.slow
    @pytest.mark.parametrize('output_mode', ['R', 'D', 'S'])
    def test_zero_range_is_no_data_and_warns(self, output_mode):
        env, source, receiver = self._rig()
        with pytest.warns(UserWarning, match=r'r = 0'):
            result = SPARC(output_mode=output_mode,
                           verbose=False).run(env, source, receiver)
        data = np.asarray(result.data)
        assert np.isnan(data[:, 0, :]).all(), (
            f"output_mode={output_mode!r} left "
            f"{np.count_nonzero(~np.isnan(data[:, 0, :]))} finite value(s) "
            f"at r = 0")

    @pytest.mark.requires_binary
    @pytest.mark.slow
    @pytest.mark.parametrize('output_mode', ['R', 'D', 'S'])
    def test_the_other_ranges_are_untouched(self, output_mode):
        """Masking must not reach past the singular column."""
        env, source, receiver = self._rig()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = SPARC(output_mode=output_mode,
                           verbose=False).run(env, source, receiver)
        data = np.asarray(result.data)
        assert np.isfinite(data[:, 1:, :]).all()
        assert np.any(data[:, 1:, :] != 0.0)

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_no_warning_when_every_receiver_is_off_axis(self):
        env, source, _ = self._rig()
        receiver = Receiver(depths=np.array([30.0]),
                            ranges=np.array([250.0, 500.0]))
        with recorded_warnings() as caught:
            result = SPARC(output_mode='R', verbose=False).run(
                env, source, receiver)
        assert not [w for w in caught if 'r = 0' in str(w.message)]
        assert np.isfinite(np.asarray(result.data)).all()


class TestSPARCHankelNormalisation:
    """Every output mode carries the full inverse-Hankel weight.

    The far-field kernel is ``H0(kr) ~ sqrt(2/(pi·k·r))·e^{i(kr-pi/4)}``, so
    inverting it weights each wavenumber sample by
    ``dk·k·sqrt(2/(pi·k·r)) = dk·sqrt(2k/(pi·r))``.

    ``sparc.f90``'s ``'D'`` branch carries exactly that — the ``:595`` kernel
    ``sqrt(2)·dk·sqrt(k)`` times the ``:292`` write scale ``1/sqrt(pi·Rr)``.
    Its ``'R'`` branch (``:622-623``) applies ``sqrt(2)·dk·sqrt(k/r)`` with no
    write scale, i.e. the same weight less the ``1/sqrt(pi)``, so the raw
    ``'R'`` trace is ``sqrt(pi)`` (+4.97 dB) hot. uacpy divides that back out.

    The constant is pinned against the raw ``.rts`` rather than only across
    modes: agreement between modes is satisfied by scaling all three onto the
    *wrong* branch, so it cannot detect this on its own.

    Tolerances: ``.rts`` is FORMATTED and written ``'( 12G15.6 )'``
    (``Scooter/sparc.f90:294,299``) from arrays already cast through ``SNGL``,
    so a value round-trips to about 6 significant digits. ``rtol=1e-5`` is an
    order of magnitude above that text precision and orders of magnitude below
    the ``sqrt(pi)`` = 1.77 factor under test.
    """

    @staticmethod
    def _rig():
        env = Environment(
            name='hankel', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'),
        )
        return (env, Source(depths=25.0, frequencies=25.0),
                Receiver(depths=np.array([30.0, 60.0]),
                         ranges=np.array([250.0, 500.0])))

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_all_three_output_modes_agree_in_absolute_level(self):
        env, source, receiver = self._rig()
        peaks = {}
        for mode in ('R', 'D', 'S'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                data = np.asarray(SPARC(output_mode=mode,
                                        verbose=False).run(env, source,
                                                           receiver).data)
            peaks[mode] = float(np.nanmax(np.abs(data)))
        assert peaks['R'] == pytest.approx(peaks['D'], rel=1e-4), peaks
        assert peaks['S'] == pytest.approx(peaks['D'], rel=1e-4), peaks

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_range_native_scales_the_raw_rts_by_2_over_sqrt_pi_and_density(
            self, tmp_path):
        """Pins the correction against the file sparc.exe actually wrote:
        the ``sqrt(pi)`` the 'R' branch is hot by, and the ``2 / rho(z_s)``
        every SPARC output is scaled by
        (``sparc._extract.scale_to_unit_source_level``)."""
        from uacpy.models._conventions import _source_density
        from uacpy.io.oalib_reader import read_rts_file
        env, source, receiver = self._rig()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = SPARC(output_mode='R', verbose=False, cleanup=False,
                           work_dir=tmp_path).run(env, source, receiver)
        rts = sorted(tmp_path.rglob('*.rts'))
        assert rts, f"no .rts under {tmp_path}"
        raw = np.asarray(read_rts_file(rts[0]).pressure)   # (nt, n_range)
        returned = np.asarray(result.data)[0]              # depth 0 -> (n_range, nt)
        rho_s = _source_density(env, float(source.depths[0]))
        np.testing.assert_allclose(returned,
                                   2.0 * raw.T / np.sqrt(np.pi) / rho_s,
                                   rtol=1e-5, atol=0.0)

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_the_looped_modes_stack_onto_their_own_axis(self, tmp_path):
        """``'R'`` and ``'D'`` are one looped helper over transposed axes
        (``sparc._plan._LOOPED_TIME_SERIES_MODES``): each loops the axis
        ``sparc.f90`` cannot write in one run, then stacks onto that axis of
        the shared (depth, range, time) contract. This pins the half the two
        modes do NOT share — which axis is looped, the run count each stamps,
        and the single output time grid every vertical run is written against.
        """
        from uacpy.io.oalib_reader import read_rts_file
        env, source, _rig_receiver = self._rig()
        # Deliberately NOT square: with equal depth and range counts the
        # stacked shape is the same whichever axis was stacked onto, so a
        # transposed stack would pass unnoticed.
        receiver = Receiver(depths=np.array([20.0, 40.0, 60.0]),
                            ranges=np.array([250.0, 500.0]))
        n_d = len(receiver.depths)
        n_r = len(receiver.ranges)
        assert n_d != n_r and n_d > 1 and n_r > 1

        for mode, n_runs, tag in (('R', n_d, '_d'), ('D', n_r, '_r')):
            work = tmp_path / mode
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = SPARC(output_mode=mode, verbose=False, cleanup=False,
                               work_dir=work).run(env, source, receiver)
            data = np.asarray(result.data)
            assert data.shape[0] == n_d and data.shape[1] == n_r
            decks = sorted(work.rglob('*.env'))
            assert len(decks) == n_runs
            assert all(tag in d.stem for d in decks), [d.stem for d in decks]
            # Every run is written against the FULL receiver extent, so the
            # per-run traces share one time grid and can be stacked at all.
            times = [np.asarray(read_rts_file(f).times, dtype=float)
                     for f in sorted(work.rglob('*.rts'))]
            assert len(times) == n_runs
            for t in times[1:]:
                np.testing.assert_allclose(t, times[0], rtol=0, atol=0)

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_vertical_array_scales_the_raw_rts_by_2_over_density_only(
            self, tmp_path):
        """The 'D' branch already carries the full Hankel weight, so only
        the ``2 / rho(z_s)`` every SPARC output takes is applied."""
        from uacpy.models._conventions import _source_density
        from uacpy.io.oalib_reader import read_rts_file
        env, source, receiver = self._rig()
        single = Receiver(depths=receiver.depths, ranges=np.array([500.0]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = SPARC(output_mode='D', verbose=False, cleanup=False,
                           work_dir=tmp_path).run(env, source, single)
        rts = sorted(tmp_path.rglob('*.rts'))
        assert rts, f"no .rts under {tmp_path}"
        raw = np.asarray(read_rts_file(rts[0]).pressure)   # (nt, n_depth)
        returned = np.asarray(result.data)[:, 0, :]        # (n_depth, nt)
        rho_s = _source_density(env, float(source.depths[0]))
        np.testing.assert_allclose(returned, 2.0 * raw.T / rho_s, rtol=1e-5,
                                   atol=0.0)


    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_rts_to_pressure_brings_both_files_to_the_run_level(
            self, tmp_path):
        """``rts_to_pressure(output_mode=, source_density=)`` applies the two
        factors ``SPARC.run`` applies, so an 'R' and a 'D' file of one
        receiver project to one value, and each equals the projection of
        the trace the run returned (on the file's own times; the run's
        uniform time grid moves it by 4e-4 through the six-digit labels).
        Without them the files keep their own convention: 'R' is
        ``sqrt(pi)`` hotter."""
        from uacpy.io import RtsFile
        from uacpy.io.oalib_reader import read_rts_file
        from uacpy.models.sparc import rts_to_pressure
        env, _, _ = self._rig()
        source = Source(depths=25.0, frequencies=50.0)
        receiver = Receiver(depths=np.array([60.0]),
                            ranges=np.array([500.0]))
        kwargs = dict(pulse_type='PN+B', pulse_frequency=50.0)
        level, raw = {}, {}
        for mode in ('R', 'D'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                # The 2.5-travel-time window the 1e-3 agreement was measured
                # on (3.4e-3 on the automatic 3 × one).
                result = SPARC(output_mode=mode, verbose=False,
                               cleanup=False, work_dir=tmp_path / mode).run(
                    env, source, receiver,
                    output_duration=2.5 * 500.0 / 1500.0)
            rts = read_rts_file(sorted((tmp_path / mode).rglob('*.rts'))[0])
            got, _ = rts_to_pressure(rts, 50.0, output_mode=mode,
                                     source_density=env.water_density, **kwargs)
            level[mode] = complex(np.ravel(got)[0])
            raw[mode] = complex(np.ravel(
                rts_to_pressure(rts, 50.0, **kwargs)[0])[0])
            trace = np.asarray(result.data)[0, 0][:, None]
            run, _ = rts_to_pressure(
                RtsFile(title='', positions=receiver.ranges,
                        times=np.asarray(rts.times), pressure=trace),
                50.0, **kwargs)
            assert abs(level[mode] / complex(np.ravel(run)[0]) - 1) < 1e-9
        assert abs(level['R'] / level['D'] - 1) < 1e-3
        assert abs(raw['R'] / raw['D']) == pytest.approx(np.sqrt(np.pi),
                                                         rel=1e-3)

class TestDefaultOutputWindowTracksTravelTime:
    """``time_max`` defaults to the shared estimate from the inputs,
    ``ARRIVALS_RECORD_FACTOR × (r_max / c + the pulse)`` (no waveform with
    the canned pulse used here, so ``3 × r_max / c``). ``rmax_factor`` is a
    wavenumber-sampling knob (``Δk ≈ 2π/RMax``); folding it into the output
    window stretched ``[0, time_max]`` by the margin while ``n_time_samples`` stayed
    fixed, so the default grid always aliased (measured 4.3 dB peak error at
    50 Hz: peak |p| 8.910e-4 on the stretched window vs 1.468e-3 resolved)."""

    @staticmethod
    def _rig(ssp=1500.0):
        env = Environment(
            name='window', bathymetry=100.0, ssp=ssp,
            bottom=BoundaryProperties(acoustic_type='rigid'),
        )
        return (env, Source(depths=25.0, frequencies=50.0),
                Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])))

    def _deck_time_max(self, tmp_path, ssp=1500.0, output_duration=None,
                       **kw):
        import re
        env, source, receiver = self._rig(ssp)
        deck = tmp_path / 'model.env'
        with recorded_warnings() as caught:
            _write_deck(SPARC(verbose=False, **kw), deck, env, source,
                        receiver, output_duration=output_duration)
        times = [re.match(r'^0\.0 (\S+) /$', ln)
                 for ln in deck.read_text().splitlines()]
        time_max = float([m for m in times if m][-1].group(1))
        return time_max, [w for w in caught if 'alias' in str(w.message)]

    def test_default_window_is_travel_time_based_and_alias_free(self, tmp_path):
        time_max, alias = self._deck_time_max(tmp_path)
        assert time_max == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1500.0, rel=1e-4)
        assert not alias, [str(w.message) for w in alias]

    def test_the_default_window_holds_the_pulse(self):
        """A 0.5 s waveform to 300 m: the shared rule's record runs from
        emission to the direct arrival plus the pulse, times the factor, so
        the window outlasts the emitted waveform (0.2 s + 0.5 s)."""
        env, source, _ = self._rig()
        fs = 4000.0
        wave = np.hanning(2000)
        with recorded_warnings():
            engine = SPARC(verbose=False).run_settings(
                env, source, Receiver(depths=[50.0], ranges=[300.0]),
                run_mode=RunMode.TIME_SERIES, source_waveform=wave,
                sample_rate=fs).engine
        pulse = (np.flatnonzero(wave)[-1] + 1) / fs
        assert engine.time_max == pytest.approx(
            ARRIVALS_RECORD_FACTOR * (300.0 / 1500.0 + pulse), rel=1e-12)
        assert engine.time_max > 0.7

    def test_margin_moves_rmax_but_not_the_window(self, tmp_path):
        time_max, _ = self._deck_time_max(tmp_path, rmax_factor=10.0)
        assert time_max == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1500.0, rel=1e-4)

    def test_output_duration_sets_the_window(self, tmp_path):
        time_max, _ = self._deck_time_max(tmp_path, output_duration=7.0)
        assert time_max == pytest.approx(7.0, rel=1e-9)

    def test_march_start_does_not_shift_the_output_window(self, tmp_path):
        """``march_start`` sets where the march begins, never the
        ``[0, time_max]`` output window the deck's time block declares."""
        default, _ = self._deck_time_max(tmp_path)
        shifted, _ = self._deck_time_max(tmp_path, march_start=-0.5)
        assert shifted == pytest.approx(default, rel=1e-9)

    def test_window_follows_the_environments_own_sound_speed(self, tmp_path):
        """The last arrival travels at the slowest speed in the column, so the
        window scales with that speed and not with a fixed 1500 m/s. Pinning it
        to a constant cuts a slow column's window short by exactly the speed
        ratio, and an arrival past ``time_max`` is simply absent from p(t)."""
        from uacpy.core import SoundSpeedProfile
        slow = SoundSpeedProfile.from_pairs([(0.0, 1450.0), (100.0, 1450.0)])
        fast = SoundSpeedProfile.from_pairs([(0.0, 1540.0), (100.0, 1540.0)])
        t_slow, _ = self._deck_time_max(tmp_path, ssp=slow)
        t_fast, _ = self._deck_time_max(tmp_path, ssp=fast)
        assert t_slow == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1450.0, rel=1e-4)
        assert t_fast == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1540.0, rel=1e-4)
        assert t_slow > t_fast

    def test_a_profiled_column_uses_its_slowest_sample(self, tmp_path):
        from uacpy.core import SoundSpeedProfile
        profile = SoundSpeedProfile.from_pairs(
            [(0.0, 1520.0), (50.0, 1480.0), (100.0, 1510.0)])
        time_max, _ = self._deck_time_max(tmp_path, ssp=profile)
        assert time_max == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1480.0, rel=1e-4)

    def test_pinned_sound_speed_wins(self, tmp_path):
        from uacpy.core import SoundSpeedProfile
        slow = SoundSpeedProfile.from_pairs([(0.0, 1450.0), (100.0, 1450.0)])
        time_max, _ = self._deck_time_max(tmp_path, ssp=slow, window_sound_speed=1500.0)
        assert time_max == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / 1500.0, rel=1e-4)

    @pytest.mark.parametrize('knobs, call, speed, origin_end', [
        ({}, {}, 1480.0, 'at the slowest SSP speed'),
        (dict(window_sound_speed=1500.0), {}, 1500.0,
         'at SPARC(window_sound_speed=…)'),
        ({}, dict(output_duration=2.0), None, None),
    ])
    def test_the_record_keeps_the_speed_the_window_was_sized_at(
            self, knobs, call, speed, origin_end):
        """``engine.window_sound_speed`` is the speed ``time_max`` was
        derived from, and ``time_max_origin`` says where that speed came
        from; ``None`` when ``run(output_duration=)`` sets the record."""
        from uacpy.core import SoundSpeedProfile
        env, source, receiver = self._rig(SoundSpeedProfile.from_pairs(
            [(0.0, 1520.0), (50.0, 1480.0), (100.0, 1510.0)]))
        with recorded_warnings():
            engine = SPARC(verbose=False, **knobs).run_settings(
                env, source, receiver, **call).engine
        assert engine.window_sound_speed == speed
        if speed is None:
            assert engine.time_max_origin == 'run(output_duration=…)'
        else:
            assert engine.time_max == pytest.approx(ARRIVALS_RECORD_FACTOR * 1000.0 / speed,
                                                    rel=1e-12)
            assert origin_end in engine.time_max_origin


def _rigid_env(depth=100.0, speed=1500.0):
    return Environment(name='rigid', bathymetry=depth, ssp=speed,
                       bottom=BoundaryProperties(acoustic_type='rigid'))


@pytest.mark.parametrize('knobs, call, said', [
    (dict(window_sound_speed=1480.0), dict(output_duration=2.0),
     "SPARC: window_sound_speed=1480.0 is not used: it sizes the automatic "
     "time_max, and time_max is run(output_duration=…)."),
    (dict(window_sound_speed=1480.0), {}, None),
    (dict(output_mode='S', max_launches=4), {},
     "SPARC: max_launches=4 is not used: output_mode='S' runs one snapshot "
     "launch, and the cap applies to the looped axis of 'R' and 'D'."),
    (dict(output_mode='R', max_launches=4), {}, None),
])
def test_a_knob_the_run_does_not_read_is_noticed(knobs, call, said):
    """``window_sound_speed`` sizes only the automatic ``time_max`` and
    ``max_launches`` caps only the looped 'R' / 'D' axes: set where the run
    does not read them, each gets one notice; read, nothing is said."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        notices = SPARC(verbose=False, **knobs).run_settings(
            _rigid_env(), *_point(), **call).engine.notices
    unused = [n.message for n in notices if 'is not used' in n.message]
    assert unused == ([] if said is None else [said])


def _write_deck(model, path, env, source, receiver, **run_kwargs):
    """Write to ``path`` the first deck ``model.run`` writes for this call —
    from the settings ``run_settings`` resolves (announcing their notices),
    through the stage-4 writer — and return those settings."""
    from uacpy.models.base import StageInputs
    settings = model.run_settings(env, source, receiver, **run_kwargs)
    work_dir = path.parent / f'{path.stem}_work'
    work_dir.mkdir(exist_ok=True)
    inputs = StageInputs(work_dir=work_dir,
                         env=model._project_environment(env), source=source,
                         receiver=receiver, settings=settings)
    model._write_input(inputs).replace(path)
    return settings


def _point(depth=50.0, freq=30.0, r=1000.0):
    return (Source(depths=depth, frequencies=freq),
            Receiver(depths=np.array([depth]), ranges=np.array([r])))


def _sediment_layer_env(layer_speed, depth=100.0, water_speed=1500.0,
                        thickness=50.0):
    """A water column over one sediment layer over a rigid floor, run
    through the same projection ``SPARC.run`` applies before any deck is
    written, so what comes back is what the writer actually sees.
    """
    bottom = SeabedColumn(
        layers=[SedimentLayer(thickness=thickness, sound_speed=layer_speed,
                              density=2.0, attenuation=0.2)],
        halfspace=BoundaryProperties(acoustic_type='rigid'),
    )
    env = Environment(name='sparc_sediment_layer', bathymetry=depth,
                      ssp=water_speed, bottom=bottom)
    return SPARC(verbose=False)._project_environment(env)


def _rigid_floor_env(depth=100.0, water_speed=1500.0):
    """A water column over a rigid floor, put through the same projection.
    SPARC's deck carries only vacuum / rigid boundaries, so it has no seabed
    medium at all."""
    env = Environment(
        name='sparc_rigid_floor', bathymetry=depth, ssp=water_speed,
        bottom=BoundaryProperties(acoustic_type='rigid'),
    )
    return SPARC(verbose=False)._project_environment(env)


#: s, the window the range-alias thresholds below were measured on: 2.5
#: travel times to 1000 m at 1500 m/s, pinned so they do not move with the
#: automatic record.
_ALIAS_WINDOW = 2.5 * 1000.0 / 1500.0


def _alias_warnings(env, tmp_path, name, **sparc_kwargs):
    source, receiver = _point()
    with recorded_warnings() as caught:
        _write_deck(SPARC(verbose=False, **sparc_kwargs),
                    tmp_path / f'{name}.env', env, source, receiver,
                    output_duration=_ALIAS_WINDOW)
    return [w for w in caught if 'range alias' in str(w.message)]


class TestSparcRangeAlias:
    """``sparc.f90:116`` gives ``dk = 2*pi/RMax`` and ``EXTRACT`` (:595, :622)
    sums over that grid directly, so the output is periodic in range with
    period ``RMax``: the receiver at ``r`` carries a copy of the response from
    ``|RMax - r|``, arriving at ``(RMax - r)/c``. At margin ``m`` that is
    ``(m-1)*r/c`` against a window of ``2.5*r/c`` (:data:`_ALIAS_WINDOW`), so
    every margin at or below 3.5 puts the replica inside that window. Measured at margin 3,
    r = 1000 m: the trace peaks at 0.0014 near t = 1.333 s where a converged
    margin-12 run has 0.0008."""

    def test_default_rmax_puts_the_replica_past_the_record(self):
        """Unpinned, RMax = r + 1.2·c_fast·time_max: the mirrored replica
        reaches the farthest receiver at (RMax − r)/c_fast = 1.2·time_max,
        past the record whatever the window; on a window of 2.5 r/c it
        is 4 r."""
        r, c = 1000.0, 1500.0
        for time_max in (2.5 * r / c, 5.0 * r / c, 0.3):
            rmax, margin, origin = resolve_rmax(r, c, time_max,
                                                rmax_factor=None)
            assert (rmax - r) / c == pytest.approx(1.2 * time_max)
            assert margin == pytest.approx(rmax / r)
            assert 'Sect. 8.3.2' in origin
        assert resolve_rmax(r, c, 2.5 * r / c, rmax_factor=None)[0] == \
            pytest.approx(4.0 * r)

    def test_the_default_rmax_reads_the_fastest_speed_of_the_deck(self):
        """The replica crosses the fold distance at the fastest speed in any
        medium (``profile_speed_bounds``), not the window's slowest one."""
        env = Environment(name='sparc_two_speeds', bathymetry=100.0,
                          ssp=np.array([[0.0, 1480.0], [100.0, 1520.0]]),
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        engine = SPARC(verbose=False).run_settings(
            env, Source(depths=50.0, frequencies=20.0),
            Receiver(depths=[50.0], ranges=[2000.0])).engine
        assert engine.time_max == pytest.approx(
            ARRIVALS_RECORD_FACTOR * 2000.0 / 1480.0)
        assert engine.rmax == pytest.approx(
            2000.0 + 1.2 * 1520.0 * engine.time_max)

    def test_a_pinned_margin_is_used_exactly(self):
        assert resolve_rmax(1000.0, 1500.0, 9.0, rmax_factor=3.0) == (
            3000.0, 3.0, 'SPARC(rmax_factor=…)')

    def test_a_long_pinned_window_keeps_the_default_silent(self):
        """The default RMax follows the window it is written with, so a
        record pinned past the auto one (3.3 s at 2 km) still has no
        replica in it; a fixed 4 r would put it at 4 s."""
        env = _rigid_env()
        with recorded_warnings() as caught:
            settings = SPARC(verbose=False).run_settings(
                env, Source(depths=50.0, frequencies=20.0),
                Receiver(depths=[50.0], ranges=[2000.0]),
                run_mode=RunMode.TIME_SERIES, output_duration=4.0)
        assert settings.engine.rmax == pytest.approx(2000.0 + 1.2 * 1500.0 * 4.0)
        assert not [w for w in caught if 'range alias' in str(w.message)]
        assert not [n for n in settings.engine.notices
                    if 'range alias' in n.message]

    def test_tight_pinned_margin_warns(self, tmp_path):
        env = _rigid_env()
        source, receiver = _point()
        with pytest.warns(UserWarning, match='range alias'):
            _write_deck(SPARC(verbose=False, rmax_factor=3.0),
                        tmp_path / 'tight.env', env, source, receiver)

    def test_default_margin_is_silent(self, tmp_path):
        env = _rigid_env()
        source, receiver = _point()
        with recorded_warnings() as caught:
            _write_deck(SPARC(verbose=False), tmp_path / 'default.env', env,
                        source, receiver)
        assert not [w for w in caught if 'range alias' in str(w.message)]

    def test_the_warning_names_a_margin_that_clears(self, tmp_path):
        env = _rigid_env()
        source, receiver = _point()
        with pytest.warns(UserWarning, match='rmax_factor') as rec:
            _write_deck(SPARC(verbose=False, rmax_factor=2.0),
                        tmp_path / 'tight2.env', env, source, receiver)
        message = ' '.join(str(w.message) for w in rec)
        needed = float(message.split('rmax_factor>')[1].split(')')[0])
        with recorded_warnings() as caught:
            _write_deck(SPARC(verbose=False,
                              rmax_factor=needed * 1.01),
                        tmp_path / 'wide.env', env, source, receiver)
        assert not [w for w in caught if 'range alias' in str(w.message)]


class TestSparcRangeAliasReadsEveryMedium:
    """The folded replica travels the distance ``RMax - r`` through the whole
    waveguide, so its earliest arrival is set by the fastest medium the deck
    marches, not by the fastest water speed. ``Scooter/sparc.f90:202-216`` takes
    ``cMax = MAX(cpR, cMax)`` over ``DO medium = 1, SSP%NMedia``, and
    ``write_layer_sections`` writes each sediment layer as one more medium.

    At a pinned margin 4 and r = 1000 m in a 1500 m/s column the replica
    lands at ``3000 / c_fast`` against the ``2.5 * 1000 / 1500 = 1.667 s``
    window pinned here (:data:`_ALIAS_WINDOW`), so the alias enters the window at exactly ``c_fast = 1800`` m/s —
    a 1.2 speed ratio, which an ordinary 1650 m/s sand seabed does not reach
    but a coarse 1900 m/s sediment does. The unpinned RMax reads the same
    fastest speed (``r + 1.2·c_fast·time_max``) and stays silent over it.
    """

    def test_the_fastest_sediment_layer_sets_the_fast_bound(self):
        env = _sediment_layer_env(1900.0)
        assert env.bottom.all_sound_speeds() == [1900.0]
        c_slow, c_fast = profile_speed_bounds(
            env, window_sound_speed=SPARC(verbose=False).window_sound_speed)
        assert (c_slow, c_fast) == (1500.0, 1900.0)

    def test_the_fastest_of_two_layers_sets_the_fast_bound(self):
        """A slower layer over a faster one: ``cMax`` is the maximum over every
        medium, so the 1900 m/s layer below sets it, not the 1600 m/s one on
        top. A single-layer seabed cannot tell a maximum over the seabed
        speeds from a minimum."""
        bottom = SeabedColumn(
            layers=[SedimentLayer(thickness=25.0, sound_speed=1600.0,
                                  density=1.8, attenuation=0.2),
                    SedimentLayer(thickness=25.0, sound_speed=1900.0,
                                  density=2.0, attenuation=0.2)],
            halfspace=BoundaryProperties(acoustic_type='rigid'))
        env = SPARC(verbose=False)._project_environment(Environment(
            name='sparc_two_layers', bathymetry=100.0, ssp=1500.0,
            bottom=bottom))
        assert sorted(env.bottom.all_sound_speeds()) == [1600.0, 1900.0]
        _c_slow, c_fast = profile_speed_bounds(
            env, window_sound_speed=SPARC(verbose=False).window_sound_speed)
        assert c_fast == 1900.0

    def test_a_fast_sediment_layer_warns_at_a_pinned_margin_4(self, tmp_path):
        found = _alias_warnings(_sediment_layer_env(1900.0), tmp_path, 'fast',
                                rmax_factor=4.0)
        assert len(found) == 1
        assert '1.579' in str(found[0].message), str(found[0].message)

    def test_the_default_rmax_is_silent_over_a_fast_sediment_layer(
            self, tmp_path):
        assert not _alias_warnings(_sediment_layer_env(1900.0), tmp_path,
                                   'fast_default')

    def test_a_layer_just_over_the_threshold_warns(self, tmp_path):
        assert _alias_warnings(_sediment_layer_env(1810.0), tmp_path, 'over',
                               rmax_factor=4.0)

    def test_a_layer_just_under_the_threshold_is_silent(self, tmp_path):
        assert not _alias_warnings(_sediment_layer_env(1790.0),
                                   tmp_path, 'under', rmax_factor=4.0)

    def test_a_sand_speed_layer_is_silent(self, tmp_path):
        assert not _alias_warnings(_sediment_layer_env(1650.0),
                                   tmp_path, 'sand', rmax_factor=4.0)

    def test_a_rigid_floor_contributes_no_speed(self, tmp_path):
        """A rigid floor leaves the deck with the water column as its only
        medium, so no seabed speed moves the fast bound."""
        env = _rigid_floor_env()
        assert env.bottom.all_sound_speeds() == []
        assert profile_speed_bounds(
            env, window_sound_speed=SPARC(verbose=False).window_sound_speed) == (1500.0,
                                                                   1500.0)
        assert not _alias_warnings(env, tmp_path, 'rigid_floor')


class TestSparcWindowTruncation:
    """``time_max`` is estimated from the inputs, which does not bound a
    waveguide's last arrival: the tail is set by the slowest modal *group*
    velocity, and SPARC's vacuum / rigid boundaries leave it undamped.
    Measured on a 100 m rigid guide at 30 Hz, r = 1000 m: the trace is still
    at 50% of its peak over the final tenth of the default window."""

    @staticmethod
    def _field(tail_level):
        time = np.linspace(0.0, 1.0, 100)
        trace = np.exp(-8.0 * time)
        trace[-10:] = tail_level * trace.max()
        return Field(data=trace.reshape(1, 1, -1),
                     coords={'depth': np.array([50.0]),
                             'range': np.array([1000.0]),
                             'time': time})

    def test_a_still_ringing_trace_is_reported(self):
        with pytest.warns(UserWarning, match='still at'):
            warn_on_truncated_window(self._field(0.5))

    @pytest.mark.parametrize('pinned_by, says, never', [
        (None, 'The auto window is estimated from the inputs', 'set —'),
        ('run(output_duration=…)', 'the one run(output_duration=…) set',
         'auto window'),
    ])
    def test_the_advice_is_about_the_window_that_was_used(self, pinned_by,
                                                          says, never):
        with recorded_warnings() as caught:
            warn_on_truncated_window(self._field(0.5), pinned_by=pinned_by)
        (message,) = [str(w.message) for w in caught
                      if 'still at' in str(w.message)]
        assert says in message and never not in message

    def test_a_decayed_trace_is_not_reported(self):
        with recorded_warnings() as caught:
            warn_on_truncated_window(self._field(0.01))
        assert not [w for w in caught if 'still at' in str(w.message)]

    def test_an_all_nan_trace_is_not_reported(self):
        field = self._field(0.5)
        field.data = np.full_like(field.data, np.nan)
        with recorded_warnings() as caught:
            warn_on_truncated_window(field)
        assert not [w for w in caught if 'still at' in str(w.message)]

    def test_an_all_nan_trace_raises_no_warning_of_its_own(self):
        """The all-NaN case is decided by masking, so numpy's 'All-NaN slice'
        RuntimeWarning is never raised and never has to be muted."""
        field = self._field(0.5)
        field.data = np.full_like(field.data, np.nan)
        with recorded_warnings() as caught:
            warn_on_truncated_window(field)
        assert [str(w.message) for w in caught] == []

    def test_the_check_opens_no_process_global_warning_filter_window(self):
        """``warnings.filters`` is process-global: a ``catch_warnings()``
        window opened here would swallow every warning other threads raise
        for as long as it is held."""
        opened = []
        real_catch_warnings = warnings.catch_warnings

        class _CountingCatchWarnings(real_catch_warnings):
            def __enter__(self):
                opened.append(1)
                return super().__enter__()

        field = self._field(0.5)
        field.data = np.full_like(field.data, np.nan)
        warnings.catch_warnings = _CountingCatchWarnings
        try:
            warn_on_truncated_window(field)
        finally:
            warnings.catch_warnings = real_catch_warnings
        assert opened == []

    def test_a_warning_raised_on_another_thread_survives_the_check(self):
        """The check runs on one thread while another raises a RuntimeWarning
        it never asked to hide. Handing off through ``warnings.simplefilter``
        puts that warning inside whatever filter window the check installs, so
        no timing decides the outcome."""
        installed_filter = threading.Event()
        probe_raised = threading.Event()
        delivered = []
        real_simplefilter = warnings.simplefilter

        def releasing_simplefilter(*args, **kwargs):
            outcome = real_simplefilter(*args, **kwargs)
            installed_filter.set()
            probe_raised.wait(30.0)
            return outcome

        field = self._field(0.5)
        field.data = np.full_like(field.data, np.nan)

        def run_the_check():
            try:
                warn_on_truncated_window(field)
            finally:
                # Nothing was installed, so raise the probe unconditionally.
                installed_filter.set()

        with warnings.catch_warnings():
            warnings.simplefilter('always')
            warnings.showwarning = (
                lambda message, *a, **k: delivered.append(str(message)))
            warnings.simplefilter = releasing_simplefilter
            try:
                worker = threading.Thread(target=run_the_check)
                worker.start()
                assert installed_filter.wait(30.0)
                warnings.warn('probe from another thread', RuntimeWarning)
                probe_raised.set()
                worker.join(30.0)
            finally:
                warnings.simplefilter = real_simplefilter
        assert not worker.is_alive()
        assert delivered == ['probe from another thread']

    def test_the_peak_helper_masks_nan_and_keeps_infinity(self):
        """``_peak_ignoring_nan`` stands in for ``np.nanmax``: NaN is a gap,
        infinity is a value, an all-NaN input is NaN."""
        from uacpy.models._extract import _peak_ignoring_nan
        assert _peak_ignoring_nan(np.array([1.0, np.nan, 3.0])) == 3.0
        assert _peak_ignoring_nan(np.array([1.0, np.nan, np.inf])) == np.inf
        assert np.isnan(_peak_ignoring_nan(np.full(4, np.nan)))


class TestSparcDeckContracts:
    """``freq_min = 0`` is legal (``sparc.f90:114`` clamps ``kMin`` to 1e-20 for
    exactly that case and ``doc/sparc.htm``'s example deck reads "0.0 15.0");
    ``t_start > 0`` is not, since the march would start from rest after the
    pulse has already turned on (``sparc.f90:409``, ``cans.f90``); and
    ``SubTab`` expands ``0.0 time_max /`` inclusive of both ends, so the output
    sample rate is ``(n_time_samples - 1)/time_max``."""

    def test_zero_f_min_reaches_the_deck(self, tmp_path):
        deck = tmp_path / 'fmin0.env'
        source, receiver = _point()
        _write_deck(SPARC(verbose=False, freq_min=0.0, freq_max=60.0), deck,
                    _rigid_env(), source, receiver)
        lines = deck.read_text().splitlines()
        assert lines[lines.index("'PN+B'") + 1] == '0.000000 60.000000'

    @pytest.mark.parametrize('kw, code', [
        (dict(freq_min=-1.0), 'knob.negative'),
        (dict(freq_min=float('nan')), 'knob.not_finite'),
        (dict(freq_min=float('inf')), 'knob.not_finite'),
        (dict(freq_max=0.0), 'knob.not_positive'),
        (dict(freq_max=float('nan')), 'knob.not_finite'),
        (dict(freq_max=float('inf')), 'knob.not_finite'),
        (dict(freq_min=200.0, freq_max=50.0), 'freq_min.not_below_freq_max'),
        (dict(freq_min=50.0, freq_max=50.0), 'freq_min.not_below_freq_max'),
    ])
    def test_a_band_edge_no_deck_can_carry_is_refused(self, kw, code):
        """The band edges are read by the rule OASP's are
        (``models._knobs.band_edges``): a finite ``freq_min`` of at least 0,
        a positive finite ``freq_max``, and ``freq_min`` below ``freq_max``."""
        with pytest.raises(ConfigurationError) as excinfo:
            SPARC(**kw)
        assert excinfo.value.code == code

    def test_positive_march_start_is_refused(self):
        with pytest.raises(ConfigurationError, match='march_start'):
            SPARC(march_start=0.2)

    @pytest.mark.parametrize('march_start', [0.0, -0.1, -1.0])
    def test_non_positive_march_start_is_kept(self, march_start):
        assert SPARC(march_start=march_start).march_start == march_start

    def test_sample_rate_counts_intervals_not_samples(self):
        # 20 samples over 1 s is 19 intervals -> 19 Hz, Nyquist 9.5 Hz, so a
        # 10 Hz band aliases. Counting samples would read 20 Hz and stay
        # silent on exactly this case.
        n_time_samples, notice = resolve_n_time_samples(
            10.0, 1.0,
            n_time_samples=SPARC(verbose=False, n_time_samples=20).n_time_samples)
        assert n_time_samples == 20 and '19.0 Hz' in notice[1]
        assert resolve_n_time_samples(
            10.0, 1.0,
            n_time_samples=SPARC(verbose=False, n_time_samples=21).n_time_samples) == (21, None)

    @staticmethod
    def _with_free(monkeypatch, nbytes):
        """Pin what the host reports free. The guard sizes the table against
        MemAvailable, so an unmocked test passes or fails on how much RAM the
        machine happens to have rather than on the contract."""
        from uacpy.models import _budget
        monkeypatch.setattr(_budget, 'available_memory_bytes',
                            lambda: nbytes)

    def test_snapshot_greens_function_cube_is_capped(self, monkeypatch):
        self._with_free(monkeypatch, 4 * 1024 ** 3)
        receiver = Receiver(depths=np.linspace(10, 90, 30),
                            ranges=np.array([50_000.0]))
        with pytest.raises(ConfigurationError, match='GiB'):
            reject_oversized_snapshot(
                receiver, nk=300_000, n_time_samples=512, output_mode='S')
        # A modest cube passes, and the looped modes are never capped here.
        reject_oversized_snapshot(
            receiver, nk=300, n_time_samples=512, output_mode='S')

    def test_the_refusal_names_the_table_and_the_budget(self, monkeypatch):
        """A table over the free memory is refused naming its terms; on a
        host whose free memory cannot be read the same table is announced
        with the same terms, not refused; a looped mode is never weighed."""
        receiver = Receiver(depths=np.linspace(10, 90, 30),
                            ranges=np.array([50_000.0]))
        self._with_free(monkeypatch, 4 * 1024 ** 3)
        with pytest.raises(
                ConfigurationError,
                match=r"SPARC: a snapshot \(output_mode='S'\)") as exc:
            reject_oversized_snapshot(
                receiver, nk=300_000, n_time_samples=512, output_mode='S')
        self._with_free(monkeypatch, None)
        notice = reject_oversized_snapshot(
            receiver, nk=300_000, n_time_samples=512, output_mode='S')
        for msg in (str(exc.value), notice.message):
            assert 'n_time_samples=512' in msg, msg
            assert 'Nk=300000' in msg, msg
        assert 'cannot be read' in notice.message
        assert reject_oversized_snapshot(
            receiver, nk=300_000, n_time_samples=512, output_mode='R') is None


@pytest.mark.requires_binary
@pytest.mark.slow
def test_sparc_reports_a_truncated_shallow_guide_trace():
    """The end-to-end wiring of the truncation check: a 100 m rigid guide at
    30 Hz still carries half its peak amplitude at the end of the default
    window, and the run has to say so."""
    with recorded_warnings() as caught:
        source, receiver = _point()
        SPARC(verbose=False).run(_rigid_env(), source, receiver,
                                 run_mode=RunMode.TIME_SERIES)
    assert [w for w in caught if 'still at' in str(w.message)], (
        "a trace still ringing at time_max was returned without a word")


class TestSparcSizesItsMeshPerMediumAtTheBandTop:
    """``misc/ReadEnvironmentMod.f90:103`` sizes an automatic mesh at
    ``deltaz = c / freq0 / 20`` — 20 points per wavelength at the deck's
    NOMINAL frequency. ``kraken.f90:75`` and ``scooter.f90:106`` then rescale
    it per frequency, which is what lets those wrappers check the mesh at
    ``freq0`` and stop there. ``sparc.f90`` has no such rescaling anywhere, and
    this wrapper writes a pulse band reaching ``2*freq``, so an automatic mesh
    ran the top of that band at 10 points per wavelength: measured 0.375
    relative rms against a converged mesh at 60 Hz / 300 m, improving to 0.106
    when sized at the band top.

    One count per MEDIUM, not one scalar. AT sizes each medium from its own
    thickness and speed, and the deck writer broadcasts a scalar to every
    sediment layer — so the water column's count landed on a 10 m layer and
    over-resolved it by the thickness ratio until the march failed outright.
    """

    @staticmethod
    def _half_space():
        from uacpy.core import BoundaryProperties, Environment
        return Environment(bathymetry=100.0, ssp=1500.0,
                           bottom=BoundaryProperties(acoustic_type='rigid'))

    @staticmethod
    def _layered():
        from uacpy.core import BoundaryProperties, Environment
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        return Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                      density=1.5, attenuation=0.2)],
                halfspace=BoundaryProperties(acoustic_type='half-space',
                                             sound_speed=1800.0, density=1.8,
                                             attenuation=0.3)))

    def test_the_count_scales_with_the_band_top(self):
        n_mesh = SPARC(verbose=False).n_mesh
        low = resolve_n_mesh(self._half_space(), 40.0, n_mesh=n_mesh)
        high = resolve_n_mesh(self._half_space(), 120.0, n_mesh=n_mesh)
        assert high[0] > low[0]

    def test_a_thin_layer_gets_its_own_count_not_the_water_columns(self):
        # The regression this guards: broadcasting the water column's count to
        # a 10 m sediment layer over-resolves it by the thickness ratio.
        counts = resolve_n_mesh(self._layered(), 120.0,
                                n_mesh=SPARC(verbose=False).n_mesh)
        assert len(counts) == 2
        assert counts[1] < counts[0]

    @pytest.mark.parametrize('pinned', [333, 0])
    def test_a_pinned_count_is_passed_through(self, pinned):
        """0 included: AT's own automatic mesh at the deck frequency
        (ReadEnvironmentMod.f90:101-106), which a caller may ask for."""
        n_mesh = SPARC(n_mesh=pinned, verbose=False).n_mesh
        assert resolve_n_mesh(self._layered(), 120.0,
                              n_mesh=n_mesh) == pinned

    def test_the_default_is_the_derived_count(self):
        assert SPARC(verbose=False).n_mesh is None
        assert isinstance(resolve_n_mesh(self._layered(), 120.0,
                                         n_mesh=None), list)

    def test_without_a_positive_band_top_the_deck_asks_for_ats_mesh(self):
        assert resolve_n_mesh(self._layered(), 0.0, n_mesh=None) == 0

    def test_the_automatic_count_is_the_toolbox_count(self):
        """100 m at 2000 m/s and 150 Hz is 149.99999999999997 ``deltaz``
        as ``misc/ReadEnvironmentMod.f90:103-104`` divides it, so 149 points;
        ``20 * thickness * f / c`` is exactly 150."""
        from uacpy.io.oalib_writer import at_mesh_count
        env = Environment(bathymetry=100.0, ssp=2000.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        assert at_mesh_count(100.0, 2000.0, 150.0) == 149
        assert resolve_n_mesh(env, 150.0, n_mesh=None) == [149]

    def test_a_pinned_zero_leaves_the_storage_check_to_the_binary(self):
        """sparc.f90:205-208 sizes AT's automatic mesh and stops on its own
        storage; uacpy sends the 0."""
        assert checked_n_mesh(self._layered(), 120.0,
                              pinned_n_mesh=0) == (0, 0)

    @pytest.mark.parametrize('bad', [2.5, -1])
    def test_a_count_that_is_not_a_whole_number_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match='SPARC: n_mesh'):
            SPARC(n_mesh=bad, verbose=False)

    @staticmethod
    def _over_a_layer():
        """100 m of water over 50 m of 1700 m/s sediment on a rigid floor:
        at the 30 Hz deck frequency AT's floor is 20 points in the water,
        8 in the layer (ReadEnvironmentMod.f90:101-112)."""
        from uacpy.core import BoundaryProperties, Environment
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        return Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=50.0, sound_speed=1700.0,
                                      density=2.0, attenuation=0.2)],
                halfspace=BoundaryProperties(acoustic_type='rigid')))

    def test_a_count_per_medium_is_recorded_as_given(self):
        """One count per medium, water first, as Kraken, Scooter and Bounce
        take it; the deck writes each on its medium line."""
        settings = SPARC(n_mesh=[300, 120], verbose=False).run_settings(
            self._over_a_layer(), *_point())
        assert settings.engine.n_mesh == (300, 120)
        assert resolve_n_mesh(self._over_a_layer(), 60.0,
                              n_mesh=(300, 120)) == [300, 120]

    def test_a_list_of_the_wrong_length_is_refused(self):
        with pytest.raises(ConfigurationError, match='2 media'):
            SPARC(n_mesh=[300], verbose=False).run_settings(
                self._over_a_layer(), *_point())

    def test_a_medium_under_ats_floor_is_refused_in_its_name(self):
        with pytest.raises(ConfigurationError, match='medium 2 7 points'):
            SPARC(n_mesh=[300, 7], verbose=False).run_settings(
                self._over_a_layer(), *_point())
        assert SPARC(n_mesh=[300, 8], verbose=False).run_settings(
            self._over_a_layer(), *_point()).engine.n_mesh == (300, 8)

    @pytest.mark.parametrize('bad', [[300, 2.5], [300, -1]])
    def test_a_count_per_medium_that_is_not_a_whole_number_is_refused(
            self, bad):
        with pytest.raises(ConfigurationError,
                           match=r'SPARC: n_mesh \(each count\)'):
            SPARC(n_mesh=bad, verbose=False)


class TestSourceTimeSeriesFromFile:
    """A ``pulse_type`` opening with ``'F'`` (or ``'B'``, played backwards)
    makes ``sparc.exe`` read its source series from ``STSFIL`` in the work
    directory (``tslib/sourceMod.f90:44-46, 97``). ``SPARC.run`` stages
    that file from ``source_waveform`` / ``sample_rate`` in the layout
    ``ReadSTS`` reads (``:99-107``: a quoted title, ``Nsd SD(1:Nsd)``, then
    ``t s(1:Nsd)`` rows), zero-padded to a power of two when the pulse is
    band-passed (``tslib/bandpassc.f90:24-25`` stops on any other length),
    and refuses a series the binary cannot use."""

    @staticmethod
    def _env():
        return Environment(
            name='sts', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='rigid'))

    @staticmethod
    def _pulse(fs=1000.0, duration=0.2, f0=30.0):
        t = np.arange(0.0, duration, 1.0 / fs)
        return np.exp(-((t - duration / 2) / (duration / 6)) ** 2) * \
            np.sin(2 * np.pi * f0 * t)

    def test_stsfil_carries_the_documented_layout(self, tmp_path):
        path = tmp_path / 'STSFIL'
        waveform = np.array([0.0, 0.5, -0.25])
        # 180 Hz: the 4 padded rows then span the 1/45 s the 15-60 Hz
        # band-pass needs (the resolution guard has its own tests below).
        assert source_series_rows('FN+B', waveform, 1) == (3, 4)
        write_sparc_source_time_series(
            path, Source(depths=50.0, frequencies=30.0), waveform,
            180.0, 4)
        lines = path.read_text().splitlines()
        assert lines[0] == "'uacpy source time series'"
        assert lines[1] == '1 50.000000'
        rows = [line.split() for line in lines[2:]]
        # 3 samples, padded to 4 (a power of two) for the band-pass.
        assert len(rows) == 4
        times = np.array([float(r[0]) for r in rows])
        values = np.array([float(r[1]) for r in rows])
        assert np.allclose(times, np.arange(4) / 180.0)
        assert np.allclose(values, [0.0, 0.5, -0.25, 0.0])
        assert all(len(r) == 2 for r in rows)

    def test_the_deck_names_the_file_letter_and_the_series_is_unpadded_without_the_filter(
            self, tmp_path):
        model = SPARC(pulse_type='BN+N', freq_min=15.0, freq_max=60.0,
                      verbose=False)
        waveform = np.array([0.0, 1.0, 0.0])
        settings = _write_deck(
            model, tmp_path / 'deck.env', self._env(),
            Source(depths=50.0, frequencies=30.0),
            Receiver(depths=[50.0], ranges=[500.0]),
            source_waveform=waveform, sample_rate=1000.0)
        assert "'BN+N'" in (tmp_path / 'deck.env').read_text()
        stsfil = tmp_path / 'deck_work' / 'STSFIL'
        assert (settings.engine.sts_samples, settings.engine.sts_rows) == (3, 3)
        assert len(stsfil.read_text().splitlines()) == 2 + 3

    @pytest.mark.requires_binary
    def test_a_short_gaussian_pulse_marches_to_a_finite_nonzero_trace(
            self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = SPARC(pulse_type='FN+B', verbose=False,
                           work_dir=tmp_path, cleanup=False).run(
                self._env(), Source(depths=50.0, frequencies=30.0),
                Receiver(depths=[50.0], ranges=[500.0]),
                run_mode=RunMode.TIME_SERIES,
                source_waveform=self._pulse(), sample_rate=1000.0)
        assert (tmp_path / 'STSFIL').exists()
        data = np.asarray(result.data, dtype=float)
        assert data.shape[:2] == (1, 1)
        assert np.isfinite(data).all()
        assert np.abs(data).max() > 0.0

    def test_requesting_f_without_a_waveform_names_source_waveform(self):
        with pytest.raises(ConfigurationError,
                           match=r"source_waveform") as ei:
            SPARC(pulse_type='FN+B', verbose=False).run(
                self._env(), Source(depths=50.0, frequencies=30.0),
                Receiver(depths=[50.0], ranges=[500.0]))
        assert 'sourceMod.f90' in str(ei.value)

    def test_a_waveform_without_a_sample_rate_is_refused_too(self):
        with pytest.raises(ConfigurationError, match=r"sample_rate"):
            SPARC(pulse_type='FN+B', verbose=False).run(
                self._env(), Source(depths=50.0, frequencies=30.0),
                Receiver(depths=[50.0], ranges=[500.0]),
                source_waveform=self._pulse())

    def test_a_waveform_beside_a_pinned_canned_pulse_is_refused(self):
        with pytest.raises(ConfigurationError,
                           match='pins a canned pulse') as exc:
            SPARC(pulse_type='PN+B', verbose=False).run_settings(
                self._env(), Source(depths=50.0, frequencies=30.0),
                Receiver(depths=[50.0], ranges=[500.0]),
                source_waveform=self._pulse(), sample_rate=1000.0)
        assert "SPARC(pulse_type='PN+B')" in str(exc.value)
        assert 'run(source_waveform=)' in str(exc.value)

    def test_a_canned_pulse_warns_that_a_lone_sample_rate_is_ignored(
            self, monkeypatch):
        model = SPARC(pulse_type='PN+B', verbose=False)

        def no_work_dir():
            raise RuntimeError('stop before the work directory')
        monkeypatch.setattr(model, '_setup_file_manager', no_work_dir)
        with pytest.warns(UserWarning, match=r"ignoring sample_rate="):
            with pytest.raises(RuntimeError,
                               match='stop before the work directory'):
                model.run(self._env(), Source(depths=50.0, frequencies=30.0),
                          Receiver(depths=[50.0], ranges=[500.0]),
                          sample_rate=1000.0)

    def test_fewer_than_two_samples_is_refused(self):
        with pytest.raises(ConfigurationError, match=r"TF\(2\) - TF\(1\)"):
            SPARC(pulse_type='FN+B', verbose=False)._require_source_time_series(
                np.array([1.0]), 1000.0)

    def test_two_samples_pass_the_length_guard(self):
        assert SPARC(pulse_type='FN+B',
                     verbose=False)._require_source_time_series(
            np.array([1.0, 0.0]), 1000.0) is None

    def test_a_padded_series_shorter_than_the_band_resolution_is_noticed(
            self):
        # Band 15-60 Hz needs 1/45 s; 4 samples at 1 kHz span 4 ms.
        notice = short_series_notice(
            'FN+B', np.array([0.0, 1.0, 0.0]), 1000.0, 15.0, 60.0)
        assert notice.category is NumericsWarning
        assert 'bandpassc.f90:14-16' in notice.message
        assert 'np.pad(source_waveform, (0, 20))' in notice.message
        assert source_series_rows(
            'FN+B', np.array([0.0, 1.0, 0.0]), 1) == (3, 4)

    def test_a_padded_series_exactly_at_the_band_resolution_is_silent(self):
        # 32 samples at 32*45 Hz span exactly 1/45 s.
        assert short_series_notice(
            'FN+B', np.zeros(32), 32.0 * 45.0, 15.0, 60.0) is None

    def test_an_unfiltered_series_is_silent_at_any_length(self):
        assert short_series_notice(
            'FN+N', np.array([0.0, 1.0, 0.0]), 1000.0, 15.0, 60.0) is None

    @pytest.mark.requires_binary
    def test_a_short_series_runs_with_its_notice(self, tmp_path):
        model = SPARC(pulse_type='FN+B', freq_min=15.0, freq_max=60.0,
                      verbose=False, work_dir=tmp_path)
        with recorded_warnings() as caught:
            result = model.run(
                self._env(), Source(depths=50.0, frequencies=30.0),
                Receiver(depths=[50.0], ranges=[500.0]),
                run_mode=RunMode.TIME_SERIES,
                source_waveform=np.array([0.0, 1.0, 0.0]),
                sample_rate=1000.0)
        assert [w for w in caught if 'bandpassc.f90:14-16'
                in str(w.message)]
        assert np.isfinite(np.asarray(result.data)).any()

    def test_a_series_over_the_binarys_point_cap_is_refused(
            self, tmp_path, monkeypatch):
        # sourceMod.f90:7 caps rows x source depths at 1e7; the cap is
        # lowered so the boundary is reachable without allocating it.
        monkeypatch.setattr(sparc_pulse, '_MAX_STS_POINTS', 8)
        with pytest.raises(ConfigurationError,
                           match=r"sourceMod\.f90:7,105-120") as ei:
            source_series_rows('FN+N', np.zeros(9), 1)
        assert 'at most 8 samples' in str(ei.value)

    def test_a_series_exactly_at_the_point_cap_is_written(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(sparc_pulse, '_MAX_STS_POINTS', 8)
        assert source_series_rows('FN+N', np.zeros(8), 1) == (8, 8)
        write_sparc_source_time_series(
            tmp_path / 'STSFIL', Source(depths=50.0, frequencies=30.0),
            np.zeros(8), 1000.0, 8)
        assert len((tmp_path / 'STSFIL').read_text().splitlines()) == 2 + 8

    def test_a_series_with_maxnt_rows_is_refused(self, tmp_path,
                                                 monkeypatch):
        # sourceMod.f90:105-120 reads DO it = 1, MaxNt and exits normally only
        # on end-of-file, so a file of exactly MaxNt rows is the fatal; the
        # bound is lowered so the boundary is reachable without allocating it.
        monkeypatch.setattr(sparc_pulse, '_MAX_STS_ROWS', 8)
        with pytest.raises(ConfigurationError, match='at most 7 samples'):
            source_series_rows('FN+N', np.zeros(8), 1)

    def test_a_series_one_row_under_maxnt_is_written(self, tmp_path,
                                                     monkeypatch):
        monkeypatch.setattr(sparc_pulse, '_MAX_STS_ROWS', 8)
        assert source_series_rows('FN+N', np.zeros(7), 1) == (7, 7)

    def test_the_unfiltered_letter_writes_the_series_unpadded(self):
        assert source_series_rows(
            'FN+N', np.array([0.0, 1.0, 0.0]), 1) == (3, 3)



class TestSparcMarchesTheWaveformItIsHanded:
    """The waveform and record length a
    TIME_SERIES run is handed mean on SPARC what they mean on every other
    engine. An unpinned pulse_type marches the waveform (STSFIL, 'FN+B') and
    output_duration is the record end."""

    def test_a_waveform_selects_the_sts_route(self):
        """The settings carry 'FN+B' and the requested record length; the
        model's own knobs are left as they were."""
        model = SPARC(verbose=False)
        settings = model.run_settings(
            _rigid_env(), Source(depths=10.0, frequencies=200.0),
            Receiver(depths=[20.0], ranges=[500.0]), RunMode.TIME_SERIES,
            source_waveform=np.hanning(64), sample_rate=8000.0,
            output_duration=0.8)
        assert settings.engine.pulse_type == 'FN+B'
        assert settings.engine.time_max == 0.8
        assert settings.engine.time_max_origin == 'run(output_duration=…)'
        assert model.pulse_type is None
        assert not hasattr(model, 'time_max')

    @pytest.mark.requires_binary
    def test_each_source_depth_marches_its_waveform_in_its_own_subdirectory(
            self, tmp_path):
        """A two-depth waveform run in a pinned ``work_dir`` gives each depth
        its own ``source_depth_<z>m`` scratch directory, so each depth's
        ``rts_file`` (one entry per depth in the field's metadata) is the
        file its own launch wrote."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            stack = SPARC(verbose=False, work_dir=tmp_path,
                          cleanup=False).run(
                _rigid_env(), Source(depths=[30.0, 60.0], frequencies=100.0),
                Receiver(depths=[50.0], ranges=[300.0]),
                source_waveform=np.hanning(40) * np.sin(
                    2 * np.pi * 100.0 * np.arange(40) / 400.0),
                sample_rate=400.0, output_duration=0.1)
        paths = stack.metadata['rts_file']
        assert 'source_depth_30m' in paths[0], paths
        assert 'source_depth_60m' in paths[1], paths
        for depth in ('30', '60'):
            assert (tmp_path / f'source_depth_{depth}m' / 'STSFIL').exists()

    def test_a_pinned_pulse_is_kept(self):
        assert SPARC(pulse_type='PN+B', verbose=False).pulse_type == 'PN+B'


class TestSparcMeshFitsItsStaticStorage:
    """``Scooter/sparc.f90:31,204-207``: every medium's ``N + 1`` points share
    ``MaxN = 17000``; past that the binary stops with 'Insufficient storage
    for mesh' (measured: 500 m of water at 2 kHz, automatic mesh 26666)."""

    def test_a_pinned_mesh_filling_maxn_exactly_passes(self):
        env = _rigid_env()
        assert checked_n_mesh(
            env, 100.0,
            pinned_n_mesh=SPARC(n_mesh=16999, verbose=False).n_mesh) == (16999,)

    def test_one_point_more_is_refused(self):
        with pytest.raises(ConfigurationError, match='MaxN'):
            checked_n_mesh(
                _rigid_env(), 100.0,
                pinned_n_mesh=SPARC(n_mesh=17000, verbose=False).n_mesh)

    def test_the_automatic_mesh_is_refused_before_the_binary_runs(
            self, tmp_path, monkeypatch):
        model = SPARC(verbose=False)

        def _no_launch(*args, **kwargs):
            raise AssertionError("a binary was launched past the guard")

        monkeypatch.setattr(model, '_run_subprocess', _no_launch)
        with pytest.raises(ConfigurationError, match='freq_max'):
            model.run(_rigid_env(depth=500.0),
                      Source(depths=250.0, frequencies=2000.0),
                      Receiver(depths=np.array([250.0]),
                               ranges=np.array([1000.0])),
                      run_mode=RunMode.TIME_SERIES)


class TestTheThreeEntryPointsRefuseAlike:
    """``validate_inputs``, ``run_settings`` and ``run`` run the same checking
    stages (the carriers in stage 2, the deck's settings in stage 3), so each
    of these calls is refused by all three with one exception and message,
    and ``run`` launches nothing."""

    @staticmethod
    def _half_space():
        return make_pekeris(name='hs')

    # label: (model kwargs, run kwargs, env, receiver depths, the refusal)
    _CASES = {
        'a half-space seabed': (dict(), dict(), 'half_space', None,
                                (ConfigurationError, 'half-space')),
        'an STSFIL pulse without a waveform':
            (dict(pulse_type='FN+B'), dict(), 'rigid', None,
             (ConfigurationError, 'sourceMod.f90:44-46')),
        'a looped axis over max_launches':
            (dict(max_launches=2), dict(), 'rigid', [20.0, 50.0, 80.0],
             (UnsupportedFeatureError, 'max_launches=2')),
        'n_time_samples below two': (dict(n_time_samples=1), dict(), 'rigid', None,
                              (ConfigurationError, 'n_time_samples=1')),
        'a mesh over MaxN': (dict(n_mesh=17000), dict(), 'rigid', None,
                             (ConfigurationError, 'MaxN')),
    }

    @pytest.mark.parametrize('label', sorted(_CASES))
    def test_the_refusal_is_the_same_from_every_entry_point(
            self, label, monkeypatch):
        model_kw, call_kw, env_kind, depths, refusal = self._CASES[label]
        env = self._half_space() if env_kind == 'half_space' else _rigid_env()
        source = Source(depths=50.0, frequencies=30.0)
        receiver = Receiver(depths=depths or [50.0], ranges=[1000.0])
        model = SPARC(verbose=False, **model_kw)

        def _no_launch(*a, **k):
            raise AssertionError('a binary was launched for a refused call')
        monkeypatch.setattr(model, '_run_subprocess', _no_launch)
        outcomes = []
        for entry in ('validate_inputs', 'run_settings', 'run'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with pytest.raises(refusal[0],
                                   match=re.escape(refusal[1])) as exc:
                    getattr(model, entry)(env, source, receiver, **call_kw)
            outcomes.append((type(exc.value), str(exc.value)))
        assert len(set(outcomes)) == 1, outcomes
        assert outcomes[0][0] is refusal[0], outcomes[0]
        assert refusal[1] in outcomes[0][1], outcomes[0]


class TestTheDeckIsWrittenFromTheResolvedSettings:
    """What ``run_settings`` shows is what the binary marched: the result
    carries those settings, and ``sparc.exe``'s own echo in the ``.prt``
    (``sparc.f90:108,118``) reads back the band and the wavenumber count
    they record."""

    @pytest.mark.requires_binary
    def test_the_binarys_echo_matches_the_settings(self, tmp_path):
        import re
        env = _rigid_env()
        source, receiver = _point(r=500.0)
        model = SPARC(verbose=False, work_dir=tmp_path, cleanup=False)
        want = model.run_settings(env, source, receiver)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = model.run(env, source, receiver)
        assert result.run_settings == want
        prt = next(tmp_path.rglob('model.prt')).read_text()
        assert int(re.search(r'Nk =\s+(\d+)', prt).group(1)) == want.engine.n_wavenumbers
        band = re.search(r'fMin, fMax =\s+(\S+)\s+(\S+)', prt)
        assert float(band.group(1)) == pytest.approx(want.engine.freq_min,
                                                     rel=1e-6)
        assert float(band.group(2)) == pytest.approx(want.engine.freq_max,
                                                     rel=1e-6)
        deck = next(tmp_path.rglob('model.env')).read_text().splitlines()
        assert deck[deck.index(f"'{want.engine.pulse_type}'") + 1] == (
            f'{want.engine.freq_min:.6f} {want.engine.freq_max:.6f}')
        assert f'0.0 {want.engine.time_max:.6f} /' in deck

    def test_the_settings_round_trip_and_pickle(self):
        import pickle
        from uacpy.core.run_settings import RunSettings
        from uacpy.models.sparc import SparcSettings
        settings = SPARC(verbose=False).run_settings(
            _rigid_env(), *_point())
        assert isinstance(settings.engine, SparcSettings)
        assert isinstance(settings.engine.n_mesh, tuple)
        assert RunSettings.from_dict(settings.to_dict()) == settings
        assert pickle.loads(pickle.dumps(settings)) == settings
        pinned = SPARC(n_mesh=300, verbose=False).run_settings(
            _rigid_env(), *_point())
        assert pinned.engine.n_mesh == (300,)       # one medium, the pinned count
        assert RunSettings.from_dict(pinned.to_dict()) == pinned

    @pytest.mark.parametrize('interp_ssp, carried', [
        (None, 'linear'), ('spline', 'spline')])
    def test_the_record_holds_the_ssp_scheme_the_deck_carries(
            self, interp_ssp, carried):
        engine = SPARC(verbose=False, interp_ssp=interp_ssp).run_settings(
            _rigid_env(), *_point()).engine
        assert engine.interp_ssp == carried
        assert engine.knobs['interp_ssp'] == interp_ssp


def test_an_elastic_preset_layer_is_collapsed_naming_the_fluid_routes():
    """SPARC's march reads cp alone, so a preset layer's shear (every preset
    carries it) is collapsed to fluid with one notice, which names
    env.without_shear() and from_preset(name, elastic=False)."""
    env = Environment(bathymetry=100.0, ssp=1500.0, bottom=SeabedColumn(
        layers=[SedimentLayer.from_preset('sand', thickness=20.0)],
        halfspace=BoundaryProperties(acoustic_type='rigid')))
    with recorded_warnings() as caught:
        SPARC(verbose=False).run_settings(env, *_point(r=500.0))
    collapsed = [str(w.message) for w in caught
                 if 'does not support elastic media' in str(w.message)]
    assert len(collapsed) == 1, collapsed
    assert 'env.without_shear()' in collapsed[0]
    assert 'from_preset(name, elastic=False)' in collapsed[0]


class TestSparcSaysItsMarchIsLossless:
    """``sparc.f90:221`` keeps the real part of each complex sound speed
    only, so the march ignores water absorption and seabed attenuation
    (measured: 0.000 dB of water loss where Scooter applies 0.9-3.4 dB, and
    a 0 or 5 dB/wavelength sediment giving the same trace energy). SPARC
    does not claim the capability, the base's lossless-water advice stays
    silent, and a run that sets any attenuation is told it is ignored."""

    NOTICE = 'the time march is lossless'

    @staticmethod
    def _env(absorption=None, layer_attenuation=None):
        from uacpy.core.boundary import SedimentLayer
        from uacpy.core.bottom import Bottom, SeabedColumn
        if layer_attenuation is None:
            bottom = BoundaryProperties(acoustic_type='rigid')
        else:
            bottom = Bottom(columns=[SeabedColumn(
                layers=[SedimentLayer(thickness=20.0, sound_speed=1600.0,
                                      density=1.8,
                                      attenuation=layer_attenuation)],
                halfspace=BoundaryProperties(acoustic_type='rigid'))])
        return Environment(name='s', bathymetry=100.0, ssp=1500.0,
                           bottom=bottom, absorption=absorption)

    def _messages(self, env):
        with recorded_warnings() as caught:
            settings = SPARC(verbose=False).run_settings(
                env, Source(depths=50.0, frequencies=50.0),
                Receiver(depths=np.array([30.0]),
                         ranges=np.array([1000.0])))
        return [str(w.message) for w in caught], settings

    def test_no_attenuation_anywhere_gives_no_notice(self):
        messages, settings = self._messages(self._env(layer_attenuation=0.0))
        assert not [m for m in messages if self.NOTICE in m]
        assert not [m for m in (x.message for x in settings.engine.notices) if self.NOTICE in m]
        # Nor the lossless-water advice to pass Thorp(): it would change
        # nothing here.
        assert not [m for m in messages if 'absorption=Thorp()' in m]

    @pytest.mark.parametrize('kind', ['absorption', 'layer'])
    def test_one_non_zero_attenuation_gives_the_notice(self, kind):
        from uacpy.core.absorption import Thorp
        env = (self._env(absorption=Thorp(), layer_attenuation=0.0)
               if kind == 'absorption'
               else self._env(layer_attenuation=0.5))
        messages, settings = self._messages(env)
        assert [m for m in messages if self.NOTICE in m], messages
        assert [m for m in (x.message for x in settings.engine.notices) if self.NOTICE in m]
        assert any('Scooter' in m for m in (x.message for x in settings.engine.notices))

    def test_the_capability_is_not_claimed(self):
        assert SPARC.spec.traits.consumes_volume_absorption is False
        assert SPARC(verbose=False).supports_feature(
            'volume_attenuation') is False



class TestRtsToPressureDividesByThePulseTheRunMarched:
    """The canned pulse is shaped by the run's deck frequency F; projecting
    the record at another frequency must divide by THAT pulse's spectrum,
    which ``pulse_frequency=`` names (the .rts does not record F)."""

    @staticmethod
    def _record(pulse_frequency, fs=1000.0, nt=1024):
        from uacpy.acoustic_signal.generate import sparc_pulse as canned
        from uacpy.io import RtsFile
        t = np.arange(nt) / fs
        freqs = np.fft.rfftfreq(nt, 1.0 / fs)

        def channel(f):
            return sum(a * np.exp(-2j * np.pi * f * tau)
                       for a, tau in ((1.0, 0.0), (0.6, 0.021),
                                      (0.35, 0.060)))
        s_t, _ = canned(t, pulse_frequency, 'P')
        p = np.fft.irfft(np.fft.rfft(s_t) * channel(freqs), n=nt)
        return RtsFile(title='', positions=np.array([1e3]), times=t,
                       pressure=p[:, None]), channel

    def test_a_projection_off_the_pulse_frequency_recovers_the_channel(self):
        from uacpy.models.sparc import rts_to_pressure
        rts, channel = self._record(50.0)
        got, _ = rts_to_pressure(rts, 40.0, pulse_type='P',
                                 pulse_frequency=50.0)
        ratio = np.asarray(got).ravel()[0] / channel(40.0)
        assert abs(20 * np.log10(abs(ratio))) < 1e-6
        assert abs(np.degrees(np.angle(ratio))) < 1e-6
        # Without it the pulse is rebuilt at 40 Hz: another spectrum.
        unnamed, _ = rts_to_pressure(rts, 40.0, pulse_type='P')
        assert abs(np.asarray(unnamed).ravel()[0] / channel(40.0) - 1) > 0.01

    def test_the_deconvolution_solves_for_no_tone_image(self):
        """The deconvolution divides two transients' spectra (the
        convolution theorem): no steady tone, so no negative-frequency image
        to solve for — near 0 Hz too it is the plain ratio of the two
        rectangular DTFTs, where the steady-tone fit would not be."""
        from uacpy.acoustic_signal.generate import sparc_pulse
        from uacpy.models.sparc import rts_to_pressure
        rts, _ = self._record(50.0)
        t = np.asarray(rts.times, dtype=float)
        s_t, _ = sparc_pulse(t, 50.0, 'P')
        kernel = np.exp(-2j * np.pi * 0.05 * t)
        want = (kernel @ np.asarray(rts.pressure)) / (kernel @ s_t)
        with recorded_warnings() as rec:
            got, _ = rts_to_pressure(rts, 0.05, pulse_type='P',
                                     pulse_frequency=50.0)
        np.testing.assert_allclose(np.asarray(got).ravel(), want.ravel(),
                                   rtol=1e-10)
        assert not [w for w in rec if 'coincides with it' in str(w.message)]

    def test_a_non_positive_pulse_frequency_is_refused(self):
        from uacpy.models.sparc import rts_to_pressure
        rts, _ = self._record(50.0)
        with pytest.raises(ConfigurationError, match='pulse_frequency'):
            rts_to_pressure(rts, 40.0, pulse_type='P', pulse_frequency=0.0)


class TestRtsToPressureNamesTheRunsLevel:
    """``output_mode=`` divides an 'R' file by ``sqrt(pi)`` and
    ``source_density=`` multiplies by ``2 / source_density``, each only when set
    (the factors ``SPARC.run`` applies); a value no ``.rts`` can come from
    is refused."""

    @staticmethod
    def _record():
        from uacpy.io import RtsFile
        t = np.arange(512) / 1000.0
        p = np.sin(2 * np.pi * 50.0 * t) * np.exp(-((t - 0.2) / 0.05) ** 2)
        return RtsFile(title='', positions=np.array([1e3]), times=t,
                       pressure=p[:, None])

    @pytest.mark.parametrize('pulse_type', [None, 'P'])
    def test_each_argument_applies_its_own_factor(self, pulse_type):
        from uacpy.models.sparc import rts_to_pressure
        rts = self._record()
        kwargs = dict(pulse_type=pulse_type)

        def value(**more):
            return complex(np.ravel(
                rts_to_pressure(rts, 50.0, **kwargs, **more)[0])[0])

        raw = value()
        assert value(output_mode='D') == raw
        assert value(output_mode='R') == pytest.approx(raw / np.sqrt(np.pi),
                                                       rel=1e-14)
        assert value(source_density=1.027) == pytest.approx(raw * 2.0 / 1.027,
                                                        rel=1e-14)
        assert value(output_mode='R', source_density=1.027) == pytest.approx(
            raw * 2.0 / 1.027 / np.sqrt(np.pi), rel=1e-14)

    @pytest.mark.parametrize('kwargs, match', [
        (dict(output_mode='S'), r"output_mode='S' is not a mode that "
                                r"writes a \.rts"),
        (dict(output_mode='r'), r"output_mode='r' is not a mode"),
        (dict(source_density=0.0), r"source_density \(g/cm³\) must be positive"),
        (dict(source_density=1027.0), r"source_density=1027 reads as kg/m³"),
    ])
    def test_a_value_no_rts_comes_from_is_refused(self, kwargs, match):
        from uacpy.models.sparc import rts_to_pressure
        with pytest.raises(ConfigurationError, match=match):
            rts_to_pressure(self._record(), 50.0, **kwargs)

class TestTheSourceGeometriesFollowTheOutputMode:
    """Only the snapshot ('S') runs a Hankel transform, so only it honours a
    line source; the geometries are read off ``output_mode`` at the run, so
    a reassigned mode takes its own set (frozen at construction, 'S' -> 'R'
    ran a line source on a mode that cannot honour it, and 'R' -> 'S'
    refused one it can)."""

    @staticmethod
    def _call():
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        return (env, Source(depths=25.0, frequencies=50.0,
                            source_type='line'),
                Receiver(depths=np.array([30.0]), ranges=np.array([500.0])))

    @pytest.mark.parametrize('built, reassigned, takes_a_line', [
        ('S', 'R', False), ('R', 'S', True), ('S', 'S', True),
        ('D', 'D', False)])
    def test_the_mode_at_the_run_decides(self, built, reassigned,
                                         takes_a_line):
        model = SPARC(output_mode=built)
        model.output_mode = reassigned
        if takes_a_line:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model.validate_inputs(*self._call())
        else:
            with pytest.raises(UnsupportedFeatureError, match="'line'"):
                model.validate_inputs(*self._call())


class TestSparcRefusesAKnobNoMarchCanUse:
    """Each was accepted and failed later or silently: a Courant factor
    past 1 marched a field that was 100 % non-finite at exit 0, an rmax
    factor under 1 reached sparc.f90:152-155's stop, and the rest went to
    the deck as given."""

    @pytest.mark.parametrize('kw, match', [
        (dict(courant_factor=1.5), 'stability limit of 1'),
        (dict(courant_factor=0.0), 'courant_factor must be positive'),
        (dict(max_launches=0), 'max_launches must be an integer >= 1'),
        (dict(rmax_factor=0.5), 'inside the receiver ranges'),
        (dict(window_sound_speed=0.0), 'window_sound_speed'),
    ])
    def test_the_constructor_refuses_it(self, kw, match):
        with pytest.raises(ConfigurationError, match=match):
            SPARC(**kw)

    @pytest.mark.parametrize('kw', [
        dict(courant_factor=1.0), dict(rmax_factor=1.0),
        dict(max_launches=np.int64(3))])
    def test_the_values_at_the_bounds_are_taken(self, kw):
        SPARC(**kw)

    def test_a_fractional_time_sample_count_is_refused_not_truncated(self):
        # The grid's resolution reads it through int(), which marches 2.5
        # as 2.
        with pytest.raises(ConfigurationError) as excinfo:
            SPARC(n_time_samples=2.5)
        assert excinfo.value.code == 'knob.not_a_whole_count'
        assert excinfo.value.parameter == 'n_time_samples'


class TestTheTimeMarchSchemeIsTheCallers:
    """SPARC's ``ALPHA BETA V`` (``sparc.f90:161-168``) are the knobs
    ``consistent_mass`` / ``implicitness`` / ``convection_velocity``: unset
    they write the sample decks' ``0.0 0.0 0.0``, set they reach the binary
    as given, and a ``courant_factor`` past 1 is refused only under an
    implicitness below 0.25, from which the march is unconditionally stable
    (Jensen et al., Sect. 7.4.8)."""

    def test_unset_the_deck_carries_the_lumped_explicit_march(
            self, tmp_path):
        deck = tmp_path / 'model.env'
        with recorded_warnings():
            engine = _write_deck(SPARC(verbose=False), deck, _rigid_env(),
                                 *_point(r=500.0)).engine
        assert (engine.consistent_mass, engine.implicitness,
                engine.convection_velocity) == (0.0, 0.0, 0.0)
        assert deck.read_text().splitlines()[-1] == (
            '-0.100000 0.999000 0.0 0.0 0.0')

    @pytest.mark.requires_binary
    def test_a_set_scheme_reaches_the_binary_as_given(self, tmp_path):
        """The implicit march with a consistent mass and a step 1.5 × the
        explicit limit: the deck and the binary's own ``.prt`` echo
        (``sparc.f90:169-173``) carry the three values, and the march comes
        back finite."""
        import re
        model = SPARC(consistent_mass=1.0, implicitness=0.25,
                      convection_velocity=10.0, courant_factor=1.5,
                      verbose=False, work_dir=tmp_path, cleanup=False)
        with recorded_warnings():
            result = model.run(_rigid_env(), *_point(r=500.0))
        engine = result.run_settings.engine
        assert (engine.consistent_mass, engine.implicitness,
                engine.convection_velocity) == (1.0, 0.25, 10.0)
        deck = next(tmp_path.rglob('model.env')).read_text().splitlines()
        assert deck[-1] == '-0.100000 1.500000 1.0 0.25 10.0'
        prt = next(tmp_path.rglob('model.prt')).read_text()
        echo = dict(re.findall(r'^\s*(alpha|beta|V)\s+=\s+(\S+)', prt,
                               flags=re.M))
        assert {k: float(v) for k, v in echo.items()} == {
            'alpha': 1.0, 'beta': 0.25, 'V': 10.0}
        assert np.isfinite(np.asarray(result.data)).all()

    @pytest.mark.parametrize('implicitness', [0.25, 0.5])
    def test_a_step_past_the_explicit_limit_runs_under_the_implicit_march(
            self, implicitness):
        model = SPARC(courant_factor=1.5, implicitness=implicitness)
        assert model.courant_factor == 1.5

    @pytest.mark.parametrize('implicitness, shown', [
        (None, '0'), (0.0, '0'), (0.2499, '0.2499')])
    def test_a_step_past_the_explicit_limit_is_refused_naming_both(
            self, implicitness, shown):
        with pytest.raises(ConfigurationError,
                           match=(rf"courant_factor=1\.5 .* implicitness="
                                  rf"{re.escape(shown)} is below 0\.25")):
            SPARC(courant_factor=1.5, implicitness=implicitness)

    def test_a_reassigned_implicitness_is_checked_at_the_run(self):
        model = SPARC(courant_factor=1.5, implicitness=0.25, verbose=False)
        model.implicitness = None
        with pytest.raises(ConfigurationError, match='implicitness=0 is'):
            model.run_settings(_rigid_env(), *_point(r=500.0))

    @pytest.mark.parametrize('name', [
        'consistent_mass', 'implicitness', 'convection_velocity'])
    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_a_non_finite_scheme_parameter_is_refused(self, name, value):
        with pytest.raises(ConfigurationError,
                           match=f'{name} must be a finite number'):
            SPARC(**{name: value})


class TestSparcUnboundedCHighIsTheToolboxDecksValue:
    """Unpinned, SPARC's c_high is 1e7 m/s — k_min = 0 (JKPS ch. 4 App. 1),
    written as every toolbox SPARC deck writes it (tests/iso.env:9) — and a
    pinned one is written as given. A deck whose per-wavenumber band-pass
    index ``INT(k·c_high/2π / deltaf)`` (sparc.f90:398,
    tslib/bandpassc.f90:16) passes the INTEGER range is refused: the binary
    zeroes every weight there and the source falls silent at exit 0
    (measured: a 16 s series at c_high 1e9 came back 78 % rms off the 1e7
    trace, which a 1e8 run matched bit for bit)."""

    _FS = 2000.0
    _C_LOW = 1350.0
    _F_MAX = 800.0

    @classmethod
    def _call(cls, **knobs):
        from uacpy.core import BoundaryProperties, Environment
        env = Environment(bathymetry=20.0, ssp=1500.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        t = np.arange(int(16.0 * cls._FS)) / cls._FS
        wave = np.exp(-((t - 0.005) * 900.0) ** 2)
        return SPARC(verbose=False, c_low=cls._C_LOW, freq_min=0.0,
                     freq_max=cls._F_MAX,
                     **knobs).run_settings(
            env, Source(depths=10.0, frequencies=300.0),
            Receiver(depths=[10.0], ranges=[50.0]),
            run_mode=RunMode.TIME_SERIES, source_waveform=wave,
            sample_rate=cls._FS, output_duration=0.15)

    @classmethod
    def _limit(cls):
        """The c_high at which the top wavenumber's index reaches 2^31 − 1
        on the 32768-row (16.384 s) series STSFIL carries."""
        return (2 ** 31 - 1) * cls._C_LOW / (cls._F_MAX * 32768 / cls._FS)

    def test_unset_c_high_is_the_toolbox_decks_value(self):
        engine = self._call().engine
        assert engine.c_high == SPARC_C_HIGH_UNBOUNDED == 1.0e7
        assert engine.sts_rows == 32768

    def test_a_pinned_c_high_under_the_limit_is_written_as_given(self):
        c_high = 0.99 * self._limit()
        assert self._call(c_high=c_high).engine.c_high == c_high

    @pytest.mark.requires_binary
    def test_just_under_the_limit_the_binary_returns_the_default_trace(self):
        """Under the limit every band-pass index holds, so a c_high 22 x
        the default passes the same frequencies at every wavenumber and the
        trace is the default's."""
        from uacpy.core import BoundaryProperties, Environment
        env = Environment(bathymetry=20.0, ssp=1500.0, water_density=1.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        t = np.arange(int(16.0 * self._FS)) / self._FS
        a = (np.pi * 300.0 * (t - 0.005)) ** 2
        wave = (1.0 - 2.0 * a) * np.exp(-a)
        traces = []
        for knobs in ({}, dict(c_high=0.99 * self._limit())):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = SPARC(verbose=False, c_low=self._C_LOW, freq_min=0.0,
                               freq_max=self._F_MAX,
                               n_time_samples=1202, **knobs).run(
                    env, Source(depths=10.0, frequencies=300.0),
                    Receiver(depths=[10.0], ranges=[50.0]),
                    run_mode=RunMode.TIME_SERIES, source_waveform=wave,
                    sample_rate=self._FS, output_duration=0.15)
            traces.append(np.asarray(result.data, dtype=float)[0, 0])
        assert np.abs(traces[0]).max() > 0.0
        np.testing.assert_array_equal(traces[1], traces[0])

    def test_a_pinned_c_high_over_the_limit_is_refused(self):
        with pytest.raises(ConfigurationError,
                           match='cannot band-pass this pulse') as err:
            self._call(c_high=1.01 * self._limit())
        message = str(err.value)
        assert 'sparc.f90:398' in message
        assert 'tslib/bandpassc.f90:16' in message
        assert 'Lower c_high' in message

    def test_a_pulse_without_an_upper_band_pass_edge_is_not_checked(self):
        assert refuse_band_pass_overflow(
            'FN+L', freq_max=800.0, c_low=1350.0, c_high=1e12,
            deck_frequency=300.0, sts_rows=32768, sample_rate=2000.0) is None

    def test_a_canned_pulse_reads_its_own_series(self):
        """sourceMod.f90:53-55: a canned pulse is 1024 samples at
        0.2/omega, i.e. 1024·0.2/(2πF) s — 0.326 s at 100 Hz, so even 1e9
        stays far inside the range; the limit sits either side of the
        c_high that series puts at 2^31 − 1."""
        duration = 1024 * 0.2 / (2.0 * np.pi * 100.0)
        limit = (2 ** 31 - 1) * 1350.0 / (300.0 * duration)
        kw = dict(freq_max=300.0, c_low=1350.0, deck_frequency=100.0,
                  sts_rows=0, sample_rate=None)
        assert refuse_band_pass_overflow('PN+B', c_high=1e9, **kw) is None
        assert refuse_band_pass_overflow(
            'PN+B', c_high=0.99 * limit, **kw) is None
        with pytest.raises(ConfigurationError, match='band-pass'):
            refuse_band_pass_overflow('PN+B', c_high=1.01 * limit, **kw)


class TestSparcRefusesAnInvertedWindowBeforeTheDeck:
    """One pinned bound past the other's derived value is refused while the
    settings resolve, naming the pinned bound, as Scooter does
    (``models/_window.resolve_window``); the binary would otherwise stop at
    ReadEnvironmentMod.f90:135 after the deck was written. Over a rigid
    seabed of 1500 m/s water the derived c_low is 0.9 x 1500 = 1350 m/s."""

    @staticmethod
    def _settings(**kw):
        from uacpy.core import BoundaryProperties, Environment
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(acoustic_type='rigid'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return SPARC(verbose=False, **kw).run_settings(
                env, Source(depths=50.0, frequencies=50.0),
                Receiver(depths=[50.0], ranges=[2000.0]))

    def test_a_pinned_c_high_at_the_derived_c_low_is_refused(self):
        with pytest.raises(ConfigurationError,
                           match=r'pinned c_high=1350\.0 m/s is at or below'):
            self._settings(c_high=1350.0)

    def test_a_pinned_c_high_above_the_derived_c_low_resolves(self):
        engine = self._settings(c_high=1350.5).engine
        assert (engine.c_low, engine.c_high) == (1350.0, 1350.5)

    def test_the_record_states_where_each_bound_came_from(self):
        """The record carries the origin of each bound, as Scooter's does: a
        pinned bound names the constructor, a derived one the rule that
        derived it from this environment."""
        derived = self._settings().engine
        assert derived.c_low_origin == (
            '0.9 × 1500 m/s, the water — the slowest speed of every medium '
            '(scooter.f90:193-259)')
        assert derived.c_high_origin.startswith('unbounded (1e+07 m/s): k_min = 0')
        pinned = self._settings(c_low=1400.0, c_high=1600.0).engine
        assert (pinned.c_low_origin, pinned.c_high_origin) == (
            'SPARC(c_low=…)', 'SPARC(c_high=…)')

    @pytest.mark.parametrize('name', ['c_low_origin', 'c_high_origin'])
    def test_a_record_without_an_origin_does_not_load(self, name):
        """uacpy reads only records the current version writes, which always
        state both origins: one without is refused, not loaded with a
        ``None`` in its place."""
        from uacpy.models.sparc import SparcSettings
        record = self._settings().engine.to_dict()
        del record[name]
        with pytest.raises(TypeError, match=name):
            SparcSettings.from_dict(record)


# ── SPARC refuses a wavenumber loop that would march nothing ──────────────────

@pytest.mark.requires_binary  # constructs SPARC (resolves its binary)
def test_sparc_refuses_empty_wavenumber_loop():
    """A near-CW band at tank-scale range gives sparc.f90:116 Nk <= 0: the
    march loop runs empty and every output would come back all-zero at
    exit 0 — the wrapper must refuse the deck instead."""
    from uacpy.models.sparc import SPARC
    env = uacpy.Environment(
        bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
    src = uacpy.Source(depths=25.0, frequencies=50.0)
    rcv = uacpy.Receiver(depths=[50.0], ranges=[2.0, 4.0])
    model = SPARC(freq_min=49.0, freq_max=50.0, c_low=1400.0, c_high=1600.0,
                  rmax_factor=1.0)
    with pytest.raises(ConfigurationError, match="wavenumber"):
        model.run(env, src, rcv)


@pytest.mark.requires_binary  # constructs SPARC (resolves its binary)
def test_sparc_refuses_inverted_pulse_band():
    """freq_min >= freq_max makes Nk negative through the sparc.f90:116 formula
    ``Nk = INT(1000·RMax·(kMax − kMin)/2π)``; the constructor names the cause
    instead. A negative freq_min is refused for the same reason.

    ``freq_min = 0`` is *not* refused: ``sparc.f90:114`` clamps the resulting
    ``kMin`` to 1e-20 ("avoid a zero that would produce a divide check when
    the phase speed is written"), so the binary runs that deck.
    """
    from uacpy.models.sparc import SPARC
    with pytest.raises(ConfigurationError) as excinfo:
        SPARC(freq_min=200.0, freq_max=50.0)
    assert excinfo.value.code == 'freq_min.not_below_freq_max'
    with pytest.raises(ConfigurationError) as excinfo:
        SPARC(freq_min=-1.0)
    assert excinfo.value.code == 'knob.negative'
    assert SPARC(freq_min=0.0).freq_min == 0.0


def test_the_deck_frequency_is_the_carrier_frequency_when_set(tmp_path):
    """The deck carries the centre of a Source band by default, and
    ``carrier_frequency`` when set, in the settings and on the deck's
    frequency line; a value that is not positive is refused as a knob."""
    env = Environment(bathymetry=100.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    source = Source(depths=50.0, frequencies=np.array([30.0, 300.0]))
    receiver = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
    default = _write_deck(SPARC(verbose=False), tmp_path / 'centre.env',
                          env, source, receiver)
    assert default.engine.deck_frequency == pytest.approx(165.0)
    assert float((tmp_path / 'centre.env').read_text().splitlines()[1]) \
        == pytest.approx(165.0)
    pinned = _write_deck(SPARC(verbose=False, carrier_frequency=60.0),
                         tmp_path / 'pinned.env', env, source, receiver)
    assert pinned.engine.deck_frequency == 60.0
    assert (pinned.engine.deck_frequency_origin
            == 'SPARC(carrier_frequency=…)')
    assert float((tmp_path / 'pinned.env').read_text().splitlines()[1]) \
        == pytest.approx(60.0)
    with pytest.raises(ConfigurationError) as excinfo:
        SPARC(carrier_frequency=-1.0)
    assert excinfo.value.code == 'knob.not_positive'
    assert excinfo.value.parameter == 'carrier_frequency'


def test_a_band_run_replays_from_its_record():
    """The pulse band edges a Source band sets are derived again when the
    record is replayed, not pinned beside that Source, which is refused."""
    from uacpy.models.base import PropagationModel
    env = Environment(bathymetry=100.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='rigid'))
    source = Source(depths=50.0, frequencies=np.array([80.0, 100.0, 120.0]))
    receiver = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
    record = SPARC(verbose=False).run_settings(
        env, source, receiver, RunMode.TIME_SERIES)
    replayed = PropagationModel.from_run_settings(record).run_settings(
        env, source, receiver, RunMode.TIME_SERIES)
    edges = ('freq_min', 'freq_max', 'freq_min_origin', 'freq_max_origin',
             'deck_frequency')
    assert ({f: getattr(replayed.engine, f) for f in edges}
            == {f: getattr(record.engine, f) for f in edges})


def test_a_carrier_frequency_that_is_not_a_number_is_refused_as_a_knob():
    with pytest.raises(ConfigurationError) as excinfo:
        SPARC(carrier_frequency='100 Hz')
    assert excinfo.value.code == 'value.not_a_number'
