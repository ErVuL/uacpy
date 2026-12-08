"""The OASES decks and files (``uacpy.io.oases_writer``,
``uacpy.io.oases_reader``): the layer and roughness records, the OASN and
OASR blocks, and the frequency axes the readers build.
"""

import io
import numpy as np
import pytest
import re
import uacpy
from pathlib import Path
from uacpy.core import BoundaryProperties
from uacpy.core import Environment
from uacpy.core.bottom import SeabedColumn
from uacpy.core.boundary import SedimentLayer
from uacpy.core.exceptions import ConfigurationError
from uacpy.io.oases_writer import OasnNoise, OasnReplicaGrid


class TestOASRFrequencyOverride:
    """An explicit ``frequencies=`` override (passed by OASR.run as
    freq_min/freq_max/n_frequencies) must win over a multi-element
    ``source.frequencies`` — honouring it only for single-frequency sources
    would silently drop it for every sweep."""

    def _freq_line(self, path):
        # The OASR deck writes "<freq_min> <freq_max> <nfreq> <out_inc>" right after the
        # source line; locate it by the 4-token float/int signature.
        for ln in Path(path).read_text().splitlines():
            toks = ln.split()
            if len(toks) == 4:
                try:
                    return float(toks[0]), float(toks[1]), int(toks[2])
                except ValueError:
                    continue
        raise AssertionError("no frequency line found in OASR deck")

    def test_override_wins_over_multifreq_source(self, tmp_path):
        from uacpy.io.oases_writer import write_oasr_input
        from uacpy.core import Environment, Source, Receiver, BoundaryProperties
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(acoustic_type='half-space',
                                                    sound_speed=1600.0,
                                                    density=1.8,
                                                    attenuation=0.5))
        # Multi-element source: must not hijack the sweep.
        src = Source(depths=50.0, frequencies=[50.0, 100.0, 150.0])
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        out = tmp_path / "oasr.dat"
        write_oasr_input(str(out), env, src, rcv,
                         angles_deg=np.linspace(0, 90, 91),
                         freq_min=200.0, freq_max=400.0, n_frequencies=5)
        freq_min, freq_max, nfreq = self._freq_line(out)
        assert (freq_min, freq_max, nfreq) == (200.0, 400.0, 5)

    def test_source_drives_sweep_without_override(self, tmp_path):
        from uacpy.io.oases_writer import write_oasr_input
        from uacpy.core import Environment, Source, Receiver, BoundaryProperties
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(acoustic_type='half-space',
                                                    sound_speed=1600.0,
                                                    density=1.8,
                                                    attenuation=0.5))
        src = Source(depths=50.0, frequencies=[50.0, 100.0, 150.0])
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        out = tmp_path / "oasr.dat"
        write_oasr_input(str(out), env, src, rcv,
                         angles_deg=np.linspace(0, 90, 91))
        freq_min, freq_max, nfreq = self._freq_line(out)
        assert (freq_min, freq_max, nfreq) == (50.0, 150.0, 3)

    @pytest.mark.parametrize('kwargs, unused', [
        (dict(n_frequencies=5), 'n_frequencies=5'),
        (dict(freq_max=400.0), 'freq_max=400.0'),
        (dict(freq_min=200.0, freq_max=400.0, n_frequencies=5), None)])
    def test_a_sweep_keyword_without_freq_min_is_said_to_be_unused(
            self, tmp_path, kwargs, unused):
        """Without ``freq_min`` the sweep is ``source.frequencies``', so a
        given ``n_frequencies`` / ``freq_max`` is not read and the writer
        says so; with ``freq_min`` all three are read and nothing is said."""
        from uacpy.io.oases_writer import write_oasr_input
        from uacpy.core import Environment, Source, Receiver
        from uacpy.tests.conftest import recorded_warnings
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        src = Source(depths=50.0, frequencies=[50.0, 100.0, 150.0])
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        out = tmp_path / "oasr.dat"
        with recorded_warnings() as caught:
            write_oasr_input(str(out), env, src, rcv, **kwargs)
        said = [str(w.message) for w in caught if 'is not used' in str(w.message)]
        if unused is None:
            assert said == [] and self._freq_line(out) == (200.0, 400.0, 5)
        else:
            assert len(said) == 1 and unused in said[0]
            assert self._freq_line(out) == (50.0, 150.0, 3)

    def test_unset_counts_and_angles_are_the_manuals_worked_deck(
            self, tmp_path):
        """``None`` angle bounds and count write OASR_DEFAULT_ANGLES_DEG
        (0 90 181, oasr.tex:373); a ``freq_min`` without ``n_frequencies``
        writes one frequency; a set angle bound is written as given."""
        from uacpy.io.oases_writer import write_oasr_input
        from uacpy.core import Environment, Source, Receiver
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        out = tmp_path / "oasr.dat"
        write_oasr_input(str(out), env, src, rcv, freq_min=200.0)
        lines = out.read_text().splitlines()
        assert self._freq_line(out) == (200.0, 200.0, 1)
        assert '0.000000 90.000000 181 18' in lines
        write_oasr_input(str(out), env, src, rcv, angle_max_deg=45.0)
        assert '0.000000 45.000000 181 18' in out.read_text().splitlines()


class TestOaspTrfFrequencyAxis:
    """TRF bin indices are 1-based, so bin k is (k-1)*DLFRQ.

    ``oasiun22.f:1256-1261`` sets ``DLFRQP = 1/(DT*NX)`` and
    ``LX = nint(FMIN/DLFRQP + 1)``. Reading bin k as ``k/(dt*nx)`` shifts the
    whole axis up by one bin.
    """

    @staticmethod
    def _axis(lx, mx, nx, dt):
        """The reader's frequency-axis expression, isolated."""
        return np.array([((k - 1) / (dt * nx)) for k in range(lx, mx + 1)],
                        dtype=np.float64)

    def test_round_trips_the_oases_index_formula(self):
        nx, dt = 1024, 1.0 / 4096.0
        dlfrq = 1.0 / (dt * nx)
        freq_min, freq_max = 100.0, 400.0
        lx = int(round(freq_min / dlfrq + 1))       # oasiun22.f:1259
        mx = int(round(freq_max / dlfrq + 1))       # oasiun22.f:1261
        axis = self._axis(lx, mx, nx, dt)
        assert axis[0] == pytest.approx(freq_min, abs=0.5 * dlfrq)
        assert axis[-1] == pytest.approx(freq_max, abs=0.5 * dlfrq)

    def test_first_bin_is_dc_not_one_bin_up(self):
        nx, dt = 512, 1.0 / 2048.0
        assert self._axis(1, 4, nx, dt)[0] == pytest.approx(0.0)

    def test_spacing_is_the_dft_bin_width(self):
        nx, dt = 2048, 1.0 / 8192.0
        axis = self._axis(10, 20, nx, dt)
        np.testing.assert_allclose(np.diff(axis), 1.0 / (dt * nx), rtol=1e-12)


class TestOaspTrfBinRangeIsHeldToTheFileSize:
    """The header's bin range ``LX..MX`` sizes the frequency axis and the
    data block. A stomped ``LX`` or ``MX`` in a file of a few hundred bytes
    is refused from the file size alone, before anything is built from it:
    the axis of ``MX = 2·10⁸`` is 2·10⁸ Python floats."""

    N_RANGES = N_DEPTHS = 2

    @classmethod
    def _trf_with_bins(cls, path, lx, mx):
        """A three-bin ``.trf`` whose header record ``NX, LX, MX, DT`` is
        rewritten to declare bins ``lx..mx``."""
        import struct
        from uacpy.tests.test_reader_block_reads import _write_trf
        _write_trf(path, np.ones((3, cls.N_RANGES, cls.N_DEPTHS, 2),
                                 dtype=np.float32),
                   cls.N_RANGES, cls.N_DEPTHS)
        raw = bytearray(path.read_bytes())
        at = 0
        while struct.unpack_from('<i', raw, at)[0] != 16:   # the 'iiif' record
            at += 8 + struct.unpack_from('<i', raw, at)[0]
        nx, _, _, dt = struct.unpack_from('<iiif', raw, at + 4)
        struct.pack_into('<iiif', raw, at + 4, nx, lx, mx, dt)
        path.write_bytes(bytes(raw))
        return path

    def test_the_declared_bins_read_when_the_file_holds_them(self, tmp_path):
        from uacpy.io._parsers import parse_oasp_trf
        raw = parse_oasp_trf(self._trf_with_bins(tmp_path / 'a.trf', 1, 3),
                             np.arange(self.N_DEPTHS, dtype=float))
        assert raw['freq'].size == 3
        assert raw['transfer_function'].shape == (3, self.N_RANGES,
                                                  self.N_DEPTHS)

    @pytest.mark.parametrize('lx, mx', [
        (1, 3_000_000), (1, 200_000_000), (1, 2**31 - 1), (-2**31, 3)])
    def test_a_bin_range_past_the_file_is_refused_before_it_is_built(
            self, tmp_path, lx, mx):
        import time
        import tracemalloc
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._parsers import parse_oasp_trf
        path = self._trf_with_bins(tmp_path / 'a.trf', lx, mx)
        assert path.stat().st_size < 1000
        tracemalloc.start()
        try:
            begin = time.perf_counter()
            with pytest.raises(FileFormatError, match='nf=.*implausible'):
                parse_oasp_trf(path, np.arange(self.N_DEPTHS, dtype=float))
            elapsed = time.perf_counter() - begin
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert elapsed < 1.0, f"{elapsed:.1f} s to refuse a {mx - lx + 1}-bin header"
        assert peak < 4 * 2**20, f"{peak / 2**20:.0f} MiB allocated"


class TestOaspRangeStepTilesTheReceiverSpan:
    """``range_step`` spaces OASP's ``R0 + i*RSPACE`` axis across the
    receiver's span: NPLOTS comes from the span, a step that does not
    divide it is refused (both sides pinned), and without it the receiver's
    own uniform ranges are the axis."""

    RX = uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0, 3000.0])

    @pytest.mark.parametrize('step, n', [(500.0, 5), (400.0, 6),
                                         (2000.0, 2)])
    def test_a_step_that_divides_the_span_reaches_its_far_end(self, step, n):
        from uacpy.io.oases_writer import _oasp_range_axis
        r0_km, dr_km, nplots = _oasp_range_axis('w', self.RX, step)
        assert (r0_km, nplots) == (1.0, n)
        assert dr_km == pytest.approx(step / 1000.0)
        assert r0_km + (nplots - 1) * dr_km == pytest.approx(3.0)

    @pytest.mark.parametrize('step', [600.0, 700.0, 2000.5])
    def test_a_step_that_does_not_divide_the_span_is_refused(self, step):
        from uacpy.io.oases_writer import _oasp_range_axis
        with pytest.raises(ConfigurationError) as excinfo:
            _oasp_range_axis('write_oasp_input', self.RX, step)
        assert excinfo.value.code == 'range_step.does_not_tile'

    @pytest.mark.parametrize('step', [0.0, -500.0, float('nan')])
    def test_a_step_that_is_not_positive_is_refused(self, step):
        from uacpy.io.oases_writer import _oasp_range_axis
        with pytest.raises(ConfigurationError) as excinfo:
            _oasp_range_axis('write_oasp_input', self.RX, step)
        assert excinfo.value.code == 'range_step.not_positive'

    def test_without_a_step_the_receivers_own_axis_is_written(self):
        from uacpy.io.oases_writer import _oasp_range_axis
        assert _oasp_range_axis('w', self.RX, None) == (1.0, 1.0, 3)


class TestOASNWavenumberSampling:
    """``n_wavenumbers`` reaches every OASN integration block. The replica and
    discrete-source wavenumber lines (``NWSIN``/``NWDIN``, unoasn22.f:227 and
    oasnun22.f:421) are what OASN samples the field on."""

    @staticmethod
    def _env_src_rcv():
        env = uacpy.Environment(name='oasn', bathymetry=100, ssp=1500)
        source = uacpy.Source(frequencies=100, depths=50)
        receiver = uacpy.Receiver(depths=np.array([30.0, 50.0, 70.0]),
                                  ranges=np.array([0.0]))
        return env, source, receiver

    @staticmethod
    def _write(tmp_path, **kwargs):
        import warnings
        from uacpy.io.oases_writer import write_oasn_input
        env, source, receiver = TestOASNWavenumberSampling._env_src_rcv()
        path = tmp_path / 'oasn.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            write_oasn_input(path, env, source, receiver, **kwargs)
        return path.read_text().splitlines()

    def test_replica_block_honours_n_wavenumbers(self, tmp_path):
        lines = self._write(tmp_path, options='N R J', n_wavenumbers=512)
        assert lines[-1].split() == ['512', '1', '512']

    def test_replica_block_defaults_to_automatic(self, tmp_path):
        lines = self._write(tmp_path, options='N R J', n_wavenumbers=None)
        assert lines[-1].split()[0] == '-1'

    def test_discrete_source_block_honours_n_wavenumbers(self, tmp_path):
        lines = self._write(
            tmp_path, options='N J', n_wavenumbers=256,
            noise=OasnNoise(discrete_sources=[
                {'depth': 40.0, 'x': 1000.0, 'y': 0.0, 'level_dB': 180.0}]))
        assert lines[-1].split() == ['256', '1', '256']


class TestTheIntegrationWindowReachesTheDeck:
    """``integration_window=(IC1, IC2)`` is the wavenumber line's pair on
    every OASES writer that integrates (oast.tex:528-538, oasp.tex:652-660,
    oasn.tex:103-105); ``None`` keeps the whole window, and a pair outside
    the manuals' bounds is refused rather than clamped by the binary."""

    @staticmethod
    def _carriers():
        return (uacpy.Environment(bathymetry=100.0, ssp=1500.0),
                uacpy.Source(depths=50.0, frequencies=100.0),
                uacpy.Receiver(depths=[30.0, 50.0, 70.0],
                               ranges=[500.0, 1000.0]))

    def _lines(self, tmp_path, writer, **kw):
        import warnings
        from uacpy.io import oases_writer
        path = tmp_path / f'{writer}.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            getattr(oases_writer, writer)(path, *self._carriers(), **kw)
        return [ln.split() for ln in path.read_text().splitlines()]

    @pytest.mark.parametrize('writer, extra', [
        ('write_oast_input', {}), ('write_oasp_input', {}),
        ('write_oasn_input', dict(options='N R J', noise=OasnNoise(
            discrete_sources=[dict(depth=40.0, x=1000.0, level_dB=60.0)]))),
    ])
    def test_the_pair_is_written_and_none_is_the_whole_window(
            self, tmp_path, writer, extra):
        windowed = self._lines(tmp_path, writer, n_wavenumbers=1024,
                               integration_window=(10, 900), **extra)
        whole = self._lines(tmp_path, writer, n_wavenumbers=1024, **extra)
        lines = [ln[:3] for ln in windowed if ln[:1] == ['1024']]
        assert lines and all(ln == ['1024', '10', '900'] for ln in lines)
        assert [ln[:3] for ln in whole if ln[:1] == ['1024']] == (
            [['1024', '1', '1024']] * len(lines))

    @pytest.mark.parametrize('window', [(0, 5), (6, 5), (1.0, 5), (1, 2048),
                                        (3,)])
    def test_a_pair_outside_the_bounds_is_refused(self, tmp_path, window):
        with pytest.raises(
                ConfigurationError,
                match=r'write_oast_input\(integration_window=') as excinfo:
            self._lines(tmp_path, 'write_oast_input', n_wavenumbers=1024,
                        integration_window=window)
        assert excinfo.value.code == 'integration_window.out_of_bounds'


class TestOASESWriterKnobsReachTheDeck:
    """Every OASES writer takes ``**kwargs``, so a knob no block reads would be
    dropped without a trace and the run would quietly use the default."""

    @staticmethod
    def _args():
        env = uacpy.Environment(name='oases', bathymetry=100, ssp=1500)
        source = uacpy.Source(frequencies=100, depths=50)
        receiver = uacpy.Receiver(depths=np.array([30.0, 50.0, 70.0]),
                                  ranges=np.linspace(100.0, 5000.0, 10))
        return env, source, receiver

    def test_documented_knobs_are_accepted(self, tmp_path):
        import warnings
        from uacpy.io.oases_writer import write_oasn_input
        env, source, receiver = self._args()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            write_oasn_input(tmp_path / 'ok.dat', env, source, receiver,
                             options='N R J', n_wavenumbers=256,
                             noise=OasnNoise(c_low=1400.0, c_high=1.0e8),
                             replica=OasnReplicaGrid(z=(None, None, 8)),
                             integration_offset=0.0)
        assert (tmp_path / 'ok.dat').exists()


class TestAWriterHoldsACountToTheEnginesRule:
    """A pinned ``n_wavenumbers`` / ``n_time_samples`` is read by one rule
    that the writers and the engines both call
    (``oases_writer.check_n_wavenumbers`` / ``check_n_time_samples``): a
    whole number of at least 1 (NW) or 2 (NT), of any numeric type (1024.0
    is the count 1024). ``int()`` would truncate 3.7 to 3 and read ``True``
    as 1."""

    @pytest.mark.parametrize('writer, kw', [
        ('write_oast_input', dict(n_wavenumbers=0)),
        ('write_oast_input', dict(n_wavenumbers=-1)),
        ('write_oasp_input', dict(n_wavenumbers=3.7)),
        ('write_oasp_input', dict(n_wavenumbers=True)),
        ('write_oasp_input', dict(n_time_samples=0)),
        ('write_oasp_input', dict(n_time_samples=1)),
        ('write_oasp_input', dict(n_time_samples=4.5)),
        ('write_oasp_input', dict(n_time_samples=True)),
    ])
    def test_a_count_that_is_not_a_whole_number_is_refused(
            self, tmp_path, writer, kw):
        import warnings
        from uacpy.io import oases_writer
        env, source, receiver = TestOASESWriterKnobsReachTheDeck._args()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with pytest.raises(ConfigurationError) as excinfo:
                getattr(oases_writer, writer)(
                    tmp_path / 'x.dat', env, source, receiver, **kw)
        assert excinfo.value.code == 'knob.not_a_whole_count'
        assert excinfo.value.parameter == next(iter(kw))
        assert str(excinfo.value).startswith(f"{writer}: ")

    @pytest.mark.parametrize('writer, kw', [
        ('write_oast_input', dict(n_wavenumbers=1024)),
        ('write_oasp_input', dict(n_time_samples=512)),
    ])
    def test_a_whole_float_writes_the_deck_of_its_count(self, tmp_path,
                                                         writer, kw):
        import warnings
        from uacpy.io import oases_writer
        env, source, receiver = TestOASESWriterKnobsReachTheDeck._args()
        (name, count), = kw.items()
        decks = []
        for value in (count, float(count), np.float64(count)):
            path = tmp_path / f'{type(value).__name__}.dat'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                getattr(oases_writer, writer)(path, env, source, receiver,
                                              **{name: value})
            decks.append(path.read_text())
        assert decks[1] == decks[0] and decks[2] == decks[0]


class TestOASNNoiseWavenumberCounts:
    """The surface- and deep-noise blocks have no automatic-sampling branch:
    ``NOIPAR`` reads three explicit counts and sums them into ``NWVNON`` /
    ``NWVNOP`` (oasnun22.f:312, :358). A negative count makes that total
    negative and the block integrates nothing — the covariance silently
    collapses to the white-noise identity."""

    @staticmethod
    def _last_line(tmp_path, **kwargs):
        import warnings
        from uacpy.io.oases_writer import write_oasn_input
        env = uacpy.Environment(name='oasn', bathymetry=100, ssp=1500)
        source = uacpy.Source(frequencies=100, depths=50)
        receiver = uacpy.Receiver(depths=np.array([30.0, 50.0, 70.0]),
                                  ranges=np.array([0.0]))
        path = tmp_path / 'oasn.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            write_oasn_input(path, env, source, receiver, options='N J',
                             **kwargs)
        return path.read_text().splitlines()[-1]

    @pytest.mark.parametrize('block', [
        {'noise': OasnNoise(surface_noise_level_dB=70.0)},
        {'noise': OasnNoise(deep_noise_level_dB=70.0)},
    ])
    @pytest.mark.parametrize('nw', [-1, 0, None])
    def test_automatic_falls_back_to_positive_counts(self, tmp_path, block, nw):
        counts = [int(v) for v in
                  self._last_line(tmp_path, n_wavenumbers=nw, **block).split()]
        assert len(counts) == 3
        assert sum(counts) > 0, "a non-positive total integrates nothing"

    @pytest.mark.parametrize('block', [
        {'noise': OasnNoise(surface_noise_level_dB=70.0)},
        {'noise': OasnNoise(deep_noise_level_dB=70.0)},
    ])
    def test_pinned_count_reaches_the_block(self, tmp_path, block):
        line = self._last_line(tmp_path, n_wavenumbers=800, **block)
        assert line.split() == ['800', '800', '200']

    @pytest.mark.parametrize('nw', [-1, 0, None])
    def test_an_unpinned_surface_block_takes_the_measured_counts(
            self, tmp_path, nw):
        line = self._last_line(tmp_path, n_wavenumbers=nw,
                               noise=OasnNoise(surface_noise_level_dB=70.0))
        assert line.split() == ['1600', '63836', '100']

    @pytest.mark.parametrize('nw', [-1, 0, None])
    def test_an_unpinned_deep_block_takes_the_manuals_counts(
            self, tmp_path, nw):
        line = self._last_line(tmp_path, n_wavenumbers=nw,
                               noise=OasnNoise(deep_noise_level_dB=70.0))
        assert line.split() == ['400', '400', '100']

    def test_each_block_takes_its_own_counts_when_both_are_written(
            self, tmp_path):
        import warnings
        from uacpy.io.oases_writer import write_oasn_input
        env = uacpy.Environment(name='oasn', bathymetry=100, ssp=1500)
        path = tmp_path / 'oasn.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            write_oasn_input(path, env, uacpy.Source(frequencies=100, depths=50),
                             uacpy.Receiver(depths=np.array([30.0, 70.0]),
                                            ranges=np.array([0.0])),
                             options='N J', noise=OasnNoise(surface_noise_level_dB=70.0,
                                                            deep_noise_level_dB=70.0))
        lines = path.read_text().splitlines()
        counts = [line for line in lines
                  if line in ('1600 63836 100', '400 400 100')]
        assert counts == ['1600 63836 100', '400 400 100']

    def test_the_surface_counts_fill_oases_array_exactly(self):
        """NOIPAR stops on a total above NP (oasnun22.f:319), not at it."""
        from uacpy.io.oases_writer import (
            _OASES_MAX_WAVENUMBERS, _OASN_SURFACE_NOISE_SAMPLES)
        assert sum(_OASN_SURFACE_NOISE_SAMPLES) == _OASES_MAX_WAVENUMBERS


@pytest.mark.requires_oases
class TestTheDefaultSurfaceNoiseDeckConverges:
    """The surface block's default counts give a covariance within 0.5 dB of
    the integral taken on the real axis (measured 0.16 dB on this 100 m
    column at 100 Hz); the manual's worked-deck 400 / 400 / 100 reads 3.8 dB
    low, held down by OASES's artificial attenuation on the discrete band
    (unoasn22.f:288-289), which falls as 1/NWSD."""

    @staticmethod
    def _diag_db(tmp_path, **kwargs):
        import warnings
        from uacpy.models import OASN
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0,
                                bottom=uacpy.BoundaryProperties(
                                    acoustic_type='half-space',
                                    sound_speed=1700.0, density=1.8,
                                    attenuation=0.5))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cov = OASN(verbose=False, work_dir=tmp_path,
                       surface_noise_level_dB=50.0, **kwargs).compute_covariance(
                env, uacpy.Source(depths=10.0, frequencies=100.0),
                uacpy.Receiver(depths=[20.0, 50.0, 80.0], ranges=[1000.0]))
        return 10.0 * np.log10(np.abs(np.diag(np.asarray(cov.covariance)[0])))

    def _real_axis(self, tmp_path):
        return self._diag_db(tmp_path / 'ref', n_wavenumbers=16384,
                             integration_offset=1e-9)

    def test_the_default_reads_within_half_a_dB_of_the_real_axis_integral(
            self, tmp_path):
        default = self._diag_db(tmp_path / 'default')
        assert np.max(np.abs(default - self._real_axis(tmp_path))) < 0.5

    def test_the_manuals_worked_deck_counts_read_several_dB_low(
            self, tmp_path):
        manual = self._diag_db(tmp_path / 'manual', n_wavenumbers=400)
        assert np.min(self._real_axis(tmp_path) - manual) > 2.0


class TestOasesInterfaceRoughness:
    """OASES reads column 7 of each layer record as that interface's RMS
    roughness (``src/oaseun31.f:54``; ``doc/oast.tex:42,48`` — the record opens
    with "D: Depth of interface" and RG is "RMS value of interface roughness").
    A record's RG therefore belongs to the interface at the TOP of its layer,
    the same convention Kraken uses for ``SSP%sigma``.
    """

    @staticmethod
    def _env(*, surface, seafloor, base):
        from uacpy.core import Environment
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        from uacpy.core.bottom import Bottom, SeabedColumn
        from uacpy.core.surface import Surface
        return Environment(
            bathymetry=100.0, ssp=1500.0,
            surface=Surface([BoundaryProperties(acoustic_type='vacuum',
                                                roughness=surface)]),
            bottom=Bottom.from_column(SeabedColumn(
                layers=[SedimentLayer(thickness=30, sound_speed=1600,
                                      density=1.8, attenuation=0.5,
                                      roughness=seafloor)],
                halfspace=BoundaryProperties(
                    acoustic_type='half-space', sound_speed=1800, density=2.0,
                    attenuation=0.6, roughness=base))))

    def test_each_record_carries_its_own_interface(self, tmp_path):
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        out = tmp_path / 'rg.dat'
        write_oast_input(out, self._env(surface=1.5, seafloor=2.0, base=0.7),
                         Source(depths=50, frequencies=100.0),
                         Receiver(depths=50, ranges=[5000.0]))
        rows = [ln.split() for ln in out.read_text().splitlines()
                if re.match(r'^[\d.]+(\s+[-\d.e+]+){7}$', ln)]
        by_depth = {r[0]: float(r[6]) for r in rows}
        # Record '0' is the upper half-space (layer 1); '0.00' the first water
        # layer (layer 2). ROUGH(1) is overwritten by ROUGH(2) at
        # oaseun31.f:377 and both manuals call RG(1) dummy (oast.tex:344,
        # oasp.tex:365), so the sea surface can only ride on the water record.
        assert by_depth['0'] == 0.0                       # RG(1), discarded
        assert by_depth['0.00'] == pytest.approx(1.5)     # sea surface
        assert by_depth['100.00'] == pytest.approx(2.0)   # seafloor
        assert by_depth['130.00'] == pytest.approx(0.7)   # base of the stack

    def test_unlayered_column_puts_halfspace_roughness_on_the_seafloor(self, tmp_path):
        from uacpy.core import Environment, Source, Receiver
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.bottom import Bottom
        from uacpy.io.oases_writer import write_oast_input
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=Bottom.from_halfspace(BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1600,
                              density=1.5, attenuation=0.5, roughness=1.2)))
        out = tmp_path / 'rg1.dat'
        write_oast_input(out, env, Source(depths=50, frequencies=100.0),
                         Receiver(depths=50, ranges=[5000.0]))
        # Selected by the layer record's shape (8 columns), not by a numeric
        # prefix: the frequency record now carries the same digits, and keying on
        # a format is only stable while different records happen to print
        # differently.
        seabed = next(ln for ln in out.read_text().splitlines()
                      if len(ln.split()) == 8
                      and ln.split()[0].startswith('100.'))
        assert float(seabed.split()[6]) == pytest.approx(1.2)


class TestOasesSeaSurfaceRoughnessRecord:
    """``env.surface.roughness`` must land on ROUGH(2), not ROUGH(1).

    INENVI reads column 7 of every layer record into ``ROUGH(M)``
    (``oases/src/oaseun31.f:54``) and then unconditionally overwrites
    ``ROUGH(1)`` with ``ROUGH(2)`` the moment the read loop closes
    (``:376-377``). ``DO 1111 M=2,NUML`` compares ``LAYTYP(M-1)`` with
    ``LAYTYP(M)`` (``:381-383``), which fixes ROUGH(M) as the roughness of
    the interface at the TOP of layer M; ``oasnun22.f:250`` places OASN's
    surface-noise sheet at ``V(2,1)+V(1,2)/(30*FREQ1)+ROUGH(2)`` on the same
    reading. Both manuals state "RG(1) is dummy" (``doc/oast.tex:344``,
    ``doc/oasp.tex:365``). So the sea surface is the FIRST WATER LAYER's RG,
    and anything written to the upper-half-space record is discarded.
    """

    SURFACE_RG = 1.5

    @staticmethod
    def _env(ssp):
        from uacpy.core import Environment
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.bottom import Bottom
        from uacpy.core.surface import Surface
        return Environment(
            bathymetry=100.0, ssp=ssp,
            surface=Surface([BoundaryProperties(
                acoustic_type='vacuum',
                roughness=TestOasesSeaSurfaceRoughnessRecord.SURFACE_RG)]),
            bottom=Bottom.from_halfspace(BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700, density=1.8,
                attenuation=0.5)))

    @staticmethod
    def _layer_records(text):
        """The deck's NL layer records, in deck order.

        The layer block opens with a bare integer NL (oaseun31.f:43) — the
        first such record in every OASES deck — followed by NL layer records
        (:54).
        """
        lines = text.splitlines()
        i = next(i for i, ln in enumerate(lines) if ln.strip().isdigit())
        n_layers = int(lines[i])
        return [ln.split() for ln in lines[i + 1:i + 1 + n_layers]]

    @pytest.mark.parametrize('writer_name,ssp', [
        ('write_oast_input', 1500.0),
        ('write_oast_input', [(0.0, 1500.0), (50.0, 1490.0), (100.0, 1510.0)]),
        ('write_oasn_input', [(0.0, 1500.0), (50.0, 1490.0), (100.0, 1510.0)]),
        ('write_oasp_input', [(0.0, 1500.0), (50.0, 1490.0), (100.0, 1510.0)]),
    ])
    def test_surface_rg_rides_on_the_first_water_record(
            self, tmp_path, writer_name, ssp):
        import warnings
        from uacpy.core import Source, Receiver
        import uacpy.io.oases_writer as W
        out = tmp_path / f'{writer_name}.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            getattr(W, writer_name)(
                out, self._env(ssp), Source(depths=50, frequencies=100.0),
                Receiver(depths=[20.0, 50.0, 80.0],
                         ranges=np.linspace(100.0, 5000.0, 10)))
        records = self._layer_records(out.read_text())
        assert float(records[0][6]) == 0.0, "RG(1) is the dummy INENVI clobbers"
        assert float(records[1][6]) == pytest.approx(self.SURFACE_RG)
        # Interfaces inside the water column are SSP sample boundaries.
        assert all(float(r[6]) == 0.0 for r in records[2:-1])

    @pytest.mark.parametrize('writer_name,extra', [
        ('write_oast_input', 1), ('write_oasn_input', 1),
        ('write_oasp_input', 2),
    ])
    def test_every_layer_record_carries_its_full_column_count(self, tmp_path, writer_name, extra):
        """INENVI's reads are list-directed but positional, so column 7 has to
        stay column 7 and the inert padding past it has to stay put."""
        import warnings
        from uacpy.core import Source, Receiver
        import uacpy.io.oases_writer as W
        out = tmp_path / f'{writer_name}_arity.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            getattr(W, writer_name)(
                out, self._env([(0.0, 1500.0), (50.0, 1490.0), (100.0, 1510.0)]),
                Source(depths=50, frequencies=100.0),
                Receiver(depths=[20.0, 50.0, 80.0],
                         ranges=np.linspace(100.0, 5000.0, 10)))
        records = self._layer_records(out.read_text())
        # The upper half-space record carries the manual's D CC CS AC AS RO
        # RG IG columns whatever the deck; the water and seabed records carry
        # this program's own trailing padding.
        assert len(records[0]) == 8
        assert all(len(r) == 7 + extra for r in records[1:])

    def test_gradient_first_layer_is_warned_about(self, tmp_path):
        """oaseun31.f:382-388 refuses roughness at an interface bounding a
        LAYTYP 2 (sound-speed-gradient) layer, but its STOP is commented out at
        :388 — so only a uacpy-side warning tells the caller."""
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        env = self._env([(0.0, 1500.0), (50.0, 1490.0), (100.0, 1510.0)])
        with pytest.warns(UserWarning, match='sound-speed gradient'):
            write_oast_input(tmp_path / 'grad.dat', env,
                             Source(depths=50, frequencies=100.0),
                             Receiver(depths=[20.0, 50.0, 80.0],
                                      ranges=np.linspace(100.0, 5000.0, 10)))

    def test_isovelocity_column_is_not_warned_about(self, tmp_path, recwarn):
        """An isovelocity first layer is LAYTYP 1, which the test at
        oaseun31.f:383 passes."""
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        write_oast_input(tmp_path / 'iso.dat', self._env(1500.0),
                         Source(depths=50, frequencies=100.0),
                         Receiver(depths=[20.0, 50.0, 80.0],
                                  ranges=np.linspace(100.0, 5000.0, 10)))
        assert not [w for w in recwarn
                    if 'sound-speed gradient' in str(w.message)]

    @pytest.mark.parametrize('top', [0.0, -5.0])
    def test_a_folded_isovelocity_column_keeps_its_first_depth(self, tmp_path,
                                                               top):
        """OAST and OASS write an isovelocity column as one water record;
        INENVI puts the surface at the first water record's depth
        (oaseun31.f:56-57), so the record carries the profile's first depth
        — 0 m, or a depth above it — as OASP's one-record-per-row form
        does."""
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        path = tmp_path / 'top.dat'
        write_oast_input(path, self._env([(top, 1500.0), (100.0, 1500.0)]),
                         Source(depths=50, frequencies=100.0),
                         Receiver(depths=[20.0, 50.0, 80.0],
                                  ranges=np.linspace(100.0, 5000.0, 10)))
        water = self._layer_records(path.read_text())[1]
        assert float(water[0]) == top
        assert float(water[1]) == 1500.0

    def test_oasr_layer_one_carries_no_surface_roughness(self, tmp_path):
        """OASR's layer 1 IS the water half-space (``SD=V(2,1)-1.0E-3``,
        unoasr21.f:89) — there is no sea surface in the model, and its RG is
        the same dummy. The reflecting interface is ROUGH(2), the seabed."""
        from uacpy.core import Environment, Source, Receiver
        from uacpy.core.boundary import BoundaryProperties
        from uacpy.core.bottom import Bottom
        from uacpy.core.surface import Surface
        from uacpy.io.oases_writer import write_oasr_input
        env = Environment(
            bathymetry=100.0, ssp=1500.0,
            surface=Surface([BoundaryProperties(acoustic_type='vacuum',
                                                roughness=self.SURFACE_RG)]),
            bottom=Bottom.from_halfspace(BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700, density=1.8,
                attenuation=0.5, roughness=0.9)))
        out = tmp_path / 'oasr.dat'
        write_oasr_input(out, env, Source(depths=50, frequencies=100.0),
                         Receiver(depths=[50.0], ranges=[1000.0]))
        records = self._layer_records(out.read_text())
        assert float(records[0][6]) == 0.0
        assert float(records[1][6]) == pytest.approx(0.9)   # seabed = ROUGH(2)


class TestOasesNegativeRoughnessRejected:
    """A negative RG changes the layer record's arity, so the writers refuse it.

    ``oaseun31.f:72`` branches on ``rough(m).lt.-1e-10``, backspaces and
    re-reads eight items with CLEN (``:75``); ``:77`` then tests
    ``clen(m).lt.-1e-10``, which is false for the CLEN==0 these decks supply,
    so ``:91`` takes the ``nvol=3`` branch and reads **nine** items from a
    record carrying eight. Every subsequent READ is shifted.

    ``BoundaryProperties`` and ``SedimentLayer`` reject it at construction and
    on assignment; these cases store it past the carrier's checks with
    ``object.__setattr__``, standing in for a carrier gap, and pin the
    writer-side guard behind them. The carrier-side refusal is pinned per
    node by ``test_environment.py::
    test_every_carrier_refuses_an_assignment_its_constructor_refuses``.
    """

    @staticmethod
    def _env():
        from uacpy.core import Environment
        from uacpy.core.boundary import BoundaryProperties, SedimentLayer
        from uacpy.core.bottom import Bottom, SeabedColumn
        from uacpy.core.surface import Surface
        return Environment(
            bathymetry=100.0, ssp=1500.0,
            surface=Surface([BoundaryProperties(acoustic_type='vacuum')]),
            bottom=Bottom.from_column(SeabedColumn(
                layers=[SedimentLayer(thickness=30, sound_speed=1600,
                                      density=1.8, attenuation=0.5)],
                halfspace=BoundaryProperties(
                    acoustic_type='half-space', sound_speed=1800, density=2.0,
                    attenuation=0.6))))

    @staticmethod
    def _write(env, tmp_path):
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        write_oast_input(tmp_path / 'neg.dat', env,
                         Source(depths=50, frequencies=100.0),
                         Receiver(depths=[50.0], ranges=[5000.0]))

    def test_negative_surface_roughness(self, tmp_path):
        env = self._env()
        object.__setattr__(env.surface.nodes[0], 'roughness', -1.0)
        with pytest.raises(ConfigurationError,
                           match='oaseun31.f:72-93') as excinfo:
            self._write(env, tmp_path)
        assert excinfo.value.code == 'roughness.negative'

    def test_negative_layer_roughness(self, tmp_path):
        env = self._env()
        object.__setattr__(env.bottom.columns[0].layers[0], 'roughness', -1.0)
        with pytest.raises(ConfigurationError,
                           match='oaseun31.f:72-93') as excinfo:
            self._write(env, tmp_path)
        assert excinfo.value.code == 'roughness.negative'

    def test_negative_halfspace_roughness(self, tmp_path):
        env = self._env()
        object.__setattr__(env.bottom.columns[0].halfspace, 'roughness', -1.0)
        with pytest.raises(ConfigurationError,
                           match='oaseun31.f:72-93') as excinfo:
            self._write(env, tmp_path)
        assert excinfo.value.code == 'roughness.negative'

    def test_zero_roughness_writes_normally(self, tmp_path):
        self._write(self._env(), tmp_path)
        assert (tmp_path / 'neg.dat').exists()


class TestOasnReplicaGridDeckDefaults:
    """oases.md §10 / DOCUMENTATION §OASN: the replica grid's ``None``
    defaults on disk — z spans 10 m to ``depth − 10`` over 20 points, x
    spans 0.1-10 km over 50, y is the degenerate 0/0 single point — and the
    deep noise sheet sits at half the water depth when its depth is unset.
    Deck-level asserts; no binary runs."""

    @staticmethod
    def _deck(tmp_path, options, **kw):
        from uacpy.io.oases_writer import write_oasn_input
        env = Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0,
                density=1.8, attenuation=0.5))
        p = tmp_path / 'oasn_run.dat'
        write_oasn_input(p, env, uacpy.Source(depths=10.0, frequencies=100.0),
                         uacpy.Receiver(depths=[30.0, 70.0], ranges=[0.0]),
                         options=options, **kw)
        return p.read_text().splitlines()

    def test_replica_grid_defaults(self, tmp_path):
        lines = self._deck(tmp_path, 'R J')
        # ZSMIN ZSMAX NSRCZ / XSMIN XSMAX NSRCX / YSMIN YSMAX NSRCY —
        # consecutive rows (unoasn22.f:184-186); x/y are km on disk.
        z = lines.index('10.00 90.00 20')
        assert lines[z + 1] == '0.100000000 10.000000000 50'
        assert lines[z + 2] == '0.000000000 0.000000000 1'

    def test_deep_sheet_defaults_to_half_the_water_depth(self, tmp_path):
        lines = self._deck(tmp_path, 'N J',
                           noise=OasnNoise(deep_noise_level_dB=60.0))
        # DPSD (oasnun22.f:325) is a bare one-value record; 100 m water
        # puts the default sheet at 50 m.
        assert '50.00' in lines

    def test_explicit_replica_grid_overrides_the_defaults(self, tmp_path):
        lines = self._deck(tmp_path, 'R J', replica=OasnReplicaGrid(
            z=(20.0, 80.0, 5), x=(500.0, 2000.0, 3)))
        z = lines.index('20.00 80.00 5')
        assert lines[z + 1] == '0.500000000 2.000000000 3'


class TestFortranTitleDecoding:
    """OASS never assigns the title it hands ``PUTXSM``
    (``unoass21.f:34``, ``oasmun21_bin.f:364``), so the field arrives as NUL
    bytes where an assigned ``CHARACTER`` would carry blanks. Stripping one
    class and then the other leaves the first behind wherever it sits inside
    the second."""

    @pytest.mark.parametrize('raw,expected', [
        (b'TITLE\x00\x00   ', 'TITLE'),
        (b'   TITLE\x00\x00', 'TITLE'),
        (b'\x00\x00   TITLE   \x00', 'TITLE'),
        (b'\x00' * 32, ''),
        (b' ' * 32, ''),
        (b'OASS run 3      ', 'OASS run 3'),
    ])
    def test_nuls_and_blanks_come_off_together(self, raw, expected):
        from uacpy.io._parsers import _decode_fortran_title
        assert _decode_fortran_title(raw) == expected


class TestOasesLayerRecordsCarryTheATDecksDigits:
    """The OASES bottom record writes speeds, attenuations and density at
    the six decimals the AT decks use, so one Environment gives OAST/OASR
    and Bellhop/Kraken the same seabed: a 1.4449 g/cm³ density and a
    0.0004 dB/λ attenuation reach the deck unrounded."""

    def test_the_halfspace_record_keeps_every_digit(self):
        from uacpy.io.oases_writer import _emit_bottom_layers
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1600.25,
                              density=1.4449, attenuation=0.0004))
        out = io.StringIO()
        _emit_bottom_layers(out, env, 100.0)
        cp, cs, ap, as_, rho = (float(v) for v in out.getvalue().split()[1:6])
        assert (cp, ap, rho) == (1600.25, 0.0004, 1.4449)

    def test_every_sediment_layer_record_keeps_every_digit(self):
        from uacpy.io.oases_writer import _emit_bottom_layers
        hs = BoundaryProperties(acoustic_type='half-space', sound_speed=1800.0,
                                density=2.0, attenuation=0.5)
        layer = SedimentLayer(thickness=5.0, sound_speed=1600.25,
                              shear_speed=100.125, density=1.4449,
                              attenuation=0.0004, shear_attenuation=0.0007)
        env = Environment(bathymetry=100.0, ssp=1500.0,
                          bottom=SeabedColumn(layers=[layer], halfspace=hs))
        out = io.StringIO()
        _emit_bottom_layers(out, env, 100.0)
        cp, cs, ap, as_, rho = (float(v) for v in
                                out.getvalue().splitlines()[0].split()[1:6])
        assert (cp, cs, ap, as_, rho) == (1600.25, 100.125, 0.0004, 0.0007,
                                          1.4449)

    def test_the_upper_halfspace_record_keeps_every_digit(self):
        from uacpy.io.oases_writer import _format_upper_halfspace
        ice = BoundaryProperties(acoustic_type='half-space',
                                 sound_speed=3500.25, shear_speed=1800.125,
                                 density=0.9171, attenuation=0.0004,
                                 shear_attenuation=0.0007)
        env = Environment(bathymetry=100.0, ssp=1500.0, surface=ice)
        cp, cs, ap, as_, rho = (float(v) for v in
                                _format_upper_halfspace(env).split()[1:6])
        assert (cp, cs, ap, as_, rho) == (3500.25, 1800.125, 0.0004, 0.0007,
                                          0.9171)


class TestOasesWritersRefuseARangeDependentEnvironment:
    """An OASES deck describes one horizontally stratified waveguide; the
    public writers refuse a range-dependent Environment rather than write
    its r = 0 column (a layered seabed would lose its layers)."""

    @staticmethod
    def _layered_range_dependent_env():
        from uacpy.core.bottom import Bottom
        granite = BoundaryProperties(acoustic_type='half-space',
                                     sound_speed=5750.0, shear_speed=3000.0,
                                     density=2.65, attenuation=0.1)
        column = SeabedColumn(
            layers=[SedimentLayer(thickness=8.0, sound_speed=1650.0,
                                  density=1.9, attenuation=0.8)],
            halfspace=granite)
        return Environment(bathymetry=100.0, ssp=1500.0,
                           bottom=Bottom(columns=[column, column],
                                         ranges=[0.0, 5000.0]))

    @pytest.mark.parametrize('writer', ['write_oast_input', 'write_oasn_input',
                                        'write_oasp_input', 'write_oasr_input'])
    def test_a_layered_range_dependent_seabed_is_refused(self, writer,
                                                          tmp_path):
        from uacpy.io import oases_writer
        env = self._layered_range_dependent_env()
        assert env.is_range_dependent
        src = uacpy.Source(depths=50.0, frequencies=100.0)
        rcv = uacpy.Receiver(depths=[50.0],
                             ranges=np.linspace(100.0, 2000.0, 10))
        with pytest.raises(ConfigurationError) as excinfo:
            getattr(oases_writer, writer)(tmp_path / 'deck.dat', env, src,
                                          rcv)
        assert excinfo.value.code == 'environment.range_dependent'
        assert not (tmp_path / 'deck.dat').exists()

    def test_a_range_dependent_profile_is_refused(self, tmp_path):
        from uacpy.io.oases_writer import write_oast_input
        ssp = uacpy.SoundSpeedProfile(
            depths=[0.0, 100.0],
            sound_speed=np.array([[1500.0, 1495.0], [1490.0, 1480.0]]),
            ranges=[0.0, 5000.0])
        env = Environment(bathymetry=100.0, ssp=ssp)
        src = uacpy.Source(depths=50.0, frequencies=100.0)
        rcv = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
        with pytest.raises(ConfigurationError) as excinfo:
            write_oast_input(tmp_path / 'deck.dat', env, src, rcv)
        assert excinfo.value.code == 'environment.range_dependent'
