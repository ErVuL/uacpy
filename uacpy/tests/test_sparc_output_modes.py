"""Tests for SPARC's run mode and output mode.

SPARC is a time-domain code: it marches a pulse and its product is ``p(t)``.
Extracting CW transmission loss from that pulse is not quantitative — ``sparc.f90:313`` sets ``Atten = 0`` so the wavenumber
sum has no contour offset to move it off the real-axis modal poles (Scooter
uses ``Atten = Deltak``, ``scooter.f90:129``); ``Nk`` is sized across the whole
pulse band so only a fraction of the samples land in the analysis frequency's
window; and the default ``pulse_type='PN+B'`` band-pass is per-wavenumber while
``rts_to_pressure`` deconvolves a single scalar ``S(omega0)``. Measured on a
guide with exactly one propagating mode — where the exact TL is smooth and
monotone — SPARC shows 2.4 dB median error with 13 dB excursions against
Scooter's 0.07 dB, and converges under no grid setting.

``RunMode.COHERENT_TL`` is therefore withdrawn. ``output_mode`` is **not** a CW
concept: ``sparc.f90:579-609`` shows ``TopOpt(5:5)`` selecting three
*time-domain* outputs — ``'R'`` = RTS (horizontal array, uacpy's
``'horizontal'``), ``'D'`` = RTS (vertical array, ``RTSrz(ir,Itout)``,
``'vertical'``), ``'S'`` = snapshot (``'snapshot'``). The two arrays both
return received time series. The snapshot writes a wavenumber-domain Green's
function
(``Green(Itout, irz, ik)``); ``doc/sparc.htm`` says FIELDS must be run
afterwards to turn it into a pressure field, which uacpy does in-tree with one
inverse Hankel transform per output time. All three modes return received time
series and are cross-checked against each other here.
"""

import contextlib
import struct
from pathlib import Path

import pytest
import warnings

import numpy as np

from uacpy import Environment, Source, Receiver, BoundaryProperties
from uacpy import Field
from uacpy.core.exceptions import (
    ConfigurationError, FileFormatError, UnsupportedFeatureError,
)
from uacpy.io.grn_reader import read_grn_file
from uacpy.models import SPARC
from uacpy.core.run_settings import RunMode


@pytest.fixture
def sparc_simple_env():
    """Isovelocity environment configured for SPARC (vacuum bottom).

    Distinct name from the conftest ``simple_env`` so SPARC's vacuum-bottom
    requirement does not shadow the shared half-space fixture.
    """
    return Environment(
        name="Test Environment",
        bathymetry=100.0,
        ssp=1500.0,
        bottom=BoundaryProperties(acoustic_type='vacuum'),
    )


@pytest.fixture
def source_50hz():
    return Source(depths=50.0, frequencies=50.0)


@pytest.fixture
def source_25hz():
    """The Source of the tests that launch the binary: the march costs
    about f**3, and none of them reads a level that depends on the
    frequency."""
    return Source(depths=50.0, frequencies=25.0)


@pytest.fixture
def receiver_grid():
    return Receiver(depths=np.array([30.0, 50.0, 70.0]),
                    ranges=np.linspace(100, 1000, 10))


class TestSPARCRunModeSurface:
    """What SPARC advertises must be what it delivers."""

    def test_time_series_is_the_only_supported_mode(self):
        assert SPARC.spec.modes == (RunMode.TIME_SERIES,)

    @pytest.mark.requires_binary
    def test_time_series_is_the_default(self, sparc_simple_env, source_50hz,
                                        receiver_grid):
        m = SPARC(verbose=False)
        assert m._default_run_mode() == RunMode.TIME_SERIES
        assert m.run_settings(sparc_simple_env, source_50hz,
                              receiver_grid).run_mode == RunMode.TIME_SERIES

    @pytest.mark.requires_binary
    def test_coherent_tl_is_refused_with_a_usable_alternative(
            self, sparc_simple_env, source_50hz, receiver_grid):
        model = SPARC(verbose=False)
        for call in (model.run, model.run_settings, model.validate_inputs):
            with pytest.raises(UnsupportedFeatureError,
                               match='does not support: RunMode.COHERENT_TL'
                               ) as ei:
                call(sparc_simple_env, source_50hz, receiver_grid,
                     run_mode=RunMode.COHERENT_TL)
            assert 'Scooter' in str(ei.value) and 'Kraken' in str(ei.value)


class TestSPARCOutputMode:
    """'horizontal' and 'vertical' are both received time series."""

    def test_unknown_output_mode_is_rejected(self):
        with pytest.raises(ConfigurationError) as excinfo:
            SPARC(verbose=False, output_mode='Z')
        assert excinfo.value.code == 'choice.unknown'

    @pytest.mark.requires_binary
    def test_vertical_array_returns_a_time_series(self, sparc_simple_env,
                                                  source_25hz):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            res = SPARC(verbose=False, output_mode='vertical').run(
                sparc_simple_env, source_25hz,
                Receiver(depths=np.array([30.0, 50.0, 70.0]),
                         ranges=np.array([300.0])))
        assert isinstance(res, Field)
        assert 'time' in res.coords
        assert res.data.shape == (3, 1, len(res.coords['time']))
        assert np.all(np.isfinite(res.data)) and np.any(res.data != 0)

    @pytest.mark.requires_binary
    def test_vertical_and_horizontal_report_the_same_field(
            self, sparc_simple_env, source_25hz):
        """``Scooter/sparc.f90:292`` scales 'D' (vertical) by 1/sqrt(pi*Rr)
        where 'R' (horizontal) carries 1/sqrt(r), so without a sqrt(pi)
        correction the vertical array reads 1/sqrt(pi) = 0.5642 of the horizontal one for the identical
        field. The 5% bound is set an order of magnitude below that 43.6%
        signature, so it catches a dropped or doubled sqrt(pi) while leaving
        room for the two paths' differing time interpolation.
        """
        import warnings as _w
        depths = np.array([30.0, 50.0, 70.0])
        rng = np.array([750.0])
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            d = np.asarray(SPARC(verbose=False, output_mode='vertical').run(
                sparc_simple_env, source_25hz,
                Receiver(depths=depths, ranges=rng)).data)
            r = np.asarray(SPARC(verbose=False, output_mode='horizontal').run(
                sparc_simple_env, source_25hz,
                Receiver(depths=depths, ranges=rng)).data)
        for i in range(len(depths)):
            peak_r = np.abs(r[i, 0]).max()
            assert np.abs(d[i, 0]).max() / peak_r == pytest.approx(1.0, abs=0.05)
            assert np.abs(d[i, 0] - r[i, 0]).max() / peak_r < 0.05

    @pytest.mark.requires_binary
    def test_horizontal_mode_returns_a_time_series(
            self, sparc_simple_env, source_25hz):
        import warnings as _w
        rcv = Receiver(depths=np.array([30.0, 50.0]),
                       ranges=np.array([300.0]))
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            res = SPARC(verbose=False, output_mode='horizontal').run(
                sparc_simple_env, source_25hz, rcv)
        assert isinstance(res, Field)
        assert 'time' in res.coords, f"expected a time axis; got {list(res.coords)}"
        assert np.all(np.isfinite(res.data))
        assert np.any(res.data != 0)


@pytest.mark.requires_binary
class TestSPARCEnvironmentHandling:
    """Behaviour that is independent of the withdrawn CW path."""

    def test_halfspace_bottom_is_refused_before_any_launch(
            self, source_50hz, monkeypatch):
        """SPARC's deck supports only vacuum / rigid floors, so a half-space
        raises ConfigurationError instead of being replaced by a rigid one,
        and no binary is launched."""
        env = Environment(
            name='hs', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=1.8,
                                      attenuation=0.5))
        m = SPARC(verbose=False)
        monkeypatch.setattr(
            m, "_run_sparc",
            lambda *a, **k: pytest.fail("binary launched for a half-space"))
        with pytest.raises(ConfigurationError, match="half-space"):
            m.run(env, source_50hz,
                  Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])))

    def test_a_depth_axis_past_a_pinned_cap_raises_before_any_launch(
            self, sparc_simple_env, source_50hz, monkeypatch):
        """``output_mode='horizontal'`` runs one subprocess per receiver depth; a
        depth axis past the caller's ``max_launches`` raises
        ``UnsupportedFeatureError`` before any binary is launched."""
        m = SPARC(verbose=False, output_mode='horizontal', max_launches=20)
        monkeypatch.setattr(
            m, "_run_sparc",
            lambda *a, **k: pytest.fail("binary launched before the "
                                        "max_launches cap fired"))
        with pytest.raises(UnsupportedFeatureError, match='max_launches'):
            m.run(sparc_simple_env, source_50hz,
                  Receiver(depths=np.linspace(10.0, 90.0, 21),
                           ranges=np.array([1000.0])))

    def test_a_range_axis_past_a_pinned_cap_raises_before_any_launch(
            self, sparc_simple_env, source_50hz, monkeypatch):
        """``'vertical'`` loops the binary per receiver range; the same pinned cap
        guards that axis."""
        m = SPARC(verbose=False, output_mode='vertical', max_launches=20)
        monkeypatch.setattr(
            m, "_run_sparc",
            lambda *a, **k: pytest.fail("binary launched before the "
                                        "max_launches cap fired"))
        with pytest.raises(UnsupportedFeatureError, match='max_launches'):
            m.run(sparc_simple_env, source_50hz,
                  Receiver(depths=np.array([50.0]),
                           ranges=np.linspace(100.0, 2100.0, 21)))

    @pytest.mark.parametrize('output_mode, axis', [
        ('horizontal', dict(depths=np.linspace(10.0, 90.0, 21),
                   ranges=np.array([1000.0]))),
        ('vertical', dict(depths=np.array([50.0]),
                   ranges=np.linspace(100.0, 2100.0, 21)))])
    def test_no_cap_by_default(self, sparc_simple_env, source_50hz,
                               output_mode, axis):
        """Unset, max_launches caps nothing: 21 launches are planned."""
        m = SPARC(verbose=False, output_mode=output_mode)
        assert m.max_launches is None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings = m.run_settings(sparc_simple_env, source_50hz,
                                      Receiver(**axis), RunMode.TIME_SERIES)
        assert len(settings.engine.run_bases) == 21

    @pytest.mark.requires_binary
    def test_one_binary_run_per_receiver_range_in_vertical_mode(
            self, sparc_simple_env, source_25hz, monkeypatch):
        """The vertical path loops the binary once per range and records the
        loop count in the result metadata."""
        import warnings as _w
        m = SPARC(verbose=False, output_mode='vertical')
        calls = {'n': 0}
        original = m._run_sparc

        def counting(*args, **kwargs):
            calls['n'] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(m, "_run_sparc", counting)
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            res = m.run(sparc_simple_env, source_25hz,
                        Receiver(depths=np.array([50.0]),
                                 ranges=np.array([200.0, 300.0, 400.0])))
        assert calls['n'] == 3, f"expected one run per range, got {calls['n']}"
        assert res.data.shape[1] == 3

    @pytest.mark.requires_binary
    def test_one_binary_run_per_receiver_depth(self, sparc_simple_env,
                                               source_25hz, monkeypatch):
        """The horizontal path loops the binary once per depth; a pinned
        max_launches caps that loop."""
        import warnings as _w
        m = SPARC(verbose=False)
        calls = {'n': 0}
        original = m._run_sparc

        def counting(*args, **kwargs):
            calls['n'] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(m, "_run_sparc", counting)
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            m.run(sparc_simple_env, source_25hz,
                  Receiver(depths=np.array([30.0, 50.0, 70.0]),
                           ranges=np.array([300.0])))
        assert calls['n'] == 3, f"expected one run per depth, got {calls['n']}"


@pytest.mark.requires_binary
class TestSPARCSnapshot:
    """``output_mode='snapshot'`` — the whole field at each output time.

    SPARC writes the wavenumber-domain field per output time; the inverse
    Hankel transform per time recovers ``p(z, r, t)`` on the receiver grid in
    a *single* binary run, where 'horizontal' / 'vertical' loop per depth /
    per range.
    """

    @staticmethod
    def _env():
        return Environment(bathymetry=100.0, ssp=1500.0,
                           bottom=BoundaryProperties(acoustic_type='vacuum'))

    def test_snapshot_returns_the_full_grid_in_one_run(self):
        import warnings as _w
        depths = np.array([30.0, 50.0, 70.0])
        rngs = np.linspace(200.0, 500.0, 4)
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            res = SPARC(verbose=False, output_mode='snapshot').run(
                self._env(), Source(depths=50.0, frequencies=25.0),
                Receiver(depths=depths, ranges=rngs))
        assert set(res.coords) == {'depth', 'range', 'time'}
        assert res.data.shape == (3, 4, len(res.coords['time']))
        assert np.all(np.isfinite(res.data)) and np.any(res.data != 0)

    def test_snapshot_matches_the_horizontal_array(self):
        """Same field by a different route: the snapshot Hankel-transforms the
        wavenumber field while 'horizontal' uses sparc.f90's own range
        synthesis. The conventions differ by exactly -2*sqrt(pi) (measured
        signed ratio -3.5449, std 0.0000), which the transform undoes. As in
        the 'vertical'-vs-'horizontal' check, 5% sits far below the factor a mis-applied convention would
        leave behind."""
        import warnings as _w
        depths = np.array([30.0, 50.0])
        rngs = np.array([500.0, 750.0])
        src = Source(depths=50.0, frequencies=25.0)
        rcv = Receiver(depths=depths, ranges=rngs)
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            S = np.asarray(SPARC(verbose=False, output_mode='snapshot').run(
                self._env(), src, rcv).data)
            R = np.asarray(SPARC(verbose=False, output_mode='horizontal').run(
                self._env(), src, rcv).data)
        for i in range(len(depths)):
            for j in range(len(rngs)):
                peak = np.abs(R[i, j]).max()
                # Arrival timing must agree bin-for-bin.
                assert np.argmax(np.abs(S[i, j])) == np.argmax(np.abs(R[i, j]))
                assert np.abs(S[i, j] - R[i, j]).max() / peak < 0.05


# ── the snapshot's one DFT row ──────────────────────────────────────────────
#
# `GreensFunction.snapshot_to_field` keeps one DFT row without transforming
# the rest.
# `np.fft.fft(cube, axis=0)[f_idx]` transforms every one of the `nt`
# frequencies and keeps one — 5.1x the cube in peak RSS, ~17 GB on a
# 512 x 200 x 4096 snapshot, for an (nrd, nk) slab. The row is a contraction
# against `exp(-2i pi f_idx n / nt)`, so what is pinned below is the equality,
# not the saving.
#
# The two branches of the row are NOT entitled to the same precision, and
# that is the trap here. `np.fft.fft` on a complex64 cube is a
# single-precision transform, so the rectangular branch trades round-off for
# round-off; but `G * win[:, None, None]` with a float64 window promotes the
# cube first, so the windowed branch is a DOUBLE-precision transform today and
# a single-precision contraction there would be an accuracy regression rather
# than an equivalent.


def _rel(ref, got):
    ref = np.asarray(ref, np.complex128)
    got = np.asarray(got, np.complex128)
    denom = np.linalg.norm(ref)
    return float(np.linalg.norm(ref - got) / denom) if denom else 0.0


def _full_fft_row(G, f_idx, win=None):
    """The full-transform expression the one-frequency kernel stands in for,
    kept here as the reference."""
    if win is None:
        return np.fft.fft(G, axis=0)[f_idx, :, :]
    return np.fft.fft(G * win[:, np.newaxis, np.newaxis], axis=0)[f_idx, :, :]


def _dft_row(G, f_idx, win=None):
    """Row ``f_idx`` of the transform along axis 0 through the package's
    one-frequency kernel: sample times ``n`` at ``f_idx / nt`` cycles per
    sample."""
    from uacpy.core._fourier import dtft_at
    nt = np.shape(G)[0]
    return dtft_at(G, np.arange(nt), f_idx / nt, window=win)


class TestSparcSnapshotKeepsOneDftRowWithoutTheOthers:
    """Row against full transform, on the bins that bracket the axis: DC, a
    quarter in, the Nyquist bin and the last one."""

    @staticmethod
    def _cube(nt=64, nrd=5, nk=32, seed=0):
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((nt, nrd, nk)) +
                1j * rng.standard_normal((nt, nrd, nk))).astype(np.complex64)

    @staticmethod
    def _bins(nt):
        return (0, nt // 4, nt // 2, nt - 1)

    def test_the_rectangular_row_matches_the_full_single_precision_fft(self):
        G = self._cube()
        for f_idx in self._bins(G.shape[0]):
            ref = _full_fft_row(G, f_idx)
            got = _dft_row(G, f_idx)
            assert got.dtype == ref.dtype == np.complex64
            assert got.shape == ref.shape
            assert _rel(ref, got) < 1e-6

    def test_the_windowed_row_holds_the_double_precision_the_upcast_gives_it(
            self):
        G = self._cube()
        win = np.hanning(G.shape[0])
        for f_idx in self._bins(G.shape[0]):
            ref = _full_fft_row(G, f_idx, win)
            got = _dft_row(G, f_idx, win)
            assert got.dtype == ref.dtype == np.complex128
            assert _rel(ref, got) < 1e-12

    def test_a_single_precision_kernel_would_lose_five_decades_there(self):
        # Why the windowed path carries a complex128 kernel: contracting in
        # single precision is ~1e-7, five orders coarser than the transform it
        # stands in for. Correct for the rectangular branch, a regression here.
        G = self._cube()
        nt = G.shape[0]
        win = np.hanning(nt)
        kernel = np.exp(-2j * np.pi * (nt // 3) * np.arange(nt) / nt) * win
        ref = _full_fft_row(G, nt // 3, win)
        single = np.tensordot(kernel.astype(np.complex64), G, axes=1)
        assert _rel(ref, single) > 1e-8

    def test_chunking_the_wavenumber_axis_leaves_the_row_unchanged(self):
        # nk past the internal 4e6-element block, so the windowed path takes
        # more than one chunk and the block arithmetic is exercised.
        G = self._cube(nt=64, nrd=8, nk=9000, seed=1)
        assert G.shape[0] * G.shape[1] * G.shape[2] > 4_000_000
        win = np.hanning(G.shape[0])
        f_idx = 21
        np.testing.assert_allclose(
            _dft_row(G, f_idx, win), _full_fft_row(G, f_idx, win),
            rtol=1e-12, atol=1e-12)

    def test_a_double_precision_cube_stays_in_double_precision(self):
        G = self._cube().astype(np.complex128)
        ref = _full_fft_row(G, 9)
        got = _dft_row(G, 9)
        assert got.dtype == ref.dtype == np.complex128
        assert _rel(ref, got) < 1e-13


def _direct_dtft_row(G, f_idx, win=None):
    """The transform at (possibly fractional) bin ``f_idx`` as a plain sum
    over the time axis — the reference for an off-bin row."""
    G = np.asarray(G)
    nt = G.shape[0]
    kernel = np.exp(-2j * np.pi * float(f_idx) * np.arange(nt) / nt)
    if win is not None:
        kernel = kernel * win
    kernel = kernel.reshape((nt,) + (1,) * (G.ndim - 1))
    return np.sum(G.astype(np.complex128) * kernel, axis=0)


def _direct_dtft(data, times, frequency, *, window=None, axis=0):
    """``dtft_at`` as a plain summed transform on the given times — the
    reference the end-to-end route is compared with."""
    x = np.moveaxis(np.asarray(data), axis, 0).astype(np.complex128)
    t = np.asarray(times, dtype=float)
    kernel = np.exp(-2j * np.pi * float(frequency) * t)
    if window is not None:
        kernel = kernel * window
    return np.sum(x * kernel.reshape((t.size,) + (1,) * (x.ndim - 1)), axis=0)



def _uniform_k_phase_speeds(c_hi, c_lo, nk, freq):
    """Phase speeds ``c_hi`` down to ``c_lo`` whose wavenumbers at ``freq``
    are uniform, as the Hankel transform requires: SPARC's and SCOOTER's own
    grid (``scooter.f90:77-79``)."""
    omega = 2.0 * np.pi * freq
    return omega / np.linspace(omega / c_hi, omega / c_lo, nk)

class TestSparcSnapshotFieldIsUnchangedByTheRowContraction:
    """End to end: the same snapshot through ``snapshot_to_field`` with
    the row contraction and with a plain summed transform at the same
    (off-bin) position, including the ``/S(f0)`` deconvolution, the
    ``2/sum(win)`` estimator scale and the Hankel transform that follow it.
    """

    @staticmethod
    def _grn(nt=64, nrd=6, nk=48, freq=25.0, seed=3):
        from uacpy.core.results import GreensFunction
        rng = np.random.default_rng(seed)
        return GreensFunction(
            data=(rng.standard_normal((nt, 1, nrd, nk)) +
                    1j * rng.standard_normal((nt, 1, nrd, nk))
                    ).astype(np.complex64),
            phase_speeds=_uniform_k_phase_speeds(2500.0, 1400.0, nk, freq),
            receiver_depths=np.linspace(10.0, 200.0, nrd),
            source_depths=[20.0], frequencies=freq,
            times=np.arange(nt) / (200.0 * freq),       # output TIMES
            title='SPARC-  synthetic snapshot', model='SPARC')

    @staticmethod
    def _field(grn, ranges, normalize, pulse_type):
        from uacpy.acoustic_signal.generate import sparc_pulse
        waveform = (None if pulse_type is None else
                    sparc_pulse(grn.times, 25.0, pulse_type)[0])
        # normalize=None always announces its uncalibrated level.
        ctx = (pytest.warns(UserWarning, match='RAW field')
               if normalize is None else contextlib.nullcontext())
        with ctx:
            return grn.snapshot_to_field(
                ranges, frequency=25.0, normalize=normalize,
                source_waveform=waveform)

    @pytest.mark.parametrize('normalize,pulse_type', [('source', 'R'),
                                                      (None, None)])
    def test_the_field_matches_the_full_fft_route(self, monkeypatch,
                                                  normalize, pulse_type):
        import uacpy.core.acoustics.wavenumber as wn
        grn = self._grn()
        ranges = np.linspace(200.0, 5000.0, 12)
        new = self._field(grn, ranges, normalize, pulse_type)
        monkeypatch.setattr(wn, 'dtft_at', _direct_dtft)
        ref = self._field(grn, ranges, normalize, pulse_type)
        # Single precision on the rectangular branch, double on the windowed
        # one — the same split the row helper is pinned to above.
        tol = 1e-6 if normalize == 'source' else 1e-12
        assert _rel(ref.data, new.data) < tol

    def test_a_fractional_row_is_the_transform_between_the_bins(self):
        G = self._grn().data[:, 0].astype(np.complex128)
        win = np.hanning(G.shape[0])
        for f_idx in (0.32, 7.5, 31.9):
            assert _rel(_direct_dtft_row(G, f_idx), _dft_row(G, f_idx)) < 1e-12
            assert _rel(_direct_dtft_row(G, f_idx, win),
                        _dft_row(G, f_idx, win)) < 1e-12


class TestSparcSnapshotIsEvaluatedAtTheSourceFrequency:
    """The calibrated snapshot field is the transfer function AT
    ``frequency``, not at the nearest DFT bin. A two-path channel
    ``h(f) = a + b·e^{-2πifτ}`` separates the two: a constant channel is
    exact at any bin by construction, so it cannot show the difference."""

    DT, NT, F0, DELAY = 1.0 / 5000.0, 510, 250.0, 40   # f0 at bin 25.5

    def _grn(self, G):
        from uacpy.core.results import GreensFunction
        nrd, nk = G.shape[1], G.shape[2]
        return GreensFunction(
            data=G[:, None].astype(np.complex128),
            phase_speeds=_uniform_k_phase_speeds(2500.0, 1400.0, nk,
                                               self.F0),
            receiver_depths=np.linspace(10.0, 100.0, nrd),
            source_depths=[20.0], frequencies=self.F0,
            times=np.arange(self.NT) * self.DT,
            title='SPARC-  two-path snapshot', model='SPARC')

    def test_the_two_path_field_is_the_transfer_function_at_f0(self):
        from uacpy.acoustic_signal.generate import sparc_pulse
        t = np.arange(self.NT) * self.DT
        s, _ = sparc_pulse(t, self.F0, 'H')
        a, b = 1.0, 0.6 - 0.3j
        delayed = np.concatenate([np.zeros(self.DELAY), s[:-self.DELAY]])
        rng = np.random.default_rng(5)
        c = rng.standard_normal((3, 16)) + 1j * rng.standard_normal((3, 16))
        two_path = (a * s + b * delayed)[:, None, None] * c
        h_f0 = a + b * np.exp(-2j * np.pi * self.F0 * self.DELAY * self.DT)
        one_path = (h_f0 * s)[:, None, None] * c
        ranges = np.array([100.0, 200.0, 300.0])
        got = self._grn(two_path).snapshot_to_field(ranges, frequency=self.F0,
                                                    source_waveform=s)
        ref = self._grn(one_path).snapshot_to_field(ranges, frequency=self.F0,
                                                    source_waveform=s)
        assert _rel(ref.data, got.data) < 1e-9


def _write_grn(path, *, title, nsd, nfreq=2, nrd=1, nk=4):
    """A minimal well-formed ``.grn`` with ``nsd`` source depths.

    Built by hand rather than by running a binary: the point under test is how
    the reader responds to a header, and fabricating one reaches the check
    without a Fortran run. Layout follows ``RWSHDFile.f90`` — record 1 carries
    ``recl`` (in 4-byte words) and the 80-char title, record 3 the seven
    counts, record 10 the phase-speed vector, and the Green's-function slabs
    follow from record 11.
    """
    recl = 41                       # words; the file's own floor
    record_bytes = recl * 4
    buf = bytearray()

    def record(payload):
        assert len(payload) <= record_bytes, (len(payload), record_bytes)
        buf.extend(payload.ljust(record_bytes, b'\x00'))

    record(struct.pack('<i', recl) + title.encode().ljust(80, b' '))
    record(b'Green'.ljust(10, b' '))
    record(struct.pack('<7i', nfreq, 1, 1, 1, nsd, nrd, nk)
           + struct.pack('<dd', 100.0, 0.0))
    record(np.arange(nfreq, dtype='<f8').tobytes())        # freqVec / times
    record(np.zeros(1, dtype='<f8').tobytes())             # theta
    record(np.zeros(1, dtype='<f4').tobytes())             # Sx
    record(np.zeros(1, dtype='<f4').tobytes())             # Sy
    record(np.zeros(max(nsd, 1), dtype='<f4').tobytes())   # Sz
    record(np.zeros(nrd, dtype='<f4').tobytes())           # Rz
    record(np.full(nk, 1500.0, dtype='<f8').tobytes())     # cVec
    for _ in range(nfreq * nsd * nrd):
        record(np.zeros(2 * nk, dtype='<f4').tobytes())

    Path(path).write_bytes(bytes(buf))


class TestSparcSnapshotTakesOneSourceDepth:
    """``sparc.f90:286-287`` indexes a snapshot as ``iG = (Itout-1)*NRz + ir``
    — output time stands in for the frequency axis (``WriteHeaderSparc`` sets
    ``Nfreq = Ntout``, sparc.f90:318-320) and there is no source-depth factor,
    because a snapshot's ``Green`` carries no source-depth axis.
    ``WriteHeaderSparc`` never rewrites ``Pos%NSz``, though, so the header
    still reports whatever the deck asked for.

    ``SPARC.run`` refuses a multi-depth Source, which is what keeps the
    reader's sequential walk correct; this pins the reader's own half of that
    coupling, so relaxing the guard upstream cannot silently mis-shape a field.
    Without the check the walk would read time slot 2's slabs into time slot
    1's second source before running off the end of the file.
    """

    def test_a_single_source_depth_snapshot_reads(self, tmp_path):
        path = tmp_path / 'ok.grn'
        _write_grn(path, title='SPARC-   snapshot', nsd=1)
        out = read_grn_file(str(path))
        assert out.is_snapshot is True
        assert out.data.shape == (2, 1, 1, 4)

    def test_a_multi_source_depth_snapshot_is_refused(self, tmp_path):
        path = tmp_path / 'bad.grn'
        _write_grn(path, title='SPARC-   snapshot', nsd=2)
        with pytest.raises(FileFormatError, match='NSz=2'):
            read_grn_file(str(path))

    def test_a_scooter_header_may_carry_several_source_depths(self, tmp_path):
        # SCOOTER's records DO carry the NSz factor (scooter.f90:588), so the
        # same header is legal there and must keep working.
        path = tmp_path / 'scooter.grn'
        _write_grn(path, title='SCOOTER- test', nsd=2)
        out = read_grn_file(str(path))
        assert out.is_snapshot is False
        assert out.data.shape == (2, 2, 1, 4)


def _write_sparc_grn(path, *, title, nfreq=3, nsd=1, nrd=1, nk=4):
    """A minimal well-formed ``.grn`` in the ``RWSHDFile.f90`` layout.

    Record 1 carries ``recl`` (in 4-byte words) and the 80-char title,
    record 3 the seven counts, record 10 the phase-speed vector, and the
    Green's-function slabs follow from record 11. The title's prefix is what
    marks a SPARC snapshot, so it is the parameter under test.
    """
    recl = 41
    record_bytes = recl * 4
    buf = bytearray()

    def record(payload):
        assert len(payload) <= record_bytes, (len(payload), record_bytes)
        buf.extend(payload.ljust(record_bytes, b'\x00'))

    record(struct.pack('<i', recl) + title.encode().ljust(80, b' '))
    record(b'Green'.ljust(10, b' '))
    record(struct.pack('<7i', nfreq, 1, 1, 1, nsd, nrd, nk)
           + struct.pack('<dd', 100.0, 0.0))
    record(np.arange(1, nfreq + 1, dtype='<f8').tobytes())   # freqVec / times
    record(np.zeros(1, dtype='<f8').tobytes())               # theta
    record(np.zeros(1, dtype='<f4').tobytes())               # Sx
    record(np.zeros(1, dtype='<f4').tobytes())               # Sy
    record(np.zeros(max(nsd, 1), dtype='<f4').tobytes())     # Sz
    record(np.zeros(nrd, dtype='<f4').tobytes())             # Rz
    # cVec: the phase speeds of a uniform, ascending k grid, as SCOOTER
    # writes it (k = omega / c, so 1/c is uniform).
    record((1.0 / np.linspace(1.0 / 2000.0, 1.0 / 1500.0, nk))
           .astype('<f8').tobytes())
    for _ in range(nfreq * nsd * nrd):
        record(np.zeros(2 * nk, dtype='<f4').tobytes())

    Path(path).write_bytes(bytes(buf))


class TestBroadbandTransformRefusesASparcSnapshot:
    """``WriteHeaderSparc`` puts the output TIME vector in the ``.grn``'s
    frequency slot (``sparc.f90:317-319``), so transforming a snapshot as a
    multi-frequency Green's function labels seconds as hertz and reports a
    ``fc`` that is a time. The two snapshot transforms already
    refuse a non-SPARC ``.grn``; this is the same guard the other way round."""

    def test_a_sparc_grn_names_the_two_snapshot_transforms(self, tmp_path):
        path = tmp_path / 'snap.grn'
        _write_sparc_grn(path, title='SPARC-   snapshot')
        grn = read_grn_file(str(path))
        assert grn.is_snapshot is True
        with pytest.raises(ConfigurationError,
                           match='snapshot_to_time_field'):
            grn.to_transfer_function(np.array([1000.0]))

    def test_a_scooter_grn_transforms_onto_its_frequency_axis(self, tmp_path):
        path = tmp_path / 'broad.grn'
        _write_sparc_grn(path, title='SCOOTER- broadband')
        grn = read_grn_file(str(path))
        field = grn.to_transfer_function(np.array([1000.0]))
        assert np.array_equal(field.coords['frequency'], [1.0, 2.0, 3.0])
        assert np.array_equal(grn.frequencies, [1.0, 2.0, 3.0])
        assert grn.times is None
        assert (grn.model, grn.backend) == ('', 'scooter')

    def test_a_sparc_grn_carries_its_times_and_its_source_frequency(
            self, tmp_path):
        # A snapshot's record-4 vector holds output times (sparc.f90:320);
        # the header's freq0 is its one frequency.
        path = tmp_path / 'snap.grn'
        _write_sparc_grn(path, title='SPARC-   snapshot')
        grn = read_grn_file(str(path))
        assert np.array_equal(grn.times, [1.0, 2.0, 3.0])
        assert np.array_equal(grn.frequencies, [100.0])
        # A file, not a model run: model is empty, as on every uacpy.io
        # reader; backend is the solver its title records.
        assert (grn.model, grn.backend) == ('', 'sparc')
