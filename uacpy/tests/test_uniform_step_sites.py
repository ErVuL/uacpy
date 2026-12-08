"""Every uniformity test of an axis a transform or a deck sweep indexes
(the OASES decks, RAM's band, a TIME_SERIES band, the synthesis axis) reads
the one tolerance: an axis jittered between the default and a looser
constant is refused at 1e-6 and accepted once the constant is loosened."""
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core import _validate
from uacpy.core.exceptions import ConfigurationError
from uacpy.io import oases_writer

JITTER = 1e-4      # between UNIFORM_STEP_RTOL (1e-6) and the loosened 1e-3


def _jittered(start, step, n):
    axis = start + step * np.arange(n, dtype=float)
    axis[2] += JITTER * step
    return axis


def _freq_sweep():
    src = uacpy.Source(depths=[50.0], frequencies=_jittered(100.0, 10.0, 6))
    oases_writer.oases_frequency_sweep(src.frequencies, 'w')


def _range_axis():
    rx = uacpy.Receiver(depths=[50.0], ranges=_jittered(1000.0, 100.0, 6))
    oases_writer._oasp_range_axis('w', rx, None)


def _linear_sweep():
    oases_writer.oases_frequency_sweep(_jittered(100.0, 10.0, 6), 'OASR',
                                       argument='frequencies=')


def _log_sweep():
    freqs = np.geomspace(100.0, 1000.0, 6)
    freqs[2] *= 1.0 + JITTER
    oases_writer.oases_frequency_sweep(freqs, 'OASR', log_spaced=True)


def _angles(tmp_path):
    env = uacpy.Environment(name='u', bathymetry=100.0, ssp=1500.0)
    oases_writer.write_oasr_input(
        tmp_path / 'r.dat', env, uacpy.Source(depths=[10.0], frequencies=100.0),
        uacpy.Receiver(depths=[10.0], ranges=[100.0]),
        angles_deg=_jittered(10.0, 5.0, 6))


def _band_call():
    """A run's carriers whose Source lists a jittered band."""
    return (uacpy.Environment(name='u', bathymetry=100.0, ssp=1500.0),
            uacpy.Source(depths=[50.0], frequencies=_jittered(100.0, 10.0, 6)),
            uacpy.Receiver(depths=[30.0], ranges=[1000.0]))


def _ram_band():
    """mpiramS marches an (fc, Q, T) sweep, which needs a uniform band."""
    uacpy.RAM(verbose=False).validate_inputs(
        *_band_call(), run_mode=uacpy.RunMode.BROADBAND)


def _time_series_band():
    """An IFFT synthesis needs a uniform band; the pulse (0.05 s) fits the
    band's 1/Δf = 0.1 s record."""
    uacpy.Kraken(verbose=False).validate_inputs(
        *_band_call(), run_mode=uacpy.RunMode.TIME_SERIES,
        source_waveform=np.hanning(100), sample_rate=2000.0)


def _synthesis_axis():
    from uacpy.acoustic_signal.channel import uniform_frequency_step
    uniform_frequency_step(_jittered(100.0, 10.0, 6))


SITES = {'frequency sweep': _freq_sweep, 'range axis': _range_axis,
         'linear sweep': _linear_sweep,
         'log sweep': _log_sweep, 'OASR angles': _angles,
         'RAM band': _ram_band, 'TIME_SERIES band': _time_series_band,
         'synthesis axis': _synthesis_axis}
#: Each site's refusal code.
REFUSAL = {'frequency sweep': 'frequencies.not_equispaced',
           'range axis': 'receiver.ranges_not_uniform',
           'linear sweep': 'frequencies.not_equispaced',
           'log sweep': 'frequencies.not_log_spaced',
           'OASR angles': 'angles.not_uniform',
           'RAM band': 'frequencies.not_equispaced',
           'TIME_SERIES band': 'frequencies.not_equispaced',
           'synthesis axis': 'frequencies.not_equispaced'}
#: The sites reached through an engine's run, which builds the engine.
_ENGINE_SITES = ('RAM band', 'TIME_SERIES band')


def _call(site, tmp_path):
    fn = SITES[site]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(tmp_path) if site == 'OASR angles' else fn()


def test_the_tolerance_is_one_part_in_a_million():
    assert _validate.UNIFORM_STEP_RTOL == 1e-6


@pytest.mark.parametrize('site, code', [
    pytest.param(site, code, id=site,
                 marks=(pytest.mark.requires_binary,)
                 if site in _ENGINE_SITES else ())
    for site, code in sorted(REFUSAL.items())])
def test_each_site_follows_the_one_tolerance(site, code, tmp_path,
                                             monkeypatch):
    with pytest.raises(ConfigurationError) as excinfo:
        _call(site, tmp_path)
    assert excinfo.value.code == code
    monkeypatch.setattr(_validate, 'UNIFORM_STEP_RTOL', 1e-3)
    _call(site, tmp_path)


# ── the one decider ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('axis, uniform', [
    ([10.0, 20.0, 30.0], True),
    ([10.0, 20.0], True),
    ([10.0, 20.0, 31.0], False),
    ([30.0, 20.0, 10.0], False),
    ([10.0, 30.0, 20.0], False),
    ([10.0, 10.0, 10.0], False),
    ([10.0], False),
    ([[10.0, 20.0], [30.0, 40.0]], False),
    ([10.0, float('nan'), 30.0], False),
])
def test_one_predicate_says_what_a_uniform_ascending_axis_is(axis, uniform):
    """At least two values on one axis, a positive first step, and every
    other step equal to it (``steps_are_uniform``)."""
    assert _validate.is_uniform_ascending(axis) is uniform


class TestOneUniformStepDecider:
    """``steps_are_uniform`` decides "are these axis steps equal" for both
    transforms that ask it (``Field.to_transfer_function``'s time axis and
    ``uniform_frequency_step``'s frequency axis), at ``UNIFORM_STEP_RTOL``.
    The axes the package writes pass; an axis with a real step error is
    refused."""

    #: float64 ``arange`` time axis, 2**23 samples at 96 kHz: step jitter
    #: 1.16e-9 relative, which a 1e-9 tolerance refused.
    LONG_TIME = np.arange(2 ** 23) / 96000.0
    #: 3000 bins of 1/3 Hz from 10 Hz, printed ``%.12g`` as an AT deck writes
    #: them and read back: step jitter 2.0e-8 relative.
    DECK_FREQS = np.array([float('%.12g' % (10.0 + i / 3.0))
                           for i in range(3000)])

    @staticmethod
    def _jitter(axis):
        steps = np.diff(axis)
        return float(np.max(np.abs(steps - steps.mean())) / steps.mean())

    def test_the_constant(self):
        from uacpy.core._validate import UNIFORM_STEP_RTOL
        assert UNIFORM_STEP_RTOL == 1e-6

    def test_the_measured_axes_carry_the_jitter_they_were_measured_at(self):
        assert self._jitter(self.LONG_TIME) > 1e-9
        assert self._jitter(self.DECK_FREQS) > 1e-8

    def test_a_long_float64_time_axis_transforms(self):
        from uacpy.core.results import Field
        trace = Field(data=np.zeros(self.LONG_TIME.size),
                      coords={'time': self.LONG_TIME},
                      frequencies=1000.0, kind='pressure')
        H = trace.to_transfer_function()
        assert 'frequency' in H.coords

    def test_a_deck_printed_frequency_axis_has_one_step(self):
        from uacpy.acoustic_signal.channel import uniform_frequency_step
        assert uniform_frequency_step(self.DECK_FREQS) == pytest.approx(
            1.0 / 3.0, rel=1e-6)

    def test_a_time_axis_with_a_real_step_error_is_refused(self):
        t = np.arange(64) / 1000.0
        t[40:] += 1e-4 / 1000.0          # one step 1e-4 too long
        from uacpy.core.results import Field
        trace = Field(data=np.zeros(t.size), coords={'time': t},
                      frequencies=100.0, kind='pressure')
        with pytest.raises(ConfigurationError, match='not uniformly spaced'):
            trace.to_transfer_function()

    def test_a_frequency_axis_with_a_real_step_error_is_refused(self):
        from uacpy.acoustic_signal.channel import uniform_frequency_step
        f = np.arange(64) * 0.5 + 10.0
        f[40:] += 1e-4 * 0.5
        with pytest.raises(ConfigurationError, match='uniformly spaced'):
            uniform_frequency_step(f)
