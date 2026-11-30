"""Acoustic intensity on a :class:`~uacpy.core.results.VectorField`:
:meth:`~uacpy.core.results.VectorField.intensity` (the active intensity, per
bin or band-averaged on a spectrum, instantaneous or time-averaged on
traces) and :meth:`~uacpy.core.results.VectorField.reactive_intensity`.

The complex intensity of a harmonic field is ``C = ½·p·conj(v)`` with
peak-amplitude phasors in uacpy's ``exp(+iωt)`` convention: the active
intensity is ``Re C`` and the reactive intensity ``Im C``. Each closed form
below is checked on the velocity :meth:`Field.particle_velocity` derives,
within the stencil's own error at the spacing used: a central difference
reads ``sin(kh)/(kh)`` of a wave's gradient, ``(kh)²/6`` low, and the
intensity, linear in ``v``, carries that error times ``½·|p|``.
"""

import inspect
from unittest import mock

import numpy as np
import pytest

import uacpy
from uacpy.acoustics import complex_intensity, instantaneous_intensity
from uacpy.analytic import free_field, ideal_waveguide, lloyd_mirror
from uacpy.core.exceptions import (ConfigurationError, NumericsWarning,
                                   ValidityWarning)
from uacpy.core.results import Field, PhaseReference, VectorField
from uacpy.core.results import vector as vector_module

#: Water sound speed (m/s).
C = 1500.0


def _deep_water():
    """Isovelocity water far deeper than every grid it is used with, so the
    whole grid is one medium at the water's density."""
    return uacpy.Environment(bathymetry=5000.0, ssp=C)


#: The water's density as the physics reads it (kg/m³).
RHO = 1000.0 * _deep_water().water_density


def _source(depths=(40.0,), frequencies=(1000.0,)):
    return uacpy.Source(depths=list(depths), frequencies=list(frequencies))


def _stencilled(sensors, frequency, fraction):
    """``sensors`` within the five-point stencil of spacing
    λ/``fraction`` at ``frequency``, and that spacing."""
    h = C / frequency / fraction
    return (sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h),
            h)


#: The band of the broadband vector: Δf = 5 Hz, a 0.2 s record at 2 kHz.
FS, DF = 2000.0, 5.0
BAND = np.arange(80.0, 120.0 + DF / 2, DF)


def _broadband_velocity(source_depths=(20.0,)):
    """The free field of a source over :data:`BAND` on a λ/50 stencil about
    2 × 3 sensors, and the velocity derived on it at the sensors."""
    sensors = uacpy.Receiver(depths=[30.0, 55.0],
                             ranges=[900.0, 1000.0, 1100.0])
    grid, _ = _stencilled(sensors, BAND.max(), 50.0)
    pressure = free_field(_source(source_depths, BAND), grid, sound_speed=C)
    return pressure.particle_velocity(_deep_water(), receiver=sensors)


def _tone_traces(vf, f0=100.0):
    """The traces of a unit cosine tone of ``f0`` Hz (on a bin of the band)
    as long as the record, 20 periods: periodic on it, so every sample is
    the steady state ``Re(V·e^{iωt})`` of each part's phasor at that bin.
    The record starts 5.12 periods in, so the clock phase moves across it."""
    tone = np.cos(2 * np.pi * f0 * np.arange(int(FS / DF)) / FS)
    # Its spectrum, on a finer grid than the band's, has the sidelobes of a
    # cut tone, which the band cuts.
    with pytest.warns(NumericsWarning, match='cuts the source waveform'):
        return vf.synthesize_time_series(source_waveform=tone,
                                         sample_rate=FS, t_start=0.0512)


def test_plane_wave_active_intensity_is_p_squared_over_two_rho_c():
    """A plane wave ``p = A·exp(−ikr)`` carries ``|A|²/(2ρc)`` along its
    propagation and nothing across it, all of it active (Butler & Sherman,
    *Transducers and Arrays for Underwater Sound*, §6.5.7). The central
    difference reads ``v_r = p/(ρc)·sin(kh)/(kh)`` exactly, a real factor,
    so the interior cells give that factor of the intensity and no
    reactive part."""
    frequency = 1000.0
    k = 2.0 * np.pi * frequency / C
    h = C / frequency / 50.0
    amplitude = 2.0 * np.exp(0.3j)
    depths = 100.0 + h * np.arange(5)
    ranges = 3000.0 + h * np.arange(7)
    plane = Field(
        data=np.tile(amplitude * np.exp(-1j * k * ranges), (depths.size, 1)),
        coords={'depth': depths, 'range': ranges}, frequencies=frequency,
        phase_reference=PhaseReference.TRAVELLING_WAVE, model='plane wave')

    vf = plane.particle_velocity(_deep_water())
    active, reactive = vf.intensity(), vf.reactive_intensity()

    expected = abs(amplitude) ** 2 / (2.0 * RHO * C)
    inner = (slice(1, -1), slice(1, -1))
    # To the rounding of a difference of two samples of phase k·r ≈ 1.3e4
    # rad over kh ≈ 0.13: ε·kr/(kh) ≈ 2e-11.
    np.testing.assert_allclose(active.radial.data[inner],
                               expected * np.sin(k * h) / (k * h),
                               rtol=1e-10, atol=0)
    assert np.all(np.abs(active.radial.data[inner] - expected)
                  <= 1.1 * (k * h) ** 2 / 6.0 * expected)
    assert np.all(np.abs(active.vertical.data) <= 1e-12 * expected)
    assert np.all(np.abs(reactive.radial.data[inner]) <= 1e-9 * expected)
    assert np.all(np.abs(reactive.vertical.data) <= 1e-12 * expected)
    for iv, family in ((active, 'intensity'),
                       (reactive, 'reactive_intensity')):
        assert iv.quantity == family and iv.frame == 'cylindrical'
        assert iv.pressure is None and list(iv.parts) == ['radial',
                                                          'vertical']
        assert iv.average is None
        for name, part in iv.parts.items():
            assert part.kind == f'{family}_{name}' and part.unit == 'W/m²'
            assert not part.is_complex
            assert part.phase_reference is None


def test_point_source_active_and_reactive_intensity():
    """``p = exp(−ikR)/R``, unit amplitude at 1 m, carries
    ``I_R = 1/(2ρcR²)`` and ``J_R = 1/(2ρωR³)`` along ``R`` (Butler &
    Sherman, §13.3.5, give ``Im(p·u*) = P²/(ρωr³)`` in ``exp(jωt)``, uacpy's
    convention): the reactive part points away from the source, down the
    gradient of mean-square pressure. Projected on range (away from the
    source) and depth (down). At 100 Hz on a λ/100 stencil the sensors sit
    at kR from 3 to 33, where the reactive part is 34 % to 3 % of the
    active one."""
    frequency, source_depth = 100.0, 40.0
    omega = 2.0 * np.pi * frequency
    k = omega / C
    sensors = uacpy.Receiver(depths=[10.0, 45.0, 90.0],
                             ranges=[5.0, 20.0, 60.0])
    grid, h = _stencilled(sensors, frequency, 100.0)
    pressure = free_field(_source((source_depth,), (frequency,)), grid,
                          sound_speed=C)

    vf = pressure.particle_velocity(_deep_water(), receiver=sensors)
    active, reactive = vf.intensity(), vf.reactive_intensity()

    dz, rr = np.meshgrid(sensors.depths - source_depth, sensors.ranges,
                         indexing='ij')
    slant = np.hypot(rr, dz)
    i_slant = 1.0 / (2.0 * RHO * C * slant ** 2)
    j_slant = 1.0 / (2.0 * RHO * omega * slant ** 3)
    # The error of ½·p·conj(v) is ½·|p|·|δv|, |δv| within (kh)²/6 of |v|.
    bound = 1.1 * (k * h) ** 2 / 6.0 * np.hypot(i_slant, j_slant)
    for name, share in (('radial', rr / slant), ('vertical', dz / slant)):
        assert np.all(np.abs(active.parts[name].data - i_slant * share)
                      <= bound), name
        assert np.all(np.abs(reactive.parts[name].data - j_slant * share)
                      <= bound), name
    # The reactive part is resolved: the bound is under a tenth of it.
    assert np.all(bound < 0.1 * j_slant)


def test_active_and_reactive_match_fahys_phase_and_mean_square_gradients():
    """Fahy's forms (*Sound Intensity*, §4.4): the active intensity
    ``I = −|p|²·∇φ/(2ωρ)``, along the gradient of the pressure's phase
    ``φ``, and the reactive one ``J = −∇|p|²/(4ωρ)``, down the gradient of
    its mean square, here on a Lloyd-mirror field. The oracle reads the
    closed-form pressure alone, at points a ten thousandth of a wavelength
    either side of each sensor: the phase gradient from the angle of the
    ratio of the two pressures, the mean-square gradient from their
    magnitudes; it never forms a velocity or a product ``p·v*``. The
    reactive form holds whatever the time convention, so it pins the sign
    of ``½·Im(p·v*)``, which would flip in ``exp(−iωt)``. The active form
    is the ``exp(+iωt)`` one, uacpy's and Fahy's: in ``exp(−iωt)`` the
    phase of the same field changes sign, and the form with it."""
    frequency, source_depth = 500.0, 25.0
    omega = 2.0 * np.pi * frequency
    k = omega / C
    sensors = uacpy.Receiver(depths=[3.0, 18.0, 41.0, 77.0],
                             ranges=[30.0, 260.0, 1400.0])
    grid, h = _stencilled(sensors, frequency, 100.0)
    field = lloyd_mirror(_source((source_depth,), (frequency,)), grid,
                         sound_speed=C)

    vf = field.particle_velocity(_deep_water(), receiver=sensors)
    active, reactive = vf.intensity(), vf.reactive_intensity()

    def pressure(z, r):
        """The image solution: the source and its negative image at −z_s
        (Jensen et al., *Computational Ocean Acoustics*, eq. 1.19)."""
        direct, image = np.hypot(z - source_depth, r), np.hypot(
            z + source_depth, r)
        return (np.exp(-1j * k * direct) / direct
                - np.exp(-1j * k * image) / image)

    z, r = np.meshgrid(sensors.depths, sensors.ranges, indexing='ij')
    d = C / frequency * 1e-4
    mean_square = np.abs(pressure(z, r)) ** 2
    steps = {'radial': (0.0, d), 'vertical': (d, 0.0)}
    # The stencil's error, against the two terms' velocities, since the
    # sum interferes: |δv| within (kh)²/6 of |v₁| + |v₂|.
    speeds = 0.0
    for depth in (z - source_depth, z + source_depth):
        slant = np.hypot(depth, r)
        speeds = speeds + np.abs(1.0 + 1.0 / (1j * k * slant)) / (
            slant * RHO * C)
    bound = 1.1 * (k * h) ** 2 / 6.0 * 0.5 * np.sqrt(mean_square) * speeds
    for name, (dz, dr) in steps.items():
        ahead, behind = pressure(z + dz, r + dr), pressure(z - dz, r - dr)
        phase_gradient = np.angle(ahead / behind) / (2.0 * d)
        mean_square_gradient = (np.abs(ahead) ** 2
                                - np.abs(behind) ** 2) / (2.0 * d)
        fahy_active = -mean_square * phase_gradient / (2.0 * omega * RHO)
        fahy_reactive = -mean_square_gradient / (4.0 * omega * RHO)
        assert np.all(np.abs(active.parts[name].data - fahy_active)
                      <= bound), name
        assert np.all(np.abs(reactive.parts[name].data - fahy_reactive)
                      <= bound), name
        # Neither form is lost in the bound.
        assert np.max(np.abs(fahy_reactive) / bound) > 10.0, name


def test_power_through_a_cylinder_is_constant_in_a_lossless_waveguide():
    """The power ``2πr·∫I_r dz`` through a cylinder about the source is the
    same at every range of a lossless waveguide (Brekhovskikh, *Waves in
    Layered Media*, §52.1). Mode by mode it is the Hankel Wronskian
    ``J₁Y₀ − J₀Y₁ = 2/(πx)`` (Williams, *Fourier Acoustics*, §4.2.1) that
    makes each mode's power range-independent, and the modes are
    orthogonal (Medwin & Clay, *Fundamentals of Acoustical Oceanography*,
    §11.1.3), so no cross term survives the depth integral: with
    ``p = Σ B_m sin(k_zm z) H₀⁽²⁾(k_rm r)`` and
    ``B_m = −2πi·sin(k_zm z_s)/D`` (the closed form's modes and source
    normalisation), ``P = Σ |B_m|²·D/(ωρ)`` over the propagating modes.
    The depth axis spans the whole water column on a λ/50 grid, whose
    trapezoid sum keeps the modes orthogonal exactly; the ranges are
    stencilled, every propagating mode at ``k_r·r > 10``."""
    depth, frequency, source_depth = 100.0, 150.0, 37.0
    omega = 2.0 * np.pi * frequency
    k = omega / C
    env = uacpy.Environment(
        bathymetry=depth, ssp=C,
        bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
    h = C / frequency / 50.0
    sensors = uacpy.Receiver(
        depths=np.linspace(0.0, depth, int(round(depth / h)) + 1),
        ranges=[150.0, 400.0, 1000.0, 2500.0, 6000.0])
    grid = sensors.with_gradient_stencil(depth_spacing=None,
                                         range_spacing=h)
    field = ideal_waveguide(env, _source((source_depth,), (frequency,)), grid)

    iv = field.particle_velocity(env, receiver=sensors).intensity()

    power = (2.0 * np.pi * sensors.ranges
             * np.trapezoid(iv.radial.data, iv.coords['depth'], axis=0))
    kz = (np.arange(1, 100) - 0.5) * np.pi / depth
    kz = kz[kz < k]
    assert np.sqrt(k ** 2 - kz[-1] ** 2) * sensors.ranges.min() > 10.0
    exact = np.sum((2.0 * np.pi * np.sin(kz * source_depth) / depth) ** 2
                   * depth / (omega * RHO))
    assert np.max(power) / np.min(power) - 1.0 <= 0.01
    # Each mode's power is read sin(k_r h)/(k_r h) low by the central
    # difference, within (kh)²/6.
    assert np.all(np.abs(power / exact - 1.0) <= 1.1 * (k * h) ** 2 / 6.0)


def test_time_average_of_tone_traces_equals_half_re_p_conj_v():
    """The mean of the instantaneous intensity ``p(t)·v(t)`` over whole
    periods of a unit cosine tone is ``½·Re(P·V*)`` of the phasors at its
    frequency (Fahy, §4.7; Abraham, *Underwater Acoustic Signal
    Processing*, §3.2.1.3): the ½ is the peak-amplitude convention of the
    phasors."""
    vf = _broadband_velocity()
    traces = _tone_traces(vf)

    instantaneous = traces.intensity()
    averaged = traces.intensity(average='time')

    narrowband = vf.at(frequency=100.0).intensity()
    assert instantaneous.average is None and averaged.average == 'time'
    for name in ('radial', 'vertical'):
        p, v = traces.pressure.data, traces.parts[name].data
        np.testing.assert_array_equal(instantaneous.parts[name].data, p * v)
        assert instantaneous.parts[name].axes == traces.parts[name].axes
        part = averaged.parts[name]
        assert 'time' not in part.coords and 'time' not in part.pinned
        assert part.axes == ['depth', 'range']
        assert part.kind == f'intensity_{name}' and part.unit == 'W/m²'
        scale = np.abs(vf.at(frequency=100.0).pressure.data
                       * vf.at(frequency=100.0).parts[name].data) / 2.0
        assert np.all(np.abs(part.data - narrowband.parts[name].data)
                      <= 1e-12 * scale), name
    # The record no longer has a time axis to be reduced in time on; the
    # band it was synthesised on is stated, as a level map of the trace
    # states it.
    assert averaged.radial.reduction_speed is None
    assert averaged.radial.band == (80.0, 120.0)
    assert repr(averaged) == (
        'VectorField(analytic, intensity radial/vertical W/m², band '
        '80–120 Hz, depths [30, 55] m × ranges [900, 1000, 1100] m, time '
        'average)')


def test_band_average_is_the_mean_of_the_bins():
    """``average='band'`` is the mean over the frequency bins, the mean
    intensity of a source with equal amplitude in every bin: the
    frequency axis pinned at the band's centre, the band ``(f_min,
    f_max)`` recorded on every part, as a band-collapsing reducer of a
    Field records it."""
    vf = _broadband_velocity()
    for call in ('intensity', 'reactive_intensity'):
        per_bin = getattr(vf, call)()
        averaged = getattr(vf, call)(average='band')
        narrowband = [getattr(vf.at(frequency=f), call)() for f in BAND]
        assert per_bin.average is None and averaged.average == 'band'
        for name in ('radial', 'vertical'):
            part = averaged.parts[name]
            np.testing.assert_allclose(
                part.data, per_bin.parts[name].data.mean(axis=-1),
                rtol=1e-14, atol=0)
            np.testing.assert_allclose(
                part.data, np.mean([iv.parts[name].data
                                    for iv in narrowband], axis=0),
                rtol=1e-12, atol=0)
            assert part.axes == ['depth', 'range']
            assert part.pinned == {'frequency': 100.0}
            assert part.band == (80.0, 120.0)
            np.testing.assert_array_equal(part.frequencies, [100.0])
            assert part.kind == f'{call}_{name}' and part.unit == 'W/m²'
        assert repr(averaged) == (
            f"VectorField(analytic, {call.replace('_', ' ')} "
            f"radial/vertical W/m², band 80–120 Hz, depths [30, 55] m × "
            f"ranges [900, 1000, 1100] m, at frequency=100 Hz (band "
            f"centroid), band average)")


def test_a_band_average_takes_a_no_mode_bin_as_zero():
    """A bin where a normal-mode model found no mode holds NaN; the modal
    sum there is empty, so its intensity is zero, as every synthesis and
    :meth:`Field.broadband_loss` take it. One warning names the bin, said
    once for every component."""
    vf = _broadband_velocity()
    gapped = {}
    for name, part in vf.parts.items():
        data = part.data.copy()
        data[..., 0] = np.nan
        gapped[name] = part.replace(data=data, no_mode_bins=(0,))
    gapped = VectorField(gapped, frame='cylindrical')

    with pytest.warns(ValidityWarning) as record:
        averaged = gapped.intensity(average='band')

    said = [str(w.message) for w in record
            if 'hold no mode' in str(w.message)]
    assert len(said) == 1
    assert said[0].startswith('VectorField.intensity: 1 bin(s) (80 Hz)')
    for name in ('radial', 'vertical'):
        whole = vf.intensity().parts[name].data
        np.testing.assert_allclose(averaged.parts[name].data,
                                   whole[..., 1:].sum(axis=-1) / BAND.size,
                                   rtol=1e-14, atol=0)
        assert averaged.parts[name].no_mode_bins is None


def test_the_methods_take_their_values_from_the_array_level_functions():
    """The delegation rule (docs/DEV.md §8.1): the methods form the
    products through :func:`uacpy.acoustics.complex_intensity` and
    :func:`uacpy.acoustics.instantaneous_intensity`, which a user holding
    the same arrays calls, and the two agree to the bit."""
    vf = _broadband_velocity()
    traces = _tone_traces(vf)
    with mock.patch.object(vector_module, 'complex_intensity',
                           wraps=complex_intensity) as spectral, \
            mock.patch.object(vector_module, 'instantaneous_intensity',
                              wraps=instantaneous_intensity) as temporal:
        active, reactive = vf.intensity(), vf.reactive_intensity()
        instantaneous = traces.intensity()
    assert spectral.call_count == 4 and temporal.call_count == 2
    for name in ('radial', 'vertical'):
        product = complex_intensity(vf.pressure.data, vf.parts[name].data)
        np.testing.assert_array_equal(active.parts[name].data, product.real)
        np.testing.assert_array_equal(reactive.parts[name].data,
                                      product.imag)
        np.testing.assert_array_equal(
            instantaneous.parts[name].data,
            instantaneous_intensity(traces.pressure.data,
                                    traces.parts[name].data))


@pytest.mark.style
def test_the_methods_carry_no_intensity_arithmetic_of_their_own():
    body = inspect.getsource(VectorField._intensity).split('"""')[2]
    assert 'np.conj' not in body and '0.5' not in body
    assert 'complex_intensity(' in body
    assert 'instantaneous_intensity(' in body


def test_the_sensor_axes_and_extractions_keep_the_average():
    vf = _broadband_velocity()
    averaged = vf.intensity(average='band')
    rotated = averaged.to_sensor_axes(30.0)
    assert rotated.quantity == 'intensity' and rotated.average == 'band'
    np.testing.assert_allclose(rotated.x.data,
                               averaged.radial.data * np.cos(np.pi / 6),
                               rtol=1e-15)
    assert averaged.at(range=1000.0).average == 'band'
    # Rotating the velocity first gives the same intensity: x and y are
    # the radial component scaled by a real factor.
    via_velocity = vf.to_sensor_axes(30.0).intensity(average='band')
    np.testing.assert_allclose(via_velocity.x.data, rotated.x.data,
                               rtol=1e-14)


def _levels(vf):
    return VectorField({name: part.to_dB() for name, part in vf.parts.items()},
                       frame=vf.frame)


def _magnitudes(vf):
    return VectorField({name: part.replace(data=np.abs(part.data))
                        for name, part in vf.parts.items()}, frame=vf.frame)


def _complex_traces(traces):
    return VectorField({name: part.replace(data=part.data + 0j)
                        for name, part in traces.parts.items()},
                       frame=traces.frame)


def _no_pressure(vf):
    return VectorField({'radial': vf.radial, 'vertical': vf.vertical},
                       frame=vf.frame)


#: Each refusal: the call, given the broadband velocity ``vf`` and its tone
#: traces, and its code and parameter.
_REFUSALS = {
    'velocity without its pressure': (
        lambda vf, tr: _no_pressure(vf).intensity(),
        'vector.no_pressure', 'parts'),
    'intensity of an intensity': (
        lambda vf, tr: vf.intensity().intensity(),
        'vector.no_pressure', 'parts'),
    'reactive intensity of an intensity': (
        lambda vf, tr: vf.reactive_intensity().reactive_intensity(),
        'vector.no_pressure', 'parts'),
    'time average of a spectrum': (
        lambda vf, tr: vf.intensity(average='time'),
        'intensity.average_mismatch', 'average'),
    'band average of one frequency': (
        lambda vf, tr: vf.at(frequency=100.0).intensity(average='band'),
        'intensity.average_mismatch', 'average'),
    'band average of traces': (
        lambda vf, tr: tr.intensity(average='band'),
        'intensity.average_mismatch', 'average'),
    'time average of a reactive spectrum': (
        lambda vf, tr: vf.reactive_intensity(average='time'),
        'intensity.average_mismatch', 'average'),
    'time average of a snapshot': (
        lambda vf, tr: tr.isel(time=100).intensity(average='time'),
        'intensity.average_mismatch', 'average'),
    'reactive intensity of traces': (
        lambda vf, tr: tr.reactive_intensity(),
        'intensity.reactive_time_domain', 'coords'),
    'reactive intensity of a snapshot': (
        lambda vf, tr: tr.isel(time=100).reactive_intensity(),
        'intensity.reactive_time_domain', 'coords'),
    'an unknown average': (
        lambda vf, tr: vf.intensity(average='weekly'),
        'choice.unknown', 'average'),
    'levels in dB': (
        lambda vf, tr: _levels(vf.at(frequency=100.0)).intensity(),
        'intensity.no_phase', 'parts'),
    'magnitudes': (
        lambda vf, tr: _magnitudes(vf).reactive_intensity(),
        'intensity.no_phase', 'parts'),
    'complex traces': (
        lambda vf, tr: _complex_traces(tr).intensity(),
        'intensity.complex_trace', 'parts'),
}


@pytest.mark.parametrize('call, code, parameter', list(_REFUSALS.values()),
                         ids=list(_REFUSALS))
def test_each_refusal_has_its_code(call, code, parameter):
    vf = _broadband_velocity()
    traces = _tone_traces(vf)
    with pytest.raises(ConfigurationError) as excinfo:
        call(vf, traces)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter
    assert str(excinfo.value).startswith('VectorField.')


def test_a_reactive_refusal_points_to_the_spectrum_not_the_time_average():
    """Traces carry the reactive part as an oscillation at 2ω whose mean is
    zero, so the remediation sends the reactive intensity to the spectrum
    the traces came from; the time average it names is the active one."""
    traces = _tone_traces(_broadband_velocity())
    with pytest.raises(ConfigurationError) as excinfo:
        traces.reactive_intensity()
    assert excinfo.value.code == 'intensity.reactive_time_domain'
    remedy = excinfo.value.remediation
    assert 'reactive_intensity(average=\'band\')' in remedy
    assert "intensity(average='time')" in remedy
    assert 'the active intensity' in remedy


def test_intensities_do_not_superpose():
    """The intensity of sources driven together is not the sum of their
    intensities (their cross terms are left out); the velocity superposes
    and its intensity is then taken."""
    vf = _broadband_velocity(source_depths=(20.0, 35.0))
    iv = vf.intensity()
    for coherent in (True, False):
        with pytest.raises(ConfigurationError) as excinfo:
            iv.superpose([1.0, 0.5], coherent=coherent)
        assert excinfo.value.code == 'intensity.not_additive'
        assert excinfo.value.parameter == 'quantity'
    summed = vf.superpose([1.0, 0.5]).intensity()
    assert summed.radial.axes == ['depth', 'range', 'frequency']
