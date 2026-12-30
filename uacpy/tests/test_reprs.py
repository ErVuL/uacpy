"""The repr of every public class: one line, ``ClassName(...)``, built by
the helpers in :mod:`uacpy.core._repr` (docs/DEV.md §5.2).

:func:`_instances` builds a realistic instance of each class;
:func:`test_every_public_class_prints_one_line_without_a_nested_constructor`
holds every class the package exports to the rule, and fails on a public
class that has no instance here."""

import importlib
import inspect
import pkgutil
import re
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core.run_settings import EngineSettings, RunSettings
from uacpy.models import EngineStatus


def _instances():
    """Every case, by id: a builder of one realistic instance."""
    import uacpy
    from uacpy.core.boundary import BoundaryProperties, SedimentLayer
    from uacpy.core.bottom import Bottom, SeabedColumn
    from uacpy.core.surface import Surface
    from uacpy.core.ssp import SoundSpeedProfile
    from uacpy.core.bathymetry import Bathymetry
    from uacpy.core.altimetry import Altimetry
    from uacpy.core import absorption as A
    from uacpy.core._water import WaterProfile
    from uacpy.core.provenance import DataProvenance, DataSource
    from uacpy.core.results import (Field, Arrivals, Modes, Rays,
                                    GreensFunction, Covariance, Replicas,
                                    ReflectionCoefficient, ResultStack,
                                    VectorField)
    from uacpy.core.results.modes import MediaTable
    from uacpy.core.results.speeds import SoundSpeeds
    from uacpy.core.engine_defaults import ScholteWave
    from uacpy.core import run_settings as RS
    from uacpy.acoustic_signal import (bands, beamforming, cqt, detect, frf,
                                       gathers, spectral, timefreq,
                                       delay_profile, dispersion)
    from uacpy.comms import channel, janus, link, sync, transceiver
    from uacpy.noise import ambient
    from uacpy.sonar import bottom_scattering, sonar_equation

    z12 = np.linspace(5.0, 95.0, 12)
    r20 = np.linspace(100.0, 10000.0, 20)
    f12 = np.linspace(100.0, 1000.0, 12)
    t64 = np.arange(64) / 1000.0
    sand = BoundaryProperties.from_preset('sand', elastic=False)
    src = DataSource(id='gebco', name='GEBCO 2024 Grid', used_for='bathymetry',
                     license='public domain', attribution='GEBCO Compilation Group',
                     citation='GEBCO 2024', url='https://www.gebco.net',
                     commercial_use=True)
    prov = DataProvenance(source=src, data_point=(43.0, 5.0),
                          requested_point=(43.01, 5.02), product='GEBCO_2024')

    c = {}
    # carriers
    c['Source'] = lambda: uacpy.Source(depths=20.0, frequencies=200.0)
    c['Source_multi'] = lambda: uacpy.Source(
        depths=[10.0, 20.0], frequencies=f12, weights=[1.0, -1.0])
    c['Receiver'] = lambda: uacpy.Receiver(depths=[10.0, 50.0], ranges=r20)
    c['Receiver_grid'] = lambda: uacpy.Receiver(depths=z12, ranges=r20)
    c['SoundSpeedProfile'] = lambda: SoundSpeedProfile(
        depths=np.array([0.0, 50.0, 100.0]),
        sound_speed=np.array([1520.0, 1495.0, 1500.0]), kind='measured')
    c['Bathymetry'] = lambda: Bathymetry(ranges=np.array([0.0, 5000.0, 10000.0]),
                                         depths=np.array([100.0, 150.0, 200.0]))
    c['Altimetry'] = lambda: Altimetry(ranges=np.linspace(0, 1000, 11),
                                       heights=np.linspace(-0.5, 0.5, 11))
    c['BoundaryProperties'] = lambda: sand
    c['BoundaryProperties_vacuum'] = lambda: BoundaryProperties('vacuum')
    c['SedimentLayer'] = lambda: SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                               density=1.7, attenuation=0.5,
                                               name='mud')
    c['SeabedColumn'] = lambda: SeabedColumn(
        layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0, density=1.7)],
        halfspace=sand)
    c['Bottom'] = lambda: Bottom(columns=[SeabedColumn(layers=[], halfspace=sand)])
    c['Bottom_rd'] = lambda: Bottom(
        columns=[SeabedColumn(layers=[], halfspace=sand)] * 3,
        ranges=np.array([0.0, 2000.0, 5000.0]))
    c['Surface'] = lambda: Surface(nodes=[BoundaryProperties('vacuum')])
    c['Thorp'] = lambda: A.Thorp()
    c['FrancoisGarrison'] = lambda: A.FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0)
    c['WaterProfile'] = lambda: WaterProfile([0.0, 60.0, 200.0],
                                             [22.0, 12.0, 10.0])
    c['FrancoisGarrison_profile'] = lambda: A.FrancoisGarrison(
        temperature=[(0.0, 22.0), (60.0, 12.0), (200.0, 10.0)], salinity=35.0, pH=8.0)
    c['ConstantAbsorption'] = lambda: A.ConstantAbsorption(0.01)
    c['BiologicalLayer'] = lambda: A.BiologicalLayer(z_top=100.0, z_bottom=300.0,
                                                     f0=5000.0, Q=10.0, a0=0.5)
    c['Biological'] = lambda: A.Biological(layers=[A.BiologicalLayer(
        z_top=100.0, z_bottom=300.0, f0=5000.0, Q=10.0, a0=0.5)])
    c['AbsorptionCoefficient'] = lambda: A.FrancoisGarrison(
        temperature=10.0, salinity=35.0, pH=8.0).table(f12, units='dB/km')
    c['Environment'] = lambda: uacpy.Environment(
        bathymetry=100.0, ssp=1500.0, bottom='sand', name='shelf')
    c['Environment_full'] = lambda: uacpy.Environment(
        bathymetry=[(0.0, 100.0), (10000.0, 200.0)], ssp=1500.0,
        bottom='sand', absorption=A.FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0),
        name='slope', water_density=1.026)
    c['DataSource'] = lambda: src
    c['DataProvenance'] = lambda: prov
    # results
    c['Field'] = lambda: Field(
        data=np.ones((12, 20), complex), coords={'depth': z12, 'range': r20},
        kind='pressure', unit='Pa', model='Bellhop', frequencies=200.0)
    c['Field_pinned'] = lambda: Field(
        data=np.ones(20), coords={'range': r20}, pinned={'depth': 50.0},
        kind='level', unit='dB', model='Kraken', frequencies=200.0)
    c['Arrivals'] = lambda: Arrivals(
        arrivals=[{'delay': 0.1}, {'delay': 0.2}],
        receiver_depths=np.array([50.0]), receiver_ranges=np.array([1000.0]),
        model='Bellhop', frequencies=100.0)
    # Non-zero shapes: a zero one is Kraken's failed-inverse-iteration mark,
    # which the repr counts.
    c['Modes'] = lambda: Modes(k=np.array([0.1 + 0j, 0.2 + 0j]), phi=np.ones((12, 2)),
                               depths=z12, model='Kraken', frequencies=25.0)
    c['Rays'] = lambda: Rays(rays=[{'r': [0.0], 'z': [0.0]}] * 41,
                             model='Bellhop', frequencies=100.0)
    c['Rays_eigen'] = lambda: Rays(rays=[{'r': [0.0], 'z': [0.0]}], is_eigen=True,
                                   receiver_depths=np.array([60.0]),
                                   receiver_ranges=np.array([3000.0]),
                                   model='Bellhop', frequencies=100.0)
    c['ReflectionCoefficient_broadband'] = lambda: ReflectionCoefficient(
        angles_deg=np.array([0.0, 45.0, 90.0]), magnitude=np.full((3, 2), 0.5),
        phase=np.zeros((3, 2)), model='OASR', frequencies=np.array([50.0, 100.0]))
    c['GreensFunction'] = lambda: GreensFunction(
        data=np.zeros((1, 1, 2, 256), complex), phase_speeds=np.linspace(1400, 1e4, 256),
        receiver_depths=np.array([50.0, 60.0]), source_depths=np.array([20.0]),
        model='Scooter', frequencies=100.0)
    c['Covariance'] = lambda: Covariance(covariance=np.eye(8, dtype=complex)[None],
                                         model='OASN', frequencies=100.0)
    c['Replicas'] = lambda: Replicas(
        replicas=np.zeros((1, 10, 8), complex),
        candidates={'depth': np.linspace(10, 100, 10)}, model='OASN',
        frequencies=100.0)
    c['ReflectionCoefficient'] = lambda: ReflectionCoefficient(
        angles_deg=np.linspace(0, 90, 91), magnitude=np.ones(91), phase=np.zeros(91),
        model='Bounce', frequencies=50.0)
    def _stack():
        def slab(z):
            return Rays(rays=[{'r': np.array([0.0, 3.0]),
                               'z': np.array([z, 5.0]), 'launch_angle_deg': -10.0,
                               'n_top_bounces': 0, 'n_bot_bounces': 1}],
                        model='Bellhop', frequencies=100.0,
                        source_depths=np.array([z]))
        return ResultStack(slabs=[slab(10.0), slab(20.0)], coordinate=[10.0, 20.0])
    c['ResultStack'] = _stack

    def _vector_field():
        p = Field(data=np.ones((3, 1), complex),
                  coords={'depth': np.array([40.0, 50.0, 60.0]),
                          'range': np.array([3000.0])},
                  kind='pressure', unit='Pa', model='Bellhop',
                  frequencies=200.0)
        return VectorField(
            {'pressure': p,
             'radial': p.replace(kind='velocity_radial', unit='m/s'),
             'vertical': p.replace(kind='velocity_vertical', unit='m/s')},
            frame='cylindrical')
    c['VectorField'] = _vector_field
    c['MediaTable'] = lambda: MediaTable(water_density=1.0, tops=np.array([100.0]),
                                         densities=np.array([1.9]), bottom_depth=100.0,
                                         halfspace_density=1.9)
    c['SoundSpeeds'] = lambda: SoundSpeeds(surface=1520.0, water_min=1495.0,
                                           water_max=1520.0, waveguide_min=1495.0,
                                           waveguide_max=1650.0)
    c['ScholteWave'] = lambda: ScholteWave(
        1240.44, 30.0, 'between the water and the bottom half-space')
    # records
    c['TimeSettings'] = lambda: RS.TimeSettings(source_waveform=np.zeros(128),
                                                sample_rate=8000.0, output_duration=1.0)
    c['WaveguideSpeeds'] = lambda: RS.WaveguideSpeeds(1495.0, 1650.0)
    c['OutputSpec'] = lambda: RS.OutputSpec('Field', kind='pressure', unit='Pa',
                                            coherent=True)
    c['Notice'] = lambda: RS.Notice('rays clipped', 'rays clipped at 80 deg',
                                    uacpy.ValidityWarning)
    # signal
    c['BandLevels'] = lambda: bands.BandLevels(centers=np.array([125.0, 250.0, 500.0, 1000.0, 2000.0]),
                                                levels_dB=np.array([80.0, 78.0, 75.0, 72.0, 70.0]),
        lower=np.array([111.0, 223, 445, 891, 1782]), upper=np.array([140.0, 281, 561, 1122, 2245]),
        band_type='octave', ref=1e-6)
    c['SpectralEstimate'] = lambda: spectral.SpectralEstimate(
        frequencies=np.linspace(0, 4000, 257), power=np.ones(257))
    c['ProbabilisticSpectralEstimate'] = lambda: spectral.ProbabilisticSpectralEstimate(
        frequencies=np.linspace(0, 4000, 257), level_edges_dB=np.linspace(40, 120, 81),
        pdf=np.zeros((257, 80)))
    c['SpectrogramResult'] = lambda: timefreq.SpectrogramResult(
        frequencies=np.linspace(0, 4000, 129), times=np.linspace(0, 1, 63),
        power=np.zeros((129, 63)))
    c['STFTResult'] = lambda: timefreq.STFTResult(
        frequencies=np.linspace(0, 4000, 129), times=np.linspace(0, 1, 63),
        coefficients=np.zeros((129, 63), dtype=complex))
    c['CWTResult'] = lambda: timefreq.CWTResult(
        frequencies=np.geomspace(100, 4000, 32), times=t64,
        coefficients=np.zeros((32, 64), complex), sample_rate=1000.0,
        wavelet='morlet', w0=6.0)
    c['WignerVilleResult'] = lambda: timefreq.WignerVilleResult(
        frequencies=np.linspace(0, 4000, 64), times=t64, distribution=np.zeros((64, 64)))
    c['Cepstrum'] = lambda: timefreq.Cepstrum(quefrencies=t64, cepstrum=np.zeros(64))
    c['ComplexCepstrum'] = lambda: timefreq.ComplexCepstrum(cepstrum=np.zeros(64), delay=3)
    c['CQTResult'] = lambda: cqt.CQTResult(frequencies=np.geomspace(100, 4000, 48),
                                           coefficients=np.zeros(48, complex))
    c['CQSpectrogramResult'] = lambda: cqt.CQSpectrogramResult(
        frequencies=np.geomspace(100, 4000, 48), times=t64, power=np.zeros((48, 64)))
    c['AmbiguityResult'] = lambda: detect.AmbiguityResult(
        delays=np.linspace(-0.01, 0.01, 201), doppler_shifts=np.linspace(-50, 50, 101),
        amplitude=np.zeros((101, 201)))
    c['FRFResult'] = lambda: frf.FRFResult(frequencies=f12,
                                           transfer_function=np.ones(12, complex), method='h1')
    c['FKResult'] = lambda: gathers.FKResult(
        frequencies=np.linspace(0, 500, 65), wavenumbers=np.linspace(-0.5, 0.5, 32),
        power=np.zeros((65, 32)), spectrum=np.zeros((65, 32), complex), scaling='density')
    c['RadonResult'] = lambda: gathers.RadonResult(
        moveout=np.linspace(0, 1e-3, 21), taus=t64, panel=np.zeros((21, 64)),
        kind='parabolic', sample_rate=1000.0, dx=5.0, nx=16)
    c['TauPResult'] = lambda: gathers.TauPResult(
        slownesses=np.linspace(0, 1e-3, 21), taus=t64, panel=np.zeros((21, 64)),
        sample_rate=1000.0, dx=5.0, nx=16)
    c['BeamformedField'] = lambda: beamforming.BeamformedField(
        response=np.zeros((181, 12)), angles_deg=np.linspace(-90, 90, 181),
        element_power=np.ones(12), frequencies=f12)
    c['Snapshots'] = lambda: beamforming.Snapshots(frequency=500.0,
                                                   data=np.zeros((8, 16), complex))
    c['Warped'] = lambda: dispersion.Warped(
        np.linspace(0, 0.5, 64), np.zeros(64), sample_rate=1000.0,
        range=5000.0, sound_speed=1500.0)
    c['ChannelRegime'] = lambda: delay_profile.ChannelRegime(
        coherence_bandwidth=250.0, signal_bandwidth=1000.0,
        rms_delay_spread=0.004, symbol_duration=0.001,
        frequency_selective=True, isi_symbols=4.0, convention='0.5')
    # comms
    c['ChannelTaps'] = lambda: channel.ChannelTaps(
        taps=np.ones(12, complex), delays=np.linspace(0.66, 0.6655, 12),
        symbol_rate=2000.0, fc=12000.0, sps=4, first_arrival=0.66)
    c['BerCurve'] = lambda: link.BerCurve(ebn0_dB=np.arange(0.0, 12.0, 2.0),
                                          ber=np.logspace(-1, -6, 6), scheme='qpsk', n_bits=100000)
    c['JanusReception'] = lambda: janus.JanusReception(bits=np.zeros(64, int), crc_ok=True)
    c['JanusDetection'] = lambda: janus.JanusDetection(
        start=811, statistic=np.linspace(0.0, 1.0, 40),
        times=np.arange(40) * 1.5625e-3, detected=True)
    c['DopplerEstimate'] = lambda: sync.DopplerEstimate(
        best_scale=0.0015, scales=np.linspace(0.0, 3e-3, 61),
        peak_metric=np.linspace(0.0, 1.0, 61))
    # noise / sonar
    c['NoiseComponents'] = lambda: ambient.NoiseComponents(
        total_dB=np.ones(12), wind_dB=np.ones(12), shipping_dB=np.ones(12),
        rain_dB=None, thermal_dB=np.ones(12), turbulence_dB=np.ones(12))
    c['WenzNoise'] = lambda: ambient.WenzNoise(frequencies=f12, wind_speed_kn=10.0)
    c['BottomParameters'] = lambda: bottom_scattering.BottomParameters(
        density_ratio=1.845, speed_ratio=1.178, loss_parameter=0.0122,
        volume_parameter=0.002, spectral_strength=0.0041, spectral_exponent=3.25)
    # models: a pinned build, as an auto-selected one names the build this
    # machine installed (test_bellhop.py pins that form)
    c['Bellhop'] = lambda: uacpy.Bellhop(backend='fortran')
    c['Bellhop_knobs'] = lambda: uacpy.Bellhop(
        backend='fortran', beam_type='gaussian', n_beams=500)
    c['RAM'] = lambda: uacpy.RAM()
    c['EngineStatus'] = lambda: uacpy.models.EngineStatus(
        engine=('Bellhop', 'Bellhop'), backend=('cuda', 'fortran'),
        binary=('bellhopcuda', 'bellhop'), install=('base', 'base'),
        found=(False, True), path=('', '/opt/uacpy/bin/oalib/bellhop.exe'),
        default=(False, True))

    # data / io / misc records
    from uacpy.data._geo import AlongTrack
    from uacpy.data.argo import ArgoProfile
    from uacpy.data.bathymetry import BathyGrid
    from uacpy.data.seaice_local import SeaIceGrid
    from uacpy.data.crust1_local import Crust1Profile
    from uacpy.data.glodap_local import PHProfile
    from uacpy.data.sediment import SeabedSample
    from uacpy.data.sound_speed import TSProfile
    from uacpy.data.waves import SeaStateRecord
    from uacpy.io.bathy_io import Boundary3dFile, BoundaryTable
    from uacpy.io.oalib_reader import ShdFile, SspTable
    from uacpy.io.refl_io import BeamPatternTable
    from uacpy.io.audio_io import WavInfo
    from uacpy.io.ramsurf_reader import PeGrid
    from uacpy.models.provenance import MODEL_PROVENANCE
    from uacpy import parallel
    from uacpy.comms import coding, constellations, equalize
    z5 = np.array([0.0, 10.0, 50.0, 100.0, 500.0])
    c['AlongTrack'] = lambda: AlongTrack(ranges=r20, lats=np.linspace(43, 43.1, 20),
        lons=np.full(20, 5.0), data=np.linspace(100, 200, 20), unit='m',
        quantity='depth', provenance=(prov,) * 20)
    c['ArgoProfile'] = lambda: ArgoProfile(platform='6902746', cycle=12, direction='A',
        lat=43.0, lon=5.0, distance_km=12.3, time='2024-05-01', data_mode='D',
        pressure_dbar=z5, temperature=np.linspace(20, 13, 5),
        salinity=np.full(5, 38.0), provenance=prov)
    c['BathyGrid'] = lambda: BathyGrid(lats=np.linspace(43, 43.1, 11),
        lons=np.linspace(5, 5.2, 21), depths=np.full((11, 21), 100.0), provenance=prov)
    c['SeaIceGrid'] = lambda: SeaIceGrid(concentration=np.full((448, 304), 0.5),
        hemi='N', month=3, provenance=prov)
    c['Crust1Profile'] = lambda: Crust1Profile(water_depth=2500.0, sediment_thickness=300.0,
        layer_names=('upper sediments', 'middle sediments'), thickness=np.array([100.0, 200.0]),
        sound_speed=np.array([1600.0, 1800.0]), shear_speed=np.array([0.0, 400.0]),
        density=np.array([1.7, 1.9]), provenance=prov)
    c['PHProfile'] = lambda: PHProfile(depths=z5, pH=np.linspace(8.1, 7.9, 5),
        ph_scale='total', provenance=prov)
    c['SeabedSample'] = lambda: SeabedSample(grain_size_phi=2.5, material='sand',
        folk_class='S', folk_class_scheme='folk', sample_point=(43.0, 5.0),
        distance_km=3.2, provenance=prov)
    c['TSProfile'] = lambda: TSProfile(depths=z5, temperature=np.linspace(20, 13, 5),
        salinity=np.full(5, 38.0), temperature_kind='in-situ', provenance=prov)
    c['SeaStateRecord'] = lambda: SeaStateRecord(hs=1.5, tp=7.0, provenance=prov)
    c['BoundaryTable'] = lambda: BoundaryTable(kind='bathymetry', path='env.bty',
        interpolation='L', ranges=np.array([0.0, 5000.0]), depths=np.array([100.0, 200.0]))
    c['Boundary3dFile'] = lambda: Boundary3dFile(interpolation='R',
        x=np.array([0.0, 1000.0, 2000.0]), y=np.array([0.0, 1000.0]),
        depths=np.array([[100.0, 90.0, 100.0], [110.0, 95.0, 110.0]]))
    c['BeamPatternTable'] = lambda: BeamPatternTable(
        angles_deg=np.array([-30.0, 0.0, 30.0]), levels_dB=np.array([-6.0, 0.0, -6.0]))
    c['WavInfo'] = lambda: WavInfo(encoding='pcm24', bits=24, n_channels=4,
        sample_rate=96000.0, n_frames=345600000)
    c['ShdFile'] = lambda: ShdFile(title='shelf', plot_type='rectilin  ',
        frequencies=np.array([200.0]), source_frequency=200.0,
        stabilizing_attenuation=0.0, bearings_deg=np.array([0.0]), source_x=None,
        source_y=None, source_depths=np.array([20.0]), receiver_depths=z12,
        receiver_ranges=r20, pressure=np.zeros((1, 1, 1, 12, 20), complex),
        pressure_frequency=200.0)
    c['SspTable'] = lambda: SspTable(path='env.ssp', ranges=np.array([0.0, 5000.0]),
        sound_speed=np.full((3, 2), 1500.0))
    c['PeGrid'] = lambda: PeGrid(quantity='transmission_loss', unit='dB', ranges=r20, depths=z12,
        data=np.zeros((12, 20)))
    c['ModelProvenance'] = lambda: MODEL_PROVENANCE['acoustics_toolbox']
    c['ParallelResult'] = lambda: parallel.ParallelResult(results=[None, None],
        errors={}, labels=[10.0, 20.0], coordinate_name='source_depth')
    c['SonarBudget'] = lambda: sonar_equation.SonarBudget(mode='passive',
        source_level_dB=180.0, detection_threshold_dB=10.0, noise_level_dB=60.0,
        directivity_index_dB=15.0)
    c['JanusPacket'] = lambda: janus.JanusPacket()
    c['LinkResult'] = lambda: link.LinkResult(ber=1e-3, evm=0.12, scheme='qpsk',
        ebn0_dB=10.0, tx_symbols=np.ones(1000, complex), rx_symbols=np.ones(1000, complex))
    c['ReceiverDiagnostics'] = lambda: transceiver.ReceiverDiagnostics(
        bits=np.zeros(2000, int), symbols=np.ones(1000, complex), mse=None,
        sync_metric=np.zeros(4000), start=120)
    c['FRF'] = lambda: frf.FRF()
    c['ConvCode'] = lambda: coding.ConvCode()
    c['Modulator'] = lambda: constellations.Modulator('qpsk')
    c['DFE'] = lambda: equalize.DFE()
    c['Transmitter'] = lambda: transceiver.Transmitter('qpsk')
    c['CommsReceiver'] = lambda: transceiver.CommsReceiver('qpsk')
    c['OFDMTransmitter'] = lambda: transceiver.OFDMTransmitter('qpsk')
    c['OFDMReceiver'] = lambda: transceiver.OFDMReceiver('qpsk')
    def _settings(model, bottom=sand):
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=bottom)
        return model.run_settings(env, uacpy.Source(depths=20.0, frequencies=200.0),
                                  uacpy.Receiver(depths=z12, ranges=r20))
    c['RunSettings'] = lambda: _settings(uacpy.Bellhop())
    c['BellhopSettings'] = lambda: _settings(uacpy.Bellhop()).engine
    c['RamSettings'] = lambda: _settings(uacpy.RAM()).engine
    c['RamGrid'] = lambda: _settings(uacpy.RAM()).engine.grids[0]
    c['MultimodalPE'] = lambda: uacpy.MultimodalPE()
    c['MultimodalPESettings'] = lambda: _settings(uacpy.MultimodalPE()).engine
    c['MultimodalGrid'] = lambda: _settings(
        uacpy.MultimodalPE()).engine.grids[0]
    c['STAR'] = lambda: uacpy.STAR()
    c['StarSettings'] = lambda: _settings(uacpy.STAR()).engine
    c['StarGrid'] = lambda: _settings(uacpy.STAR()).engine.grids[0]
    c['ScooterSettings'] = lambda: _settings(uacpy.Scooter()).engine
    c['KrakenSettings'] = lambda: _settings(uacpy.Kraken()).engine
    c['KrakenLaunch'] = lambda: _settings(uacpy.Kraken()).engine.launches[0]
    c['ModelSpec'] = lambda: uacpy.Bellhop.spec

    from uacpy.models import oases as _oases
    from uacpy.io.oalib_reader import FlpFile, Flp3dFile, RtsFile, Ssp3dFile
    from uacpy.io.mpirams_reader import PsifFile
    from uacpy.io.multimodal_pe_reader import MultimodalPEFile
    c['MultimodalPEFile'] = lambda: MultimodalPEFile(
        frequency=100.0, n_basis=60, depths=z12, ranges=r20,
        pressure=np.zeros((12, 20), complex))
    from uacpy.io.star_reader import StarFile
    c['StarFile'] = lambda: StarFile(
        frequency=100.0, n_iterations=5, n_sections=1, on_device=False,
        residual=1e-5,
        pressure=np.zeros((12, 20), complex))
    from uacpy.io.oases_reader import OasesRhsHeader
    from uacpy.io.oases_writer import OasnNoise, OasnReplicaGrid
    c['Surface_rd'] = lambda: Surface(nodes=[BoundaryProperties('vacuum'), sand],
                                      ranges=np.array([0.0, 5000.0]))
    c['Bounce'] = lambda: uacpy.Bounce()
    c['Kraken'] = lambda: uacpy.Kraken()
    c['Scooter'] = lambda: uacpy.Scooter()
    c['SPARC'] = lambda: uacpy.SPARC()
    c['OASN'] = lambda: _oases.OASN()
    c['OASP'] = lambda: _oases.OASP()
    c['OASR'] = lambda: _oases.OASR()
    c['OASS'] = lambda: _oases.OASS(correlation_length=10.0, rms_roughness=0.5)
    c['OASSP'] = lambda: _oases.OASSP(correlation_length=10.0, rms_roughness=0.5)
    c['OAST'] = lambda: _oases.OAST()
    c['BounceSettings'] = lambda: _settings(uacpy.Bounce()).engine
    c['SparcSettings'] = lambda: uacpy.SPARC().run_settings(
        uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=BoundaryProperties('rigid')),
        uacpy.Source(depths=20.0, frequencies=200.0),
        uacpy.Receiver(depths=z12, ranges=r20)).engine
    c['OASNSettings'] = lambda: _settings(_oases.OASN()).engine
    c['OASPSettings'] = lambda: _settings(_oases.OASP()).engine
    c['OASRSettings'] = lambda: _settings(_oases.OASR()).engine
    rough = BoundaryProperties('half-space', sound_speed=1650.0, density=1.9,
                               attenuation=0.8, roughness=0.5)
    c['OASSSettings'] = lambda: _settings(_oases.OASS(correlation_length=10.0, rms_roughness=0.5), rough).engine
    c['OASSPSettings'] = lambda: _settings(_oases.OASSP(correlation_length=10.0, rms_roughness=0.5, n_wavenumbers=2048), rough).engine
    c['OASTSettings'] = lambda: _settings(_oases.OAST()).engine
    c['Job'] = lambda: parallel.Job(model=uacpy.Bellhop(), env=None, source=None,
                                    receiver=None, label=20.0)
    c['FlpFile'] = lambda: FlpFile(title='shelf', option='RA', component='P', n_modes=12,
        profile_ranges=np.array([0.0]), source_depths=np.array([20.0]),
        receiver_depths=z12, receiver_ranges=r20, receiver_range_offsets=np.zeros(12))
    c['Flp3dFile'] = lambda: Flp3dFile(title='shelf', option='STD', method='GBT',
        tesselation_check=False, sbp_flag='O', n_modes=12, source_x=0.0, source_y=0.0,
        source_depths=np.array([20.0]), receiver_depths=z12, receiver_ranges=r20,
        bearings_deg=np.linspace(0, 350, 36), node_x=np.zeros(3), node_y=np.zeros(3),
        node_mode_files=('a', 'b', 'c'), elements=np.zeros((1, 3), int))
    c['RtsFile'] = lambda: RtsFile(title='shelf', positions=np.zeros((2, 2)),
        times=np.linspace(0, 1, 1001), pressure=np.zeros((1001, 2)))
    c['Ssp3dFile'] = lambda: Ssp3dFile(n_x=3, n_y=3, n_z=12, x=np.linspace(0, 1000, 3),
        y=np.linspace(0, 1000, 3), z=z12, sound_speed=np.full((12, 3, 3), 1500.0))
    c['PsifFile'] = lambda: PsifFile(n_samples=1024, c0=1500.0, water_min=1480.0,
        sample_rate=1024.0, q_factor=2.0, frequencies=f12, depths=z12, ranges=r20,
        pe_field=np.zeros((12, 12, 20), complex))
    c['OasesRhsHeader'] = lambda: OasesRhsHeader(n_time_samples=1024, freq_min=50.0,
        freq_max=350.0, time_step=0.001, frequency=200.0, source_layer=2,
        n_wavenumbers=4096, interface=0)
    c['OasnNoise'] = lambda: OasnNoise(surface_noise_level_dB=60.0, white_noise_level_dB=40.0)
    c['OasnReplicaGrid'] = lambda: OasnReplicaGrid(z=(10.0, 100.0, 10), c_low=1400.0,
                                                   c_high=1e8)
    # records the compute functions behind the plotters return
    c['ChannelResponse'] = lambda: __import__(
        'uacpy.acoustic_signal.channel', fromlist=['ChannelResponse']
    ).ChannelResponse(np.linspace(-500.0, 375.0, 8), np.ones(8, complex))
    c['BerTheory'] = lambda: __import__(
        'uacpy.comms.metrics', fromlist=['BerTheory']).BerTheory(
        np.arange(0.0, 12.0, 2.0), np.logspace(-1, -6, 6), scheme='qpsk')
    c['RocCurve'] = lambda: __import__(
        'uacpy.sonar.detection', fromlist=['RocCurve']).RocCurve(
        np.logspace(-6, -0.01, 16), np.linspace(0.1, 1.0, 16),
        deflection=2.0)
    c['CumulativeExposure'] = lambda: __import__(
        'uacpy.core.acoustics.levels', fromlist=['CumulativeExposure']
    ).CumulativeExposure(times=np.array([0.25, 0.5, 0.75, 1.0]),
                         levels_dB=np.array([114.0, 117.0, 118.75, 120.0]),
                         ref=1e-6)
    c['WavenumberSampling'] = lambda: uacpy.acoustics.wavenumber_sampling(
        200.0, c_low=1400.0, c_high=1e9, delta_k=1e-4, rmax=8000.0,
        water_sound_speed=1500.0, seabed_sound_speed=1700.0)
    c['SSPDiagnostics'] = lambda: uacpy.acoustics.ssp_diagnostics(
        SoundSpeedProfile.from_munk(5000.0).depths,
        SoundSpeedProfile.from_munk(5000.0).sound_speed[:, 0],
        seafloor_depth=5000.0)
    c['FieldStatistics'] = lambda: __import__(
        'uacpy.core.results.metrics',
        fromlist=['FieldStatistics']).FieldStatistics(
        labels=('Bellhop', 'Kraken'), mean_dB=np.array([62.0, 63.5]),
        std_dB=np.array([8.0, 7.5]),
        rms_dB=np.array([[0.0, 4.4], [4.4, 0.0]]), depth=50.0,
        kinds=('pressure', 'pressure'))
    c['ModeDispersion'] = lambda: __import__(
        'uacpy.core.results.modes', fromlist=['ModeDispersion']
    ).ModeDispersion(frequencies=np.array([50.0, 100.0, 150.0]),
                     phase_speeds=np.full((3, 4), 1510.0),
                     group_frequencies=np.array([75.0, 125.0]),
                     group_speeds=np.full((2, 4), 1490.0), model='Kraken',
                     backend='kraken', model_source_id='acoustics_toolbox')
    c['ExcitationPattern'] = lambda: __import__(
        'uacpy.core.results.modes', fromlist=['ExcitationPattern']
    ).ExcitationPattern(grazing_angles_deg=np.linspace(2.0, 30.0, 14),
                        excitation=np.linspace(0.1, 0.8, 14),
                        pattern_angles_deg=np.linspace(0.0, 90.0, 721),
                        pattern=np.linspace(0.0, 7.0, 721),
                        directional=False, sound_speed=1500.0, n_sources=7,
                        aperture=60.0, model='Kraken', backend='kraken',
                        model_source_id='acoustics_toolbox')
    # the records the PE grid scorer and the rams stability rule return
    from uacpy.models import pe_grid
    c['GridChoice'] = lambda: pe_grid.GridChoice(
        dr=5.0, dz=0.25, predicted_error=8e-4, growth=0.0, c0=1500.0,
        kz_max=0.42, alpha=0.08, n_pade=8, xi_min=-0.2, xi_max=0.0,
        xi_stab_min=-1.0, xi_stab_max=0.1, trapped_end_binds=False)
    c['GrowthMargin'] = lambda: pe_grid.GrowthMargin(
        floor=1e-5, floor_leak=2e-5, floor_xi=-0.6, floor_excess=-1e-5,
        growth=3e-5, leak=4e-5, xi=-0.5, grazing_deg=45.0, excess=-1e-5)
    return c


#: Classes with no realistic instance of their own: abstract bases.
_ABSTRACT = {
    'uacpy.core.absorption.Absorption',
    'uacpy.core.results._base.Result',
    'uacpy.core.run_settings.EngineSettings',
    'uacpy.models.base.PropagationModel',
    'uacpy.models.oases._base.OASES',
}

#: A second constructor inside the parentheses: ``Name(`` after the head.
_NESTED_CONSTRUCTOR = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\(")


def _built():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return {key: build() for key, build in _instances().items()}


@pytest.fixture(scope='module')
def built():
    return _built()


def _public_classes():
    """Every class a public (no ``_``-prefixed component) uacpy module
    lists in ``__all__``, by dotted name; exceptions and enums excluded."""
    import enum
    found = {}
    for info in pkgutil.walk_packages(uacpy.__path__, 'uacpy.'):
        parts = info.name.split('.')[1:]
        if 'tests' in parts or 'third_party' in parts or any(
                p.startswith('_') for p in parts):
            continue
        module = importlib.import_module(info.name)
        for name in getattr(module, '__all__', ()):
            obj = getattr(module, name, None)
            if (inspect.isclass(obj) and obj.__module__.startswith('uacpy')
                    and not issubclass(obj, (BaseException, enum.Enum))):
                found[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return found


@pytest.mark.requires_binary
def test_every_public_class_prints_one_line_without_a_nested_constructor(built):
    bad = []
    for dotted, cls in sorted(_public_classes().items()):
        if dotted in _ABSTRACT:
            continue
        objs = [obj for obj in built.values() if type(obj) is cls]
        if not objs:
            bad.append(f"{dotted}: no instance in _instances()")
            continue
        for obj in objs:
            text = repr(obj)
            head = f"{cls.__name__}("
            # A run record and the engine status table print one aligned
            # line per entry between ``Name(`` and ``)``.
            if isinstance(obj, (RunSettings, EngineSettings, EngineStatus)):
                ok = (text.startswith(head + '\n') and text.endswith('\n)'))
            else:
                inner = text[len(head):-1]
                ok = ('\n' not in text and text.startswith(head)
                      and text.endswith(')')
                      and not _NESTED_CONSTRUCTOR.search(inner))
            if not ok:
                bad.append(f"{dotted}: {text[:160]!r}")
    assert not bad, '\n'.join(bad)
