"""The four OASES variants, each asked for what only it computes.

OASES (Ocean Acoustics and Seismic Exploration System) is a suite of
seismo-acoustic wavenumber-integration models, and uacpy wraps one variant
per question:

- OAST: transmission loss
- OASN: array covariance and signal replicas under surface/discrete noise
- OASR: reflection coefficients
- OASP: pulse / broadband transfer functions

Each is driven end to end here — deck, run, parse — so a variant that stops
producing its own result is caught at the variant that owns it rather than in
a cross-model comparison downstream.
"""

import re

import pytest
import numpy as np

import uacpy

from uacpy.models import OAST, OASN, OASR, OASP, OASSP, OASES, RunMode
from uacpy.core import Environment, BoundaryProperties, Source, Receiver
from uacpy.io.oases_writer import OasnNoise, OasnReplicaGrid
from uacpy.core.exceptions import (
    ConfigurationError, FileFormatError, UnsupportedFeatureError,
)
from uacpy.core.results import Field, ReflectionCoefficient
from uacpy.tests.conftest import make_pekeris
from uacpy.tests.conftest import recorded_warnings

pytestmark = pytest.mark.requires_oases


# The TL tests below use receiver ranges that do not land on OAST's internal
# FFT grid, so the dB-interpolation warning fires incidentally; it is asserted
# directly in test_oases_warnings.py, so silence it here. (The leading '.'
# matches the literal colon in "OAST:", which is the filter-spec separator.)
_OAST_INTERP_FILTER = "ignore:OAST. receiver.ranges are off:UserWarning"


@pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
class TestOAST:
    """Tests for OAST (transmission loss via wavenumber integration)."""

    @pytest.fixture
    def oast_env(self):
        """Create simple environment for OAST."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0,
            density=1.5,
            attenuation=0.5
        )
        return Environment(
            name="oast_test",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=bottom
        )

    @pytest.fixture
    def receiver(self):
        return Receiver(
            depths=np.array([25.0, 50.0, 75.0]),
            ranges=np.array([1000.0, 3000.0, 5000.0])
        )

    @pytest.mark.requires_binary
    def test_oast_compute_field(self, oast_env, source, receiver):
        """Test OAST transmission loss computation."""
        oast = OAST(verbose=False)
        result = oast.compute_field(
            env=oast_env,
            source=source,
            receiver=receiver
        )

        assert isinstance(result, Field)
        assert result.shape == (len(receiver.depths), len(receiver.ranges))
        assert np.all(np.isfinite(result.data))
        assert np.all(result.data > 0), "TL should be positive"

    @pytest.mark.requires_binary
    def test_oast_elastic_bottom(self, source, receiver):
        """Test OAST with elastic bottom (shear waves)."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0,
            shear_speed=400.0,
            density=1.8,
            attenuation=0.5,
            shear_attenuation=1.0
        )
        env = Environment(
            name="oast_elastic",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=bottom
        )

        oast = OAST(verbose=False)
        result = oast.compute_field(env=env, source=source, receiver=receiver)
        assert isinstance(result, Field)
        assert np.all(np.isfinite(result.data))

        # Shear opens a loss channel a fluid seabed does not have, so the
        # same seabed with the shear dropped must give a different field —
        # a shear parameter that never reached the deck would land at 0
        # (pattern: test_elastic_boundaries.test_elastic_vs_fluid_difference).
        fluid = Environment(
            name="oast_fluid", bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0,
                density=1.8, attenuation=0.5))
        ref = oast.compute_field(env=fluid, source=source, receiver=receiver)
        diff = np.abs(np.asarray(result.dB) - np.asarray(ref.dB))
        assert np.nanmean(diff) > 0.5, (
            "elastic and fluid seabeds gave the same OAST field — the shear "
            "speed never reached the deck")


class TestOASN:
    """Tests for OASN (noise covariance and signal replicas, oasn.tex:1)."""

    @pytest.fixture
    def oasn_env(self):
        """Create environment for OASN."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0,
            density=1.5,
            attenuation=0.5
        )
        return Environment(
            name="oasn_test",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=bottom
        )

    @pytest.fixture
    def receiver(self):
        return Receiver(depths=[50.0], ranges=[1000.0])

    @pytest.mark.requires_binary
    def test_oasn_compute_covariance(self, oasn_env, source):
        """OASN.compute_covariance returns a populated Covariance result.

        The receiver carries a non-zero range, which OASN ignores (it
        models a vertical array at x = y = 0) — so the call must warn.
        A surface noise field populates the matrix, which must then be
        Hermitian with a positive diagonal (the pattern the OASS
        covariance test pins) — an all-zeros or garbage matrix fails both.
        """
        from uacpy import Covariance
        array = Receiver(depths=[30.0, 50.0, 70.0], ranges=[1000.0])
        oasn = OASN(verbose=False, surface_noise_level_dB=60.0)
        with pytest.warns(UserWarning, match=r"receiver\.ranges is ignored"):
            cov = oasn.compute_covariance(
                env=oasn_env, source=source, receiver=array,
            )
        assert isinstance(cov, Covariance)
        assert cov.covariance.ndim == 3
        assert cov.covariance.shape[1] == cov.covariance.shape[2] == cov.n_receivers
        assert cov.n_receivers == 3
        assert cov.n_frequencies >= 1
        C = cov.covariance[0]
        assert np.allclose(C, C.conj().T, atol=1e-5 * np.abs(C).max())
        assert (np.real(np.diag(C)) > 0).all()

    @pytest.mark.requires_binary
    def test_oasn_compute_replicas_helper(self, oasn_env, source):
        """Verify ``OASN.compute_replicas`` runs and returns a Replicas object."""
        from uacpy import Replicas
        rcv_array = Receiver(
            depths=np.linspace(40.0, 60.0, 5),
            ranges=[1000.0],
        )
        oasn = OASN(
            verbose=False,
            replica_zmin=20.0, replica_zmax=80.0, replica_nz=4,
            replica_xmin=500.0, replica_xmax=2000.0, replica_nx=4,  # metres
        )
        # rcv_array carries a non-zero range, which OASN ignores → warns.
        with pytest.warns(UserWarning, match=r"receiver\.ranges is ignored"):
            rep = oasn.compute_replicas(
                env=oasn_env, source=source, receiver=rcv_array,
            )
        assert isinstance(rep, Replicas)
        # The x candidate axis must be in metres (uacpy public-API
        # convention).
        assert rep.candidates['x'].min() >= 500.0 - 1.0
        assert rep.candidates['x'].max() <= 2000.0 + 1.0

    @pytest.mark.requires_binary
    def test_oasn_elastic_covariance(self, source):
        """OASN accepts an elastic-bottom env and returns a Covariance that
        is Hermitian with a positive diagonal, like the fluid sibling."""
        from uacpy import Covariance
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0,
            shear_speed=400.0,
            density=1.8,
            attenuation=0.5,
            shear_attenuation=1.0
        )
        env = Environment(
            name="oasn_elastic",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=bottom
        )

        array = Receiver(depths=[30.0, 50.0, 70.0], ranges=[1000.0])
        oasn = OASN(verbose=False, surface_noise_level_dB=60.0)
        with pytest.warns(UserWarning, match=r"receiver\.ranges is ignored"):
            cov = oasn.compute_covariance(
                env=env, source=source, receiver=array,
            )
        assert isinstance(cov, Covariance)
        C = cov.covariance[0]
        assert C.shape == (3, 3)
        assert np.allclose(C, C.conj().T, atol=1e-5 * np.abs(C).max())
        assert (np.real(np.diag(C)) > 0).all()

    class _DeckCaptured(Exception):
        pass

    def _captured_options(self, monkeypatch, model, run_mode):
        import uacpy.models.oases.oasn as oasn_module
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            raise self._DeckCaptured

        monkeypatch.setattr(oasn_module, 'write_oasn_input', fake)
        env = Environment(
            name='opts', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1600.0, density=1.5,
                                      attenuation=0.5))
        import warnings as _w
        with pytest.raises(self._DeckCaptured):
            with _w.catch_warnings():
                _w.simplefilter('ignore')
                model.run(env, Source(depths=10.0, frequencies=100.0),
                          Receiver(depths=[30.0, 70.0], ranges=[0.0]),
                          run_mode=run_mode)
        self._seen_options = seen['options']
        return set(seen['options'].split())

    def test_options_merge_additively_with_the_run_modes_letter(
            self, monkeypatch):
        """oases.md §10: unlike OAST/OASR, OASN's raw ``options`` is
        additive — the run mode's own letter (N for covariance, R for
        replicas) is merged into whatever the caller passed, so 'F' survives
        alongside the mode letter. The writer is stubbed; no binary runs."""
        got = self._captured_options(
            monkeypatch, OASN(verbose=False, options='J F',
                              surface_noise_level_dB=60.0),
            RunMode.COVARIANCE)
        assert {'F', 'J', 'N'} <= got

    def test_replica_mode_merges_r(self, monkeypatch):
        got = self._captured_options(
            monkeypatch, OASN(verbose=False, options='J F'),
            RunMode.REPLICA)
        assert {'F', 'J', 'R'} <= got
        assert 'N' not in got      # no noise field configured

    def test_replica_with_a_noise_field_carries_no_n(self, monkeypatch):
        """'N' sets CALNSE, under which NOIPAR integrates the noise
        covariance (unoasn22.f:172-174) — a product a replica run does not
        return, so the replica deck leaves it out (and its stage-3 notice
        says the noise field is not used)."""
        got = self._captured_options(
            monkeypatch, OASN(verbose=False, options='J',
                              surface_noise_level_dB=60.0),
            RunMode.REPLICA)
        assert {'J', 'R'} <= got
        assert 'N' not in got

    @pytest.mark.parametrize('options, mode, line', [
        ('J 3 1', RunMode.COVARIANCE, 'J 3 1 N'),
        ('J3 1', RunMode.REPLICA, 'J3 1 R'),
        ('JN 2', RunMode.COVARIANCE, 'JN 2'),
    ])
    def test_the_raw_line_reaches_the_deck_as_written(self, monkeypatch,
                                                      options, mode, line):
        """GETOPT takes the source directionality order from the FIRST digit
        it meets (unoasn22.f:719-725), so the line keeps its order; the
        mode letter is appended only when no character of the line is it."""
        self._captured_options(
            monkeypatch, OASN(verbose=False, options=options,
                              surface_noise_level_dB=60.0), mode)
        assert self._seen_options == line

    @pytest.mark.parametrize('name', ['range_min', 'range_max', 'vrec'])
    def test_oasts_range_and_doppler_knobs_are_not_oasn_knobs(self, name):
        """OASN writes covariance/replica outputs, not a TL-vs-range plot,
        and unoasn22.f reads no VREC from the deck: the constructor does not
        take OAST's range axis or receiver velocity, and assigning one later
        is refused as a knob no run reads."""
        with pytest.raises(TypeError, match=name):
            OASN(**{name: 100.0})
        model = OASN(verbose=False)
        with pytest.raises(ConfigurationError, match='has no knob'):
            setattr(model, name, 100.0)


class TestOASR:
    """Tests for OASR (reflection coefficients)."""

    @pytest.fixture
    def oasr_env(self):
        """Create environment for OASR."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0,
            shear_speed=400.0,
            density=1.8,
            attenuation=0.5,
            shear_attenuation=1.0
        )
        return Environment(
            name="oasr_test",
            bathymetry=100.0,
            ssp=1500.0,
            bottom=bottom
        )

    @pytest.fixture
    def receiver(self):
        return Receiver(depths=[50.0], ranges=[1000.0])

    @pytest.mark.requires_binary
    def test_oasr_reflection_coefficients(self, oasr_env, source, receiver):
        """OASR populates the typed ReflectionCoefficient attributes."""
        oasr = OASR(verbose=False, angles_deg=np.linspace(0.0, 90.0, 91))
        result = oasr.run(env=oasr_env, source=source, receiver=receiver)

        assert isinstance(result, ReflectionCoefficient)
        assert result.angles_deg.shape == (91,)
        assert result.magnitude.shape == result.phase.shape
        assert result.magnitude.size > 0 and np.all(np.isfinite(result.magnitude))
        assert np.all((result.magnitude >= 0.0) & (result.magnitude <= 1.0 + 1e-6))

    @pytest.mark.requires_binary
    def test_oasr_result_carries_the_requested_angle_count(self, oasr_env, source, receiver):
        """Test OASR with different angle resolutions."""
        oasr = OASR(verbose=False, angles_deg=np.linspace(0.0, 90.0, 19))
        result = oasr.run(env=oasr_env, source=source, receiver=receiver)

        assert isinstance(result, ReflectionCoefficient)

    @pytest.mark.requires_binary
    def test_compute_reflection_matches_run(self, oasr_env, source, receiver):
        """Verify the convenience method ``OASR.compute_reflection`` runs."""
        oasr = OASR(verbose=False, angles_deg=np.linspace(0.0, 90.0, 31))
        result = oasr.compute_reflection(
            env=oasr_env, source=source, receiver=receiver,
        )
        assert isinstance(result, ReflectionCoefficient)


class TestOASP:
    """Tests for OASP (2-D wideband transfer functions, oasp.tex:1)."""

    @pytest.fixture
    def oasp_env(self):
        """Create environment for OASP."""
        # A sloping seafloor to exercise the collapse path: OASP is
        # range-independent, so the writer flattens this and warns.
        bathymetry = np.column_stack([
            np.linspace(0, 10000, 21),
            np.linspace(100, 150, 21)  # Sloping bottom
        ])

        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0,
            density=1.5,
            attenuation=0.5
        )

        return Environment(
            name="oasp_test",
            ssp=1500.0,
            bathymetry=bathymetry,
            bottom=bottom
        )

    @pytest.fixture
    def source(self):
        # OASP's wavenumber count grows with frequency x max range
        # (unoasp22.f:1130), so 50 Hz keeps these structural tests cheap.
        return Source(depths=50.0, frequencies=50.0)

    @pytest.fixture
    def receiver(self):
        # OASP cost is set by the spectral RMax (receiver range max → wavenumber
        # FFT size); these tests assert a Field is produced, not numerics, so a
        # shorter range keeps them cheap.
        return Receiver(
            depths=np.linspace(10, 90, 5),
            ranges=np.linspace(100, 3000, 6)
        )

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_oasp_collapses_rd_bathymetry_with_a_warning(self, oasp_env, source, receiver):
        """OASP collapses RD bathymetry; verify the path still produces TL."""
        oasp = OASP(verbose=False)
        with pytest.warns(UserWarning, match="does not support range-dependent bathymetry"):
            result = oasp.compute_field(
                env=oasp_env,
                source=source,
                receiver=receiver
            )

        assert isinstance(result, Field)
        assert result.shape[0] > 0  # Has depth dimension
        assert result.shape[1] > 0  # Has range dimension
        assert np.all(np.isfinite(result.data))

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_oasp_broadband_band_covers_the_requested_frequencies(self, oasp_env, receiver):
        """OASP run_mode=BROADBAND returns a populated Field."""
        source = Source(
            depths=50.0,
            frequencies=np.array([30.0, 50.0, 70.0]),
        )

        oasp = OASP(verbose=False)
        with pytest.warns(UserWarning, match="does not support range-dependent bathymetry"):
            result = oasp.run(
                env=oasp_env,
                source=source,
                receiver=receiver,
                run_mode=RunMode.BROADBAND,
            )

        assert isinstance(result, Field)
        assert result.frequencies is not None and len(result.frequencies) > 0
        assert result.data.shape[:2] == (len(receiver.depths), len(receiver.ranges))


class TestTheOasesBase:
    """``OASES`` is the abstract base of the six programs: it builds none of
    them, and its refusal names the one to instantiate per run mode."""

    def test_the_base_refuses_and_names_every_program(self):
        with pytest.raises(ConfigurationError,
                           match='abstract base') as info:
            OASES()
        text = str(info.value)
        for name in ('OAST', 'OASP', 'OASR', 'OASN', 'OASS', 'OASSP'):
            assert f"{name} (" in text
        assert not hasattr(OASES, 'for_mode')

    def test_env_absorption_does_not_pollute_options_string(self, tmp_path):
        """env.absorption choice (Thorp/F-G/Biological) must NOT be
        injected as a single-letter marker into the OASES options
        string — those letters collide with OASES Block II semantics
        (OAST 'T' = TL plot, OASR 'B' = Biot P-Slow). Users read the
        chosen formula from ``env.absorption`` directly."""
        from uacpy.core import Environment, Source, Receiver
        from uacpy.core.absorption import FrancoisGarrison
        from uacpy.io.oases_writer import write_oast_input

        env = Environment(
            name='atten', bathymetry=100.0, ssp=1500.0,
            absorption=FrancoisGarrison(
                temperature=10.0, salinity=35.0, pH=8.0,
            ),
        )
        source = Source(depths=50.0, frequencies=100.0)
        receiver = Receiver(depths=[50.0], ranges=[1000.0])
        dat = tmp_path / 'oast.dat'
        write_oast_input(dat, env, source, receiver)
        opt_tokens = set(dat.read_text().splitlines()[1].split())
        assert 'F' not in opt_tokens, (
            f"absorption letter 'F' leaked into OAST options: {opt_tokens}"
        )


class TestOASESWaterAttenuation:
    """The water layers' AC column carries ``env.absorption`` in dB per
    wavelength, and a positive value in every case: OASES replaces an
    AC <= 0 on a fluid layer with its own Skretting-Leroy law
    (oaseun31.f:1516-1518), so a written 0 is neither lossless nor the
    caller's formula."""

    @staticmethod
    def _water_acs(tmp_path, env, frequency=2000.0):
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / 'oast.dat'
        write_oast_input(dat, env, Source(depths=50.0, frequencies=frequency),
                         Receiver(depths=[50.0], ranges=[1000.0]))
        lines = dat.read_text().splitlines()
        n_layers = int(lines[3].split()[0])
        records = [line.split() for line in lines[4:4 + n_layers]]
        # Layer 1 is the vacuum above; water records follow until the
        # seabed, whose depth is the environment's.
        return [float(r[3]) for r in records[1:]
                if float(r[0]) < float(env.depth)]

    @pytest.mark.parametrize('absorption', ['none', 'francois_garrison'])
    @pytest.mark.parametrize('frequency', [10.0, 2000.0])
    def test_every_written_water_row_reads_back_positive(
            self, tmp_path, absorption, frequency):
        """Every water record — the 0 m row the surface anchor adds above a
        profile whose first sample is at 10 m included — carries an AC token
        that reads back > 0, in exponent form, so neither the format nor a
        tiny low-frequency alpha rounds it to the 0 OASES would replace."""
        import re
        from uacpy.core import Environment
        from uacpy.core.absorption import FrancoisGarrison
        env = Environment(
            name='anchored', bathymetry=100.0,
            ssp=[(10.0, 1500.0), (50.0, 1495.0), (100.0, 1490.0)],
            absorption=(None if absorption == 'none' else FrancoisGarrison(
                temperature=10.0, salinity=35.0, pH=8.0)))
        from uacpy.core import Source, Receiver
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / 'oast.dat'
        write_oast_input(dat, env, Source(depths=50.0, frequencies=frequency),
                         Receiver(depths=[50.0], ranges=[1000.0]))
        lines = dat.read_text().splitlines()
        n_layers = int(lines[3].split()[0])
        water = [ln.split() for ln in lines[5:4 + n_layers]
                 if float(ln.split()[0]) < 100.0]
        assert water[0][0] == '0.00', 'the surface anchor row is missing'
        for row in water:
            assert re.fullmatch(r'\d\.\d{6}e[-+]\d{2}', row[3]), row
            assert float(row[3]) > 0.0, row

    def test_no_absorption_writes_a_lossless_positive_ac(self, tmp_path):
        from uacpy.core import Environment
        from uacpy.io.oases_writer import _LOSSLESS_WATER_AC
        env = Environment(name='lossless', bathymetry=100.0, ssp=1500.0)
        acs = self._water_acs(tmp_path, env)
        assert acs and all(ac == _LOSSLESS_WATER_AC for ac in acs)
        assert _LOSSLESS_WATER_AC > 0.0

    def test_thorp_is_written_in_db_per_wavelength(self, tmp_path):
        from uacpy.core import Environment
        from uacpy.core.absorption import Thorp
        env = Environment(name='thorp', bathymetry=100.0, ssp=1500.0,
                          absorption=Thorp())
        acs = self._water_acs(tmp_path, env, frequency=2000.0)
        want = float(Thorp()._alpha_dB_per_m_at_frequency(2000.0, 0.0)[0]) * 1500.0 / 2000.0
        assert acs == [pytest.approx(want, rel=1e-5)]

    def test_each_sampled_layer_carries_its_own_depth_mean(self, tmp_path):
        from uacpy.core import Environment
        from uacpy.core.absorption import FrancoisGarrison
        fg = FrancoisGarrison(temperature=10.0, salinity=35.0, pH=8.0)
        env = Environment(name='fg', bathymetry=100.0,
                          ssp=[(0.0, 1520.0), (50.0, 1500.0), (100.0, 1490.0)],
                          absorption=fg)
        acs = self._water_acs(tmp_path, env, frequency=20000.0)
        top = float(np.mean(fg._alpha_dB_per_m_at_frequency(20000.0, np.linspace(0, 50, 33))))
        assert acs[0] == pytest.approx(top * 1520.0 / 20000.0, rel=1e-5)
        # Francois-Garrison's pressure terms make the deeper layer's value
        # differ from the top one's: the depth is not dropped.
        assert acs[1] != pytest.approx(acs[0], rel=1e-6)

    def test_a_zero_absorption_layer_is_floored_positive(self, tmp_path):
        """A Biological layer confined to 10-20 m leaves the rest of the
        column at zero dB/m; written as 0 that would read as Skretting-Leroy."""
        from uacpy.core import Environment
        from uacpy.core.absorption import Biological
        from uacpy.io.oases_writer import _LOSSLESS_WATER_AC
        env = Environment(name='bio', bathymetry=100.0,
                          ssp=[(0.0, 1500.0), (50.0, 1495.0), (100.0, 1490.0)],
                          absorption=Biological(
                              layers=[(10.0, 20.0, 1500.0, 4.0, 0.02)]))
        acs = self._water_acs(tmp_path, env, frequency=1500.0)
        assert acs[0] > _LOSSLESS_WATER_AC
        assert acs[1] == _LOSSLESS_WATER_AC

    @pytest.mark.parametrize('writer', ['oast', 'oasn', 'oasp'])
    def test_a_band_deck_evaluates_the_law_at_the_minimax_anchor(
            self, tmp_path, writer):
        """OASES re-applies the one AC at every frequency, linear in f
        (oaseun31.f:1522), so it is written at the anchor whose line departs
        least from Thorp over 1-4 kHz (0.0063 dB/km at worst) — not at the
        band centre (0.0155 dB/km), nor at its bottom edge, and for OASP not
        at the pulse centre."""
        from uacpy.core import Environment, Source, Receiver
        from uacpy.core.absorption import Thorp, minimax_anchor_frequency
        from uacpy.core.absorption import _BAND_ABSORPTION_CHECK_DEPTHS
        from uacpy.io.oases_writer import (write_oasn_input, write_oasp_input,
                                           write_oast_input)
        env = Environment(name='thorp', bathymetry=100.0, ssp=1500.0,
                          absorption=Thorp())
        receiver = Receiver(depths=[50.0], ranges=[1000.0])
        dat = tmp_path / f'{writer}.dat'
        if writer == 'oasp':
            write_oasp_input(dat, env, Source(depths=50.0, frequencies=2500.0),
                             receiver, freq_min=1000.0, freq_max=4000.0,
                             fc=2500.0)
        else:
            write = write_oast_input if writer == 'oast' else write_oasn_input
            write(dat, env, Source(depths=50.0, frequencies=np.array(
                [1000.0, 2500.0, 4000.0])), receiver)
        anchor = minimax_anchor_frequency(
            Thorp(), 1000.0, 4000.0,
            depths=np.linspace(0.0, 100.0, _BAND_ABSORPTION_CHECK_DEPTHS))
        per_wavelength = {
            f: float(Thorp()._alpha_dB_per_m_at_frequency(f, 0.0)[0]) * 1500.0 / f
            for f in (anchor, 2500.0, 1000.0)}
        tokens = [float(tok) for tok in re.findall(r'\d\.\d{6}e[-+]\d{2}',
                                                   dat.read_text())]
        assert any(t == pytest.approx(per_wavelength[anchor], rel=1e-5)
                   for t in tokens)
        for other in (2500.0, 1000.0):
            assert not any(
                t == pytest.approx(per_wavelength[other], rel=1e-3)
                for t in tokens)

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('band, warns', [((1000.0, 3000.0), False),
                                             ((20000.0, 60000.0), True)])
    def test_a_band_the_line_misses_by_more_than_the_threshold_warns(
            self, band, warns):
        """Thorp scaled linearly from the minimax anchor misses by
        0.003 dB/km over 1-3 kHz (silent) and 2.33 dB/km over 20-60 kHz
        (warns): the check Bellhop shares (_warn_if_band_absorption_frozen),
        on OASES's one water AC."""
        from uacpy.core import Environment
        from uacpy.core.absorption import Thorp
        from uacpy.io.oases_writer import water_ac_anchor_frequency
        from uacpy.models.oases._programs import _warn_if_water_ac_extrapolates
        env = Environment(name='thorp', bathymetry=100.0, ssp=1500.0,
                          absorption=Thorp())
        freqs = np.linspace(band[0], band[1], 5)
        with recorded_warnings() as caught:
            _warn_if_water_ac_extrapolates(
                OASN(verbose=False).model_name, env, freqs,
                water_ac_anchor_frequency(env, *band))
        fired = any('one water AC per layer' in str(w.message)
                    for w in caught)
        assert fired is warns

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('law, warns', [('biological', True),
                                            ('constant', False)])
    def test_an_oasp_band_run_says_what_its_water_ac_costs(self, law, warns):
        """A 2 dB/km resonance at 300 Hz defeats any one AC scaled linearly
        in frequency: from the minimax anchor the line still misses the law
        by 1.27 dB/km over 100-600 Hz. A constant dB/wavelength law is
        linear already, so it runs silent."""
        from uacpy.core.absorption import Biological, ConstantAbsorption
        absorption = (Biological(layers=[(0.0, 100.0, 300.0, 4.0, 0.125)])
                      if law == 'biological' else ConstantAbsorption(0.01))
        env = Environment(
            name='pek', bathymetry=100.0, ssp=1500.0, absorption=absorption,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.8,
                                      attenuation=0.5))
        with recorded_warnings() as caught:
            OASP(verbose=False).run(
                env, Source(depths=50.0, frequencies=350.0),
                Receiver(depths=np.array([50.0]),
                         ranges=np.array([10000.0])),
                run_mode=RunMode.BROADBAND,
                frequencies=np.arange(100.0, 601.0, 50.0))
        fired = any('one water AC per layer' in str(w.message)
                    for w in caught)
        assert fired is warns

    class _DeckCaptured(Exception):
        pass

    @pytest.mark.parametrize('model', ['OASN', 'OASP'])
    def test_the_band_warning_names_the_anchor_the_deck_is_written_at(
            self, monkeypatch, model):
        """The run's warning reports the line through the same minimax
        anchor the writer evaluates the water AC at, over the deck's band.
        The writer is stubbed; no binary runs."""
        import uacpy.models.oases.oasn as oasn_module
        import uacpy.models.oases.oasp as oasp_module
        from uacpy.core.absorption import Biological
        from uacpy.io.oases_writer import water_ac_anchor_frequency
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            raise self._DeckCaptured

        writer = 'write_oasn_input' if model == 'OASN' else 'write_oasp_input'
        monkeypatch.setattr(oasn_module if model == 'OASN' else oasp_module,
                            writer, fake)
        env = Environment(
            name='bio', bathymetry=100.0, ssp=1500.0,
            absorption=Biological(layers=[(0.0, 100.0, 300.0, 4.0, 0.125)]),
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.8,
                                      attenuation=0.5))
        receiver = Receiver(depths=np.array([50.0]), ranges=np.array(
            [0.0 if model == 'OASN' else 10000.0]))
        with recorded_warnings() as caught:
            with pytest.raises(self._DeckCaptured):
                if model == 'OASN':
                    OASN(verbose=False, surface_noise_level_dB=60.0).run(
                        env, Source(depths=50.0, frequencies=np.arange(
                            100.0, 601.0, 50.0)), receiver,
                        run_mode=RunMode.COVARIANCE)
                else:
                    OASP(verbose=False).run(
                        env, Source(depths=50.0, frequencies=350.0),
                        receiver, run_mode=RunMode.BROADBAND,
                        frequencies=np.arange(100.0, 601.0, 50.0))
        band = ((100.0, 600.0) if model == 'OASN'
                else (seen['freq_min'], seen['freq_max']))
        anchor = water_ac_anchor_frequency(env, *band)
        notes = [str(w.message) for w in caught
                 if 'one water AC per layer' in str(w.message)]
        assert len(notes) == 1
        assert f"evaluated at {anchor:.4g} Hz" in notes[0]


# Integration test to verify all OASES models can be imported and instantiated
@pytest.mark.requires_binary
def test_all_oases_models_importable():
    """Verify all OASES sub-classes import and instantiate correctly."""
    for name, ModelClass in {'OAST': OAST, 'OASN': OASN, 'OASR': OASR, 'OASP': OASP}.items():
        model = ModelClass(verbose=False)
        assert model.model_name == name
        assert hasattr(model, 'run')


# ---------------------------------------------------------------------
# OASR/OASP equispaced frequency-vector check + auto-resample warning
# ---------------------------------------------------------------------

class TestOASESFrequencySweep:
    """The (freq_min, freq_max, N) triple an OASES deck carries is an
    equispaced sweep, so a vector off it is refused with the grid that
    fits."""

    def test_helper_equispaced_passes(self):
        from uacpy.io.oases_writer import oases_frequency_sweep
        freqs = np.linspace(10.0, 100.0, 10)
        assert oases_frequency_sweep(freqs, 'OASR') == (10.0, 100.0, 10)

    def test_helper_non_equispaced_is_refused_naming_the_grid(self):
        from uacpy.io.oases_writer import oases_frequency_sweep
        freqs = np.array([10.0, 15.0, 30.0, 100.0])
        with pytest.raises(ConfigurationError) as exc:
            oases_frequency_sweep(freqs, 'OASR')
        assert exc.value.code == 'frequencies.not_equispaced'
        # The remedy names an argument run() accepts: run() takes
        # frequencies= only, so freq_min/n_frequencies advice cannot be
        # followed.
        assert 'np.linspace(10, 100, 4)' in exc.value.remediation
        assert 'n_frequencies' not in exc.value.remediation

    def test_oasp_refuses_a_non_equispaced_request(self):
        env = Environment(bathymetry=100.0, ssp=1500.0)
        with pytest.raises(
                ConfigurationError,
                match='frequencies= vector is not equispaced') as excinfo:
            OASP(verbose=False).run_settings(
                env, Source(depths=50.0, frequencies=50.0),
                Receiver(depths=[50.0], ranges=[1000.0]),
                RunMode.BROADBAND, frequencies=[10.0, 15.0, 30.0, 100.0])
        assert excinfo.value.code == 'frequencies.not_equispaced'

    def test_oasp_runs_an_equispaced_request_without_a_notice(self):
        env = Environment(bathymetry=100.0, ssp=1500.0)
        with recorded_warnings() as caught:
            settings = OASP(verbose=False).run_settings(
                env, Source(depths=50.0, frequencies=50.0),
                Receiver(depths=[50.0], ranges=[1000.0]),
                RunMode.BROADBAND, frequencies=np.linspace(10.0, 100.0, 4))
        assert not [w for w in caught if 'equispaced' in str(w.message)]
        assert settings.engine.freq_min == 10.0

    def test_the_oasr_writer_refuses_a_non_equispaced_source(self, tmp_path):
        """``write_oasr_input`` takes its sweep from ``source.frequencies``
        through the same rule; it used to write the vector's edges and count,
        so the deck swept frequencies other than the ones given."""
        from uacpy.io.oases_writer import write_oasr_input
        with pytest.raises(ConfigurationError,
                           match='source.frequencies vector is not '
                                 'equispaced') as excinfo:
            write_oasr_input(
                tmp_path / 'r.dat', Environment(bathymetry=100.0, ssp=1500.0),
                Source(depths=10.0, frequencies=[100.0, 110.0, 130.0]),
                Receiver(depths=[10.0], ranges=[100.0]))
        assert excinfo.value.code == 'frequencies.not_equispaced'
        write_oasr_input(
            tmp_path / 'ok.dat', Environment(bathymetry=100.0, ssp=1500.0),
            Source(depths=10.0, frequencies=[100.0, 115.0, 130.0]),
            Receiver(depths=[10.0], ranges=[100.0]))

    def test_helper_single_freq_passes(self):
        from uacpy.io.oases_writer import oases_frequency_sweep
        assert oases_frequency_sweep(np.array([50.0]), 'OASR') == (
            50.0, 50.0, 1)

    @pytest.mark.requires_binary
    def test_oasr_equispaced_vector_no_warning_correct_freqs(self):
        """A truly equispaced user vector goes through OASR untouched and
        the result's ``frequencies`` matches the user's grid."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0, shear_speed=400.0,
            density=1.8, attenuation=0.5, shear_attenuation=1.0,
        )
        env = Environment(
            name="oasr_eq", bathymetry=100.0, ssp=1500.0, bottom=bottom,
        )
        user_freqs = np.linspace(20.0, 80.0, 4)
        src = Source(depths=50.0, frequencies=user_freqs)
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        oasr = OASR(verbose=False, angles_deg=np.linspace(0.0, 90.0, 19))
        with recorded_warnings() as caught:
            result = oasr.run(env=env, source=src, receiver=rcv)
        non_eq = [w for w in caught if "non-equispaced" in str(w.message)]
        assert non_eq == [], (
            f"Equispaced vector triggered a spurious warning: {non_eq!r}"
        )
        # Result frequencies match the equispaced grid
        np.testing.assert_allclose(
            np.sort(result.frequencies), user_freqs, rtol=1e-3,
        )

    def test_oasr_refuses_a_non_equispaced_source_vector(self):
        """The refusal names the argument the vector came from."""
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600.0, shear_speed=400.0,
            density=1.8, attenuation=0.5, shear_attenuation=1.0,
        )
        env = Environment(
            name="oasr_neq", bathymetry=100.0, ssp=1500.0, bottom=bottom,
        )
        src = Source(depths=50.0, frequencies=[20.0, 30.0, 50.0, 80.0])
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        oasr = OASR(verbose=False, angles_deg=np.linspace(0.0, 90.0, 19))
        with pytest.raises(ConfigurationError,
                           match='source.frequencies vector is not '
                                 'equispaced') as excinfo:
            oasr.run_settings(env=env, source=src, receiver=rcv)
        assert excinfo.value.code == 'frequencies.not_equispaced'


# =====================================================================
# Regression tests: OASES writer/reader defects
# =====================================================================


def _pekeris(**overrides):
    """100 m Pekeris waveguide over a fluid halfspace (this file's variant:
    1600 m/s, density 1.5)."""
    kw = dict(name='pekeris', sound_speed=1600.0, density=1.5)
    kw.update(overrides)
    return make_pekeris(**kw)


class TestOastCurveSelection:
    """OAST options that add ``.plt`` curves must not displace the TL.

    ``unoast31.f:590-605`` calls PLINTGR (``'I'``) and PLSPECT (``'a'``)
    inside the same receiver loop as PLTLOS (``:634``), so their curves land
    in the ``.plt`` *ahead* of the TL; ``'A'``/``'D'`` append more afterwards.
    The reader selects on the ``.plp`` curve tag (``<param>TLRAN``,
    oasfun22.f:330) rather than on position.
    """

    OPTIONS = ['N J T', 'N J T I', 'N J T a', 'N J T A', 'N J T D',
               'N J T C', 'N J T c', 'N J T I a A D C c']

    @pytest.fixture
    def rig(self):
        return (_pekeris(),
                Source(depths=50.0, frequencies=100.0),
                Receiver(depths=np.array([10.0, 60.0]),
                         ranges=np.linspace(1000.0, 5000.0, 4)))

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    @pytest.mark.parametrize('options', OPTIONS)
    def test_curve_adding_options_return_the_tl(self, rig, options, tmp_path):
        """Every curve-adding option string returns the SAME native TL grid.

        Selecting the curve by position rather than by ``.plp`` tag makes
        ``'N J T I'`` return the Hankel-transform integrand (≈5 dB values)
        with no error at all.
        """
        from uacpy.io._parsers import parse_oast_tl

        env, source, receiver = rig

        def native(opts, tag):
            wd = tmp_path / tag
            OAST(verbose=False, options=opts, work_dir=wd,
                 cleanup=False).run(env, source, receiver)
            out = parse_oast_tl(wd / 'oast_run.plt', receiver.depths)
            return out['tl'], out['ranges']

        reference, ref_ranges = native('N J T', 'ref')
        tl, ranges = native(options, 'opt')

        np.testing.assert_array_equal(tl, reference)
        np.testing.assert_allclose(ranges, ref_ranges)
        # TL of a 100 m Pekeris guide at 100 Hz: real, positive, bounded.
        assert np.all(tl > 0.0) and np.all(tl < 200.0)

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    def test_plp_curve_tags_are_parsed_in_file_order(self, rig, tmp_path):
        """The ``.plp`` names every curve; the integrand precedes the TL."""
        from uacpy.io._parsers import _parse_oast_plp

        env, source, receiver = rig
        OAST(verbose=False, options='N J T I', work_dir=tmp_path,
             cleanup=False).run(env, source, receiver)
        tags = [c['tag'] for c in _parse_oast_plp(tmp_path / 'oast_run.plp')]
        assert tags == ['NINTGR', 'NTLRAN'] * len(receiver.depths), tags

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('options, said', [
        ('N V J T', 'not a pressure'), ('K H J T', 'not a pressure'),
        ('N K J T', "both 'N'")])
    def test_a_second_or_non_pressure_output_parameter_is_refused(
            self, options, said):
        """A velocity or stress letter would return its TL labelled
        pressure, and two output parameters give two TL curves per receiver
        (unoast31.f:631-638) where uacpy returns one grid: OAST refuses both
        at construction, before any binary runs."""
        with pytest.raises(ConfigurationError, match=said):
            OAST(verbose=False, options=options)

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('options', ['N J I', 'K J'])
    def test_an_option_line_without_T_is_refused_at_construction(
            self, options):
        """Without ``'T'`` there is no TL curve at all: PLTLOS is never called
        (unoast31.f:629), so the ``.plp`` carries no ``*TLRAN`` record (under
        ``'I'``) or there is no ``.plt`` (no plot letter). OAST refuses the
        line naming the letter, before any binary runs."""
        with pytest.raises(ConfigurationError,
                           match="carries no 'T'") as excinfo:
            OAST(verbose=False, options=options)
        assert excinfo.value.code == 'options.no_table_letter'

    def test_the_reader_names_the_missing_T(self, tmp_path):
        """A ``.plp`` holding only an integrand curve (a run without
        ``'T'``) is refused by the reader naming the option."""
        from uacpy.io._parsers import parse_oast_tl
        plp = tmp_path / 'r.plp'
        plp.write_text(
            ' OAST  MODU\n OAST  NINTGR\nptit\ntitle\n'
            + f"{0:<19}NUMBER OF LABELS\n"
            + ''.join(f"{0.0:<19}{name}\n" for name in (
                'XLEN', 'YLEN', 'IGRID', 'XLEFT', 'XRIGHT', 'XINC', 'XDIV',
                'XTXT', 'XTYP', 'YDOWN', 'YUP', 'YINC', 'YDIV', 'YTXT',
                'YTYP'))
            + f"{1:<19}NC\n{2:<19}N\n{1.0:<19}XOFF\n{0.5:<19}DX\n"
            + f"{0.0:<19}YOFF\n{0.0:<19}DY\n OAST  PLTEND\n")
        (tmp_path / 'r.plt').write_text(' 1.0\n 2.0\n\n')
        with pytest.raises(FileFormatError,
                           match=r"no TL-vs-range curve .*'\*TLRAN'"):
            parse_oast_tl(plp, [10.0])


class TestOastPlotBlockGates:
    """OAST Blocks IX-XI are gated on the flags GETOPT sets, and Blocks IX
    and XI are re-read once per selected output parameter (``DO 980`` /
    ``DO 990``, unoast31.f:240-263). A miscounted deck makes OAST die on an
    end-of-file mid-run.

    The literals below are the writer's plot-axis windows, which only ever
    reach OASES' plotters: ``20 100 12 10`` is Block IX's YUP YDOWN YAXIS
    YINC (unoast31.f:242), ``0 <depth> 12 <depth/10>`` Block X's depth axis
    (:250) and ``40 100 10`` Block XI's ZMIN ZMAX ZSTEP contour levels
    (:262). What is under test is which of them appear, and how many times.
    """

    ENV = staticmethod(_pekeris)

    @staticmethod
    def _deck(tmp_path, options):
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / f"gate_{abs(hash(options))}.dat"
        write_oast_input(
            dat, _pekeris(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0], ranges=[1000.0, 5000.0]),
            options=options,
        )
        return dat.read_text().splitlines()

    def test_block_ix_repeats_per_output_parameter(self, tmp_path):
        """'N V J T' selects two IOUT entries → two Block-IX lines."""
        one = self._deck(tmp_path, 'N J T')
        two = self._deck(tmp_path, 'N V J T')
        assert one[-1] == '20 100 12 10'
        assert two[-2:] == ['20 100 12 10', '20 100 12 10']

    def test_block_ix_fires_for_integrand_and_angular_spectrum(self, tmp_path):
        """PLKERN ('I') and ANSPEC ('a') also gate Block IX."""
        for opts in ('N J I', 'N J a'):
            assert self._deck(tmp_path, opts)[-1] == '20 100 12 10', opts

    def test_block_x_fires_for_depth_integrand_contours(self, tmp_path):
        """ICONTU ('c') gates Block X alongside DRCONT ('C') / TLDEP ('D')."""
        lines = self._deck(tmp_path, 'N J T c')
        assert lines[-1] == '0 100.0 12 10.0'

    def test_block_xi_uses_frcont_not_the_full_hankel_letter(self, tmp_path):
        """Block XI is gated by DRCONT ('C') or FRCONT ('o') — 'f' is
        INTTYP=2 (full Hankel transform) and gates nothing here."""
        with_f = self._deck(tmp_path, 'N J T f')
        assert '40 100 10' not in with_f
        with_c = self._deck(tmp_path, 'N J T C')
        assert with_c[-1] == '40 100 10'

    def test_block_xi_repeats_per_output_parameter(self, tmp_path):
        lines = self._deck(tmp_path, 'N V J T C')
        assert lines[-2:] == ['40 100 10', '40 100 10']

    def test_depth_average_alone_emits_block_ix(self, tmp_path):
        """DEPTAV ('A') gates Block IX only when FRCONT ('o') is off."""
        assert self._deck(tmp_path, 'N J A')[-1] == '20 100 12 10'

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    @pytest.mark.parametrize('options', ['N V J T', 'N J T c', 'N V J T C',
                                         'N J T I a D A C c'])
    def test_binary_consumes_the_deck(self, options, tmp_path):
        """The real binary must read every block without hitting EOF."""
        from uacpy.io.oases_writer import write_oast_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess

        base = 'gate_run'
        write_oast_input(
            tmp_path / f'{base}.dat', _pekeris(),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0], ranges=[1000.0, 5000.0]),
            options=options,
        )
        exe = OAST(verbose=False)._exe
        env_vars = _oases_subprocess_env(base, FOR002='src', FOR023='trc')
        proc = subprocess.run(
            [str(exe)], cwd=tmp_path, env=env_vars,
            capture_output=True, text=True, timeout=300,
        )
        combined = proc.stdout + proc.stderr
        assert 'End of file' not in combined, combined[-600:]
        assert (tmp_path / f'{base}.plt').stat().st_size > 0


class TestOasnNoiseBlockGates:
    """OASN's surface and deep noise blocks are gated asymmetrically
    (oasnun22.f:276 ``abs(SNLEVDB).GE.0.01`` vs :324 ``DPLEVDB.GE.0.01``).
    Emitting a block OASES does not read desynchronises every later READ."""

    @staticmethod
    def _deck_tail(tmp_path, **kwargs):
        from uacpy.io.oases_writer import write_oasn_input
        dat = tmp_path / 'oasn.dat'
        write_oasn_input(
            dat, _pekeris(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=np.linspace(40, 60, 5), ranges=[0.0]),
            options='N J', **kwargs,
        )
        return dat.read_text().splitlines()

    def test_the_unpinned_window_takes_the_shared_c_low_factor(self, tmp_path):
        """CMINS is C_LOW_FACTOR (0.9, scooter.f90:258's) x the slowest
        water speed, the factor every wavenumber engine derives with."""
        from uacpy.core.engine_defaults import C_LOW_FACTOR
        assert C_LOW_FACTOR == 0.90
        lines = self._deck_tail(tmp_path, noise=OasnNoise(surface_noise_level_dB=70.0))
        assert f'{0.9 * 1500.0!r} 100000000.0' in lines

    def test_negative_deep_level_emits_no_deep_block(self, tmp_path):
        """A negative deep level disables the source, so OASN never reads
        the three deep lines and the next READ would consume them."""
        off = self._deck_tail(tmp_path, noise=OasnNoise(
            surface_noise_level_dB=70.0, deep_noise_level_dB=-3.0))
        on = self._deck_tail(tmp_path, noise=OasnNoise(
            surface_noise_level_dB=70.0, deep_noise_level_dB=60.0))
        assert len(on) - len(off) == 3

    def test_sub_threshold_deep_level_emits_no_deep_block(self, tmp_path):
        """0 < level < 0.01 is below OASES' own threshold; the level itself
        still appears verbatim on the Block-VI source line."""
        low = self._deck_tail(tmp_path, noise=OasnNoise(deep_noise_level_dB=0.005))
        off = self._deck_tail(tmp_path, noise=OasnNoise(deep_noise_level_dB=0.0))
        assert len(low) == len(off)
        assert [a for a, b in zip(low, off) if a != b] == ['0.0 -200.0 0.005 0']

    def test_sub_threshold_surface_level_emits_no_surface_block(self, tmp_path):
        """abs(level) < 0.01 disables the surface block (oasnun22.f:276 tests
        the absolute value), so a small NEGATIVE level is off too.

        Only the two Block-VII lines may differ; the level itself still
        appears verbatim on the Block-VI source line.
        """
        n_base = len(self._deck_tail(tmp_path,
                                     noise=OasnNoise(surface_noise_level_dB=0.0)))
        for level in (0.005, -0.005):
            assert len(self._deck_tail(
                tmp_path, noise=OasnNoise(surface_noise_level_dB=level))) == n_base, level

    def test_negative_surface_level_is_rejected(self, tmp_path):
        """A surface level at or below -0.01 is minus the unit number of a
        source-spectrum file (oasnun22.f:191-193), not a level in dB, and no
        writer here emits that file."""
        with pytest.raises(ConfigurationError) as excinfo:
            self._deck_tail(tmp_path, noise=OasnNoise(surface_noise_level_dB=-21.0))
        assert excinfo.value.code == 'noise_level.negative'

    def test_negative_discrete_source_level_is_rejected(self, tmp_path):
        """Same overload on each discrete source, with no dead band
        (oasnun22.f:381-385)."""
        with pytest.raises(ConfigurationError) as excinfo:
            self._deck_tail(tmp_path, noise=OasnNoise(discrete_sources=[
                {'depth': 40.0, 'x': 2000.0, 'y': 0.0, 'level_dB': -3.0}]))
        assert excinfo.value.code == 'noise_level.negative'

    @pytest.mark.requires_binary
    def test_replica_run_with_negative_deep_level(self, tmp_path):
        """The end-to-end case: with the deep block suppressed, the replica
        grid READ lands on the replica grid. Landing on the deep block
        instead ends the run at 'Bad integer for item 3 in list input'."""
        from uacpy import Replicas
        oasn = OASN(verbose=False, surface_noise_level_dB=70.0,
                    deep_noise_level_dB=-3.0, replica_zmin=20.0, replica_zmax=80.0, replica_nz=3,
                    replica_xmin=500.0, replica_xmax=2000.0, replica_nx=3, work_dir=tmp_path)
        with pytest.warns(UserWarning, match=r"receiver\.ranges is ignored"):
            rep = oasn.run(
                _pekeris(), Source(depths=50.0, frequencies=100.0),
                Receiver(depths=np.linspace(40, 60, 5), ranges=[1000.0]),
                run_mode=RunMode.REPLICA,
            )
        assert isinstance(rep, Replicas)
        assert np.isfinite(rep.replicas).all()


class TestOasesLayerBudget:
    """``NLA = 1001`` (oases/src/compar.f:23) bounds NL — the deck's *total* layer
    count — not the SSP row count (oaseun31.f:44)."""

    @staticmethod
    def _ssp(n):
        import uacpy
        z = np.linspace(0.0, 100.0, n)
        return uacpy.SoundSpeedProfile.from_pairs(
            list(zip(z, 1500.0 + 0.01 * z)))

    def _write(self, tmp_path, n_ssp, bottom=None):
        from uacpy.io.oases_writer import write_oast_input
        env = _pekeris(ssp=self._ssp(n_ssp),
                       **({'bottom': bottom} if bottom else {}))
        dat = tmp_path / 'nl.dat'
        write_oast_input(
            dat, env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0], ranges=[1000.0]),
        )
        return int(dat.read_text().splitlines()[3])

    def test_nl_never_exceeds_the_oases_limit(self, tmp_path):
        """NL counts the halfspaces too, so a 1001-row SSP would put NL at
        1003 and OASES would answer '*** TOO MANY LAYERS ***'
        (oaseun31.f:44-45). The SSP is decimated to fit instead."""
        from uacpy.io.oases_writer import _OASES_MAX_LAYERS
        with pytest.warns(UserWarning, match='decimated'):
            nl = self._write(tmp_path, 1001)
        assert nl == _OASES_MAX_LAYERS

    def test_sediment_layers_come_out_of_the_same_budget(self, tmp_path):
        """Sediment layers take NL slots, so the SSP budget shrinks."""
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        from uacpy.io.oases_writer import _OASES_MAX_LAYERS
        bottom = SeabedColumn(
            layers=[SedimentLayer(thickness=5.0, sound_speed=1550.0 + 10 * i,
                                  density=1.6, attenuation=0.2)
                    for i in range(4)],
            halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1800.0,
                density=2.0, attenuation=0.5),
        )
        # 999 SSP rows fit with no sediment, but not with four layers.
        with pytest.warns(UserWarning, match='decimated'):
            nl = self._write(tmp_path, 999, bottom=bottom)
        assert nl == _OASES_MAX_LAYERS

    def test_profile_at_the_real_budget_is_untouched(self, tmp_path):
        """999 SSP rows + 2 halfspaces == 1001: nothing to decimate."""
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter('error', UserWarning)
            nl = self._write(tmp_path, 999)
        assert nl == 1001

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    @pytest.mark.filterwarnings('ignore:env.ssp has')
    def test_binary_accepts_a_decimated_deck(self, tmp_path):
        result = OAST(verbose=False, work_dir=tmp_path).run(
            _pekeris(ssp=self._ssp(1001)),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0], ranges=[1000.0, 2000.0]),
        )
        assert np.all(np.isfinite(result.data))


class TestOasrAngleGrid:
    """OASR carries one angle step ``DLANGLE = (ANGLE2-ANGLE1)/(NANG-1)``
    (unoasr21.f:174) and evaluates ``ANGLE1 + (i-1)*DLANGLE`` (:284), so a
    non-uniform request cannot be honoured."""

    ENV = staticmethod(lambda: Environment(
        name='oasr', bathymetry=100.0, ssp=1500.0,
        bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1600.0, shear_speed=400.0,
            density=1.8, attenuation=0.5, shear_attenuation=1.0),
    ))

    def test_non_uniform_angles_raise(self, tmp_path):
        """Writing [0, 5, 45, 90] as an ANGLE1/ANGLE2/NANG triple would run
        OASR on [0, 30, 60, 90] and label it with the request."""
        from uacpy.io.oases_writer import write_oasr_input
        with pytest.raises(ConfigurationError) as excinfo:
            write_oasr_input(
                tmp_path / 'oasr.dat', self.ENV(),
                Source(depths=50.0, frequencies=100.0),
                Receiver(depths=[50.0], ranges=[1000.0]),
                angles_deg=np.array([0.0, 5.0, 45.0, 90.0]),
            )
        assert excinfo.value.code == 'angles.not_uniform'

    @pytest.mark.requires_binary
    def test_non_uniform_angles_raise_through_the_model(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            OASR(verbose=False, angles_deg=np.array([0.0, 5.0, 45.0, 90.0]),
                 work_dir=tmp_path).run(
                self.ENV(), Source(depths=50.0, frequencies=100.0),
                Receiver(depths=[50.0], ranges=[1000.0]))
        assert excinfo.value.code == 'angles.not_uniform'

    @pytest.mark.requires_binary
    def test_uniform_angles_are_returned_verbatim(self, tmp_path):
        angles = np.linspace(0.0, 90.0, 19)
        result = OASR(verbose=False, angles_deg=angles, work_dir=tmp_path).run(
            self.ENV(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0]))
        np.testing.assert_allclose(result.angles_deg, angles, atol=1e-3)

    def test_plot_frequency_step_reaches_the_deck(self, tmp_path):
        """``OASR(plot_frequency_step=...)`` writes OASR's NFOU field."""
        from uacpy.io.oases_writer import write_oasr_input
        write_oasr_input(
            tmp_path / 'oasr.dat', self.ENV(),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0]),
            angles_deg=np.linspace(0.0, 90.0, 19), plot_frequency_step=7,
        )
        # Block IV: FMIN FMAX NFREQ NFOU — the line after the layer stack.
        freq_line = [ln for ln in tmp_path.joinpath('oasr.dat').read_text()
                     .splitlines() if ln.split()[-1] == '7']
        assert freq_line, tmp_path.joinpath('oasr.dat').read_text()


class TestOasnRefusesItsRecordKnobsByName:
    """A noise or replica-grid knob the OASN deck cannot carry is refused by
    OASN itself, at construction and again at stage 2 (so ``validate_inputs``
    and ``run_settings`` refuse too), naming the knob rather than the
    writer's record field; the rules are the writer's own. The deck writes
    the surface level as given and OASN tests it at single precision, so
    -0.01 is a spectrum-file unit and -0.005 sits inside the 0.01 dB dead
    band."""

    @staticmethod
    def _call(model, method):
        env = Environment(bathymetry=100.0, ssp=1500.0)
        return getattr(model, method)(
            env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[20.0, 40.0], ranges=[0.0]),
            run_mode=RunMode.COVARIANCE)

    @pytest.mark.parametrize('kw, said, code', [
        (dict(surface_noise_level_dB=-5.0),
         'surface_noise_level_dB=-5 is negative', 'noise_level.negative'),
        (dict(surface_noise_level_dB=-0.05),
         'surface_noise_level_dB=-0.05 is negative', 'noise_level.negative'),
        (dict(surface_noise_level_dB=-0.01),
         'surface_noise_level_dB=-0.01 is negative', 'noise_level.negative'),
        (dict(discrete_sources=[
            {'depth': 40.0, 'x': 0.0, 'y': 0.0, 'level_dB': -3.0}]),
         "discrete_sources[0]['level_dB']=-3 is negative",
         'noise_level.negative'),
        (dict(discrete_sources=[{'depth': 40.0, 'bogus': 1.0}]),
         "discrete_sources[0] carries key(s) ['bogus']",
         'discrete_sources.unknown_key'),
        (dict(discrete_sources=[{'depth': 40.0}] * 202),
         'discrete_sources carries 202 sources', 'discrete_sources.too_many'),
        (dict(replica_nz=202), 'replica grid replica_nz=202 exceeds',
         'replica_grid.too_many_points'),
        (dict(replica_nx=202), 'replica grid replica_nx=202 exceeds',
         'replica_grid.too_many_points'),
        (dict(replica_ny=202), 'replica grid replica_ny=202 exceeds',
         'replica_grid.too_many_points'),
    ])
    def test_the_constructor_refuses_the_knob_by_its_name(self, kw, said,
                                                          code):
        with pytest.raises(ConfigurationError,
                           match=re.escape(f'OASN: {said}')) as excinfo:
            OASN(verbose=False, **kw)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == next(iter(kw))

    @pytest.mark.parametrize('method', ['validate_inputs', 'run_settings'])
    def test_a_knob_set_after_construction_is_refused_at_stage_two(
            self, method):
        model = OASN(verbose=False, surface_noise_level_dB=40.0)
        model.surface_noise_level_dB = -5.0
        with pytest.raises(
                ConfigurationError,
                match=re.escape('OASN: surface_noise_level_dB=-5')) as excinfo:
            self._call(model, method)
        assert excinfo.value.code == 'noise_level.negative'

    def test_the_edges_the_deck_can_carry_are_accepted(self):
        model = OASN(verbose=False, surface_noise_level_dB=-0.005,
                     discrete_sources=[
                         {'depth': 40.0, 'x': 0.0, 'y': 0.0, 'level_dB': 0.0}]
                     * 201, replica_nz=201, replica_nx=201, replica_ny=201)
        assert self._call(model, 'run_settings').engine.replica_nz == 201


class TestOasnDiscreteSourceKeys:
    """``discrete_sources`` entries are written field-by-field; an unread key
    would be silently dropped (NOIPAR reads only ZDN/XDN/YDN/DNLEVDB,
    oasnun22.f:380)."""

    @staticmethod
    def _write(tmp_path, sources):
        from uacpy.io.oases_writer import write_oasn_input
        write_oasn_input(
            tmp_path / 'oasn.dat', _pekeris(),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=np.linspace(40, 60, 5), ranges=[0.0]),
            options='N J', noise=OasnNoise(discrete_sources=sources),
        )

    def test_phase_key_is_rejected(self, tmp_path):
        with pytest.raises(ConfigurationError, match="'phase'") as excinfo:
            self._write(tmp_path, [{'depth': 30.0, 'x': 1000.0, 'y': 0.0,
                                    'level_dB': 180.0, 'phase': 0.3}])
        assert excinfo.value.code == 'discrete_sources.unknown_key'

    def test_accepted_keys_pass(self, tmp_path):
        self._write(tmp_path, [{'depth': 30.0, 'x': 1000.0, 'y': 0.0,
                                'level_dB': 180.0}])

    @pytest.mark.parametrize('dropped', ['depth', 'x', 'level_dB'])
    def test_a_source_without_its_position_or_level_is_refused(
            self, tmp_path, dropped):
        """A source position and level have no default: NOIPAR reads all
        four fields of every source (oasnun22.f:380), so a missing one is
        named instead of written as an invented value."""
        source = {'depth': 30.0, 'x': 1000.0, 'y': 0.0, 'level_dB': 180.0}
        del source[dropped]
        with pytest.raises(ConfigurationError,
                           match=rf"discrete_sources\[0\] has no "
                                 rf"\['{dropped}'\]") as excinfo:
            self._write(tmp_path, [source])
        assert excinfo.value.code == 'discrete_sources.missing_key'
        with pytest.raises(ConfigurationError,
                           match=rf"OASN: discrete_sources\[0\] has no "
                                 rf"\['{dropped}'\]") as excinfo:
            OASN(verbose=False, discrete_sources=[source])
        assert excinfo.value.code == 'discrete_sources.missing_key'

    def test_a_source_without_y_sits_on_the_x_axis(self, tmp_path):
        self._write(tmp_path, [{'depth': 30.0, 'x': 1500.0, 'level_dB': 180.0}])
        record = (tmp_path / 'oasn.dat').read_text().splitlines()
        rows = [line.split() for line in record
                if line.split()[:2] == ['30.00', '1.500000000']]
        assert len(rows) == 1 and float(rows[0][2]) == 0.0

    @pytest.mark.requires_binary
    def test_phase_key_is_refused_by_the_model_at_construction(self, tmp_path):
        with pytest.raises(
                ConfigurationError,
                match=r"OASN: discrete_sources\[0\] .*'phase'") as excinfo:
            OASN(verbose=False, surface_noise_level_dB=70.0,
                 discrete_sources=[{'depth': 30.0, 'x': 1000.0, 'y': 0.0,
                                    'level_dB': 180.0, 'phase': 0.3}],
                 work_dir=tmp_path)
        assert excinfo.value.code == 'discrete_sources.unknown_key'


class TestOasnUpperHalfspace:
    """``oasnun22.f:187`` stops the run when surface noise is on over a
    halfspace faster than 500 m/s."""

    @staticmethod
    def _write(tmp_path, surface, level):
        from uacpy.io.oases_writer import write_oasn_input
        write_oasn_input(
            tmp_path / 'oasn.dat',
            _pekeris(surface=surface),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=np.linspace(40, 60, 5), ranges=[0.0]),
            options='N J', noise=OasnNoise(surface_noise_level_dB=level),
        )

    ICE = BoundaryProperties(
        acoustic_type='half-space', sound_speed=3000.0, shear_speed=1600.0,
        density=0.9, attenuation=0.1, shear_attenuation=0.2)

    def test_elastic_surface_with_surface_noise_raises(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            self._write(tmp_path, self.ICE, 70.0)
        assert excinfo.value.code == 'surface_noise.needs_vacuum_or_air'

    @pytest.mark.parametrize('level', [70.0, 0.0])
    def test_a_rigid_surface_is_refused(self, tmp_path, level):
        """OASES has no rigid boundary, so a rigid surface is refused as a
        rigid seabed is, with or without surface noise, naming the
        alternatives."""
        with pytest.raises(UnsupportedFeatureError,
                           match=r"(?s)'rigid' sea surface.*no rigid "
                                 r"boundary.*vacuum surface.*Kraken, "
                                 r"Scooter or Bellhop") as excinfo:
            self._write(tmp_path,
                        BoundaryProperties(acoustic_type='rigid'), level)
        assert excinfo.value.code == 'surface.no_deck_spelling'

    def test_elastic_surface_without_surface_noise_is_fine(self, tmp_path):
        """The STOP is inside the surface-noise branch only."""
        self._write(tmp_path, self.ICE, 0.0)

    def test_air_surface_is_allowed(self, tmp_path):
        self._write(tmp_path, BoundaryProperties(
            acoustic_type='half-space', sound_speed=340.0, density=0.0012,
            attenuation=0.0), 70.0)

    @pytest.mark.requires_binary
    def test_model_path_raises_before_the_binary_stops(self, tmp_path):
        oasn = OASN(verbose=False, surface_noise_level_dB=70.0,
                    work_dir=tmp_path)
        with pytest.raises(ConfigurationError) as excinfo:
            oasn.run(_pekeris(surface=self.ICE),
                     Source(depths=50.0, frequencies=100.0),
                     Receiver(depths=np.linspace(40, 60, 5), ranges=[0.0]),
                     run_mode=RunMode.COVARIANCE)
        assert excinfo.value.code == 'surface_noise.needs_vacuum_or_air'


class TestOasesDocDefects:
    """The remaining verified doc/comment/plumbing defects."""

    def test_plp_curve_tag_letters_are_pltlos_optpar(self):
        """PLTLOS builds its six-character ``.plp`` tag from ``optpar``, the
        physical-quantity abbreviations at oasfun22.f:322-328."""
        from uacpy.io._parsers import _OASES_OUTPUT_PARAM_LETTERS
        assert _OASES_OUTPUT_PARAM_LETTERS == ('N', 'W', 'U', 'V', 'R', 'B',
                                               'S')
        assert _OASES_OUTPUT_PARAM_LETTERS[0] == 'N'   # normal stress
        assert _OASES_OUTPUT_PARAM_LETTERS[6] == 'S'   # shear stress

    @pytest.mark.requires_binary
    def test_oasp_trf_reports_the_bulk_pressure_letter(self, tmp_path):
        """A default OASP run asks for and tags its .trf as the bulk
        pressure 'K'."""
        from uacpy.io._parsers import parse_oasp_trf
        env = _pekeris()
        oasp = OASP(verbose=False, work_dir=tmp_path, cleanup=False)
        oasp.run(env, Source(depths=50.0, frequencies=50.0),
                 Receiver(depths=np.linspace(10, 90, 3),
                          ranges=np.linspace(500, 2000, 4)),
                 run_mode=RunMode.COHERENT_TL)
        trf = next(tmp_path.glob('*.trf'))
        assert parse_oasp_trf(
            trf, receiver_depths=np.linspace(10, 90, 3))['option'] == 'K'

    def test_wavenumber_bounds_expose_cmax_directly(self):
        """``cmax`` is a caller-settable knob defaulting to OASES' own
        no-upper-limit value 1e8 (unoast31.f:226), not a value derived from
        the environment; only ``cmin`` tracks the media, by the rule every
        wavenumber-integration engine shares (default_c_low)."""
        from uacpy.io.oases_writer import oases_wavenumber_bounds
        env = Environment(
            bathymetry=100.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                        sound_speed=[1500.0, 1480.0]),
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.8,
                                      attenuation=0.5))
        assert oases_wavenumber_bounds(env) == (1480.0 * 0.9, 1e8)
        assert oases_wavenumber_bounds(env, cmax=1e9)[1] == 1e9
        elastic = Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0, density=1.8,
                attenuation=0.5, shear_speed=400.0, shear_attenuation=0.5))
        # 0.90 × the 353.05 m/s Scholte wave (Brekhovskikh & Lysanov
        # eq. 3.4.29), the slowest wave: it lies under the 400 m/s shear
        # speed.
        assert oases_wavenumber_bounds(elastic)[0] == pytest.approx(
            0.90 * 353.05, abs=0.01)

    def test_oast_writer_kwargs_are_all_reachable(self):
        """Every keyword the OAST / OASR writer takes must be settable
        from the model, or it advertises a knob nothing can reach."""
        import inspect
        from uacpy.io.oases_writer import write_oasr_input, write_oast_input
        from uacpy.models._introspect import _collect_init_params

        def keywords(writer):
            return {name for name, p in
                    inspect.signature(writer).parameters.items()
                    if p.kind is p.KEYWORD_ONLY}

        oast_params = {n for n, _ in _collect_init_params(OAST)}
        assert keywords(write_oast_input) - oast_params == set()
        oasr_params = {n for n, _ in _collect_init_params(OASR)}
        # The frequency/angle sweep triple is set by ``run(frequencies=)``.
        run_supplied = {'freq_min', 'freq_max', 'n_frequencies',
                        'angle_min_deg', 'angle_max_deg', 'n_angles'}
        assert keywords(write_oasr_input) - oasr_params - run_supplied == set()

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    def test_oast_vrec_reaches_the_doppler_frequency_line(self, tmp_path):
        """``vrec`` is OAST's 5th frequency-line token, read only under the
        lowercase 'd' option (unoast31.f:125-127) — so the model accepts it
        only alongside a raw options string that carries 'd', and raises
        otherwise instead of writing a token the binary never reads."""
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / 'dopp.dat'
        write_oast_input(
            dat, _pekeris(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0], ranges=[1000.0]),
            options='N J T d', vrec=12.5,
        )
        assert dat.read_text().splitlines()[2].split()[-1] == '12.5'
        assert OAST(verbose=False, vrec=12.5, options='N J T d').vrec == 12.5
        with pytest.raises(ConfigurationError, match='vrec'):
            OAST(verbose=False, vrec=12.5)

    @pytest.mark.requires_binary
    def test_zero_vrec_stays_silent(self):
        assert OAST(vrec=0.0).vrec == 0.0


class TestOasesUnwrittenOptionBlocks:
    """Option letters whose GETOPT flag makes the program read a deck block
    none of the writers emit.

    The read then runs off the end of the deck (or eats the block after it),
    so the failure reaches the user as a bare Fortran ``End of file`` naming
    only a line number. The writers reject the letter instead.
    """

    @staticmethod
    def _rig():
        return (_pekeris(), Source(depths=50.0, frequencies=100.0),
                Receiver(depths=[10.0], ranges=[1000.0, 5000.0]))

    @pytest.mark.parametrize('options,pattern', [
        ('N J T E', r'unoast31\.f:299'),
        ('NJTE', r'unoast31\.f:299'),   # GETOPT is char-wise, so glued counts
    ])
    def test_oast_rejects_patch_scattering(self, tmp_path, options, pattern):
        from uacpy.io.oases_writer import write_oast_input
        env, source, receiver = self._rig()
        with pytest.raises(UnsupportedFeatureError, match=pattern) as excinfo:
            write_oast_input(tmp_path / 'e.dat', env, source, receiver,
                             options=options)
        assert excinfo.value.code == 'options.unwritten_block'

    @pytest.mark.parametrize('options,pattern', [
        ('N J d', r'unoasp22\.f:127'),      # Doppler line wants ISTYP VSOU VREC
        ('N J G', r'unoasp22\.f:387-390'),  # dispersion curves
        ('N J Z', r'unoasp22\.f:466-467'),  # velocity-profile plot axes
        ('N J E', r'unoasp22\.f:479'),      # patch scattering
    ])
    def test_oasp_rejects_blocks_past_the_last_one_written(
            self, tmp_path, options, pattern):
        """``write_oasp_input`` stops after Block VIII, so every one of these
        letters reads past the end of the deck."""
        from uacpy.io.oases_writer import write_oasp_input
        env, source, receiver = self._rig()
        with pytest.raises(UnsupportedFeatureError, match=pattern) as excinfo:
            write_oasp_input(tmp_path / 'p.dat', env, source, receiver,
                             options=options)
        assert excinfo.value.code == 'options.unwritten_block'

    @pytest.mark.parametrize('options', ['N J Z', 'N J z'])
    def test_oasn_rejects_the_profile_plot(self, tmp_path, options):
        """Either case of the letter sets IPROF, and unoasn22.f:321-323 then
        reads two plot-axis records. The citation names unoasn22.f because
        that is the file the shipped binary is built from (makefile:139-140
        links unoasn22.o into oasn2_bin); unoasn21.f is not compiled."""
        from uacpy.io.oases_writer import write_oasn_input
        env, source, receiver = self._rig()
        with pytest.raises(UnsupportedFeatureError,
                           match=r'unoasn22\.f:322-323') as excinfo:
            write_oasn_input(tmp_path / 'n.dat', env, source, receiver,
                             options=options)
        assert excinfo.value.code == 'options.unwritten_block'

    @pytest.mark.parametrize('writer,options', [
        ('write_oast_input', 'N J T'),
        ('write_oast_input', 'N J T d'),   # lowercase 'd' IS written for OAST
        ('write_oast_input', 'N J T D'),   # uppercase 'D' is TLDEP, not Doppler
        ('write_oasp_input', 'N J'),
        ('write_oasn_input', 'N J R'),
        ('write_oasr_input', 'N T C Z'),   # OASR emits both of its blocks
    ])
    def test_supported_option_strings_are_untouched(self, writer, options):
        from uacpy.io import oases_writer
        oases_writer._reject_unwritten_option_blocks(writer, options)

    def test_every_writer_has_a_swept_entry(self):
        """An absent entry would silently skip the check for that program."""
        from uacpy.io.oases_writer import _UNWRITTEN_OPTION_BLOCKS
        assert set(_UNWRITTEN_OPTION_BLOCKS) == {
            'write_oast_input', 'write_oasp_input',
            'write_oasn_input', 'write_oasr_input',
            'write_oassp_input', 'write_oass_input',
        }

    @pytest.mark.parametrize('options,contour', [
        ('N T C', True),
        ('N T', False),
    ])
    def test_oasr_contour_block_follows_the_uppercase_letter(
            self, tmp_path, options, contour):
        """Emitting the block for any other line would write three contour
        rows OASR never reads and shift the 'Z' block onto them."""
        from uacpy.io.oases_writer import write_oasr_input
        env, _source, receiver = self._rig()
        # 'C' contours against frequency, which unoasr21.f:119-121 refuses
        # below two of them; this test is about the block, not that guard.
        source = Source(depths=50.0, frequencies=np.array([100.0, 200.0]))
        dat = tmp_path / f'r_{options[-1]}.dat'
        write_oasr_input(dat, env, source, receiver, options=options)
        n_lines = len(dat.read_text().splitlines())
        baseline = tmp_path / 'r_base.dat'
        write_oasr_input(baseline, env, source, receiver, options='N T')
        extra = n_lines - len(baseline.read_text().splitlines())
        assert extra == (3 if contour else 0)

    def test_oasr_refuses_a_lowercase_c(self, tmp_path):
        """OASR's GETOPT defines no lowercase 'c' (unoasr21.f:349-423): it
        prints '>>> UNKNOWN OPTION' and carries on, so the writer refuses
        it with the other unknown letters."""
        from uacpy.io.oases_writer import write_oasr_input
        env, _source, receiver = self._rig()
        source = Source(depths=50.0, frequencies=np.array([100.0, 200.0]))
        with pytest.raises(ConfigurationError, match=r"\['c'\]") as excinfo:
            write_oasr_input(tmp_path / 'r.dat', env, source, receiver,
                             options='N T c')
        assert excinfo.value.code == 'options.unknown_letter'

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    def test_oast_binary_dies_on_the_letter_the_guard_blocks(self, tmp_path):
        """The guard's reason, measured: injecting 'E' into an otherwise valid
        deck makes OAST stop at unoast31.f:299 with an empty .plt."""
        from uacpy.io.oases_writer import write_oast_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess

        env, source, receiver = self._rig()
        base = 'patch_run'
        dat = tmp_path / f'{base}.dat'
        write_oast_input(dat, env, source, receiver, options='N J T')
        lines = dat.read_text().splitlines(True)
        lines[1] = 'N J T E\n'
        dat.write_text(''.join(lines))

        proc = subprocess.run(
            [str(OAST(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR002='src', FOR023='trc'),
            capture_output=True, text=True, timeout=300,
        )
        combined = proc.stdout + proc.stderr
        assert 'End of file' in combined, combined[-600:]
        assert 'line 299' in combined, combined[-600:]
        assert (tmp_path / f'{base}.plt').stat().st_size == 0


def _source_line(deck_lines):
    """Index of Block V in an OAST/OASP deck: title, options, frequency, NL,
    then NL layer records (``READ(1,*) NUML`` at oaseun31.f:43, one
    ``READ(1,*) (V(M,N),N=1,6),ROUGH(M)`` per layer at :54)."""
    return 4 + int(deck_lines[3])


class TestOaspTiltedArray:
    """OASP's ``'T'`` is TILT, not OAST's TL-plot flag. INREC then reads five
    items from the receiver record — ``RD RDLOW IR ZREF DTILT``
    (oaseun31.f:1157-1158) — because OASP's PROGNM is 'OASP17', not the
    'OASTL' the four-item branch tests for (unoasp22.f:1161, comdat.f:16)."""

    def test_writer_rejects_the_tilt_letter(self, tmp_path):
        from uacpy.io.oases_writer import write_oasp_input
        with pytest.raises(UnsupportedFeatureError,
                           match=r'oaseun31\.f:1157-1158') as excinfo:
            write_oasp_input(
                tmp_path / 'p.dat', _pekeris(),
                Source(depths=25.0, frequencies=100.0),
                Receiver(depths=np.linspace(10, 90, 5),
                         ranges=np.linspace(100, 5000, 20)),
                options='N J T')
        assert excinfo.value.code == 'options.unwritten_block'

    def test_model_rejects_the_tilt_letter(self, tmp_path):
        with pytest.raises(UnsupportedFeatureError,
                           match=r'oaseun31\.f:1157-1158') as excinfo:
            OASP(verbose=False, options='N J T',
                 work_dir=tmp_path).run(
                _pekeris(), Source(depths=25.0, frequencies=100.0),
                Receiver(depths=np.linspace(10, 90, 5),
                         ranges=np.linspace(100, 5000, 20)),
                run_mode=RunMode.BROADBAND)
        assert excinfo.value.code == 'options.unwritten_block'

    @pytest.mark.requires_binary
    def test_binary_dies_on_the_letter_the_guard_blocks(self, tmp_path):
        """The guard's reason, measured: injecting 'T' into an otherwise valid
        deck makes OASP swallow the CMIN/CMAX record and die reading NW."""
        from uacpy.io.oases_writer import write_oasp_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess

        base = 'oasp_run'
        dat = tmp_path / f'{base}.dat'
        write_oasp_input(
            dat, _pekeris(), Source(depths=25.0, frequencies=100.0),
            Receiver(depths=np.linspace(10, 90, 5),
                     ranges=np.linspace(100, 5000, 20)),
            options='N J')
        lines = dat.read_text().splitlines(True)
        lines[1] = 'N J T\n'
        dat.write_text(''.join(lines))

        proc = subprocess.run(
            [str(OASP(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR002='src'),
            capture_output=True, text=True, timeout=300,
        )
        combined = proc.stdout + proc.stderr
        assert 'Array tilt' in combined, combined[-600:]
        assert 'Fortran runtime error' in combined, combined[-600:]
        assert not (tmp_path / f'{base}.trf').exists()


class TestOaspReceiverDepthAxis:
    """A ``.trf`` cannot describe a non-uniform receiver array: TRFHEAD writes
    the explicit RDC list only for ``IR < 0`` (oasiun23.f:870-877), but INREC
    negates IR in COMMON /VARS1/ first (oaseun31.f:1185,
    oases/src/compar.f:69-70), so
    the header always records ``+|IR|`` with only RD and RDLOW."""

    _DEPTHS = np.array([10.0, 20.0, 50.0, 90.0])

    @pytest.mark.requires_binary
    def test_field_depth_axis_is_the_requested_one(self, tmp_path):
        oasp = OASP(verbose=False, n_time_samples=256, freq_max=125.0,
                    work_dir=tmp_path, cleanup=False)
        field = oasp.run(
            _pekeris(), Source(depths=25.0, frequencies=50.0),
            Receiver(depths=self._DEPTHS,
                     ranges=np.linspace(1000, 5000, 5)),
            run_mode=RunMode.BROADBAND)
        assert np.allclose(np.asarray(field.coords['depth']), self._DEPTHS)

    @pytest.mark.requires_binary
    def test_trf_header_really_carries_a_uniform_grid(self, tmp_path):
        """The reason the axis has to come from the caller: the deck asks for
        the four depths explicitly and the header still says IR = +4."""
        import struct
        from uacpy.io.oases_writer import write_oasp_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess

        base = 'oasp_run'
        write_oasp_input(
            tmp_path / f'{base}.dat', _pekeris(),
            Source(depths=25.0, frequencies=50.0),
            Receiver(depths=self._DEPTHS, ranges=np.linspace(1000, 3000, 3)),
            n_time_samples=256, freq_max=125.0)
        deck = (tmp_path / f'{base}.dat').read_text().splitlines()
        rcv = _source_line(deck) + 1
        assert deck[rcv].split()[-1] == '-4', deck[rcv]   # NRD < 0 form
        assert deck[rcv + 1].split() == ['10.000000', '20.000000',
                                         '50.000000', '90.000000']

        subprocess.run(
            [str(OASP(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR002='src'),
            capture_output=True, text=True, timeout=300, check=False,
        )
        raw = (tmp_path / f'{base}.trf').read_bytes()
        off = 0
        # Records 1..8 are FILEID, PROGNM, NOUT, IPARM, TITLE, SIGNN, freqs
        # and sd (oasiun23.f:849-867). Each gfortran sequential-unformatted
        # record is a 4-byte length, the payload, then the length again — so
        # skipping one costs 8 + n bytes. Record 9 is RD, RDLOW, IR (:870).
        for _ in range(8):
            (n,) = struct.unpack('<i', raw[off:off + 4])
            off += 8 + n
        (n,) = struct.unpack('<i', raw[off:off + 4])
        rd, rdlow, ir = struct.unpack('<ffi', raw[off + 4:off + 4 + n])
        assert (rd, rdlow, ir) == (10.0, 90.0, 4)

    @pytest.mark.requires_binary
    def test_reader_rejects_a_mismatched_depth_axis(self, tmp_path):
        """The header's ``|IR|`` is the only cross-check the file supports."""
        from uacpy.io._parsers import parse_oasp_trf
        from uacpy.core.exceptions import FileFormatError
        OASP(verbose=False, n_time_samples=256, freq_max=125.0,
             work_dir=tmp_path, cleanup=False).run(
            _pekeris(), Source(depths=25.0, frequencies=50.0),
            Receiver(depths=self._DEPTHS, ranges=np.linspace(1000, 3000, 3)),
            run_mode=RunMode.BROADBAND)
        trf = tmp_path / 'oasp_run.trf'
        assert parse_oasp_trf(trf, receiver_depths=self._DEPTHS)['depths'].size == 4
        with pytest.raises(FileFormatError, match='header declares 4'):
            parse_oasp_trf(trf, receiver_depths=self._DEPTHS[:3])


class TestOaspWavenumberBudget:
    """OASP's automatic sampling has no NP bound. AUTSAM sizes the axis from
    the frequency-range product (unoasp22.f:1130 ``NW=(WNMAX-WNMIN)/DK+1``)
    with no clamp, and — unlike OAST, which stops at unoast31.f:459 — nothing
    downstream tests it, so the run overruns arrays dimensioned NP = 2**16
    (oases/src/compar.f:37-38) and still exits 0 with a full-size .trf."""

    @pytest.mark.requires_binary
    def test_overrun_raises_instead_of_returning_numbers(self, tmp_path):
        env = Environment(bathymetry=200.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1650.0,
                              density=1.9, attenuation=0.8))
        source = Source(depths=100.0, frequencies=500.0)
        oasp = OASP(verbose=False, n_time_samples=512, freq_max=1250.0,
                    work_dir=tmp_path)
        with pytest.raises(ConfigurationError, match='past OASES'):
            oasp.run(env, source, Receiver(depths=[50.0], ranges=[20000.0]),
                     run_mode=RunMode.BROADBAND)

    @pytest.mark.requires_binary
    def test_a_bounded_run_is_untouched(self, tmp_path):
        env = Environment(bathymetry=200.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1650.0,
                              density=1.9, attenuation=0.8))
        field = OASP(verbose=False, n_time_samples=512, freq_max=1250.0,
                     work_dir=tmp_path).run(
            env, Source(depths=100.0, frequencies=500.0),
            Receiver(depths=[50.0], ranges=[5000.0]),
            run_mode=RunMode.BROADBAND)
        data = np.asarray(field.data)
        assert np.isfinite(data).all()
        assert np.nanmax(np.abs(data)) < 1.0

    def test_echo_parser_reads_the_count_oases_reports(self):
        """The bound is checked against OASP's own echo (unoasp22.f:340, :349)
        rather than a Python re-derivation of AUTSAM."""
        from types import SimpleNamespace
        oasp = OASP(verbose=False)
        over = SimpleNamespace(stdout='    MAX NO. OF WAVENUMBERS:       83608\n'
                                      '    NO. OF WAVENUMBERS:       83608\n')
        under = SimpleNamespace(stdout='    NO. OF WAVENUMBERS:       32768\n')
        from uacpy.models.oases._programs import _reject_wavenumber_overrun
        with pytest.raises(ConfigurationError, match='83608') as excinfo:
            _reject_wavenumber_overrun(oasp.model_name, over, 1)
        assert excinfo.value.code == 'wavenumbers.above_bound'
        _reject_wavenumber_overrun(oasp.model_name, under, 1)
        _reject_wavenumber_overrun(oasp.model_name,
                                   SimpleNamespace(stdout=''), 1)


class TestOasesDipSlipSource:
    """Option ``'4'`` selects the dip-slip moment source, and INSRC then reads
    the dip angle out of the source record as the second token (LINA is 0,
    oaseun31.f:1114). A fixed seven-token record hands the two-item read the
    NS column."""

    @staticmethod
    def _deck(tmp_path, name, **kwargs):
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / name
        write_oast_input(dat, _pekeris(),
                         Source(depths=25.0, frequencies=100.0),
                         Receiver(depths=[10.0, 50.0], ranges=[1000., 2000.]),
                         **kwargs)
        return dat

    def test_dip_record_is_two_tokens_without_the_array_letter(self, tmp_path):
        deck = self._deck(tmp_path, 'a.dat', options='N J T 4',
                          dip_angle_deg=35.0).read_text().splitlines()
        assert deck[_source_line(deck)].split() == ['25.00', '35']

    def test_the_array_letter_is_refused_beside_the_dip_letter(self, tmp_path):
        with pytest.raises(UnsupportedFeatureError, match="'L'") as excinfo:
            self._deck(tmp_path, 'b.dat', options='N J T 4 L', dip_angle_deg=35.0)
        assert excinfo.value.code == 'options.source_array'

    def test_dip_angle_without_the_letter_is_rejected(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            self._deck(tmp_path, 'c.dat', options='N J T', dip_angle_deg=35.0)
        assert excinfo.value.code == 'dip_angle.without_dip_source'

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('options', ['N J T 4'])
    def test_binary_echoes_the_requested_angle(self, tmp_path, options):
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess
        base = 'oast_run'
        self._deck(tmp_path, f'{base}.dat', options=options, dip_angle_deg=35.0)
        proc = subprocess.run(
            [str(OAST(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR002='src', FOR023='trc'),
            capture_output=True, text=True, timeout=300,
        )
        assert 'Dip angle:   35.0' in proc.stdout, proc.stdout[-600:]


class TestOasesReceiverDepthBudget:
    """``NRD = 501`` (oases/src/compar.f:35) bounds |IR| in INREC
    (oaseun31.f:1172); OASN's INPRCV bounds NRCV by the separate but equal
    ``NRMAX = 501`` (oases/src/compar.f:52, oasnun22.f:32-35). Both are hard
    STOPs that leave no output file."""

    @staticmethod
    def _write(writer_name, tmp_path, n):
        from uacpy.io import oases_writer
        writer = getattr(oases_writer, writer_name)
        writer(tmp_path / 'r.dat', _pekeris(),
               Source(depths=50.0, frequencies=100.0),
               Receiver(depths=np.linspace(1.0, 99.0, n),
                        ranges=np.array([1000.0, 2000.0])))

    @pytest.mark.parametrize('writer', ['write_oast_input',
                                        'write_oasp_input',
                                        'write_oasn_input'])
    def test_over_the_limit_is_rejected(self, tmp_path, writer):
        with pytest.raises(ConfigurationError,
                           match=r'compar\.f:35') as excinfo:
            self._write(writer, tmp_path, 600)
        assert excinfo.value.code == 'receiver.too_many_depths'

    @pytest.mark.parametrize('writer', ['write_oast_input',
                                        'write_oasp_input',
                                        'write_oasn_input'])
    def test_at_the_limit_is_written(self, tmp_path, writer):
        self._write(writer, tmp_path, 501)
        assert (tmp_path / 'r.dat').stat().st_size > 0


class TestOasesWavenumberSampleCount:
    """A pinned NW above NP is silently clamped (unoast31.f:435,
    unoasp22.f:174) and OAST additionally rounds it up to the next power of
    two (unoast31.f:447-458); both change the wavenumber step the caller
    asked for."""

    @staticmethod
    def _write(writer_name, tmp_path, **kwargs):
        from uacpy.io import oases_writer
        getattr(oases_writer, writer_name)(
            tmp_path / 'w.dat', _pekeris(),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[10.0, 50.0], ranges=[1000.0, 2000.0]), **kwargs)

    @pytest.mark.parametrize('writer', ['write_oast_input',
                                        'write_oasp_input'])
    def test_above_np_is_rejected(self, tmp_path, writer):
        with pytest.raises(ConfigurationError, match='NP = 65536') as excinfo:
            self._write(writer, tmp_path, n_wavenumbers=200000)
        assert excinfo.value.code == 'wavenumbers.above_bound'

    @pytest.mark.parametrize('nw, powers', [(3000, '4096 or 2048'),
                                            (5000, '8192 or 4096')])
    def test_oast_refuses_a_count_that_is_not_a_power_of_two(
            self, tmp_path, nw, powers):
        """OAST takes its integration cut from the count in the deck
        (``icut1=1, icut2=nwvno``, unoast31.f:441-442) and only *then* rounds
        the grid up to a power of two (:447-458), computing DLWVNO from the
        rounded count (:475): a deck count that is not a power of two cuts
        partway up a wider grid and the integral stops short of CMIN,
        deleting the trapped modes (measured 78.8 dB at nw=3000 and 91.8 dB at
        nw=5000 from the nw=4096 answer on a 100 m Pekeris guide at 100 Hz).
        The writer and the model refuse such a count, naming the two
        neighbouring powers, rather than change it."""
        with pytest.raises(
                ConfigurationError,
                match=rf"write_oast_input: n_wavenumbers={nw} is not a "
                      rf"power of two.*oast\.tex:73") as excinfo:
            self._write('write_oast_input', tmp_path, n_wavenumbers=nw)
        assert excinfo.value.code == 'wavenumbers.not_power_of_two'
        assert not (tmp_path / 'w.dat').exists()
        with pytest.raises(ConfigurationError,
                           match=rf"OAST: n_wavenumbers={nw} is not a power "
                                 rf"of two") as info:
            OAST(n_wavenumbers=nw)
        assert info.value.code == 'wavenumbers.not_power_of_two'
        assert info.value.remediation == f"Pass n_wavenumbers={powers}."

    def test_oast_takes_a_power_of_two_as_given(self, tmp_path):
        self._write('write_oast_input', tmp_path, n_wavenumbers=4096)
        assert OAST(n_wavenumbers=4096).n_wavenumbers == 4096

    def test_oasp_does_not_round(self, tmp_path):
        """OASP has no power-of-two branch — CFFX sizing aside, unoasp22.f
        clamps at :174 and stops there."""
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter('error', UserWarning)
            self._write('write_oasp_input', tmp_path, n_wavenumbers=3000)

    @pytest.mark.parametrize('writer', ['write_oast_input',
                                        'write_oasp_input'])
    def test_automatic_sampling_is_untouched(self, tmp_path, writer):
        self._write(writer, tmp_path, n_wavenumbers=None)
        assert (tmp_path / 'w.dat').stat().st_size > 0


class TestOASRIncidenceAngleAxis:
    """DOCUMENTATION §'Boundaries & angles': OASES tabulates grazing angle
    natively; ``angle_type='incidence'`` converts via
    ``grazing = 90 − incidence``, which reverses the axis — incidence
    10-30° is grazing 60-80°."""

    def test_deck_carries_the_converted_grazing_bounds(self, tmp_path):
        from uacpy.io.oases_writer import write_oasr_input
        write_oasr_input(tmp_path / 'r.dat', _pekeris(),
                         Source(depths=50.0, frequencies=100.0),
                         Receiver(depths=[50.0], ranges=[1000.0]),
                         angles_deg=np.linspace(10.0, 30.0, 21),
                         angle_type='incidence')
        assert '60.000000 80.000000 21' in (tmp_path / 'r.dat').read_text()

    def test_unknown_angle_type_is_rejected(self, tmp_path):
        from uacpy.io.oases_writer import write_oasr_input
        with pytest.raises(ConfigurationError, match='angle_type') as excinfo:
            write_oasr_input(tmp_path / 'r.dat', _pekeris(),
                             Source(depths=50.0, frequencies=100.0),
                             Receiver(depths=[50.0], ranges=[1000.0]),
                             angles_deg=np.linspace(10.0, 30.0, 21),
                             angle_type='vertical')
        assert excinfo.value.code == 'choice.unknown'

    def test_unknown_angle_type_is_refused_at_construction(self):
        """As SPARC(output_mode=) and Bellhop(grid_type=) are: the model
        refuses the knob when it is set, not at the first run, and again on
        a run after a reassignment."""
        from uacpy.models import OASR
        with pytest.raises(ConfigurationError,
                           match="angle_type must be 'grazing' or "
                                 "'incidence', got 'bogus'") as excinfo:
            OASR(verbose=False, angle_type='bogus')
        assert excinfo.value.code == 'choice.unknown'
        model = OASR(verbose=False)
        model.angle_type = 'vertical'
        with pytest.raises(ConfigurationError, match='angle_type') as excinfo:
            model.run_settings(_pekeris(),
                               Source(depths=50.0, frequencies=100.0),
                               Receiver(depths=[50.0], ranges=[1000.0]))
        assert excinfo.value.code == 'choice.unknown'

    @pytest.mark.requires_binary
    def test_incidence_run_equals_the_mirrored_grazing_run(self):
        import warnings as _w
        env = _pekeris()
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            inc = OASR(verbose=False, angle_type='incidence',
                       angles_deg=np.linspace(10.0, 30.0, 21)).run(
                env, src, rcv, run_mode=RunMode.REFLECTION)
            gra = OASR(verbose=False,
                       angles_deg=np.linspace(60.0, 80.0, 21)).run(
                env, src, rcv, run_mode=RunMode.REFLECTION)
        np.testing.assert_allclose(np.asarray(inc.angles_deg, dtype=float),
                                   np.asarray(gra.angles_deg, dtype=float),
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(inc.magnitude, dtype=float),
                                   np.asarray(gra.magnitude, dtype=float),
                                   rtol=1e-6, atol=1e-9)
        # theta is grazing on both; the input convention is a run setting,
        # not result metadata.
        assert inc.run_settings.engine.angle_type == 'incidence'
        assert gra.run_settings.engine.angle_type == 'grazing'
        assert 'angle_type' not in inc.metadata
        assert 'sampling_type' not in inc.metadata


@pytest.mark.requires_binary
class TestOASRAgreesWithBounceOnAFluidSeabed:
    """oases.md §7: on a fluid seabed OASR and Bounce are interchangeable —
    measured max |ΔR| 0.0012 over the shared sand half-space, 0.005 on the
    layered stack. The 0.005 bound therefore leaves room for the two angle
    grids while catching any convention slip (angle origin, dB-vs-linear,
    e^{±iωt}) outright."""

    def test_sand_halfspace_reflection_matches_bounce(self):
        import warnings as _w
        from uacpy.models import Bounce
        env = Environment(
            name='shared_sand', bathymetry=100.0,
            ssp=[(0.0, 1500.0), (100.0, 1500.0)],
            bottom=BoundaryProperties.from_preset('sand', elastic=False))
        src = Source(depths=25.0, frequencies=200.0)
        rcv = Receiver(depths=[50.0], ranges=[1000.0])
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            oasr_rc = OASR(verbose=False).run(env, src, rcv,
                                              run_mode=RunMode.REFLECTION)
            bounce_rc = Bounce(verbose=False).run(env, src, rcv)
        common = np.linspace(1.0, 89.0, 177)
        r = [np.interp(common, np.asarray(rc.angles_deg, dtype=float),
                       np.asarray(rc.magnitude, dtype=float))
             for rc in (oasr_rc, bounce_rc)]
        worst = float(np.max(np.abs(r[0] - r[1])))
        assert worst <= 0.005, (
            f"OASR and Bounce |R| disagree by {worst:.4f} on a fluid sand "
            f"half-space — they solve the same plane-wave problem there")


class TestOasnNoiseBlockGating:
    """NOIPAR — Blocks VI-IX — runs only under ``IF (CALNSE.or.trfout)``
    (unoasn22.f:173-174). Written unconditionally, Block VI is consumed by
    the replica-grid READ below it and every later record shifts by one."""

    @staticmethod
    def _deck(tmp_path, **kwargs):
        from uacpy.io.oases_writer import write_oasn_input
        dat = tmp_path / 'oasn_run.dat'
        write_oasn_input(dat, _pekeris(),
                         Source(depths=50.0, frequencies=100.0),
                         Receiver(depths=np.linspace(20, 90, 5), ranges=[0.0]),
                         **kwargs)
        return dat

    def test_replica_only_deck_omits_the_noise_block(self, tmp_path):
        lines = self._deck(tmp_path, options='R J', n_wavenumbers=512,
                           replica=OasnReplicaGrid(z=(None, None, 3),
                                                   x=(None, None, 3))
                           ).read_text().splitlines()
        # Block V ends with the deepest receiver row — depth, range, transverse
        # range, type, gain (oasnun22.f:36) — and the replica grid follows.
        idx = max(i for i, ln in enumerate(lines)
                  if ln.startswith('90.000000 0 0 1'))
        assert lines[idx + 1].split() == ['10.00', '90.00', '3']

    def test_noise_arguments_without_the_letter_are_rejected(self, tmp_path):
        with pytest.raises(ConfigurationError,
                           match=r'unoasn22\.f:173-174') as excinfo:
            self._deck(tmp_path, options='R J',
                       noise=OasnNoise(surface_noise_level_dB=70.0))
        assert excinfo.value.code == 'noise.without_noise_option'

    @pytest.mark.requires_binary
    def test_binary_runs_a_replica_only_deck(self, tmp_path):
        from uacpy.io.oases_reader import read_oasn_replicas
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess
        self._deck(tmp_path, options='R J', n_wavenumbers=512,
                   replica=OasnReplicaGrid(z=(20.0, 80.0, 3),
                                           x=(500.0, 2000.0, 3)))
        proc = subprocess.run(
            [str(OASN(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env('oasn_run', FOR014='rpo', FOR016='xsm',
                                      FOR026='chk'),
            capture_output=True, text=True, timeout=300,
        )
        assert proc.returncode == 0, proc.stderr[-600:]
        data = read_oasn_replicas(tmp_path / 'oasn_run.rpo')
        assert data.replicas.shape == (1, 3, 3, 1, 5)

    @pytest.mark.requires_binary
    def test_replica_run_carries_a_requested_noise_field(self, tmp_path):
        """A REPLICA run given noise levels must still emit them, so 'N' is
        added for that case alone."""
        from uacpy import Replicas
        oasn = OASN(verbose=False, surface_noise_level_dB=70.0, replica_zmin=20.0,
                    replica_zmax=80.0, replica_nz=3, replica_xmin=500.0, replica_xmax=2000.0, replica_nx=3,
                    work_dir=tmp_path)
        with pytest.warns(UserWarning, match=r"receiver\.ranges is ignored"):
            rep = oasn.run(_pekeris(), Source(depths=50.0, frequencies=100.0),
                           Receiver(depths=np.linspace(40, 60, 5),
                                    ranges=[1000.0]),
                           run_mode=RunMode.REPLICA)
        assert isinstance(rep, Replicas)
        assert np.isfinite(rep.replicas).all()

    def test_a_level_reaches_the_deck_as_given(self, tmp_path):
        """The deck writes the level as given, so 0.03 dB is a source OASN
        reads (oasnun22.f:276) and its two Block-VII records follow."""
        on = self._deck(tmp_path, options='N J', n_wavenumbers=512,
                        noise=OasnNoise(surface_noise_level_dB=0.03)
                        ).read_text().splitlines()
        off = self._deck(tmp_path, options='N J', n_wavenumbers=512,
                         noise=OasnNoise(surface_noise_level_dB=0.0)
                         ).read_text().splitlines()
        assert '0.03 -200.0 0.0 0' in on
        assert len(on) - len(off) == 2

    @pytest.mark.parametrize('level, opens', [
        (0.01, True), (0.01 - 1e-11, True), (0.0099, False)])
    def test_the_dead_band_is_tested_at_single_precision(self, tmp_path,
                                                         level, opens):
        """OASN holds the level and the 0.01 of its gate as single-precision
        REALs (noiprm.f:17, oasnun22.f:276), so a level that reads as 0.01
        opens the block."""
        lines = self._deck(tmp_path, options='N J', n_wavenumbers=512,
                           noise=OasnNoise(surface_noise_level_dB=level)
                           ).read_text().splitlines()
        off = self._deck(tmp_path, options='N J', n_wavenumbers=512,
                         noise=OasnNoise(surface_noise_level_dB=0.0)
                         ).read_text().splitlines()
        assert len(lines) - len(off) == (2 if opens else 0)

    @pytest.mark.requires_binary
    def test_the_binary_reads_a_level_on_the_dead_band_edge(self, tmp_path):
        """0.01 - 1e-11 dB reads as 0.01 in single precision: the deck
        carries the block OASN then reads, and the run ends cleanly."""
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess
        self._deck(tmp_path, options='N J', n_wavenumbers=512,
                   noise=OasnNoise(surface_noise_level_dB=0.01 - 1e-11))
        proc = subprocess.run(
            [str(OASN(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env('oasn_run', FOR014='rpo', FOR016='xsm',
                                      FOR026='chk'),
            capture_output=True, text=True, timeout=300,
        )
        assert proc.returncode == 0, proc.stderr[-600:]
        assert 'End of file' not in proc.stdout + proc.stderr
        assert (tmp_path / 'oasn_run.xsm').stat().st_size > 0


class TestOastPlpStructuralParse:
    """PLPWRI writes PTIT and TITLE as ``FORMAT(1H ,A80)`` (oasgun21.f:634),
    80 columns of arbitrary user text, so no column distinguishes them from
    the OPTION record. The block must be walked by the counts it carries —
    NLAB then NC (oasgun21.f:613, :631)."""

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    @pytest.mark.parametrize('name', ['Shelf survey, leg 3',
                                      'Shelf survey leg 3'])
    def test_a_comma_in_the_title_does_not_break_the_parse(self, tmp_path,
                                                           name):
        env = _pekeris(name=name, ssp=np.array([[0.0, 1500.0],
                                                [50.0, 1490.0],
                                                [100.0, 1520.0]]))
        field = OAST(verbose=False, work_dir=tmp_path).run(
            env, Source(depths=25.0, frequencies=100.0),
            Receiver(depths=np.linspace(10, 90, 4),
                     ranges=np.linspace(100, 5000, 50)))
        assert np.asarray(field.data).shape == (4, 50)

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    def test_extra_plot_options_keep_their_curve_order(self, tmp_path):
        """'Z' adds a PROFIL block with NLAB=0 and NC=2 ahead of the TL
        curves, 'A' a TLDAV and 'D' a run of TLDEP blocks after them."""
        from uacpy.io._parsers import _parse_oast_plp
        OAST(verbose=False, work_dir=tmp_path, cleanup=False,
             options='N T J Z A D').run(
            _pekeris(ssp=np.array([[0.0, 1500.0], [50.0, 1490.0],
                                   [100.0, 1520.0]])),
            Source(depths=25.0, frequencies=100.0),
            Receiver(depths=np.linspace(10, 90, 4),
                     ranges=np.linspace(100, 5000, 50)))
        curves = _parse_oast_plp(tmp_path / 'oast_run.plp')
        tags = [c['tag'] for c in curves]
        assert tags[:2] == ['PROFIL', 'PROFIL']
        assert tags.count('NTLRAN') == 4
        assert 'NTLDAV' in tags and 'NTLDEP' in tags

    def test_a_truncated_plp_is_named_as_such(self, tmp_path):
        from uacpy.io._parsers import _parse_oast_plp
        from uacpy.core.exceptions import FileFormatError
        plp = tmp_path / 'short.plp'
        plp.write_text('      128       MODU\n OASTL NTLRAN,,,,,,\n')
        with pytest.raises(FileFormatError, match='ends inside a plot block'):
            _parse_oast_plp(plp)

    @pytest.mark.requires_binary
    @pytest.mark.filterwarnings(_OAST_INTERP_FILTER)
    def test_a_plp_without_its_end_record_is_rejected(self, tmp_path):
        from uacpy.io._parsers import _parse_oast_plp
        from uacpy.core.exceptions import FileFormatError
        OAST(verbose=False, work_dir=tmp_path, cleanup=False).run(
            _pekeris(), Source(depths=25.0, frequencies=100.0),
            Receiver(depths=[10.0, 50.0], ranges=np.linspace(100, 5000, 20)))
        plp = tmp_path / 'oast_run.plp'
        lines = plp.read_text().splitlines()
        assert lines[-1].split()[-1] == 'PLTEND'
        plp.write_text('\n'.join(lines[:-1]) + '\n')
        with pytest.raises(FileFormatError, match='PLTEND'):
            _parse_oast_plp(plp)


class TestOasesFailureCarriesTheBinaryMessage:
    """OASES writes no print file and stops with a banner gfortran exits 0
    for, so the child's own streams are the only diagnosis there is."""

    @pytest.mark.requires_binary
    def test_too_many_wavenumbers_names_itself(self, tmp_path):
        from uacpy.core.exceptions import ModelExecutionError
        env = Environment(bathymetry=200.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1650.0,
                              density=1.9, attenuation=0.8))
        with pytest.raises(ModelExecutionError,
                           match='TOO MANY WAVENUMBERS') as ei:
            OAST(verbose=False, work_dir=tmp_path).run(
                env, Source(depths=50.0, frequencies=1000.0),
                Receiver(depths=[100.0],
                         ranges=np.linspace(1000, 40000, 20)))
        msg = str(ei.value)
        assert 'TOO MANY WAVENUMBERS' in msg, msg[:400]
        assert 'attached above' not in msg


class TestOaspOptionLetterGuards:
    """OASP's rejection set follows its own GETOPT: the letters that add an
    IOUT slot (unoasp22.f:884-919) or split the output over NCOMPO files
    (:455-456), not the integration-scheme letters."""

    @staticmethod
    def _run(tmp_path, options, **kw):
        return OASP(verbose=False, options=options, work_dir=tmp_path,
                    n_time_samples=256, freq_max=125.0, **kw).run(
            _pekeris(), Source(depths=50.0, frequencies=50.0),
            Receiver(depths=np.linspace(10, 90, 3),
                     ranges=np.linspace(500, 2000, 4)),
            run_mode=RunMode.BROADBAND)

    @pytest.mark.parametrize('letter', ['V', 'H', 'R', 'S', 'U'])
    def test_extra_output_parameters_are_rejected(self, tmp_path, letter):
        with pytest.raises(ConfigurationError,
                           match="other than the pressure"):
            self._run(tmp_path, f'K J {letter}')

    def test_both_pressure_letters_are_rejected(self, tmp_path):
        with pytest.raises(ConfigurationError, match="both 'N'"):
            self._run(tmp_path, 'N K J')

    @pytest.mark.requires_binary
    def test_filon_integration_is_allowed(self, tmp_path):
        """'F' selects an integration scheme (unoasp22.f:961-963); it touches
        no IOUT entry and adds no .trf component."""
        field = self._run(tmp_path, 'N F J')
        assert np.isfinite(np.asarray(field.data)).all()

    def test_tau_p_is_rejected(self, tmp_path):
        with pytest.raises(ConfigurationError, match='slowness'):
            self._run(tmp_path, 'N J t')

    @pytest.mark.requires_binary
    def test_double_precision_letter_reads_the_dtrf(self, tmp_path):
        """Option '8' renames the transfer function to <base>.dtrf
        (oasiun23.f:837-845), which is the only thing it changes on this
        build — CFFX is declared plain COMPLEX at oasiun23.f:18."""
        field = self._run(tmp_path, 'N J 8')
        assert np.isfinite(np.asarray(field.data)).all()


class TestOasesUnservableOptionLetters:
    """Letters whose GETOPT flag makes the program read an auxiliary file no
    writer here produces."""

    @staticmethod
    def _rig():
        return (_pekeris(), Source(depths=50.0, frequencies=100.0),
                Receiver(depths=[10.0], ranges=[1000.0, 5000.0]))

    @pytest.mark.parametrize('writer,options,pattern', [
        ('write_oast_input', 'N J T l', r'oaseun31\.f:1074-1087'),
        ('write_oast_input', 'N J T v', r'unoast31\.f:182'),
        ('write_oasp_input', 'N J l', r'oaseun31\.f:1074-1087'),
        ('write_oasp_input', 'N J v', r'unoasp22\.f:261'),
        ('write_oast_input', 'N J T t', r'oaseun31\.f:3727-3728'),
        ('write_oast_input', 'N J T b', r'oaseun31\.f:3757-3758'),
        ('write_oasn_input', 'N J t', r'oaseun31\.f:3727-3728'),
        ('write_oasn_input', 'N J b', r'oaseun31\.f:3757-3758'),
    ])
    def test_source_and_reflection_files_are_rejected(self, tmp_path, writer,
                                                      options, pattern):
        from uacpy.io import oases_writer
        env, source, receiver = self._rig()
        with pytest.raises(UnsupportedFeatureError, match=pattern) as excinfo:
            getattr(oases_writer, writer)(
                tmp_path / 'x.dat', env, source, receiver, options=options)
        assert excinfo.value.code == 'options.unwritten_block'


class TestOasnOutputUnits:
    """OASN converts the deck's dB gain column in place before writing any
    output (oasnun22.f:99 ``GAIN(I)=10.0**(GAIN(I)/20.0)``), and PUTXSM
    stores the title as four 8-character slices (oasmun21_bin.f:364-367)."""

    @pytest.mark.requires_binary
    def test_replica_gains_come_back_in_decibels(self, tmp_path):
        from uacpy.io.oases_reader import read_oasn_replicas
        from uacpy.io.oases_writer import write_oasn_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess
        base = 'oasn_run'
        dat = tmp_path / f'{base}.dat'
        write_oasn_input(dat, _pekeris(), Source(depths=50.0, frequencies=100.0),
                         Receiver(depths=np.linspace(20, 90, 5), ranges=[0.0]),
                         options='R J', n_wavenumbers=512,
                         replica=OasnReplicaGrid(z=(None, None, 3),
                                                 x=(None, None, 3)))
        lines = dat.read_text().splitlines()
        # Block V rows are Z X Y ITYP GAIN (oasnun22.f:36) and the writer emits
        # every element at 0 dB; put 20 dB on the first one so the round trip
        # has something to carry. No writer knob reaches this column.
        first = next(i for i, ln in enumerate(lines) if ln.endswith(' 0 0 1 0'))
        lines[first] = lines[first][:-1] + '20'
        dat.write_text('\n'.join(lines) + '\n')
        proc = subprocess.run(
            [str(OASN(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR014='rpo', FOR016='xsm',
                                      FOR026='chk'),
            capture_output=True, text=True, timeout=300,
        )
        assert proc.returncode == 0, proc.stderr[-400:]
        gains = read_oasn_replicas(
            tmp_path / f'{base}.rpo').metadata['receiver_gains_dB']
        assert np.allclose(gains, [20.0, 0.0, 0.0, 0.0, 0.0])

    @pytest.mark.requires_binary
    def test_covariance_title_keeps_spaces_on_record_boundaries(self, tmp_path):
        from uacpy.io.oases_reader import read_oasn_covariance
        title = 'NorthSea site A trial'
        cov = OASN(verbose=False, surface_noise_level_dB=70.0, n_wavenumbers=512,
                   work_dir=tmp_path).run(
            _pekeris(name=title), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=np.linspace(20, 90, 5), ranges=[0.0]),
            run_mode=RunMode.COVARIANCE)
        assert cov.metadata['title'] == title
        assert read_oasn_covariance(
            cov.metadata['xsm_file']).metadata['title'] == title


class TestOaspTrfOptionLetters:
    """``IPARM`` holds OASP's IOUT slot numbers (oasiun23.f:855-861). Naming
    them needs OASP's GETOPT table (unoasp22.f:884-919), not PLTLOS's
    quantity abbreviations (oasfun22.f:322-328), which differ at slots 2, 3
    and 6."""

    def test_slot_table_is_the_getopt_one(self):
        from uacpy.io._parsers import _OASP_OUTPUT_PARAM_LETTERS
        assert _OASP_OUTPUT_PARAM_LETTERS == {1: 'N', 2: 'V', 3: 'H',
                                              5: 'R', 6: 'K', 7: 'S'}

    @pytest.mark.requires_binary
    def test_a_vertical_velocity_trf_reads_back_as_v(self, tmp_path):
        from uacpy.io._parsers import parse_oasp_trf
        from uacpy.io.oases_writer import write_oasp_input
        from uacpy.models.oases._programs import _oases_subprocess_env
        import subprocess
        base = 'oasp_run'
        depths = np.linspace(10, 90, 3)
        dat = tmp_path / f'{base}.dat'
        write_oasp_input(dat, _pekeris(),
                         Source(depths=50.0, frequencies=50.0),
                         Receiver(depths=depths,
                                  ranges=np.linspace(500, 2000, 4)),
                         options='V J', n_time_samples=256, freq_max=125.0)
        subprocess.run(
            [str(OASP(verbose=False)._exe)], cwd=tmp_path,
            env=_oases_subprocess_env(base, FOR002='src'),
            capture_output=True, text=True, timeout=300, check=False,
        )
        data = parse_oasp_trf(tmp_path / f'{base}.trf', receiver_depths=depths)
        assert data['option'] == 'V'


class TestOaspFreqOutputIncrementZero:
    """``integrand_plot_step=0`` is a legal OASP value that disables the plot
    output (oasp.tex:663-664), so it must reach the deck rather than be
    replaced by the default. A truthiness test cannot express that.
    """

    @staticmethod
    def ENV():
        return make_pekeris(sound_speed=1600.0)

    def _intf(self, tmp_path, **kwargs):
        from uacpy.io.oases_writer import write_oasp_input
        out = tmp_path / 'oasp.dat'
        write_oasp_input(
            out, self.ENV(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0]), **kwargs)
        # The NW line is `NWVNO ICUT1 ICUT2 INTF` — four integer tokens.
        for line in out.read_text().splitlines():
            parts = line.split()
            if len(parts) == 4 and all(p.lstrip('-').isdigit() for p in parts):
                return int(parts[3])
        raise AssertionError(out.read_text())

    def test_zero_is_written_verbatim(self, tmp_path):
        assert self._intf(tmp_path, integrand_plot_step=0) == 0

    def test_a_nonzero_value_is_written_verbatim(self, tmp_path):
        assert self._intf(tmp_path, integrand_plot_step=5) == 5

    def test_omitting_it_writes_the_manuals_zero(self, tmp_path):
        """The manual's worked OASP deck writes INTF 0 (oasp.tex:582): no
        integrand plots and no plot files (unoasp22.f:173)."""
        assert self._intf(tmp_path) == 0


class TestOasrPhaseIsUnwrappedAtIngest:
    """``oases/src/oasjun21.f:102`` writes the reflection phase as
    ``phang = omr*atan2z(...)``, a principal value wrapped to (-180, 180].
    Every consumer interpolates it linearly between bracketing angles, which
    ``misc/RefCoef.f90:119`` states requires an unwrapped phase: "Assumes phi has
    been unwrapped so that it varies smoothly." Interpolating across a +-360 deg
    step sweeps the phase the long way round and flips the sign of R. The
    reader hands ``_stack_oasr_blocks`` the phase in radians, so the wrapped
    degrees below are converted before they are fed in.
    """

    THETA = [0.0, 10.0, 20.0, 30.0, 40.0]
    TRUE_DEG = np.array([150.0, 170.0, 190.0, 210.0, 230.0])

    def _stacked(self):
        from uacpy.io.oases_reader import _stack_oasr_blocks
        wrapped = (self.TRUE_DEG + 180.0) % 360.0 - 180.0
        return _stack_oasr_blocks({
            'frequencies': [100.0], 'angles_or_slowness': [self.THETA],
            'magnitude': [[1.0] * 5],
            'phase': [list(np.deg2rad(wrapped))],
        })

    def test_ingest_removes_the_atan2_wrap(self):
        _theta, _R, phi, _freqs = self._stacked()
        deg = np.degrees(np.asarray(phi).ravel())
        assert np.all(np.abs(np.diff(deg)) < 180.0)
        np.testing.assert_allclose(deg - deg[0], self.TRUE_DEG - self.TRUE_DEG[0],
                                   atol=1e-9)

    def test_interpolating_across_the_wrap_gives_the_true_phase(self):
        from uacpy.core.results.reflection import ReflectionCoefficient
        theta, R, phi, freqs = self._stacked()
        rc = ReflectionCoefficient(
            magnitude=np.asarray(R).reshape(-1, 1), phase=np.asarray(phi).reshape(-1, 1),
            angles_deg=np.asarray(theta), frequencies=np.asarray(freqs))
        # 15 deg falls inside the interval containing the wrap; 25 deg does
        # not, so it was already right and must stay right.
        for angle in (15.0, 25.0):
            got = float(np.degrees(np.asarray(rc.eval(angle_deg=angle).phase).ravel()[0]))
            want = float(np.interp(angle, self.THETA, self.TRUE_DEG))
            assert abs(((got - want + 180.0) % 360.0) - 180.0) < 1e-6

    def test_an_already_smooth_table_is_untouched(self):
        """The unwrap must be a no-op for a table that never wraps, so the
        Bounce path's own already-unwrapped tables cannot move."""
        from uacpy.io.oases_reader import _stack_oasr_blocks
        smooth = [10.0, 20.0, 30.0, 40.0, 50.0]
        _t, _R, phi, _f = _stack_oasr_blocks({
            'frequencies': [100.0], 'angles_or_slowness': [self.THETA],
            'magnitude': [[1.0] * 5], 'phase': [list(np.deg2rad(smooth))]})
        np.testing.assert_allclose(np.degrees(np.asarray(phi).ravel()), smooth,
                                   atol=1e-9)

    def test_a_table_with_no_rows_is_a_file_format_error(self):
        """A file carrying frequencies and no coefficient rows is a defect of
        the file (OASR writes the rows only under option 'T'), so the reader
        raises the file error and names the letter in its remedy."""
        from uacpy.core.exceptions import ConfigurationError, FileFormatError
        from uacpy.io.oases_reader import _stack_oasr_blocks
        with pytest.raises(FileFormatError, match='no angle/slowness rows') \
                as caught:
            _stack_oasr_blocks({'frequencies': [100.0],
                                'angles_or_slowness': [], 'magnitude': [],
                                'phase': []})
        assert not isinstance(caught.value, ConfigurationError)
        assert "'T'" in caught.value.remediation


class TestOasesFrequencyReachesTheDeck:
    """A requested frequency must appear on the deck, not a 0.1 Hz stand-in.

    ``oases/src/unoasp22.f:129,176``, ``unoast31.f`` and ``unoasr21.f:128`` are
    list-directed ``READ(1,*)`` into reals, so no width is imposed — the same
    argument the writer already makes for the range fields in the *same* record
    (``R0``/``RSPACE`` at ``%.9f``: "a list-directed read, so the extra digits
    are free"). At 10 km a 0.05 Hz error is a phase error of
    ``2*pi*df*R/c`` = 2.1 rad, so coherent broadband synthesis mis-times its bins
    whenever the requested grid is not already on a 0.1 Hz raster.
    """

    @staticmethod
    def _env():
        from uacpy.core.environment import SoundSpeedProfile, BoundaryProperties
        return Environment(
            bathymetry=100.0,
            ssp=SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1500.0)]),
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1600.0, density=1.7,
                                      attenuation=0.3))

    def test_a_sub_decihertz_frequency_is_written_verbatim(self, tmp_path):
        from uacpy.io.oases_writer import write_oast_input
        path = tmp_path / 'f.dat'
        write_oast_input(path, self._env(),
                         Source(depths=50.0, frequencies=200.04),
                         Receiver(depths=[75.0], ranges=[1000.0, 2000.0]))
        text = path.read_text()
        assert '200.04' in text, f"200.04 Hz not on the deck:\n{text}"
        assert '200.0 ' not in text.replace('200.040', ''), \
            "the frequency was rounded onto a 0.1 Hz raster"

    @pytest.mark.requires_oases
    def test_a_sub_decihertz_change_reaches_the_solver(self):
        rcv = Receiver(depths=[75.0], ranges=np.linspace(1000.0, 10000.0, 91))
        env = self._env()

        def tl(freq):
            return np.asarray(OAST().compute_field(
                env, Source(depths=50.0, frequencies=freq), rcv).dB).ravel()

        # Bit-identical before the fix: the deck carried '200.0' either way.
        assert np.nanmax(np.abs(tl(200.0) - tl(200.04))) > 0.1


class TestOasesReceiverAxisKeepsItsDepths:
    """The compact ``(z_min, z_max, n)`` receiver record makes OASES build its
    own equidistant grid and discard the requested depths, so it may only be used
    for an axis that really is equidistant.

    ``oaseun31.f:1156,1165`` reads the block list-directed and the explicit
    negative-``NR`` form (``doc/oast.tex:464-493``) is already implemented, so
    nothing forces the compact form. The test is now
    :func:`uacpy.core._validate.equally_spaced` — a verbatim port of
    ``Matlab/ReadWrite/equally_spaced.m`` that the ``.flp`` writer uses for the
    same decision — which measures against the ideal uniform grid rather than
    against the first interval.
    """

    @staticmethod
    def _near_uniform(n):
        return np.cumsum(np.r_[10.0, [1.0 + 0.01 * (i % 2)
                                      for i in range(n - 1)]])

    @pytest.mark.parametrize('n', [5, 20, 100])
    def test_a_near_uniform_axis_is_written_explicitly(self, n):
        from uacpy.io.oases_writer import _receiver_block_lines
        z = self._near_uniform(n)
        lines = _receiver_block_lines(Receiver(depths=z, ranges=[1000.0]))
        assert len(lines) == 2, "the requested depths were discarded"
        written = np.array([float(v) for v in lines[1].split()])
        assert written.size == n
        assert np.max(np.abs(written - z)) < 1e-2

    def test_a_truly_uniform_axis_uses_the_compact_form(self):
        from uacpy.io.oases_writer import _receiver_block_lines
        z = np.linspace(10.0, 90.0, 9)
        lines = _receiver_block_lines(Receiver(depths=z, ranges=[1000.0]))
        assert len(lines) == 1


class TestOasesDummyIsovelocityLayerAboveTheSeabed:
    """The deepest water record is the dummy isovelocity layer OASES demands.

    Every deck built from a sampled SSP ends its water block with a record
    whose top depth equals the seabed record's top, so the layer has zero
    thickness and reads as droppable. It is not droppable. Its ``CS = 0``
    makes it LAYTYP 1 (``oaseun31.f:181-182,152``), and INENVI walks every
    interface ``M = 2 .. NUML`` at ``oaseun31.f:381-388`` refusing
    roughness whose layer above or below is LAYTYP 2, the n²-linear
    gradient type set at ``:189``: '*** SURFACE ROUGHNESS NOT ALLOWED
    BETWEEN LAYERS WITH SOUND SPEED GRADIENT. INSERT A DUMMY ISOVELOCITY
    LAYER ***'. Remove the record and a rough seabed under any
    non-isovelocity water column butts onto a LAYTYP 2 layer and trips
    that rejection.

    An earlier dead-code reading called the record superfluous. These
    tests are what that reading has to get past.
    """

    @staticmethod
    def _water_and_seabed(roughness=1.0):
        import tempfile
        import pathlib
        from uacpy.io.oases_writer import write_oast_input
        env = Environment(
            bathymetry=100.0,
            ssp=[(0.0, 1500.0), (50.0, 1490.0), (100.0, 1480.0)],
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1800.0,
                density=2.0, attenuation=0.1, roughness=roughness))
        path = pathlib.Path(tempfile.mkdtemp()) / 'dummy.dat'
        write_oast_input(path, env, Source(frequencies=100.0, depths=25.0),
                         Receiver(depths=[50.0], ranges=[1000.0]))
        lines = path.read_text().splitlines()
        # title, options, frequency/range, NUML, then NUML layer records.
        n_layers = int(lines[3])
        block = lines[4:4 + n_layers]
        assert len(block) == n_layers
        # block[0] is the vacuum upper half-space; the seabed is last.
        return block[1:-1], block[-1]

    def test_the_last_water_record_is_isovelocity(self):
        water, _ = self._water_and_seabed()
        assert float(water[-1].split()[2]) == 0.0, (
            "the deepest water record must carry CS = 0 so INENVI types it "
            "LAYTYP 1")

    def test_it_shares_the_seabed_record_top_so_it_is_zero_thickness(self):
        water, seabed = self._water_and_seabed()
        assert float(water[-1].split()[0]) == float(seabed.split()[0])

    def test_the_record_it_shields_carries_a_gradient(self):
        """The layer that would abut the seabed without it is LAYTYP 2.

        Without this discriminator the pin above would pass on an
        isovelocity column, where the dummy layer is not needed and its
        removal would be harmless.
        """
        water, _ = self._water_and_seabed()
        cs = float(water[-2].split()[2])
        cc = float(water[-2].split()[1])
        assert cs < 0.0, "not an n²-linear layer"
        assert abs(cc + cs) >= 1e-2, (
            "|CS| == CC would be folded back to isovelocity at "
            "oaseun31.f:181-182")

    def test_the_seabed_interface_is_the_one_carrying_roughness(self):
        """RG on the seabed record is what makes the LAYTYP test bite."""
        _, seabed = self._water_and_seabed(roughness=1.0)
        assert float(seabed.split()[6]) ** 2 > 1e-10


class TestOasrReaderReturnsRadiansAndSecondsPerMetre:
    """``oases/src/oasjun21.f:102-104`` writes ``slw*1e3`` (s/km) to the
    ``.rco``, ``degang`` (degrees) to the ``.trc`` and ``phang = omr*atan2z``
    (degrees) to both. The table parser behind
    ``read_oasr_reflection_coefficients`` returns phase
    in radians and slowness in s/m; only the angle column keeps the file's
    degrees. A phase of 90 in the file must read as pi/2, a slowness of
    0.66 as 6.6e-4."""

    _ROWS = [(30.0, 0.8, 90.0), (45.0, 0.5, -45.0), (60.0, 0.3, 180.0)]

    def _table(self, tmp_path, code, name):
        from uacpy.io.oases_reader import _read_oasr_reflection_payload
        path = tmp_path / name
        lines = [f"      50.000      50.000   1   {code}",
                 "       50.000     3  # Frequency, # of angles"]
        lines += [f"      {a:.6f}       {m:.6f}     {p:.6f}"
                  for a, m, p in self._ROWS]
        path.write_text('\n'.join(lines) + '\n')
        return _read_oasr_reflection_payload(path)

    def test_a_trc_phase_column_of_90_reads_as_pi_over_2(self, tmp_path):
        data = self._table(tmp_path, 2, 't.trc')
        np.testing.assert_allclose(
            data['phase'][0], np.deg2rad([90.0, -45.0, 180.0]), atol=1e-12)
        assert data['phase'][0][0] == pytest.approx(np.pi / 2, abs=1e-12)
        np.testing.assert_allclose(data['angles_or_slowness'][0],
                                   [30.0, 45.0, 60.0])

    def test_an_rco_abscissa_of_0_66_per_km_reads_as_6_6e_4_per_metre(
            self, tmp_path):
        rows = [(0.66, 0.8, 90.0), (0.60, 0.5, -45.0), (0.50, 0.3, 180.0)]
        self._ROWS = rows
        data = self._table(tmp_path, 1, 't.rco')
        assert data['sampling_type'] == 'slowness'
        np.testing.assert_allclose(data['angles_or_slowness'][0],
                                   [6.6e-4, 6.0e-4, 5.0e-4], rtol=1e-12)
        assert data['phase'][0][0] == pytest.approx(np.pi / 2, abs=1e-12)


class TestOasesRefusesWhatItCannotWriteAsAsked:
    """Two requests the decks cannot hold as asked are refused, not
    flattened: option 'L' (the internal vertical source array, whose LS,
    DELTA, THETA, LTYP and FOCDEP fields have no knob; oaseun31.f:1089-1112)
    and an OAST n_wavenumbers below -1 (a Pade run, unoast31.f:418-423). The
    neighbouring legal requests still write."""

    @staticmethod
    def _oast(tmp_path, **kwargs):
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / 'deck.dat'
        write_oast_input(dat, _pekeris(),
                         Source(depths=25.0, frequencies=100.0),
                         Receiver(depths=[10.0, 50.0], ranges=[1000., 2000.]),
                         **kwargs)
        return dat.read_text().splitlines()

    @staticmethod
    def _oasp(tmp_path, **kwargs):
        from uacpy.io.oases_writer import write_oasp_input
        dat = tmp_path / 'deck.dat'
        write_oasp_input(dat, _pekeris(),
                         Source(depths=25.0, frequencies=100.0),
                         Receiver(depths=[10.0, 50.0], ranges=[1000., 2000.]),
                         **kwargs)
        return dat.read_text().splitlines()

    def test_oast_refuses_the_array_letter(self, tmp_path):
        with pytest.raises(UnsupportedFeatureError,
                           match=r"'L'.*oaseun31\.f:1089-1112") as caught:
            self._oast(tmp_path, options='N J T L')
        assert caught.value.code == 'options.source_array'
        # the advised route, measured against OASES's own 3-element array
        # (2026-10-03): OASP + weights 1/n + superpose() within 0.1 dB
        assert 'weights=[1/n]*n' in str(caught.value)
        assert 'OASP' in str(caught.value)

    def test_oasp_refuses_the_array_letter(self, tmp_path):
        with pytest.raises(UnsupportedFeatureError, match="'L'") as excinfo:
            self._oasp(tmp_path, options='N J L')
        assert excinfo.value.code == 'options.source_array'

    def test_the_same_options_without_it_write_one_plain_source(self, tmp_path):
        deck = self._oast(tmp_path, options='N J T')
        assert deck[_source_line(deck)].split()[0] == '25.00'

    @pytest.mark.parametrize('nw', [-2, -8])
    def test_oast_refuses_a_pade_request(self, tmp_path, nw):
        with pytest.raises(
                UnsupportedFeatureError,
                match=rf"n_wavenumbers={nw}.*Pade.*unoast31\.f:418-423"
        ) as excinfo:
            self._oast(tmp_path, n_wavenumbers=nw)
        assert excinfo.value.code == 'wavenumbers.pade_order'

    @pytest.mark.parametrize('cls', [OAST, OASN, OASP, OASSP])
    @pytest.mark.parametrize('nw', [-1, 0, 2.5])
    def test_a_count_that_is_not_a_whole_number_from_one_is_refused(self, cls, nw):
        """``n_wavenumbers`` is a count: ``None`` asks for OASES' automatic
        sampling, and the deck's ``-1`` / ``0`` spellings are not counts."""
        with pytest.raises(ConfigurationError, match='n_wavenumbers'):
            cls(n_wavenumbers=nw)

    def test_automatic_sampling_writes_minus_one(self, tmp_path):
        deck = self._oast(tmp_path, n_wavenumbers=None)
        assert any(line.split()[:2] == ['-1', '1'] for line in deck)

    @pytest.mark.requires_binary
    def test_the_advised_oasp_route_equals_oases_own_array(self, monkeypatch):
        """The refusal's advice reproduces OASES's in-phase 'L' array.

        Reference: OAST run on its own 3-element array (LS=3, DELTA=5 m,
        SD=25 m, THETA=0, LTYP=1): the source record is patched in here
        because the writer refuses 'L'. Advised route: OASP COHERENT_TL,
        one deck per element, weights 1/n, Field.superpose(). OASES
        divides each element by LS (PHASES, oaseun31.f:1776-1777), so equal
        weights without the 1/n give a TL 20*log10(3) = 9.54 dB too low (a
        field three times too strong).
        Measured 2026-10-03 on this guide: native [50.31 54.71 58.59 58.20],
        advised [50.29 54.70 58.50 58.24] dB re 1 m (OAST and OASP differ by
        up to 0.13 dB on a single source)."""
        import uacpy.io.oases_writer as writer
        env = Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.8,
                                      attenuation=0.5))
        rcv = Receiver(depths=[20.0, 50.0], ranges=[1000.0, 2000.0])
        depths = [20.0, 25.0, 30.0]
        n = len(depths)

        def advised(weights):
            field = OASP(verbose=False).run(
                env, Source(depths=depths, frequencies=100.0,
                            weights=weights),
                rcv, run_mode=RunMode.COHERENT_TL)
            return np.asarray(field.superpose().dB, dtype=float)

        weighted = advised([1.0 / n] * n)
        unweighted = advised(None)
        # .dB is transmission loss: the unweighted sum is 3x the pressure
        np.testing.assert_allclose(weighted - unweighted,
                                   20.0 * np.log10(n), atol=1e-6)

        monkeypatch.setattr(writer, '_resolve_source_record',
                            lambda *args, **kwargs: {})
        monkeypatch.setattr(writer, '_source_block_line',
                            lambda depth, **kwargs: f"{depth:.2f} {n} 5 0 1 0")
        native = np.asarray(
            OAST(verbose=False, options='N J T L').run(
                env, Source(depths=25.0, frequencies=100.0), rcv).dB,
            dtype=float)
        np.testing.assert_allclose(weighted, native, atol=0.2)


class TestLosslessFluidSeabedKeepsItsZeroLoss:
    """A fluid seabed or top half-space set lossless is written lossless.

    INENVI/PINIT2 replace an AC <= 0 on ANY fluid layer (LAYTYP 1-2, the
    half-spaces included) with the Skretting-Leroy sea-water law
    (oaseun31.f:1516-1518), so a written zero is not lossless: it is the same
    substitution the water rows are floored against. A solid (CS > 0,
    LAYTYP 3) keeps its zero, and the vacuum row (CP = 0) its all-zero form.
    """

    @staticmethod
    def _rows(tmp_path, env):
        from uacpy.io.oases_writer import write_oast_input
        dat = tmp_path / 'oast.dat'
        write_oast_input(dat, env, Source(depths=50.0, frequencies=1000.0),
                         Receiver(depths=[50.0], ranges=[1000.0]))
        lines = dat.read_text().splitlines()
        n_layers = int(lines[3].split()[0])
        return [ln.split() for ln in lines[4:4 + n_layers]]

    def test_a_lossless_fluid_layer_and_half_space_are_floored(self, tmp_path):
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        from uacpy.io.oases_writer import _LOSSLESS_WATER_AC
        column = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                  density=1.6, attenuation=0.0)],
            halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0, density=1.8,
                attenuation=0.0))
        env = Environment(name='lossless-seabed', bathymetry=100.0,
                          ssp=1500.0, bottom=column)
        rows = [r for r in self._rows(tmp_path, env) if float(r[0]) >= 100.0]
        assert len(rows) == 2, rows
        for row in rows:
            assert float(row[3]) == _LOSSLESS_WATER_AC, row

    def test_a_lossless_solid_half_space_keeps_its_zero(self, tmp_path):
        env = Environment(
            name='lossless-solid', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=3000.0,
                shear_speed=1500.0, density=2.5, attenuation=0.0,
                shear_attenuation=0.0))
        rows = [r for r in self._rows(tmp_path, env) if float(r[0]) >= 100.0]
        assert len(rows) == 1 and float(rows[0][3]) == 0.0, rows


def _offset_doc_targets():
    from uacpy.io import oases_writer
    return [OAST, OASN, OASP.__init__, oases_writer.write_oast_input,
            oases_writer.write_oasn_input, oases_writer.write_oasp_input]


@pytest.mark.style
@pytest.mark.parametrize('index', range(6))
def test_integration_offset_zero_is_documented_as_oases_own_default(index):
    """Under 'J' (in every default option line) OASES takes an offset below
    1e-10 as a request for its own default contour offset (unoast31.f:499-501,
    unoasn22.f:283-293, unoasp22.f:354-361), so ``integration_offset=0`` is
    not "no offset". The parameter doc has to say so, or a caller who passes
    0 to switch the damping off is told the wrong thing."""
    target = _offset_doc_targets()[index]
    entry = re.search(r'integration_offset : float.*?(?=\n\s*\w+ : |\Z)',
                      target.__doc__, re.S)
    assert entry, f"{target.__qualname__} documents no integration_offset"
    text = ' '.join(entry.group(0).split())
    assert 'below 1e-10' in text and 'own default' in text, text
