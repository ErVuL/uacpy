"""Tests that apply to every uacpy propagation model, not to one of them.

The shared surface in ``uacpy.models.base``: what ``run()`` accepts and the
order it accepts it in, how the speed bounds and ``c_max`` are derived from
the environment rather than guessed, backend selection as pure
introspection, the broadband frequency guard, the time-series entry points,
and the staged run protocol (settings, launches, the keyword rule).

Per-model behaviour lives in that model's own file (``test_kraken.py``,
``test_ram.py``, ...); what is here is the contract they are all held to,
usually parametrised across every wrapper so a new model cannot quietly
opt out of it.
"""

import numpy as np
import pytest
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union
from uacpy.core import Environment
from uacpy.core import Source
from uacpy.core.bottom import Bottom
from uacpy.core.boundary import BoundaryProperties
from uacpy.core.bottom import SeabedColumn
from uacpy.core.boundary import SedimentLayer
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core.exceptions import ValidityWarning
from uacpy.core.exceptions import UnsupportedFeatureError
from uacpy.core.receiver import Receiver
from uacpy.core.results import Field
from uacpy.core.results import Modes
from uacpy.core.surface import Surface
from uacpy.models import Bellhop
from uacpy.models import Bounce
from uacpy.models import Kraken
from uacpy.models import OASN
from uacpy.models import OASP
from uacpy.models import OASR
from uacpy.models import OASS
from uacpy.models import OASSP
from uacpy.models import OAST
from uacpy.models import RAM
from uacpy.models import SPARC
from uacpy.models import Scooter
from uacpy.core.run_settings import EngineSettings
from uacpy.core.run_settings import OutputSpec
from uacpy.core.run_settings import RunSettings
from uacpy.models._band import broadband_band
from uacpy.models._checks import (
    check_carrier_types, check_per_range_receiver_depth, speed_bounds,
)
from uacpy.models._projection import (
    _smooth_surface, collapse_elastic_boundary, has_shear,
)
from uacpy.models._spec import EngineTraits, ModelSpec
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, _host_options,
)
from uacpy.core.run_settings import RunMode
from uacpy.models import _launch as launch_module
from uacpy.models.kraken import _launch
from uacpy.tests.conftest import make_halfspace
from uacpy.tests.conftest import recorded_warnings
from uacpy.models._extract import (
    finish_broadband, mask_source_axis, result_kwargs,
)
from uacpy.core.environment import SoundSpeedProfile
from uacpy.tests.conftest import engine_entry
import functools
from uacpy.tests.conftest import make_pekeris
import re
import uacpy


ALL_WRAPPERS = [Bellhop, Bounce, Kraken, RAM, Scooter, SPARC,
                OAST, OASN, OASR, OASP, OASSP, OASS]


TIMESERIES_WRAPPERS = [Bellhop, Kraken, RAM, Scooter, OASP, OASSP]


BAD_SAMPLE_RATES = [0.0, -10000.0, float('nan'), float('inf')]


_OASES_WRAPPERS = (OAST, OASN, OASR, OASP, OASSP, OASS)


def _wrapper_params(classes):
    """One parameter per wrapper class, named after it; the OASES ones carry
    ``requires_oases`` because constructing them looks up the separately
    installed OASES binaries."""
    return [pytest.param(c, id=c.__name__,
                         marks=(pytest.mark.requires_oases,)
                         if c in _OASES_WRAPPERS else ())
            for c in classes]


# OASES instantiation/supported-mode tests live in test_oases_variants.py;
# the cross-model workflow tests below cover Bounce → {Bellhop, Scooter,
# Kraken(backend='krakenc')}.


@pytest.mark.requires_binary
class TestTheSourceAxisIsMaskedByOneMethod:
    """``_extract.mask_source_axis`` NaNs the ``r = 0`` column of a point-source field
    and warns once with one text for every engine; a line or scaled source
    carries no ``1/sqrt(r)`` and keeps its column; a grid clear of the axis is
    returned untouched and silent."""

    @staticmethod
    def _field(ranges):
        return Field(data=np.ones((2, len(ranges))),
                     coords={'depth': np.array([10.0, 20.0]),
                             'range': np.asarray(ranges, dtype=float)})

    @pytest.mark.parametrize("make", [
        pytest.param(lambda: Kraken(verbose=False), id='Kraken'),
        pytest.param(lambda: OASP(verbose=False), id='OASP',
                     marks=pytest.mark.requires_oases),
        pytest.param(lambda: OASS(verbose=False, correlation_length=10.0),
                     id='OASS', marks=pytest.mark.requires_oases),
        pytest.param(lambda: RAM(verbose=False), id='RAM'),
        pytest.param(lambda: Scooter(verbose=False), id='Scooter'),
    ])
    def test_a_point_source_column_is_no_data_with_one_warning(self, make):
        wrapper = make()
        source = Source(depths=10.0, frequencies=100.0)
        with pytest.warns(UserWarning) as record:
            out = mask_source_axis(wrapper.model_name,
                                   self._field([0.0, 100.0, 500.0]), source)
        texts = [str(w.message) for w in record if 'r = 0' in str(w.message)]
        assert len(texts) == 1 and texts[0].startswith(
            f"{wrapper.model_name}: 1 receiver range(s) at r = 0, where the "
            "point-source cylindrical-spreading factor 1/sqrt(r) is singular")
        assert np.isnan(out.data[:, 0]).all()
        assert np.isfinite(out.data[:, 1:]).all()

    @pytest.mark.parametrize("source_type", ['line', 'scaled'])
    def test_line_and_scaled_sources_keep_the_column(self, source_type):
        field = self._field([0.0, 100.0])
        source = Source(depths=10.0, frequencies=100.0, source_type=source_type)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = mask_source_axis('Kraken', field, source)
        assert out is field and np.isfinite(out.data).all()

    def test_a_grid_clear_of_the_axis_is_untouched_and_silent(self):
        field = self._field([1.0, 100.0])
        data_before = field.data
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = mask_source_axis(
                'Kraken', field, Source(depths=10.0, frequencies=100.0))
        assert out is field and out.data is data_before


class TestTheBroadbandTailIsShared:
    """``_extract.finish_broadband`` returns the BROADBAND transfer function as is and
    synthesises TIME_SERIES with the prepared pulse — the one tail every
    IFFT-based wrapper ends its broadband route with — the transfer function
    carrying the run's settings, so the synthesis reads the waveguide the
    run resolved."""

    @staticmethod
    def _settings(mode, time=None):
        return RunSettings(model='Kraken', run_mode=mode,
                           frequencies=np.array([100.0]),
                           source_depths=np.array([30.0]), time=time)

    def test_broadband_returns_the_transfer_function_itself(self):
        tf = object()
        assert finish_broadband(
            'Kraken', tf, self._settings(RunMode.BROADBAND)) is tf

    def test_time_series_synthesises_with_the_prepared_pulse(self):
        from uacpy.core.run_settings import TimeSettings
        calls = []
        series = Field(data=np.zeros((1, 1, 16)),
                       coords={'depth': np.array([30.0]),
                               'range': np.array([500.0]),
                               'time': np.arange(16) / 8000.0})

        class _Tf:
            _run_settings = None

            def _synthesized(self, source_waveform, sample_rate, **kw):
                kw.update(source_waveform=source_waveform,
                          sample_rate=sample_rate)
                calls.append((self._run_settings, kw))
                return series
        settings = self._settings(
            RunMode.TIME_SERIES,
            TimeSettings(source_waveform=np.ones(4), sample_rate=8000.0))
        out = finish_broadband('Kraken', _Tf(), settings)
        assert out is series
        (seen, kw), = calls
        assert seen is settings
        assert kw['sample_rate'] == 8000.0 and kw['t_start'] is None
        assert kw['who'] == 'Kraken.run'
        np.testing.assert_array_equal(kw['source_waveform'], np.ones(4))


@pytest.mark.requires_binary  # constructs models (resolves their binaries)
class TestBasePlumbing:
    """Shared ``PropagationModel`` behaviour that no single wrapper owns."""

    def test_use_tmpfs_beside_a_pinned_work_dir_is_refused_naming_both(
            self, tmp_path, simple_env, source, receiver_small):
        """Both say where the scratch files go and a named directory cannot
        be relocated to /dev/shm: two contradictory settings, refused at
        construction, through ``.copy(work_dir=)`` and, for attributes
        reassigned after construction, by every entry point."""
        pinned = tmp_path / 'pinned'
        both = r"use_tmpfs=True, work_dir='.*pinned'\): the two settings"
        with pytest.raises(ConfigurationError, match=both):
            Bellhop(verbose=False, work_dir=pinned, use_tmpfs=True)
        with pytest.raises(ConfigurationError, match=both):
            Bellhop(verbose=False, use_tmpfs=True).copy(work_dir=pinned)
        model = Bellhop(verbose=False, use_tmpfs=True)
        model.work_dir = pinned
        with pytest.raises(ConfigurationError, match=both):
            model.validate_inputs(simple_env, source, receiver_small)
        assert not pinned.exists()

    @pytest.mark.parametrize('name, bad', [
        ('use_tmpfs', 'yes'), ('use_tmpfs', 1), ('cleanup', 'no'),
        ('cleanup', 0)])
    def test_a_host_switch_that_is_not_a_bool_is_refused(self, name, bad):
        """Read by truthiness, ``cleanup='no'`` would remove the files and
        ``use_tmpfs='no'`` would ask for /dev/shm."""
        with pytest.raises(ConfigurationError, match=f"{name} must be True"):
            Bellhop(verbose=False, **{name: bad})

    def test_use_tmpfs_without_work_dir_is_silent(self):
        """Dual: the knob is honoured when uacpy owns the directory."""
        model = Bellhop(verbose=False, use_tmpfs=True)
        with recorded_warnings() as caught:
            fm = model._setup_file_manager()
        fm.cleanup_work_dir()
        assert not any('use_tmpfs' in str(w.message) for w in caught)

    def test_default_backend_is_the_lowercase_binary_name(self, simple_env,
                                                          source,
                                                          receiver_small):
        """``result.backend`` names the binary that ran, lowercase across the
        package; a model passing no explicit value must not report the
        capitalised class name."""
        from uacpy.core import Environment, BoundaryProperties
        env = Environment(
            name='elastic', bathymetry=simple_env.depth,
            ssp=float(simple_env.ssp.sound_speed[0, 0]),
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1600, density=1.8,
                attenuation=0.2, shear_speed=400, shear_attenuation=0.5),
        )
        result = Bounce(verbose=False).run(env, source, receiver_small)
        assert result.backend == 'bounce'


@pytest.mark.requires_binary  # runs the models
class TestModelConsistency:
    """Tests for consistency between different models."""

    # Bellhop ↔ Kraken TL agreement is covered with tighter
    # tolerance in test_cross_model_agreement.py.

    @pytest.mark.slow
    @pytest.mark.requires_binary
    def test_krakenc_on_a_bounce_table_matches_the_direct_half_space(
            self, source, tmp_path):
        """KRAKENC reads a BOUNCE ``.brc`` through the Robin pair it builds
        from R at the real-part angle (``Kraken/BCImpedanceMod.f90:96-111``).
        Its trapped modes (c_high = the seabed's compressional speed) match
        KRAKENC on the elastic half-space itself: measured, 5 modes each,
        leading wavenumbers within 1.5e-4 relative."""
        from uacpy.core import BoundaryProperties, Receiver
        elastic = BoundaryProperties(
            acoustic_type='half-space', sound_speed=1600, shear_speed=400,
            density=1.8, attenuation=0.2, shear_attenuation=0.5)
        env = Environment(name='direct', bathymetry=100.0, ssp=1500.0,
                          bottom=elastic)
        table = Bounce(verbose=False, work_dir=tmp_path).run(
            env=env, source=source,
            receiver=Receiver(depths=[50.0], ranges=[5000.0]))
        via_table = Environment(
            name='table', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='file',
                reflection_file=table.metadata['brc_file'],
                sound_speed=1600, density=1.8))
        kw = dict(backend='krakenc', verbose=False, c_low=1400.0,
                  c_high=1600.0)
        direct = Kraken(**kw).compute_modes(env=env, source=source)
        tabled = Kraken(**kw).compute_modes(env=via_table, source=source)
        assert len(tabled.k) == len(direct.k) == 5
        np.testing.assert_allclose(np.real(tabled.k), np.real(direct.k),
                                   rtol=5e-4)

    @pytest.mark.parametrize(
        "downstream",
        [
            pytest.param("Bellhop", id="bellhop"),
            pytest.param("Kraken", id="krakenc"),
            pytest.param("Scooter", id="scooter"),
        ],
    )
    def test_bounce_to_downstream_workflow(
        self, simple_env, source, receiver_small, tmp_path, downstream
    ):
        """BOUNCE → downstream model workflow via .brc reflection coefficients.

        Step 1 computes reflection coefficients on an elastic half-space with
        BOUNCE, persisting the .brc file to ``tmp_path``. Step 2 feeds the
        .brc back into the downstream model (Bellhop / Kraken on its krakenc
        backend / Scooter) and verifies it produces a valid result.
        """
        import os

        from uacpy.core import Environment, BoundaryProperties

        # Step 1 — BOUNCE on elastic bottom
        bottom_elastic = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1600,
            shear_speed=400,
            density=1.8,
            attenuation=0.2,
            shear_attenuation=0.5,
        )
        env_elastic = Environment(
            name="elastic_test",
            bathymetry=simple_env.depth,
            ssp=float(simple_env.ssp.sound_speed[0, 0]),
            bottom=bottom_elastic,
        )
        bounce = Bounce(verbose=False, work_dir=tmp_path)
        bounce_result = bounce.run(
            env=env_elastic, source=source, receiver=receiver_small,
        )
        assert 'brc_file' in bounce_result.metadata
        brc_file = bounce_result.metadata['brc_file']
        assert os.path.exists(brc_file), "BRC file should exist"

        # Step 2 — feed .brc into the downstream model
        bottom_with_rc = BoundaryProperties(
            acoustic_type='file',
            reflection_file=brc_file,
            sound_speed=1600,
            density=1.8,
        )
        env_with_rc = Environment(
            name="test_with_rc",
            bathymetry=simple_env.depth,
            ssp=float(simple_env.ssp.sound_speed[0, 0]),
            bottom=bottom_with_rc,
        )

        c_low_brc = bounce_result.run_settings.engine.c_low
        c_high_brc = bounce_result.run_settings.engine.c_high

        if downstream == "Kraken":
            # BOUNCE's c_high (1e9) sizes a table over the full angular span;
            # as KRAKENC's c_high it asks for every leaky mode, and on this
            # table the root finder keeps none of them (the direct elastic
            # half-space at that c_high ran past the 600 s timeout). The
            # seabed's compressional speed bounds the trapped modes, which
            # the table reproduces.
            modes = Kraken(backend='krakenc',
                verbose=False, c_low=c_low_brc,
                c_high=float(bottom_elastic.sound_speed),
            ).compute_modes(env=env_with_rc, source=source)
            assert isinstance(modes, Modes)
            assert modes.k is not None and len(modes.k) > 0
            assert modes.phi.shape[1] == len(modes.k)
            assert np.all(np.isfinite(modes.k))
        else:
            model_cls = {"Bellhop": Bellhop, "Scooter": Scooter}[downstream]
            if downstream == "Scooter":
                model = model_cls(
                    verbose=False, c_low=c_low_brc, c_high=c_high_brc,
                )
            else:
                model = model_cls(verbose=False)
            result = model.compute_field(
                env=env_with_rc, source=source, receiver=receiver_small,
            )
            assert isinstance(result, Field)
            assert result.shape == (
                len(receiver_small.depths), len(receiver_small.ranges)
            )
            assert np.all(np.isfinite(result.data))


class TestUserFrameSkipSpansTheLibrary:
    """``skip_file_prefixes=USER_FRAME_SKIP`` must skip every library frame —
    a warning raised in an io reader a model delegates to still points at the
    user's call — while ``tests`` and ``examples`` stay reportable (their
    files play the caller role the attribution points at)."""

    def test_prefixes_cover_library_subpackages_but_not_tests(self):
        import os
        import uacpy
        from uacpy.core._warn_frames import USER_FRAME_SKIP

        pkg = os.path.dirname(os.path.abspath(uacpy.__file__)) + os.sep
        assert USER_FRAME_SKIP
        assert all(p.startswith(pkg) for p in USER_FRAME_SKIP)
        tops = {os.path.relpath(p, pkg).split(os.sep)[0]
                for p in USER_FRAME_SKIP}
        for sub in ('models', 'io', 'core', 'acoustic_signal', 'data'):
            assert sub in tops, f"{sub} missing from USER_FRAME_SKIP"
        assert 'tests' not in tops
        assert 'examples' not in tops


class TestSmoothSurfaceWritesNodesSilently:
    """``_smooth_surface`` zeroes roughness on every node without the
    multi-node broadcast warning the ``Surface`` delegated write emits."""

    def _three_node_surface(self):
        return Surface(
            nodes=[
                BoundaryProperties(acoustic_type='vacuum', roughness=r)
                for r in (0.5, 1.0, 1.5)
            ],
            ranges=[0.0, 5000.0, 10000.0],
        )

    def test_every_node_is_zeroed_without_a_warning(self):
        surface = self._three_node_surface()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            smoothed = _smooth_surface(surface)
        assert [node.roughness for node in smoothed.nodes] == [0, 0, 0]

    def test_the_input_surface_keeps_its_roughness(self):
        surface = self._three_node_surface()
        _smooth_surface(surface)
        assert [node.roughness
                for node in surface.nodes] == [0.5, 1.0, 1.5]


class TestSpeedBoundsFindThePhysicalExtremes:
    """``_checks.speed_bounds`` spans the water column plus every
    geoacoustic seabed speed — the physical bracket the ``c_max`` stamp is
    taken from."""

    def test_the_halfspace_sets_the_maximum_when_fastest(self):
        env = Environment(name='hs', bathymetry=100.0, ssp=1500.0,
                          bottom=make_halfspace(3000.0))
        assert speed_bounds(env) == (1500.0, 3000.0)

    def test_a_sediment_layer_faster_than_the_halfspace_sets_the_maximum(self):
        bottom = Bottom([SeabedColumn(
            layers=[SedimentLayer(thickness=20.0, sound_speed=1700.0,
                                  density=1.6, attenuation=0.3)],
            halfspace=make_halfspace(1600.0))])
        env = Environment(name='layered', bathymetry=100.0, ssp=1500.0,
                          bottom=bottom)
        assert speed_bounds(env)[1] == 1700.0

    def test_a_rigid_halfspace_contributes_no_speed(self):
        env = Environment(
            name='rigid', bathymetry=100.0,
            ssp=[(0.0, 1500.0), (100.0, 1520.0)],
            bottom=BoundaryProperties(acoustic_type='rigid'))
        assert speed_bounds(env) == (1500.0, 1520.0)

    def test_it_always_returns_a_two_tuple_of_speeds(self):
        """The premise ``run_settings.waveguide`` is written against.

        It used to guard its result with ``if bounds else None``, an arm no
        environment can reach: there is one ``return`` here and it hands back
        a 2-tuple, which is always truthy. The rigid bottom above is the
        emptiest seabed on offer and the water column still fills both
        slots, because an Environment always carries an SSP
        (``ssp=None`` resolves to the isovelocity default).
        """
        for env in (
            Environment(name='bare', bathymetry=100.0),
            Environment(name='rigid', bathymetry=100.0, ssp=1500.0,
                        bottom=BoundaryProperties(acoustic_type='rigid')),
            Environment(name='vacuum', bathymetry=100.0, ssp=1500.0,
                        bottom=BoundaryProperties(acoustic_type='vacuum')),
        ):
            bounds = speed_bounds(env)
            assert isinstance(bounds, tuple) and len(bounds) == 2, (
                env.name, bounds)
            assert all(np.isfinite(b) and b > 0 for b in bounds), (
                env.name, bounds)
            assert bounds, env.name       # never the falsy arm

    def test_there_is_one_return_and_it_is_unconditional(self):
        """Read from the source, so a second ``return`` added later — one
        that could hand back ``None`` or a bare value — reopens an arm the
        waveguide record does not check for."""
        import inspect
        body = inspect.getsource(speed_bounds)
        assert body.count('return') == 1, body


@pytest.mark.requires_binary
class TestTheWaveguideCMaxIsThePhysicalMaximum:
    """``run_settings.waveguide.c_max`` is the fastest compressional speed
    anywhere in the environment — the anchor speed ``Field.to_time_trace``
    needs, never an algorithmic reference — and an engine's result carries
    it there, not as a second copy in its metadata."""

    def _waveguide(self, env):
        return Kraken(verbose=False).run_settings(
            env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0])).waveguide

    def test_the_seabed_speed_wins_over_the_water_column(self):
        env = Environment(name='cmax', bathymetry=100.0, ssp=1500.0,
                          bottom=make_halfspace(3000.0))
        assert self._waveguide(env).c_max == 3000.0

    def test_the_water_column_wins_under_a_rigid_bottom(self):
        env = Environment(
            name='cmax_rigid', bathymetry=100.0,
            ssp=[(0.0, 1500.0), (100.0, 1520.0)],
            bottom=BoundaryProperties(acoustic_type='rigid'))
        assert self._waveguide(env).c_max == 1520.0


class TestBroadbandBandExpansion:
    """``_band.broadband_band`` expands a one-frequency Source to the
    package's default band, 128 bins over ``fc·(1 ± 0.25)``, built as
    given; a multi-frequency Source is the band."""

    def test_a_centre_frequency_expands_to_the_default_band(self):
        got = broadband_band(Source(depths=50.0, frequencies=1000.0))
        assert got.frequencies.size == 128
        np.testing.assert_allclose(got.frequencies[[0, -1]], [750.0, 1250.0])
        assert got.notice is None

    def test_a_sub_1_hz_band_is_built_as_given(self):
        got = broadband_band(Source(depths=50.0, frequencies=0.5))
        np.testing.assert_allclose(got.frequencies[[0, -1]], [0.375, 0.625])

    def test_a_multi_frequency_source_is_the_band(self):
        got = broadband_band(Source(depths=50.0, frequencies=[90.0, 100.0]))
        np.testing.assert_allclose(got.frequencies, [90.0, 100.0])


class TestABandKnobBesideASourceBandIsRefused:
    """A Source listing several frequencies is the band of the run, so a
    knob that states the band too (an engine's ``_BAND_KNOBS``: the
    ``freq_min`` / ``freq_max`` of SPARC, OASP and OASSP) is refused in
    stage 2 by the one rule the run
    protocol applies, ``_band.refuse_band_knobs_beside_a_source_band``,
    whatever its value."""

    BAND = Source(depths=50.0, frequencies=np.arange(100.0, 501.0, 10.0))
    RECEIVER = Receiver(depths=[30.0], ranges=[1000.0])

    @pytest.mark.requires_binary
    def test_the_refusal_opens_with_the_call_and_names_the_knobs_set(self):
        with pytest.raises(ConfigurationError) as excinfo:
            SPARC(freq_max=300.0).validate_inputs(make_pekeris(), self.BAND,
                                                  self.RECEIVER)
        assert excinfo.value.code == 'band_knob.beside_source_band'
        assert str(excinfo.value).startswith(
            'SPARC.run(): SPARC(freq_max=300)')

    @pytest.mark.parametrize('entry', ['validate_inputs', 'run_settings'])
    @pytest.mark.parametrize('build, knob', [
        pytest.param(lambda: SPARC(freq_max=300.0), 'freq_max', id='SPARC',
                     marks=pytest.mark.requires_binary),
        pytest.param(lambda: SPARC(freq_min=100.0), 'freq_min',
                     id='SPARC-the-edge-of-the-band',
                     marks=pytest.mark.requires_binary),
        pytest.param(lambda: OASP(freq_max=300.0), 'freq_max', id='OASP',
                     marks=pytest.mark.requires_oases),
        pytest.param(lambda: OASP(freq_max=500.0), 'freq_max',
                     id='OASP-the-edge-of-the-band',
                     marks=pytest.mark.requires_oases),
        pytest.param(lambda: OASSP(correlation_length=5.0, freq_max=300.0),
                     'freq_max', id='OASSP',
                     marks=pytest.mark.requires_oases),
    ])
    def test_each_engine_with_a_band_knob_refuses_it(self, entry, build,
                                                     knob):
        with pytest.raises(ConfigurationError) as excinfo:
            getattr(build(), entry)(make_pekeris(), self.BAND, self.RECEIVER)
        assert excinfo.value.code == 'band_knob.beside_source_band'
        assert excinfo.value.parameter == knob


_BAND_UP = np.arange(100.0, 141.0, 10.0)
_BAND_PULSE = dict(
    source_waveform=(np.hanning(100)
                     * np.sin(2 * np.pi * 120.0 * np.arange(100) / 2000.0)),
    sample_rate=2000.0)


def _band_engine(cls, mode, *, time_series=False, oases=False, **knobs):
    """One engine and run mode of the band-order tests, named for both."""
    name = cls.__name__ + ('' if mode is None else f'-{mode.name}')
    return pytest.param(
        lambda: cls(verbose=False, **knobs), mode,
        _BAND_PULSE if time_series else {}, id=name,
        marks=(pytest.mark.requires_oases if oases
               else pytest.mark.requires_binary))


class TestABandIsMarchedAscendingWhateverItsOrder:
    """The run protocol sorts the band of a Source once, in its first stage
    (``_band.source_with_ascending_band``), so every engine marches it
    ascending and every result's frequency axis ascends, in whatever order
    the Source lists it. The Source keeps the order it was given."""

    ORDERS = [pytest.param(_BAND_UP[::-1].copy(), id='descending'),
              pytest.param(_BAND_UP[[2, 0, 4, 1, 3]], id='shuffled')]
    RECEIVER = Receiver(depths=[30.0, 60.0], ranges=[1000.0, 2000.0])

    @pytest.mark.requires_binary
    def test_only_the_order_of_the_frequencies_changes(self):
        """The depths, weights and level the run records are the Source's,
        and the Source keeps the order it was given."""
        band = _BAND_UP[[2, 0, 4, 1, 3]]
        given = Source(depths=[20.0, 50.0], frequencies=band,
                       weights=[1.0, -1.0], source_level_dB=170.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings = Kraken(verbose=False).run_settings(
                make_pekeris(), given, self.RECEIVER)
        np.testing.assert_array_equal(settings.frequencies, _BAND_UP)
        np.testing.assert_array_equal(settings.source_depths, [20.0, 50.0])
        np.testing.assert_array_equal(settings.source_weights, [1.0, -1.0])
        assert settings.source_level_dB == 170.0
        np.testing.assert_array_equal(given.frequencies, band)

    @pytest.mark.parametrize('band', ORDERS)
    @pytest.mark.parametrize('build, mode, call', [
        _band_engine(Bellhop, RunMode.BROADBAND),
        _band_engine(Kraken, RunMode.BROADBAND),
        _band_engine(Scooter, RunMode.BROADBAND),
        _band_engine(RAM, RunMode.BROADBAND),
        _band_engine(OASP, RunMode.BROADBAND, oases=True),
        _band_engine(OASR, None, oases=True),
        _band_engine(OASN, RunMode.COVARIANCE, oases=True),
        _band_engine(Bellhop, RunMode.TIME_SERIES, time_series=True),
        _band_engine(Kraken, RunMode.TIME_SERIES, time_series=True),
        _band_engine(Scooter, RunMode.TIME_SERIES, time_series=True),
        _band_engine(RAM, RunMode.TIME_SERIES, time_series=True),
        _band_engine(OASP, RunMode.TIME_SERIES, time_series=True,
                     oases=True),
    ])
    def test_the_settings_are_those_of_the_ascending_band(
            self, build, mode, call, band):
        given = Source(depths=50.0, frequencies=band)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings, ascending = (
                build().run_settings(make_pekeris(), source, self.RECEIVER,
                                     run_mode=mode, **call)
                for source in (given,
                               Source(depths=50.0, frequencies=_BAND_UP)))
        assert np.all(np.diff(settings.frequencies) > 0)
        assert settings == ascending
        np.testing.assert_array_equal(given.frequencies, band)

    @pytest.mark.parametrize('build, mode, call', [
        _band_engine(Kraken, RunMode.TIME_SERIES, time_series=True),
        _band_engine(Scooter, RunMode.TIME_SERIES, time_series=True),
        _band_engine(RAM, RunMode.TIME_SERIES, time_series=True),
        _band_engine(OASP, RunMode.BROADBAND, oases=True),
    ])
    def test_an_uneven_band_is_refused_in_any_order(self, build, mode,
                                                    call):
        uneven = Source(depths=50.0, frequencies=[140.0, 100.0, 110.0, 130.0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ConfigurationError) as excinfo:
                build().validate_inputs(make_pekeris(), uneven,
                                        self.RECEIVER, run_mode=mode, **call)
        assert excinfo.value.code == 'frequencies.not_equispaced'

    @pytest.mark.parametrize('band', ORDERS)
    @pytest.mark.parametrize('build, mode, call', [
        _band_engine(Bellhop, RunMode.BROADBAND),
        _band_engine(Kraken, RunMode.BROADBAND),
        _band_engine(Scooter, RunMode.BROADBAND),
    ])
    def test_the_result_is_the_ascending_bands(self, build, mode, call,
                                               band):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            given, ascending = (
                build().run(make_pekeris(),
                            Source(depths=50.0, frequencies=frequencies),
                            self.RECEIVER, run_mode=mode)
                for frequencies in (band, _BAND_UP))
        np.testing.assert_array_equal(given.frequencies, _BAND_UP)
        np.testing.assert_array_equal(given.coords['frequency'], _BAND_UP)
        np.testing.assert_array_equal(np.asarray(given.data),
                                      np.asarray(ascending.data))


@pytest.mark.requires_binary
class TestSelectBackendIsPureIntrospection:
    """``Kraken.select_backend`` decides the backend name from the
    environment alone; the ``.irc`` header read is a refusal of the
    validation stage, and the executable lookup happens at launch."""

    @staticmethod
    def _env(bottom):
        return Environment(name='sb', bathymetry=200.0,
                           ssp=[(0.0, 1500.0), (200.0, 1500.0)],
                           bottom=bottom)

    @staticmethod
    def _no_disk(*args, **kwargs):
        raise AssertionError('select_backend touched the executable lookup')

    def test_the_name_decision_reads_no_disk(self, monkeypatch):
        model = Kraken(verbose=False)
        monkeypatch.setattr(launch_module, 'find_executable_in_paths',
                            self._no_disk)
        elastic = self._env(make_halfspace(1800.0, shear_speed=400.0,
                                       shear_attenuation=0.5))
        fluid = self._env(make_halfspace(1800.0))
        assert model.select_backend(elastic) == 'krakenc'
        assert model.select_backend(fluid) == 'kraken'

    def test_forcing_kraken_on_elastic_media_names_kraken_without_disk(
            self, monkeypatch):
        """kraken.exe runs elastic media when forced (kraken.f90:177-195):
        the name decision reads no disk and says nothing, and the run's
        settings carry the one ValidityWarning stating what it computes."""
        model = Kraken(verbose=False, backend='kraken')
        monkeypatch.setattr(launch_module, 'find_executable_in_paths',
                            self._no_disk)
        elastic = self._env(make_halfspace(1800.0, shear_speed=400.0,
                                       shear_attenuation=0.5))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert model.select_backend(elastic) == 'kraken'
        with pytest.warns(ValidityWarning, match='over elastic media'):
            settings = model.run_settings(
                elastic, Source(depths=50.0, frequencies=100.0),
                Receiver(depths=[50.0], ranges=[1000.0]))
        said = [n for n in settings.engine.notices
                if n.category is ValidityWarning]
        assert len(said) == 1 and 'over elastic media' in said[0].message

    def test_a_malformed_irc_bottom_is_refused_by_validation_not_by_select_backend(
            self, tmp_path):
        table = tmp_path / 'bot.irc'
        table.write_text('3\n0.0 1.0 180.0\n45.0 1.0 180.0\n')
        env = self._env(BoundaryProperties(acoustic_type='precalc',
                                           reflection_file=str(table)))
        model = Kraken(verbose=False)
        assert model.select_backend(env) == 'krakenc'
        with pytest.raises(ConfigurationError, match=r'\.irc'):
            model.validate_inputs(env, Source(depths=50.0, frequencies=100.0),
                                  Receiver(depths=[50.0], ranges=[1000.0]))


@pytest.mark.requires_binary
class TestFieldPrtAttach:
    """``kraken._launch.attach_field_prt_path`` records field.exe's
    hard-coded ``field.prt`` under its own metadata key, existence-checked,
    iff the scratch survives — ``attach_output_paths`` only ever sees the
    modes binary's ``kfield.prt``."""

    def test_field_prt_is_attached_when_the_scratch_survives(self, tmp_path):
        (tmp_path / 'field.prt').write_text('Field completed successfully\n')
        result = types.SimpleNamespace(metadata={})
        model = Kraken(verbose=False, cleanup=False)
        _launch.attach_field_prt_path(
            result, tmp_path, cleanup=model.cleanup)
        assert result.metadata['field_prt_file'] == str(tmp_path / 'field.prt')

    def test_a_missing_field_prt_leaves_no_key(self, tmp_path):
        result = types.SimpleNamespace(metadata={})
        model = Kraken(verbose=False, cleanup=False)
        _launch.attach_field_prt_path(
            result, tmp_path, cleanup=model.cleanup)
        assert 'field_prt_file' not in result.metadata

    def test_cleanup_true_leaves_no_key(self, tmp_path):
        (tmp_path / 'field.prt').write_text('Field completed successfully\n')
        result = types.SimpleNamespace(metadata={})
        model = Kraken(verbose=False, cleanup=True)
        _launch.attach_field_prt_path(
            result, tmp_path, cleanup=model.cleanup)
        assert 'field_prt_file' not in result.metadata


def _env():
    return Environment(name='triple', bathymetry=100.0, ssp=1500.0)


def _source():
    return Source(depths=25.0, frequencies=200.0)


def _receiver():
    return Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))


def _model(cls):
    # OASSP/OASS refuse construction without the roughness spectrum's
    # correlation length; every other wrapper constructs bare.
    extra = ({'correlation_length': 5.0} if cls in (OASSP, OASS) else {})
    return cls(verbose=False, **extra)


@pytest.mark.requires_binary
class TestRunRejectsSwappedCarriers:
    """Every wrapper's ``run()`` opens with
    ``_checks.check_carrier_types``: the (env, source, receiver)
    argument order is checked before run-mode resolution or deck assembly,
    so a swapped pair raises one typed error instead of a raw
    ``AttributeError`` from deep inside the writer."""

    @pytest.mark.parametrize('cls', _wrapper_params(ALL_WRAPPERS))
    def test_source_passed_in_the_env_slot_is_refused(self, cls):
        with pytest.raises(ConfigurationError) as excinfo:
            _model(cls).run(_source(), _env(), _receiver())
        assert excinfo.value.code == 'carriers.wrong_type'
        assert excinfo.value.parameter == 'env'

    @pytest.mark.parametrize('cls', _wrapper_params(ALL_WRAPPERS))
    def test_receiver_and_source_swapped_is_refused(self, cls):
        with pytest.raises(ConfigurationError) as excinfo:
            _model(cls).run(_env(), _receiver(), _source())
        assert excinfo.value.code == 'carriers.wrong_type'
        assert excinfo.value.parameter == 'source'

    def test_the_error_names_the_order_and_each_wrong_slot_with_its_type(
            self):
        with pytest.raises(ConfigurationError,
                           match='in that order; got env=Source, '
                                 'source=Environment'):
            _model(Bellhop).run(_source(), _env(), _receiver())

    def test_a_correct_triple_passes_the_validator(self):
        check_carrier_types('Bellhop', _env(), _source(), _receiver())

    def test_carrier_subclasses_pass_the_validator(self):
        class _TaggedSource(Source):
            pass

        tagged = _TaggedSource(depths=25.0, frequencies=200.0)
        check_carrier_types('Bellhop', _env(), tagged, _receiver())


def _waveform(n=256, rate=1000.0, freq=100.0):
    return np.sin(2.0 * np.pi * freq * np.arange(n) / rate)


@pytest.mark.requires_binary
class TestTimeSeriesRequiresAPositiveFiniteSampleRate:
    """``_checks.require_timeseries_signal``, reached in stage 2 of a run
    (through ``validate_inputs`` here), is the one gate every IFFT-based
    TIME_SERIES wrapper passes its ``sample_rate`` through, so the check
    belongs there rather than in six wrappers.

    The test is NaN-closed on purpose: written as ``sample_rate <= 0`` the
    guard admits nan, which compares False against both bounds. Measured
    before the fix on Bellhop, an accepted rate produced a ZeroDivisionError
    at 0 Hz, a raw ValueError at -10 kHz with long delays, and — with short
    delays — a 419-sample trace on a descending time axis, i.e. a
    silently wrong answer at exit 0.
    """

    @staticmethod
    def _check(model, waveform, rate):
        """A TIME_SERIES call of ``model`` on the pulse pair, checked as
        ``run`` checks it: stage 2 reads the pair before the carriers."""
        return model.validate_inputs(
            Environment(name='flat', bathymetry=100.0, ssp=1500.0),
            Source(depths=25.0, frequencies=200.0),
            Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])),
            run_mode=RunMode.TIME_SERIES,
            source_waveform=waveform, sample_rate=rate)

    @pytest.mark.parametrize('cls', _wrapper_params(TIMESERIES_WRAPPERS))
    @pytest.mark.parametrize('rate', BAD_SAMPLE_RATES)
    def test_every_timeseries_wrapper_names_the_bad_rate(self, cls, rate):
        with pytest.raises(ConfigurationError) as excinfo:
            self._check(_model(cls), _waveform(), rate)
        assert excinfo.value.code in ('value.not_positive',
                                      'value.not_finite')
        assert excinfo.value.parameter == 'sample_rate'

    def test_a_positive_finite_rate_is_accepted(self):
        self._check(_model(Bellhop), _waveform(), 1000.0)

    def test_a_non_numeric_rate_raises_the_typed_error(self):
        with pytest.raises(ConfigurationError,
                           match=r"sample_rate must be a number, not text "
                                 r"\(got 'fast'\)") as excinfo:
            self._check(_model(Bellhop), _waveform(), 'fast')
        assert excinfo.value.code == 'value.not_a_number'

    @pytest.mark.parametrize('rate', [True, '8000'])
    def test_a_bool_or_numeric_text_is_not_read_as_a_rate(self, rate):
        """``float()`` reads ``True`` as 1.0 and ``'8000'`` as 8000.0; the
        package's one rule for a scalar reads neither as a number."""
        with pytest.raises(ConfigurationError) as excinfo:
            self._check(_model(Bellhop), _waveform(), rate)
        assert excinfo.value.code == 'value.not_a_number'
        assert excinfo.value.parameter == 'sample_rate'

    @pytest.mark.parametrize('rate', BAD_SAMPLE_RATES)
    def test_bellhop_run_refuses_the_rate_before_it_traces_rays(self, rate):
        # ``run()`` reaches the guard in stage 2, so no deck is
        # written and no binary is spawned.
        with pytest.raises(ConfigurationError) as excinfo:
            _model(Bellhop).run(
                Environment(name='flat', bathymetry=100.0, ssp=1500.0),
                Source(depths=25.0, frequencies=200.0),
                Receiver(depths=np.array([50.0]), ranges=np.array([1000.0])),
                run_mode=RunMode.TIME_SERIES,
                source_waveform=_waveform(), sample_rate=rate)
        assert excinfo.value.code in ('value.not_positive',
                                      'value.not_finite')
        assert excinfo.value.parameter == 'sample_rate'


class TestSynthesizeTimeSeriesRequiresAPositiveFiniteSampleRate:
    """The deep guard in ``acoustic_signal/_synthesis.py`` backs the wrapper-level one
    for callers that reach ``Field.synthesize_time_series`` directly. It was
    NaN-open: nan slipped past ``sample_rate <= 0`` into the ``int(nfft)``
    sizing and surfaced as ``ValueError: cannot convert float NaN to
    integer``, and inf as an OverflowError.
    """

    @staticmethod
    def _broadband_field():
        freqs = np.linspace(80.0, 120.0, 21)
        return Field(
            data=np.ones((2, 3, freqs.size), dtype=complex),
            coords={'depth': np.array([10.0, 20.0]),
                    'range': np.array([100.0, 200.0, 300.0]),
                    'frequency': freqs},
            kind='pressure', unit='Pa')

    @pytest.mark.parametrize('rate', BAD_SAMPLE_RATES)
    def test_the_typed_error_names_the_rate(self, rate):
        with pytest.raises(ConfigurationError, match='sample_rate'):
            self._broadband_field().synthesize_time_series(source_waveform=_waveform(),
                                                           sample_rate=rate)

    def test_a_positive_finite_rate_yields_an_ascending_time_axis(self):
        out = self._broadband_field().synthesize_time_series(source_waveform=_waveform(),
                                                             sample_rate=1000.0)
        t = np.asarray(out.coords['time'])
        assert t.size > 1
        assert np.all(np.diff(t) > 0)


@pytest.mark.requires_binary
class TestTheModeCapIsAWholeCountOnTheModel:
    """The mode cap is ``Kraken(n_modes=)``, the one home of the setting
    (``compute_modes`` takes none). A fractional cap would run a different
    cap than the caller asked for, and ``True`` is refused for the same
    reason ``Bellhop(n_beams=True)`` is: bool is an int subclass and would
    silently mean 1."""

    @pytest.mark.parametrize('n_modes', [50.5, -0.5, float('nan'),
                                         float('inf'), np.float64(3.25),
                                         True])
    def test_a_fractional_non_finite_or_bool_cap_is_refused(self, n_modes):
        with pytest.raises(ConfigurationError,
                           match='must be (an integer|a number, not a bool)'):
            Kraken(verbose=False, n_modes=n_modes)

    @pytest.mark.parametrize('n_modes', [1, np.int64(4)])
    def test_a_whole_cap_is_kept(self, n_modes):
        assert Kraken(verbose=False, n_modes=n_modes).n_modes == n_modes


@pytest.mark.requires_binary
class TestIrregularReceiverGridIsCheckedPairwise:
    """``grid_type='I'`` writes RunType(5:5)='I', where BELLHOP walks the
    depth and range arrays together — receiver *i* is (depths[i], ranges[i]).
    Scoring the below-seafloor check on the Cartesian product therefore
    reports pairs the deck never evaluates: on the 50 m → 200 m slope below,
    both real receivers clear their local seafloor while the cross term
    (100 m at r = 1000 m, floor 50 m) does not.
    """

    @staticmethod
    def _env():
        return Environment(
            name='slope', ssp=1500.0,
            bathymetry=[(0.0, 50.0), (1000.0, 50.0), (5000.0, 200.0)])

    @staticmethod
    def _receiver():
        return Receiver(depths=np.array([20.0, 100.0]),
                        ranges=np.array([1000.0, 5000.0]))

    @staticmethod
    def _check(model, env, receiver):
        """The per-range seafloor check on the (depth, range) pairs
        ``model``'s deck carries."""
        check_per_range_receiver_depth(
            model.model_name, env, receiver,
            paired=model._receiver_grid_is_paired(receiver),
            verbose=model.verbose)

    def test_a_paired_grid_clear_of_its_own_seafloor_is_silent(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._check(Bellhop(grid_type='I', verbose=False), self._env(),
                        self._receiver())

    def test_a_rectilinear_grid_logs_the_cross_term(self, capsys):
        # 100 m at 1 km is under the 50 m seafloor, but 20 m keeps that range
        # in the water: a rectangular grid's buried cells are an info line.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._check(Bellhop(grid_type='R', verbose='info'), self._env(),
                        self._receiver())
        assert 'below the local seafloor' in capsys.readouterr().out

    def test_a_paired_grid_reports_a_receiver_below_its_own_seafloor(self):
        deep = Receiver(depths=np.array([80.0, 100.0]),
                        ranges=np.array([1000.0, 5000.0]))
        with pytest.warns(UserWarning, match=r'range=1000\.0 m, depth=80\.0 m'):
            self._check(Bellhop(grid_type='I', verbose=False), self._env(),
                        deep)

    def test_a_non_bellhop_wrapper_spans_the_product(self):
        # Both depths under the 50 m seafloor at 1 km: a buried range.
        deep = Receiver(depths=np.array([80.0, 100.0]),
                        ranges=np.array([1000.0, 5000.0]))
        with pytest.warns(UserWarning, match='lie entirely below the local '
                                             'seafloor'):
            self._check(Kraken(verbose=False), self._env(), deep)


# The six wrappers that synthesise p(t) from a broadband transfer function and
# so route their TIME_SERIES arguments through
# ``_checks.require_timeseries_signal`` (the base's stage-2 hook
# ``_check_time_series_request``). SPARC also declares
# TIME_SERIES but computes p(t) from its own ``pulse_type`` and never calls
# the helper.


# Rates that are not a positive finite number of Hz. 0 divided by zero in the
# delay-and-sum, -10000 produced a descending time axis, and nan/inf reached
# ``int()`` as a raw ValueError/OverflowError.


# ── what run() can hand back, and what it says it hands back ────────────────

def _builds_a_result_stack(func):
    """Whether a call to ``func`` builds a ``ResultStack``: the constructor,
    or ``ResultStack.from_slabs``, which stacks two or more results."""
    import ast

    if isinstance(func, ast.Name):
        return func.id == 'ResultStack'
    return (isinstance(func, ast.Attribute) and func.attr == 'from_slabs'
            and getattr(func.value, 'id', '') == 'ResultStack')


def _joins_fields_over_source_depth(func):
    """Whether a call to ``func`` joins per-depth Fields into one Field over
    a ``source_depth`` axis: ``stack_fields``, its labelled form
    ``_stack_fields`` or ``restack_source_depths``."""
    import ast

    return isinstance(func, ast.Name) and func.id in (
        'stack_fields', '_stack_fields', 'restack_source_depths')


def _functions_calling(builds):
    """``{module path: sorted function names}``: every function in shipped
    code holding a call whose callee ``builds`` accepts, credited to the
    innermost function around the call (``'<module>'`` at module level).
    Read by AST, so the gates below cannot drift away from the code that
    builds the results."""
    import ast
    import pathlib

    import uacpy

    package = pathlib.Path(uacpy.__file__).resolve().parent
    found = {}
    for path in sorted(package.rglob('*.py')):
        if set(path.relative_to(package).parts) & {'tests', 'examples',
                                                   'third_party', 'bin',
                                                   '__pycache__'}:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        owners = set()

        def visit(node, owner):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = node.name
            if isinstance(node, ast.Call) and builds(node.func):
                owners.add(owner)
            for child in ast.iter_child_nodes(node):
                visit(child, owner)

        visit(tree, '<module>')
        if owners:
            found[str(path.relative_to(package.parent))] = sorted(owners)
    return found


#: Every function in shipped code that builds a ``ResultStack``, which holds
#: results that are not Fields: the ``.arr`` and ``.ray`` readers on a file
#: with several source depths (Bellhop's ARRIVALS and RAYS), the depth loop
#: joining sparse per-depth results (Bellhop's EIGENRAYS, one of its
#: ``spec.traits.python_stacked_modes``), ``ParallelResult.stack`` over
#: results that are not all Fields, and the join of the components the
#: source depths of one Field hold differently (the per-depth arrivals
#: behind a Bellhop BROADBAND field).
_RESULT_STACK_BUILDERS = {
    'uacpy/core/results/_superposition.py': [
        '_merged_components', 'components_at_source_depths'],
    'uacpy/io/oalib_reader.py': ['_ray_file_result', '_read_arrivals_body'],
    'uacpy/models/_stacking.py': ['run_per_source_depth'],
    'uacpy/parallel.py': ['stack'],
}


#: Entry points that return a Field in every case: over a ``Source`` with
#: several depths, one Field whose leading ``source_depth`` axis holds the
#: field of each depth (test_engine_conformance.py drives every engine's
#: default field mode over a two-depth Source).
_SOURCE_AXIS_ENTRY_POINTS = [
    ('PropagationModel', 'compute_field'),
    ('PropagationModel', 'compute_time_series'),
    ('PropagationModel', 'compute_transfer_function'),
]


#: Entry points that can hand back a ``ResultStack``: Bellhop's RAYS,
#: ARRIVALS and EIGENRAYS over a Source with several depths (test_bellhop.py
#: drives each), and every route that reaches those modes. The third item is
#: the one-result class a mode's ``compute_*`` declares beside ``ResultStack``
#: (``None``: a route reaching several modes, declared ``Result``).
_RESULT_STACK_ENTRY_POINTS = [
    ('PropagationModel', 'run', None), ('Bellhop', 'run', None),
    ('Bellhop', 'run_with_bounce', None),
    ('PropagationModel', 'compute_rays', 'Rays'),
    ('PropagationModel', 'compute_arrivals', 'Arrivals'),
    ('PropagationModel', 'compute_eigenrays', 'Rays'),
]


#: The rest of ``compute_*``: the non-field modes, with the class each
#: declares. Every model that declares these **refuses** a multi-depth
#: ``Source`` with a ``ConfigurationError`` ("<model> takes a single source
#: depth per <MODE> run"), or, for REFLECTION, reads no source depth and
#: returns one table, so one class is total. Pinned so widening one needs the
#: measurement repeated rather than assumed.
_SINGLE_RESULT_ENTRY_POINTS = [
    ('PropagationModel', 'compute_modes', 'Modes'),
    ('PropagationModel', 'compute_reflection', 'ReflectionCoefficient'),
    ('PropagationModel', 'compute_covariance', 'Covariance'),
    ('PropagationModel', 'compute_replicas', 'Replicas'),
]


def _result_class(name):
    """The result class ``name`` from ``uacpy.core.results``."""
    import uacpy.core.results as results
    return getattr(results, name)


_OWNERS = {'PropagationModel': PropagationModel, 'Bellhop': Bellhop}


def test_only_results_that_are_not_fields_are_built_into_a_result_stack():
    """A ``ResultStack`` holds rays, arrivals, eigenrays and other results
    that are not Fields, so it is built only where those are joined; the
    ``.shd`` reader and the field modes build one Field over
    ``source_depth`` instead and are not among the builders. Pinned as the
    whole set, so a new builder needs the shape it returns checked rather
    than assumed."""
    builders = _functions_calling(_builds_a_result_stack)
    assert builders == _RESULT_STACK_BUILDERS, builders


def test_the_field_modes_join_their_source_depths_into_one_field():
    """The other half of the sweep: the depth loop every engine's field
    modes run through joins its per-depth Fields with ``stack_fields``, and
    every return of the ``.shd`` reader builds one ``Field`` — with a
    leading ``source_depth`` axis when the file carries several source
    depths — so a multi-depth TL read from a ``.shd`` is one Field."""
    import ast
    import pathlib

    import uacpy

    joiners = _functions_calling(_joins_fields_over_source_depth)
    assert 'run_per_source_depth' in joiners.get(
        'uacpy/models/_stacking.py', []), joiners
    reader = pathlib.Path(uacpy.__file__).resolve().parent / 'io' / \
        'oalib_reader.py'
    (shd,) = [node for node in ast.parse(reader.read_text(encoding='utf-8'))
              .body if isinstance(node, ast.FunctionDef)
              and node.name == 'read_shd_file']
    returns = [node.value for node in ast.walk(shd)
               if isinstance(node, ast.Return)]
    assert returns, "read_shd_file returns nothing"
    assert all(isinstance(value, ast.Call)
               and getattr(value.func, 'id', '') == 'Field'
               for value in returns), [ast.unparse(v)[:60] for v in returns]
    assert "'source_depth'" in ast.unparse(shd), (
        "read_shd_file no longer names a 'source_depth' axis")


@pytest.mark.parametrize('owner_name,method_name', _SOURCE_AXIS_ENTRY_POINTS,
                         ids=[f'{o}.{m}' for o, m in _SOURCE_AXIS_ENTRY_POINTS])
def test_a_field_entry_point_declares_a_field_and_names_the_source_axis(
        owner_name, method_name):
    """A Field over ``source_depth`` is a Field, so the annotation covers
    every return when it is ``Field`` or a base of it. Nothing in the type
    says a multi-depth Source adds a leading axis, so the docstring's
    Returns section names ``source_depth``."""
    import typing

    method = getattr(_OWNERS[owner_name], method_name)
    annotation = typing.get_type_hints(method)['return']
    assert isinstance(annotation, type) and issubclass(Field, annotation), (
        f"{owner_name}.{method_name} declares {annotation!r}, which does not "
        f"cover the Field it returns")
    assert 'source_depth' in (method.__doc__ or ''), (
        f"{owner_name}.{method_name}'s docstring does not name the "
        f"source_depth axis a multi-depth Source adds to its Field")


@pytest.mark.parametrize('owner_name,method_name,one_result',
                         _RESULT_STACK_ENTRY_POINTS,
                         ids=[f'{o}.{m}' for o, m, _ in
                              _RESULT_STACK_ENTRY_POINTS])
def test_an_entry_point_that_can_return_a_result_stack_declares_both_shapes(
        owner_name, method_name, one_result):
    """These return one result, or a ResultStack of rays, arrivals or
    eigenrays over a Source with several depths. A mode's ``compute_*``
    declares both, ``Union[<its result>, ResultStack]``; a route reaching
    several modes declares ``Result``, which covers ``ResultStack`` as a
    subclass. The stacking is not visible at the call site — for RAYS and
    ARRIVALS it happens inside the ``.ray`` / ``.arr`` readers — so the
    docstring names ResultStack."""
    import typing

    from uacpy.core.results import Result
    from uacpy.core.results.stack import ResultStack

    assert issubclass(ResultStack, Result), ResultStack.__mro__
    method = getattr(_OWNERS[owner_name], method_name)
    annotation = typing.get_type_hints(method)['return']
    expected = (Result if one_result is None
                else Union[_result_class(one_result), ResultStack])
    assert annotation == expected, (
        f"{owner_name}.{method_name} declares {annotation!r}; over a "
        f"multi-depth Source it can hand back a ResultStack, so it declares "
        f"{expected!r}")
    assert 'ResultStack' in (method.__doc__ or ''), (
        f"{owner_name}.{method_name}'s docstring Returns section does not "
        f"name ResultStack, so a reader who trusts the prose over the "
        f"annotation is told the wrong type")


@pytest.mark.parametrize('owner_name,method_name,one_result',
                         _SINGLE_RESULT_ENTRY_POINTS,
                         ids=[f'{o}.{m}' for o, m, _ in
                              _SINGLE_RESULT_ENTRY_POINTS])
def test_an_entry_point_that_refuses_multiple_depths_declares_one_shape(
        owner_name, method_name, one_result):
    """The other side, pinned so it cannot be widened on a hunch either.

    Every model declaring these modes raises ``ConfigurationError`` on a
    ``Source`` with more than one depth, so neither multi-depth shape (a
    Field over ``source_depth``, a ResultStack) is reachable through them
    and the one result class is total. Widening one of these means the
    sweep has to be re-run, not re-argued."""
    import typing

    method = getattr(_OWNERS[owner_name], method_name)
    annotation = typing.get_type_hints(method)['return']
    assert annotation is _result_class(one_result), (
        f"{owner_name}.{method_name} declares {annotation!r}; every model "
        f"that supports this mode refuses a multi-depth Source, so it "
        f"declares its one result class, {one_result}")


class TestMissingVolumeAbsorptionIsAnnounced:
    """The Acoustics Toolbox adds volume attenuation only when the option
    string asks for it — ``misc/AttenMod.f90:35-38`` makes ``T``/``F``/``B``
    the letters that add Thorp, Francois-Garrison or biological loss, and the
    SELECT CASE at ``:84`` has no default branch. So an environment with no
    absorption model runs through lossless water, in every model. That is a
    legitimate choice (the analytic benchmarks depend on it), but at high
    frequency it silently discards most of the loss, so it is said out loud
    whenever the omission is worth more than a decibel over the track."""

    @staticmethod
    def _triple(frequency, range_m):
        from uacpy.core.boundary import BoundaryProperties
        env = Environment(
            bathymetry=1000.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1650.0, density=1.9,
                                      attenuation=0.8))
        return (env, Source(depths=100.0, frequencies=frequency),
                Receiver(depths=[200.0], ranges=[range_m]))

    def _warnings_for(self, env, source, receiver):
        from uacpy.models._notices import _warn_if_volume_absorption_is_missing
        with recorded_warnings() as caught:
            _warn_if_volume_absorption_is_missing(env, source, receiver)
        return [str(w.message) for w in caught if 'absorption' in
                str(w.message)]

    def test_a_high_frequency_link_says_what_it_is_leaving_out(self):
        env, src, rcv = self._triple(40e3, 1000.0)
        msgs = self._warnings_for(env, src, rcv)
        assert msgs, "lossless water at 40 kHz was not announced"
        assert 'Thorp' in msgs[0] and 'FrancoisGarrison' in msgs[0]

    def test_a_low_frequency_run_stays_quiet(self):
        # 100 Hz over 1 km omits 4.5e-3 dB: below anything that could change
        # a decision, so warning about it would only train users to ignore it.
        env, src, rcv = self._triple(100.0, 1000.0)
        assert not self._warnings_for(env, src, rcv)

    def test_an_environment_that_names_a_model_stays_quiet(self):
        from uacpy.core.absorption import Thorp
        env, src, rcv = self._triple(40e3, 1000.0)
        env.absorption = Thorp()
        assert not self._warnings_for(env, src, rcv)

    def test_the_notice_quantifies_the_loss_it_is_dropping(self):
        from uacpy.core.absorption import Thorp
        env, src, rcv = self._triple(40e3, 1000.0)
        alpha = float(np.atleast_1d(
            Thorp()._alpha_dB_per_m_at_frequency(40e3, 0.0))[0])
        expected = alpha * 1000.0
        msg = self._warnings_for(env, src, rcv)[0]
        assert f"{expected:.1f}" in msg, msg

    def test_every_model_reaches_the_check(self):
        """It hangs off the argument-check stage every entry point runs
        (``run``, ``run_settings``, ``validate_inputs``), so no model can
        omit absorption quietly. Asserted by CALLING that stage on a
        stand-in model rather than by reading the source, which would stay
        green if the call were disabled."""
        env, src, rcv = self._triple(40e3, 1000.0)
        with recorded_warnings() as caught:
            _AbsorbingStub().run_settings(env, src, rcv)
        assert [w for w in caught if 'absorption' in str(w.message)]

    def test_only_models_that_carry_absorption_advise_setting_it(self):
        """A wrapper that ignores ``env.absorption`` must not tell anyone to
        set it. RAM carries the model as a dB/wavelength profile on every
        backend and the OASES propagators as each water layer's AC in
        dB/wavelength, so they advise like the Acoustics Toolbox wrappers.
        OASR's water is a lossless half-space with no path to act on."""
        from uacpy.models import Bellhop, Kraken, Scooter, SPARC, Bounce, RAM
        from uacpy.models.oases import OAST, OASN, OASP, OASR, OASS, OASSP
        for model in (Bellhop, Kraken, Scooter, RAM,
                      OAST, OASN, OASP, OASS, OASSP):
            assert model.spec.traits.consumes_volume_absorption, model.__name__
        # Bounce reaches the engine's TopOpt(4) too, but it tabulates R(theta)
        # at an interface: its `receiver` sizes the table's resolution rather
        # than describing a path, so the notice would quote that knob as a
        # propagation distance. SPARC writes it into the deck, but its march
        # keeps the real part of the sound speed only (sparc.f90:221).
        for model in (Bounce, OASR, SPARC):
            assert not model.spec.traits.consumes_volume_absorption, (
                model.__name__)

    def test_one_user_run_gives_one_notice(self):
        """A run or run_settings started inside a run (a model one of its
        hooks runs) reaches the check too. Left alone that hands a user two
        notices quoting two different amounts of dropped loss at two
        different frequencies, one of which they never asked for. The
        stand-in asks for a 20 kHz run's settings inside a 40 kHz run: one
        notice, the outer one."""
        env, src, rcv = self._triple(40e3, 1000.0)
        with recorded_warnings() as caught:
            _AbsorbingStub().run(env, src, rcv)
        said = [str(w.message) for w in caught if 'absorption' in
                str(w.message)]
        assert len(said) == 1, said
        assert '40000 Hz' in said[0], said

    def test_every_user_run_is_told_even_on_the_same_environment(self):
        """Once per RUN, not once per Environment: a second
        run on the same object, or on a copy of it, is a new run the user
        asked for and is told again; nothing is written on the carrier."""
        env, src, rcv = self._triple(40e3, 1000.0)
        counts = []
        for target in (env, env, env.copy()):
            with recorded_warnings() as caught:
                _AbsorbingStub().run(target, src, rcv)
            counts.append(sum('absorption' in str(w.message)
                              for w in caught))
        assert counts == [1, 1, 1]
        assert not hasattr(env, '_absorption_notice_given')

    def test_the_default_is_not_to_advise(self):
        """Off by default, so a wrapper added later cannot inherit advice it
        does not honour — it has to say that it carries the model."""
        assert EngineTraits().consumes_volume_absorption is False


class TestASinkCollectsTheNotices:
    """A sink collects the notices a resolver gives, as
    :class:`~uacpy.core.run_settings.Notice` records, and nothing is said
    until the run announces them."""

    def test_a_sink_collects_and_no_sink_warns(self):
        from uacpy.models._notices import give_notice
        sink = []
        with recorded_warnings() as caught:
            give_notice(sink, 'collected', FallbackWarning)
        assert [n.message for n in sink] == ['collected'] and caught == []
        assert sink[0].category is FallbackWarning
        with recorded_warnings() as caught:
            give_notice(None, 'said', FallbackWarning)
        assert [(str(w.message), w.category) for w in caught] == [
            ('said', FallbackWarning)]


class TestOneRunnerLaunchesEveryBinary:
    """``_launch.run_launch``: the stale outputs and the ``.prt`` go before
    the binary runs; a failure is raised with the ``.prt`` tail attached and
    no check run, unless ``tolerate_exit`` accepts it, when the checks run
    on ``None``; otherwise the checks run in order on the completed
    process."""

    @staticmethod
    def _launch(tmp_path, **kw):
        from uacpy.models._launch import Launch
        return Launch(argv=('engine', 'deck'), cwd=tmp_path,
                      stale_outputs=('deck.out',), prt_root='deck', **kw)

    @staticmethod
    def _failure():
        from uacpy.core.exceptions import ModelExecutionError
        return ModelExecutionError('Engine', return_code=3, stdout=None,
                                   stderr='boom')

    def test_the_stale_files_go_and_the_checks_run_in_order(self, tmp_path):
        import subprocess
        from uacpy.models._launch import LaunchContext, run_launch
        (tmp_path / 'deck.out').write_text('old')
        (tmp_path / 'deck.prt').write_text('old')
        seen = []

        def run(argv, *, cwd, timeout, env):
            seen.append(sorted(p.name for p in tmp_path.iterdir()))
            return subprocess.CompletedProcess(argv, 0, 'out', '')
        result = run_launch(LaunchContext('Engine', run), self._launch(
            tmp_path, checks=(
                lambda r: seen.append(('first', r.stdout)),
                lambda r: seen.append(('second', r.returncode)))))
        assert seen == [[], ('first', 'out'), ('second', 0)]
        assert result.args == ['engine', 'deck']

    def test_a_failure_carries_the_prt_tail_and_skips_the_checks(
            self, tmp_path):
        from uacpy.core.exceptions import ModelExecutionError
        from uacpy.models._launch import LaunchContext, run_launch
        checked = []

        def run(argv, *, cwd, timeout, env):
            (tmp_path / 'deck.prt').write_text('*** FATAL ERROR *** why')
            raise self._failure()
        with pytest.raises(ModelExecutionError, match='why'):
            run_launch(LaunchContext('Engine', run),
                       self._launch(tmp_path, checks=(checked.append,)))
        assert checked == []

    @pytest.mark.parametrize('tolerated', [True, False])
    def test_a_tolerated_failure_runs_the_checks_on_none(self, tmp_path,
                                                         tolerated):
        from uacpy.core.exceptions import ModelExecutionError
        from uacpy.models._launch import LaunchContext, run_launch
        checked = []

        def run(argv, *, cwd, timeout, env):
            raise self._failure()
        launch = self._launch(tmp_path, checks=(checked.append,),
                              tolerate_exit=lambda exc: tolerated)
        context = LaunchContext('Engine', run)
        if tolerated:
            assert run_launch(context, launch) is None
            assert checked == [None]
        else:
            with pytest.raises(ModelExecutionError, match='boom'):
                run_launch(context, launch)
            assert checked == []


class TestTheBoundaryCarriersAlwaysDeclareTheFieldsModelsRead:
    """``models/_projection.py``, ``models/kraken/`` and ``bounce/_plan.py`` read
    ``shear_speed`` / ``shear_attenuation`` / ``roughness`` / ``layers``
    straight off their carriers, with no ``getattr`` default and no
    ``or 0.0``. That is only sound while the carriers guarantee the field.

    ``BoundaryProperties.__post_init__`` fills every key of
    ``_ACOUSTIC_DEFAULTS`` unconditionally and then requires each
    non-negative; ``SedimentLayer`` declares the three as non-Optional floats
    defaulting to 0.0; ``SeabedColumn.__post_init__`` normalises ``layers`` to
    a list. Make any of them Optional again and the model layer starts
    comparing ``None > 0`` — which raises rather than reading as zero, so the
    failure would be loud but far from its cause. This pins it at the cause.
    """

    FLOAT_FIELDS = ('shear_speed', 'shear_attenuation', 'roughness')

    @pytest.mark.parametrize('boundary', [
        BoundaryProperties(),
        BoundaryProperties(acoustic_type='half-space', sound_speed=1600.0),
        BoundaryProperties(acoustic_type='rigid'),
        BoundaryProperties(acoustic_type='vacuum'),
        BoundaryProperties(shear_speed=300.0, shear_attenuation=0.2,
                           roughness=0.5),
    ])
    def test_a_boundary_carries_concrete_floats(self, boundary):
        for name in self.FLOAT_FIELDS:
            value = getattr(boundary, name)
            assert isinstance(value, float), (name, type(value), value)
            assert value >= 0.0, (name, value)

    @pytest.mark.parametrize('layer', [
        SedimentLayer(thickness=10.0, sound_speed=1600.0, density=1.6),
        SedimentLayer(thickness=10.0, sound_speed=1600.0, density=1.6,
                      shear_speed=300.0, shear_attenuation=0.2,
                      roughness=0.5),
    ])
    def test_a_sediment_layer_carries_concrete_floats(self, layer):
        for name in self.FLOAT_FIELDS:
            value = getattr(layer, name)
            assert isinstance(value, float), (name, type(value), value)
            assert value >= 0.0, (name, value)

    def test_a_pure_halfspace_column_has_an_empty_layers_list(self):
        column = SeabedColumn(layers=[], halfspace=BoundaryProperties())
        assert column.layers == []
        assert isinstance(column.layers, list)

    def test_the_readers_take_the_largest_roughness_off_the_carriers(self):
        """The call sites, not just the carriers: each folded reader against
        the value the old ``getattr(..., 0.0) or 0.0`` form would have
        produced."""
        from uacpy.models._projection import _bottom_roughness, _max_roughness
        layer = SedimentLayer(thickness=10.0, sound_speed=1600.0, density=1.6,
                              shear_speed=300.0, roughness=0.7)
        halfspace = BoundaryProperties(acoustic_type='half-space',
                                       sound_speed=1800.0, roughness=0.2)
        bottom = Bottom([SeabedColumn(layers=[layer], halfspace=halfspace)])
        assert _max_roughness([layer, halfspace]) == pytest.approx(0.7)
        assert _bottom_roughness(bottom) == pytest.approx(0.7)
        # A pure half-space column: the layers list is empty, not absent.
        bare = Bottom([SeabedColumn(layers=[], halfspace=halfspace)])
        assert _bottom_roughness(bare) == pytest.approx(0.2)

    def test_the_elastic_collapse_zeroes_both_shear_fields(self):
        """``_zero_shear`` assigns unconditionally now, so it must still
        reach a layer, a half-space and a surface node."""
        layer = SedimentLayer(thickness=10.0, sound_speed=1600.0, density=1.6,
                              shear_speed=300.0, shear_attenuation=0.2)
        halfspace = BoundaryProperties(acoustic_type='half-space',
                                       sound_speed=1800.0, shear_speed=600.0,
                                       shear_attenuation=0.4)
        bottom = Bottom([SeabedColumn(layers=[layer], halfspace=halfspace)])
        collapsed = collapse_elastic_boundary(bottom, 'fluid')
        for column in collapsed.columns:
            for carrier in (*column.layers, column.halfspace):
                assert carrier.shear_speed == 0.0
                assert carrier.shear_attenuation == 0.0
        # ... and the original is untouched (it deep-copies).
        assert bottom.columns[0].layers[0].shear_speed == 300.0

        surface = Surface(nodes=[
            BoundaryProperties(shear_speed=200.0, shear_attenuation=0.1)])
        smoothed = collapse_elastic_boundary(
            surface, 'fluid')
        assert smoothed.nodes[0].shear_speed == 0.0
        assert smoothed.nodes[0].shear_attenuation == 0.0

    def test_has_shear_keeps_its_duck_typed_fall_through(self):
        """``has_shear``'s ``getattr`` is deliberately NOT
        folded: it is reached only past the Bottom/Surface isinstance branch
        and accepts a bare object that merely carries a shear speed. A sweep
        that folds the idiom everywhere would break this one."""
        class _JustAShearSpeed:
            shear_speed = 400.0

        class _NoShearAtAll:
            pass

        assert has_shear(_JustAShearSpeed()) is True
        assert has_shear(_NoShearAtAll()) is False
        assert has_shear(None) is False


def _never_launched(self, *args):
    """A stage hook of a stand-in model whose calls are all refused before
    stage 4."""
    raise AssertionError('refused before any launch')


class _AbsorbingStub(PropagationModel):
    """A model that carries ``env.absorption`` and launches nothing: while
    it builds its result it asks for the settings of a 20 kHz run, as a
    model one of its hooks runs would, and returns a one-cell field."""
    spec = ModelSpec(modes=(RunMode.COHERENT_TL,),
                     traits=EngineTraits(consumes_volume_absorption=True))
    provenance_id = 'acoustics_toolbox'

    def _write_input(self, inputs):
        return inputs.work_dir

    def _launch(self, inputs, deck):
        pass

    def _read_output(self, inputs, deck):
        return None

    def _to_result(self, inputs, deck, raw):
        source, receiver = inputs.source, inputs.receiver
        inner = Source(depths=float(source.depths[0]), frequencies=20e3)
        self.run_settings(inputs.env, inner, receiver)
        return Field(data=np.ones((1, 1), complex),
                     coords={'depth': [float(receiver.depths[0])],
                             'range': [float(receiver.ranges[0])]},
                     **result_kwargs(self.model_name, self.model_source, source,
                                     frequencies=source.frequencies,
                                     phase_reference='travelling_wave'))


# ── the run protocol: one resolution, one validation, one stamp ──────────

def _stub_triple(n_depths=1, weights=None, frequencies=100.0):
    env = Environment(bathymetry=100.0, ssp=1500.0)
    depths = [30.0, 60.0][:n_depths]
    kw = {} if weights is None else {'weights': weights}
    src = Source(depths=depths, frequencies=frequencies, **kw)
    rcv = Receiver(depths=[20.0, 50.0], ranges=[500.0, 1000.0])
    return env, src, rcv


class _FieldStub(PropagationModel):
    """A field model that launches nothing: COHERENT_TL / BROADBAND /
    TIME_SERIES, ``run_mode=None`` resolving to BROADBAND for a Source
    listing more than one frequency (the base rule), no native
    multi-depth mode. Each call of the engine records the mode, source and
    frequencies it was handed and returns a field whose value is the source
    depth."""
    spec = ModelSpec(modes=(RunMode.COHERENT_TL, RunMode.BROADBAND,
                            RunMode.TIME_SERIES),
                     traits=EngineTraits(consumes_run_t_start=True))
    provenance_id = 'acoustics_toolbox'

    def __init__(self, *, use_tmpfs: bool = False,
                 verbose: Union[bool, str] = False,
                 work_dir: Optional[Path] = None,
                 cleanup: Optional[bool] = None,
                 timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
                 collapse: Optional[Dict[str, str]] = None):
        super().__init__(**_host_options(locals()))
        self.calls = []

    def _write_input(self, inputs):
        return inputs.work_dir

    def _launch(self, inputs, deck):
        pass

    def _read_output(self, inputs, deck):
        return None

    def _to_result(self, inputs, deck, raw):
        source, receiver = inputs.source, inputs.receiver
        f = inputs.settings.frequencies
        self.calls.append((inputs.settings.run_mode, source.depths.tolist(),
                           f.tolist()))
        data = np.full((receiver.depths.size, receiver.ranges.size),
                       float(source.depths[0]), dtype=complex)
        return Field(data=data,
                     coords={'depth': receiver.depths,
                             'range': receiver.ranges},
                     **result_kwargs(self.model_name, self.model_source, source,
                                     frequencies=f,
                                     phase_reference='travelling_wave'))


class TestRunSettings:
    """``RunSettings``: immutable, printable, round-trips, pickles."""

    def _settings(self):
        env, src, rcv = _stub_triple(2, weights=[1.0, 0.5j],
                                     frequencies=[90.0, 100.0, 110.0])
        return _FieldStub().run_settings(env, src, rcv)

    def test_the_repr_is_one_line_per_setting_and_the_summary_one_line(self):
        s = self._settings()
        text = repr(s)
        assert text.startswith('RunSettings(\n') and text.endswith('\n)')
        lines = text.splitlines()[1:-1]
        assert lines[0].split()[0] == 'model'
        assert lines[1].split()[:2] == ['run', 'mode']
        assert 'BROADBAND' in lines[1] and '90, 100, 110 Hz' in text
        assert 'per_depth' in text and 'applied' in text
        assert '\n' not in s.summary()
        assert s.summary().startswith('_FieldStub; broadband; f 90, 100, 110 Hz')

    def test_it_is_frozen_and_its_arrays_are_read_only(self):
        import dataclasses
        s = self._settings()
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.run_mode = RunMode.COHERENT_TL
        for arr in (s.frequencies, s.source_depths, s.source_weights):
            with pytest.raises(ValueError,
                               match='assignment destination is read-only'):
                arr[0] = 0.0

    def test_to_dict_is_plain_types_and_from_dict_rebuilds_it(self):
        import json
        from uacpy.core.run_settings import RunSettings
        s = self._settings()
        d = s.to_dict()
        json.dumps(d)                       # plain types only
        back = RunSettings.from_dict(d)
        assert back == s
        assert back.run_mode is RunMode.BROADBAND
        assert back.source_weights.tolist() == [1.0, 0.5j]

    def test_it_pickles_and_stays_read_only(self):
        import pickle
        s = self._settings()
        back = pickle.loads(pickle.dumps(s))
        assert back == s
        with pytest.raises(ValueError,
                           match='assignment destination is read-only'):
            back.frequencies[0] = 0.0


@pytest.mark.requires_binary
class TestALawTheRunWouldRefuseIsRefusedByItsSettings:
    """``run_settings`` and ``validate_inputs`` refuse what ``run`` refuses
    before it launches: a Francois–Garrison law whose α turns negative over
    the run's frequencies at the profile's depths (a kelvin temperature) is
    refused at the settings stage, with the law's own message, on every
    engine that reads the absorption; the same water in °C passes."""

    @staticmethod
    def _env(temperature):
        from uacpy.core.absorption import FrancoisGarrison
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            law = FrancoisGarrison(temperature=temperature, salinity=35.0,
                                   pH=8.05)
        return Environment(bathymetry=100.0, ssp=1500.0, bottom=1700.0,
                           absorption=law)

    @pytest.mark.parametrize('name', [
        'Bellhop', 'Kraken', 'Scooter', 'RAM',
        pytest.param('OAST', marks=pytest.mark.requires_oases)])
    def test_a_kelvin_law_is_refused_before_anything_launches(self, name):
        import uacpy
        model = getattr(uacpy.models, name)(verbose=False)
        call = (Source(depths=30.0, frequencies=1000.0),
                uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0]))
        for entry in (model.run_settings, model.validate_inputs):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with pytest.raises(ConfigurationError,
                                   match=r'FrancoisGarrison: alpha must be '
                                         r'non-negative; got -\S+ dB/km at '
                                         r'1000 Hz .* A negative absorption '
                                         r'is a gain\.'):
                    entry(self._env(291.15), *call)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.run_settings(self._env(18.0), *call)


class TestTheStampCarriesTheGridTheResultWasComputedOn:
    """Stage 6 stamps the settings with the frequencies the result carries
    (``_settings_as_run``): unchanged when they are the resolved ones, with
    a note naming both grids when they differ. A note never names two
    identical summaries: when the grids print alike it adds the largest
    difference."""

    @staticmethod
    def _stamp(realised):
        from uacpy.models._extract import _settings_as_run
        env, src, rcv = _stub_triple(1, frequencies=[90.0, 100.0, 110.0])
        settings = _FieldStub().run_settings(env, src, rcv)
        return settings, _settings_as_run(
            settings, types.SimpleNamespace(frequencies=np.asarray(realised)))

    def test_the_resolved_grid_stamps_the_settings_unchanged(self):
        settings, stamped = self._stamp([90.0, 100.0, 110.0])
        assert stamped is settings

    def test_a_different_grid_is_stamped_with_a_note_naming_both(self):
        settings, stamped = self._stamp([90.0, 100.0, 120.0])
        np.testing.assert_array_equal(stamped.frequencies,
                                      [90.0, 100.0, 120.0])
        assert stamped.notes[-1] == (
            "frequencies: _FieldStub's run propagated 90, 100, 120 Hz in "
            "place of the resolved 90, 100, 110 Hz")

    def test_a_grid_that_prints_alike_names_its_largest_difference(self):
        settings, stamped = self._stamp([90.0, 100.0, 110.0 + 2e-6])
        assert stamped.notes[-1] == (
            "frequencies: _FieldStub's run propagated 90, 100, 110 Hz in "
            "place of the resolved 90, 100, 110 Hz (largest difference "
            "2e-06 Hz)")


    @pytest.mark.parametrize('offset, noted', [(0.9, False), (1.1, True)])
    def test_a_grid_within_the_decks_text_precision_gets_no_note(
            self, offset, noted):
        """A grid read back from a deck's ``%.12g`` text differs from the
        resolved one by rounding alone (a multi-depth Scooter run: 4.84e-10
        Hz): within ``DECK_FREQUENCY_RTOL`` of the largest frequency the
        settings are stamped unchanged; past it, the note names both."""
        from uacpy.models._extract import DECK_FREQUENCY_RTOL
        settings, stamped = self._stamp(
            [90.0, 100.0, 110.0 + offset * DECK_FREQUENCY_RTOL * 110.0])
        assert (stamped is not settings) is noted
        assert any('in place of the resolved' in n
                   for n in stamped.notes) is noted


class TestARequestedAxisIsRestoredWithinItsPrecision:
    """``_restore_requested_axis`` gives back the requested axis when the
    one read from an engine's file agrees with it to within ``rtol`` of the
    axis's largest magnitude, the precision the file carries it at, and the
    read-back axis otherwise."""

    @staticmethod
    def _restore(read, requested, rtol):
        from uacpy.models._extract import _restore_requested_axis
        return _restore_requested_axis(np.asarray(read, dtype=float),
                                       np.asarray(requested, dtype=float),
                                       rtol)

    @pytest.mark.parametrize('offset,restored', [(0.9, True), (1.1, False)])
    def test_the_bound_is_rtol_times_the_largest_magnitude(self, offset,
                                                           restored):
        requested = np.array([0.0, 200.0, 400.0])
        read = requested + np.array([0.0, 0.0, offset * 1e-6 * 400.0])
        out = self._restore(read, requested, 1e-6)
        np.testing.assert_array_equal(out, requested if restored else read)

    def test_an_axis_of_another_length_is_returned_as_read(self):
        out = self._restore([0.0, 200.0], [0.0, 200.0, 400.0], 1e-6)
        np.testing.assert_array_equal(out, [0.0, 200.0])

    def test_a_band_read_back_from_twelve_digit_deck_text_is_restored(self):
        """Kraken writes the band ``%.12g`` (``oalib_writer``) and reads it
        back from the ``.shd``."""
        from uacpy.models._extract import DECK_FREQUENCY_RTOL
        band = np.linspace(10.0, 1280.0, 127)
        read = np.array([float(f"{f:.12g}") for f in band])
        assert not np.array_equal(read, band)
        np.testing.assert_array_equal(
            self._restore(read, band, DECK_FREQUENCY_RTOL), band)
        shifted = read + 1e-6
        np.testing.assert_array_equal(
            self._restore(shifted, band, DECK_FREQUENCY_RTOL), shifted)

    def test_a_depth_axis_read_back_in_real4_is_restored(self):
        """Kraken reads the receiver depths back from the ``.shd`` as
        REAL*4 (``field.f90`` ``Pos%Rz``): float32 rounding is restored to
        the requested depths, and an axis off by more than that is a
        different grid and kept as read."""
        from uacpy.models.kraken._extract import _SHD_DEPTH_RTOL
        depths = np.array([0.1, 17.3, 55.55, 99.9, 4321.7])
        read = depths.astype(np.float32).astype(float)
        assert not np.array_equal(read, depths)
        np.testing.assert_array_equal(
            self._restore(read, depths, _SHD_DEPTH_RTOL), depths)
        shifted = depths * (1.0 + 4.0 * 2.0 ** -23)
        np.testing.assert_array_equal(
            self._restore(shifted, depths, _SHD_DEPTH_RTOL), shifted)

    def test_a_range_axis_read_back_in_real4_is_restored(self):
        """OASP and OASSP read ``R0``/``RSPACE`` (km) back from the ``.trf``
        as REAL*4 (``TRFHEAD``, ``oasiun23.f:814``)."""
        from uacpy.models.oases.oasp import _TRF_RANGE_RTOL
        requested = np.array([0.0, 200.0, 400.0])
        read = 1e3 * (np.float32(0.0)
                      + np.arange(3) * float(np.float32(0.2)))
        assert not np.array_equal(read, requested)
        np.testing.assert_array_equal(
            self._restore(read, requested, _TRF_RANGE_RTOL), requested)
        np.testing.assert_array_equal(
            self._restore(read + 0.01, requested, _TRF_RANGE_RTOL),
            read + 0.01)


class TestOneRunProtocol:
    """``run`` resolves every fact once and hands the engine the resolved
    mode; ``run_settings`` and ``validate_inputs`` run the same stages."""

    def test_run_mode_none_with_a_source_band_splits_a_multi_depth_source(
            self):
        """The mode that decides the depth loop is
        the mode that runs. ``run_mode=None`` on a Source listing a band is
        BROADBAND, which this model does not batch, so a 2-depth Source is
        one run per depth and comes back as one Field whose leading
        ``source_depth`` axis holds each depth's own field."""
        env, src, rcv = _stub_triple(2, frequencies=[90.0, 100.0, 110.0])
        model = _FieldStub()
        out = model.run(env, src, rcv)
        assert isinstance(out, Field)
        assert list(out.coords)[0] == 'source_depth'
        assert out.coords['source_depth'].tolist() == [30.0, 60.0]
        assert [c[0] for c in model.calls] == [RunMode.BROADBAND] * 2
        assert [c[1] for c in model.calls] == [[30.0], [60.0]]
        assert [float(out.data[i].real.flat[0]) for i in range(2)] == [30.0,
                                                                       60.0]
        assert out.run_mode is RunMode.BROADBAND

    def test_run_mode_none_with_a_source_band_applies_the_weight(self):
        """The other half of the depth-loop rule: a weighted one-depth Source on
        the implicit BROADBAND route is scaled by its weight."""
        env, src, rcv = _stub_triple(1, weights=[2.0],
                                     frequencies=[90.0, 110.0])
        out = _FieldStub().run(env, src, rcv)
        assert float(out.data.real.flat[0]) == 60.0

    def test_the_t_start_warning_names_the_mode_that_runs(self):
        """``run(t_start=...)`` with a Source listing a band, on a
        model whose default then is BROADBAND, warns naming BROADBAND."""
        env, src, rcv = _stub_triple(1, frequencies=[90.0, 110.0])
        with pytest.warns(UserWarning,
                          match=r'run_mode=BROADBAND\): ignoring t_start='):
            _FieldStub().run(env, src, rcv, t_start=0.0)

    def test_the_engine_receives_the_resolved_mode_never_none(self):
        env, src, rcv = _stub_triple(1)
        model = _FieldStub()
        model.run(env, src, rcv)
        model.run(env, src, rcv, 'coherent_tl')
        assert [c[0] for c in model.calls] == [RunMode.COHERENT_TL] * 2
        assert all(isinstance(c[0], RunMode) for c in model.calls)

    def test_every_result_carries_the_settings_it_ran_with(self):
        from uacpy.core.results._superposition import split_source_depths
        env, src, rcv = _stub_triple(2)
        model = _FieldStub()
        want = model.run_settings(env, src, rcv, RunMode.COHERENT_TL)
        out = model.run(env, src, rcv, RunMode.COHERENT_TL)
        assert out._run_settings == want
        for plane in split_source_depths(out):
            assert plane._run_settings == want
        assert want.depth_loop == 'per_depth'
        assert want.frequencies.tolist() == [100.0]

    def test_an_engine_grid_is_recorded_with_a_note(self):
        """An engine whose result is computed on a grid of its own: the
        stamped settings carry what the result was computed on, and say
        so."""
        class _OwnGrid(_FieldStub):
            def _to_result(self, inputs, deck, raw):
                out = super()._to_result(inputs, deck, raw)
                out.frequencies = np.array([99.0])
                return out
        env, src, rcv = _stub_triple(1)
        out = _OwnGrid().run(env, src, rcv)
        s = out._run_settings
        assert s.frequencies.tolist() == [99.0]
        assert s.notes and '99 Hz' in s.notes[0] and '100 Hz' in s.notes[0]

    def test_run_settings_launches_nothing_and_writes_nothing(self, tmp_path):
        env, src, rcv = _stub_triple(2, frequencies=[90.0, 110.0])
        model = _FieldStub(work_dir=tmp_path / 'wd')
        a = model.run_settings(env, src, rcv)
        b = model.run_settings(env, src, rcv)
        assert a == b and model.calls == []
        assert not (tmp_path / 'wd').exists()

    @pytest.mark.parametrize('call', ['run', 'run_settings',
                                      'validate_inputs'])
    @pytest.mark.parametrize('kw,exc,match', [
        (dict(run_mode=RunMode.RAYS), 'UnsupportedFeatureError', 'RAYS'),
        (dict(t_start=float('nan')), 'ConfigurationError', 't_start'),
        (dict(t_start=True), 'ConfigurationError', 't_start'),
        (dict(output_duration=-1.0), 'ConfigurationError', 'output_duration'),
    ])
    def test_the_three_entry_points_refuse_the_same_calls(self, call, kw,
                                                          exc, match):
        """``validate_inputs`` IS the checking
        stage of ``run``, keywords included, and ``run_settings`` runs it
        too, so all three raise the same exception."""
        import uacpy
        env, src, rcv = _stub_triple(1)
        model = _FieldStub()
        kw = dict(kw)
        run_mode = kw.pop('run_mode', None)
        with pytest.raises(getattr(uacpy, exc), match=match):
            getattr(model, call)(env, src, rcv, run_mode, **kw)
        assert model.calls == []

    @pytest.mark.parametrize('frequencies', [[200.0, 150.0, 100.0],
                                             np.array([1e-3, 5e3])])
    def test_a_source_band_is_the_grid_in_ascending_order(self, frequencies):
        """A Source band takes any order and any positive value, and the
        BROADBAND grid is that band, ascending."""
        env, src, rcv = _stub_triple(1, frequencies=frequencies)
        s = _FieldStub().run_settings(env, src, rcv, RunMode.BROADBAND)
        assert s.frequencies.tolist() == sorted(np.atleast_1d(
            np.asarray(frequencies, dtype=float)).tolist())

    def test_validate_inputs_refuses_what_run_refuses_for_a_missing_env(self):
        """The carrier types are part of the one checking
        stage, so ``validate_inputs(None, ...)`` refuses as ``run`` does
        instead of passing a model that reads no geometry."""
        _, src, rcv = _stub_triple(1)
        with pytest.raises(ConfigurationError, match='takes \\(env'):
            _FieldStub().validate_inputs(None, src, rcv)


# ── the staged path: the same stages through the engine's hooks ────────


@dataclass(frozen=True, eq=False)
class _SeafloorSettings(EngineSettings):
    """What ``_StagedFieldStub`` resolves: the seafloor depth (m) of the
    environment it runs on."""
    seafloor_m: float


_PRESSURE = OutputSpec('Field', kind='pressure', unit='Pa',
                       phase_reference='travelling_wave')


class _StagedFieldStub(PropagationModel):
    """``_FieldStub`` on the stage hooks, launching no binary: the deck
    holds the source depth, the "launch" copies it to an output file, and
    the field's value is that depth. Range-independent, so a sloping seafloor
    is projected to one depth. Every hook records what it was handed; the
    settings refuse a receiver beyond 5 km."""
    spec = ModelSpec(modes=(RunMode.COHERENT_TL, RunMode.BROADBAND))
    provenance_id = 'acoustics_toolbox'
    outputs = {RunMode.COHERENT_TL: _PRESSURE, RunMode.BROADBAND: _PRESSURE}

    def __init__(self, *, use_tmpfs: bool = False,
                 verbose: Union[bool, str] = False,
                 work_dir: Optional[Path] = None,
                 cleanup: Optional[bool] = None,
                 timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
                 collapse: Optional[Dict[str, str]] = None):
        super().__init__(**_host_options(locals()))
        self.calls = []

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None):
        self.calls.append(('settings', env, given_env))
        if receiver.range_max > 5000.0:
            raise ConfigurationError('_StagedFieldStub: its grid stops at '
                                     '5 km')
        return _SeafloorSettings(seafloor_m=float(env.depth))

    def _write_input(self, inputs):
        deck = inputs.work_dir / 'stub.env'
        deck.write_text(repr(float(inputs.source.depths[0])))
        self.calls.append(('write', inputs.env, inputs.settings))
        return deck

    def _launch(self, inputs, deck):
        (inputs.work_dir / 'stub.out').write_text(deck.read_text())
        self.calls.append(('launch', deck.name))

    def _read_output(self, inputs, deck):
        return float((inputs.work_dir / 'stub.out').read_text())

    def _to_result(self, inputs, deck, raw):
        rcv = inputs.receiver
        return Field(
            data=np.full((rcv.depths.size, rcv.ranges.size), raw,
                         dtype=complex),
            coords={'depth': rcv.depths, 'range': rcv.ranges},
            **result_kwargs(
                self.model_name, self.model_source, inputs.source,
                frequencies=inputs.settings.frequencies,
                phase_reference=inputs.settings.output.phase_reference))


class _TwoLaunchStub(_StagedFieldStub):
    """``_StagedFieldStub`` made of two launches: launch 1's deck is launch
    0's output plus one, read from ``inputs.earlier``, so the result holds
    the source depth plus one. Records each launch's work directory, the
    outputs it saw and what ``_prepare_launches`` built."""

    def _n_launches(self, settings):
        return 2

    def _prepare_launches(self, env, settings):
        prepared = object()
        self.calls.append(('prepared', prepared))
        return prepared

    def _write_input(self, inputs):
        deck = inputs.work_dir / f'stub{inputs.launch}.env'
        value = (float(inputs.source.depths[0]) if inputs.launch == 0
                 else inputs.earlier[0] + 1.0)
        deck.write_text(repr(value))
        self.calls.append(('write', inputs.launch, inputs.work_dir,
                           inputs.earlier, inputs.prepared))
        return deck

    def _to_result(self, inputs, deck, raw):
        self.calls.append(('result', inputs.launch, deck, raw))
        return super()._to_result(inputs, deck[-1], raw[-1])


class TestTheLaunchesOfOneCall:
    """``_n_launches`` launches share one work directory; launch ``i``
    reads the outputs of the launches before it as ``inputs.earlier``, and
    what ``_prepare_launches`` built as ``inputs.prepared``; ``_to_result``
    gets every deck and output. One launch hands ``_to_result`` its own."""

    def test_launch_1_reads_launch_0_in_the_same_directory(self):
        env, src, rcv = _stub_triple(1)
        model = _TwoLaunchStub()
        field = model.run(env, src, rcv)
        writes = [c for c in model.calls if c[0] == 'write']
        (_, prepared), = [c for c in model.calls if c[0] == 'prepared']
        assert [w[1] for w in writes] == [0, 1]
        assert writes[0][2] == writes[1][2]
        assert writes[0][3] == () and writes[1][3] == (30.0,)
        assert writes[0][4] is prepared and writes[1][4] is prepared
        (_, launch, decks, raws), = [c for c in model.calls
                                     if c[0] == 'result']
        assert launch == 0 and raws == [30.0, 31.0]
        assert [d.name for d in decks] == ['stub0.env', 'stub1.env']
        assert np.all(np.asarray(field.data) == 31.0)

    def test_one_launch_hands_its_own_output(self):
        env, src, rcv = _stub_triple(1)
        model = _StagedFieldStub()
        model.run(env, src, rcv)
        assert [c[0] for c in model.calls] == ['settings', 'write', 'launch']


def _sloping_triple(n_depths=1, weights=None):
    env, src, rcv = _stub_triple(n_depths, weights=weights)
    env = Environment(bathymetry=np.array([[0.0, 100.0], [2000.0, 120.0]]),
                      ssp=1500.0)
    return env, src, rcv


class TestTheStagedPath:
    """A :class:`PropagationModel` runs the protocol through its hooks: the
    environment is projected once, before the checks; the settings are
    resolved once and every hook reads them; the depth loop, the weights
    and the stamp are the base class's; the result is held to the declared
    output contract."""

    def test_the_hooks_run_on_the_projected_environment(self):
        env, src, rcv = _sloping_triple()
        model = _StagedFieldStub()
        with pytest.warns(UserWarning, match='bathymetry'):
            model.run(env, src, rcv)
        (_, seen, given), (_, written, _), _ = model.calls
        assert given is env and not seen.bathymetry.varies_with_range
        assert written is seen and seen.depth == 120.0

    def test_the_settings_carry_the_engine_part_the_waveguide_and_output(
            self):
        env, src, rcv = _sloping_triple()
        model = _StagedFieldStub()
        with pytest.warns(UserWarning, match='bathymetry'):
            settings = model.run_settings(env, src, rcv)
        # The stub's one knob is the base's collapse, recorded as given.
        assert settings.engine == _SeafloorSettings(
            seafloor_m=120.0, knobs={'collapse': None})
        assert settings.output == _PRESSURE
        assert (settings.waveguide.c_min, settings.waveguide.c_max) == (
            1500.0, 1600.0)

    def test_every_launch_writes_the_settings_run_resolved(self):
        env, src, rcv = _stub_triple(1)
        model = _StagedFieldStub()
        out = model.run(env, src, rcv)
        written = [c[2] for c in model.calls if c[0] == 'write']
        assert written == [out.run_settings]
        assert [c[0] for c in model.calls].count('settings') == 1

    def test_a_multi_depth_source_is_one_launch_per_depth(self):
        env, src, rcv = _stub_triple(2)
        model = _StagedFieldStub()
        out = model.run(env, src, rcv)
        assert isinstance(out, Field)
        assert out.coords['source_depth'].tolist() == [30.0, 60.0]
        assert [float(out.data[i].real.flat[0]) for i in range(2)] == [30.0,
                                                                       60.0]
        assert [c[0] for c in model.calls].count('launch') == 2

    def test_a_weighted_one_depth_source_is_scaled_once(self):
        env, src, rcv = _stub_triple(1, weights=[2.0])
        out = _StagedFieldStub().run(env, src, rcv)
        assert float(out.data.real.flat[0]) == 60.0

    @pytest.mark.parametrize('call', ['run', 'run_settings',
                                      'validate_inputs'])
    def test_a_settings_refusal_comes_from_every_entry_point(self, call):
        env, src, _ = _stub_triple(1)
        rcv = Receiver(depths=[20.0], ranges=[9000.0])
        model = _StagedFieldStub()
        with pytest.raises(ConfigurationError, match='stops at 5 km'):
            getattr(model, call)(env, src, rcv)
        assert 'launch' not in [c[0] for c in model.calls]

    def test_run_settings_launches_nothing_and_writes_nothing(self,
                                                              tmp_path):
        env, src, rcv = _stub_triple(2)
        model = _StagedFieldStub(work_dir=tmp_path / 'wd')
        assert model.run_settings(env, src, rcv) == model.run_settings(
            env, src, rcv)
        assert [c[0] for c in model.calls] == ['settings', 'settings']
        assert not (tmp_path / 'wd').exists()

    def test_a_result_that_breaks_the_output_contract_is_refused(self):
        class _WrongUnit(_StagedFieldStub):
            outputs = {RunMode.COHERENT_TL: OutputSpec(
                'Field', kind='pressure', unit='dB',
                phase_reference='travelling_wave')}
        from uacpy.core.exceptions import OutputContractError
        with pytest.raises(OutputContractError,
                           match="unit 'Pa', declared 'dB'"):
            _WrongUnit().run(*_stub_triple(1))

    @pytest.mark.parametrize('coherent', [True, False, None])
    def test_stage_6_stamps_the_declared_coherence_on_a_field(self,
                                                              coherent):
        """An engine's Field carries the coherence its mode
        declares (``outputs[mode].coherent``), assigned once by stage 6 —
        on the Field over ``source_depth``, whose depth planes inherit a
        declared True or False — not derived from the payload."""
        from uacpy.core.results._superposition import split_source_depths

        class _Declared(_StagedFieldStub):
            outputs = {RunMode.COHERENT_TL: OutputSpec(
                'Field', kind='pressure', unit='Pa',
                phase_reference='travelling_wave', coherent=coherent)}
        result = _Declared().run(*_stub_triple(2))
        assert 'source_depth' in result.coords
        assert 'coherent' not in result.metadata
        assert result.coherent is coherent
        if coherent is not None:
            # A plane inherits a declared answer; ``Field.replace`` decides
            # a None anew from the plane's own storage.
            for plane in split_source_depths(result):
                assert plane.coherent is coherent

    @pytest.mark.parametrize('init, refusal', [
        ('def __init__(self, *, use_tmpfs: bool = False, '
         'verbose: Union[bool, str] = False, work_dir: Optional[Path] = None, '
         'cleanup: Optional[bool] = None, timeout: float = 5.0, '
         'collapse: Optional[Dict[str, str]] = None): pass',
         "parameter 'timeout' differs"),
        ('def __init__(self, *, use_tmpfs: bool = False, '
         'verbose: Union[bool, str] = False, work_dir: Optional[Path] = None, '
         'cleanup: Optional[bool] = None, '
         'timeout: Optional[float] = DEFAULT_RUN_TIMEOUT): pass',
         "lacks the host option 'collapse'"),
        ('def __init__(self, use_tmpfs: bool = False, *, '
         'verbose: Union[bool, str] = False, work_dir: Optional[Path] = None, '
         'cleanup: Optional[bool] = None, '
         'timeout: Optional[float] = DEFAULT_RUN_TIMEOUT, '
         'collapse: Optional[Dict[str, str]] = None): pass',
         "parameter 'use_tmpfs' must be keyword-only"),
        ('def __init__(self, *, use_tmpfs: int = 0, '
         'verbose: Union[bool, str] = False, work_dir: Optional[Path] = None, '
         'cleanup: Optional[bool] = None, '
         'timeout: Optional[float] = DEFAULT_RUN_TIMEOUT, '
         'collapse: Optional[Dict[str, str]] = None): pass',
         "parameter 'use_tmpfs' differs"),
        ('def __init__(self, **kw): pass', 'must not use \\*\\*kwargs'),
    ])
    def test_a_constructor_whose_host_options_differ_is_refused(
            self, init, refusal):
        """Every model constructor repeats ``PropagationModel.__init__``'s
        host options as keyword-only parameters with the same default and
        annotation (``_host.check_host_parameters``): a copy that differs,
        lacks one, takes one by position or hides them in ``**kwargs`` is a
        ``TypeError`` naming the class and the parameter when the class is
        defined."""
        namespace = dict(Union=Union, Optional=Optional, Path=Path,
                         Dict=Dict, DEFAULT_RUN_TIMEOUT=DEFAULT_RUN_TIMEOUT)
        exec(init, namespace)
        with pytest.raises(TypeError, match=refusal) as err:
            type('_Planted', (PropagationModel,),
                 {'__init__': namespace['__init__']})
        assert '_Planted.__init__()' in str(err.value)

    def test_an_instance_carries_its_capabilities_as_one_set(self):
        """``__init__`` sets ``_features``, a frozenset of names of
        ``_spec._CAPABILITY_FLAGS``: the stand-in's spec declares none, so
        it carries only what its traits state."""
        from uacpy.models._spec import _CAPABILITY_FLAGS
        model = _StagedFieldStub()
        assert isinstance(model._features, frozenset)
        assert model._features <= _CAPABILITY_FLAGS
        assert model.supported_features == sorted(model._features)

    def test_a_constructor_repeating_the_host_options_is_accepted(self):
        """The stand-ins of this file repeat the host options as every
        engine does, and forward them as given."""
        model = _StagedFieldStub(verbose='info', timeout=7.5)
        assert (model.verbose, model.timeout) == ('info', 7.5)

    def test_an_engine_without_spec_is_refused_at_definition(self):
        """The stage hooks make a class concrete, so it must declare the
        ``spec`` and ``provenance_id`` a model a user can hold needs."""
        with pytest.raises(TypeError, match='declares no spec'):
            class _NoSpec(PropagationModel):
                provenance_id = 'acoustics_toolbox'

                def _write_input(self, inputs):
                    return inputs.work_dir

                def _launch(self, inputs, deck):
                    pass

                def _read_output(self, inputs, deck):
                    return None

                def _to_result(self, inputs, deck, raw):
                    return raw


class _StagedTimeSeriesStub(_StagedFieldStub):
    """``_StagedFieldStub`` declaring ``TIME_SERIES`` too, with an engine
    notice: the announce hook records every call it gets."""
    spec = ModelSpec(modes=(RunMode.COHERENT_TL, RunMode.BROADBAND,
                            RunMode.TIME_SERIES))
    outputs = {RunMode.COHERENT_TL: _PRESSURE, RunMode.BROADBAND: _PRESSURE,
               RunMode.TIME_SERIES: _PRESSURE}

    def _announce_engine_settings(self, env, source, receiver, settings):
        self.calls.append(('announce', settings.engine))


def _pulse():
    return dict(source_waveform=np.hanning(40), sample_rate=400.0)


def _said(caught, text):
    return [str(w.message) for w in caught if text in str(w.message)]


class TestTheStagedTimeSeriesStage:
    """On a :class:`PropagationModel` that declares ``TIME_SERIES``, the base owns
    the time-series keywords once per call: the pulse refusal and the
    dropped-keyword warning in stage 2 (before the projection), the
    auto-derived grid notice in stage 3 (``run`` and
    ``run_settings``, not ``validate_inputs``), and the engine's own notices
    through ``_announce_engine_settings`` on the same terms."""

    def test_a_missing_pulse_is_refused_alike_by_every_entry_point(self):
        env, src, rcv = _stub_triple(1)
        model = _StagedTimeSeriesStub()
        outcomes = []
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(
                    ConfigurationError,
                    match='requires source_waveform and sample_rate') as exc:
                getattr(model, call)(env, src, rcv, RunMode.TIME_SERIES)
            outcomes.append(str(exc.value))
        assert len(set(outcomes)) == 1
        assert 'requires source_waveform and sample_rate' in outcomes[0]
        assert not [c for c in model.calls if c[0] in ('write', 'launch')]

    def test_the_dropped_keywords_warn_once_per_call_not_per_depth(self):
        env, src, rcv = _stub_triple(2)
        with recorded_warnings() as caught:
            _StagedTimeSeriesStub().run(env, src, rcv, RunMode.BROADBAND,
                                        **_pulse())
        said = _said(caught, 'ignoring source_waveform=')
        assert len(said) == 1 and 'BROADBAND returns' in said[0], said

    def test_a_single_frequency_mode_drops_them_with_the_general_reason(
            self):
        env, src, rcv = _stub_triple(1)
        with recorded_warnings() as caught:
            _StagedTimeSeriesStub().run_settings(env, src, rcv, **_pulse())
        said = _said(caught, 'ignoring source_waveform=')
        assert len(said) == 1 and 'BROADBAND/TIME_SERIES only' in said[0]

    def test_the_derived_grid_is_announced_by_run_settings_only(self):
        env, src, rcv = _stub_triple(1)
        model = _StagedTimeSeriesStub()
        for call, expected in (('run_settings', 1), ('validate_inputs', 0)):
            with recorded_warnings() as caught:
                getattr(model, call)(env, src, rcv, RunMode.TIME_SERIES,
                                     **_pulse())
            assert len(_said(caught, 'auto-derived')) == expected, call

    def test_the_derived_grid_is_announced_once_per_call_not_per_depth(
            self):
        env, src, rcv = _stub_triple(2)
        with recorded_warnings() as caught:
            _StagedTimeSeriesStub().run(env, src, rcv, RunMode.TIME_SERIES,
                                        **_pulse())
        assert len(_said(caught, 'auto-derived')) == 1

    def test_a_sub_1_hz_band_is_run_without_a_notice(self):
        env, src, rcv = _stub_triple(1, frequencies=1.0)
        with recorded_warnings() as caught:
            settings = _StagedTimeSeriesStub().run_settings(
                env, src, rcv, RunMode.BROADBAND)
        assert settings.frequencies[0] == pytest.approx(0.75)
        assert not _said(caught, 'band')

    def test_the_engine_announces_through_run_settings_only(self):
        env, src, rcv = _stub_triple(1)
        model = _StagedTimeSeriesStub()
        settings = model.run_settings(env, src, rcv)
        model.validate_inputs(env, src, rcv)
        announced = [c for c in model.calls if c[0] == 'announce']
        assert announced == [('announce', settings.engine)]

    def test_a_model_without_time_series_keeps_its_keyword_rule(self):
        """Bounce-like: no TIME_SERIES, so the waveform keywords are refused
        by the one keyword rule, not dropped here."""
        env, src, rcv = _stub_triple(1)
        with pytest.raises(
                UnsupportedFeatureError,
                match=r'run parameter\(s\): sample_rate, source_waveform'):
            _StagedFieldStub().run_settings(env, src, rcv, **_pulse())


class TestOneKeywordRule:
    """A keyword no mode of the model reads raises
    ``UnsupportedFeatureError`` (``t_start`` included); one the model reads
    on another mode is warned about and dropped."""

    class _ReflectionOnly(PropagationModel):
        spec = ModelSpec(modes=(RunMode.REFLECTION,))
        provenance_id = 'acoustics_toolbox'
        _write_input = _launch = _read_output = _to_result = _never_launched

    def test_the_never_consumed_table_follows_the_modes(self):
        from uacpy.models.base import _RUN_KEYWORDS
        assert self._ReflectionOnly()._run_keywords_never_consumed() == \
            frozenset(_RUN_KEYWORDS)
        assert _FieldStub()._run_keywords_never_consumed() == frozenset()

    @pytest.mark.parametrize('value, refused', [
        ('2.0', True), (True, True), (float('nan'), True), (0.0, True),
        (0.5, False)])
    def test_output_duration_is_one_positive_finite_number(self, value,
                                                           refused):
        """``output_duration`` is read by the knobs' one predicate
        (``_knobs.is_positive_finite``): text and a bool are refused as a
        NaN or a non-positive duration is, not cast."""
        env, src, rcv = _stub_triple(1)
        kw = dict(run_mode=RunMode.TIME_SERIES,
                  source_waveform=np.hanning(16), sample_rate=1000.0,
                  output_duration=value)
        if refused:
            with pytest.raises(ConfigurationError,
                               match='output_duration must be a positive'):
                _FieldStub().validate_inputs(env, src, rcv, **kw)
        else:
            _FieldStub().validate_inputs(env, src, rcv, **kw)

    def test_t_start_on_a_model_without_time_series_raises(self):
        from uacpy.core.exceptions import UnsupportedFeatureError
        env, src, rcv = _stub_triple(1)
        with pytest.raises(UnsupportedFeatureError,
                           match=r'run parameter\(s\): t_start$'):
            self._ReflectionOnly().run(env, src, rcv, t_start=0.1)

    def test_every_never_consumed_keyword_is_named_in_one_refusal(self):
        from uacpy.core.exceptions import UnsupportedFeatureError
        env, src, rcv = _stub_triple(1)
        with pytest.raises(UnsupportedFeatureError,
                           match='does not support: run parameter') as info:
            self._ReflectionOnly().validate_inputs(
                env, src, rcv, source_waveform=np.ones(4), sample_rate=10.0,
                output_duration=1.0, t_start=0.1)
        assert str(info.value).splitlines()[0].endswith(
            'output_duration, sample_rate, source_waveform, t_start')

    def test_a_refused_call_emits_no_warning_first(self):
        """Every refusal of a call comes before any warning about
        how it would have run, so a refused weighted call does not also
        warn that its weights would have been dropped."""
        from uacpy.core.exceptions import UnsupportedFeatureError
        env, src, rcv = _stub_triple(1, weights=[2.0])
        with recorded_warnings() as caught:
            with pytest.raises(UnsupportedFeatureError,
                               match=r'run parameter\(s\): output_duration'):
                self._ReflectionOnly().run(env, src, rcv,
                                           output_duration=1.0)
        assert not caught, [str(w.message) for w in caught]

    def test_t_start_on_another_mode_of_a_consumer_warns_and_drops(self):
        env, src, rcv = _stub_triple(1)
        model = _FieldStub()
        with pytest.warns(UserWarning, match='ignoring t_start='):
            model.run(env, src, rcv, RunMode.COHERENT_TL, t_start=0.2)


class TestModeRefusalHook:
    def test_an_engine_can_refuse_a_mode_in_its_own_words(self):
        """``_refuse_run_mode`` runs before the generic refusal; SPARC uses
        it to point COHERENT_TL at the models that compute CW TL, and every
        entry point raises it."""
        from uacpy.core.exceptions import UnsupportedFeatureError

        class _Named(_FieldStub):
            def _refuse_run_mode(self, run_mode):
                if run_mode == RunMode.RAYS:
                    raise UnsupportedFeatureError('Named', 'RAYS, by name')
        env, src, rcv = _stub_triple(1)
        for call in ('run', 'run_settings', 'validate_inputs'):
            with pytest.raises(UnsupportedFeatureError, match='by name'):
                getattr(_Named(), call)(env, src, rcv, RunMode.RAYS)


@pytest.mark.parametrize('cls,cites', [
    (Bellhop, 'The BELLHOP Manual'),
    (Kraken, 'The KRAKEN Normal Mode Program'),
    (SPARC, 'time-marched fast-field program'),
    (Scooter, 'Computational Ocean Acoustics'),
    (Bounce, 'BOUNCE'),
])
def test_each_acoustics_toolbox_engine_cites_its_own_reference(cls, cites):
    """The five engines share one licence entry, which used
    to hand every one of them the KRAKEN manual. ``citation`` is the
    engine's own reference; the licence facts stay shared."""
    from uacpy.models.provenance import MODEL_PROVENANCE
    entry = MODEL_PROVENANCE['acoustics_toolbox']
    assert cites in entry.citation_for(cls.__name__)
    if cls is not Kraken:
        assert 'KRAKEN' not in entry.citation_for(cls.__name__)
    assert entry.citation_for('SomeOtherEngine') == entry.citation
    if cls is Bellhop:
        model = cls.__new__(cls)
        model.model_name = 'Bellhop'
        model._resolved_backend = 'fortran'
        assert cites in model.citation


def test_the_shared_multi_frequency_refusal_names_the_broadband_modes():
    """``_check_carriers`` refuses a multi-frequency Source on a
    single-frequency mode with ``_multi_frequency_refusal``; the base's
    message is the one every engine without an override raises (OAST names
    OASP instead)."""
    from types import SimpleNamespace
    from uacpy import Source
    src = Source(depths=50.0, frequencies=[90.0, 110.0])
    exc = PropagationModel._multi_frequency_refusal(
        SimpleNamespace(model_name='Kraken'), RunMode.COHERENT_TL, src)
    assert isinstance(exc, ConfigurationError)
    assert str(exc) == (
        f"Kraken.run(run_mode=COHERENT_TL) takes a single source frequency; "
        f"got 2: [90, 110] Hz. For broadband H(f) use "
        f"RunMode.BROADBAND, and for time-domain p(t) use "
        f"RunMode.TIME_SERIES.")


@pytest.mark.parametrize('mode, remedy', [
    (RunMode.MODES, "Run one MODES run per frequency; "
                    "Modes.dispersion([modes_1, modes_2, ...]) gives the "
                    "phase and group speeds against frequency."),
    (RunMode.RAYS, "Run one RAYS run per frequency."),
    (RunMode.EIGENRAYS, "Run one EIGENRAYS run per frequency."),
    (RunMode.ARRIVALS, "Run one ARRIVALS run per frequency. For broadband "
                       "H(f) use RunMode.BROADBAND, and for time-domain p(t) "
                       "use RunMode.TIME_SERIES."),
])
def test_the_multi_frequency_refusal_names_a_remedy_that_gives_the_product(
        mode, remedy):
    """Neither BROADBAND nor TIME_SERIES gives modes or ray paths: the
    refusal of several frequencies on those modes names one run per
    frequency (and, for modes, the dispersion across the runs)."""
    from types import SimpleNamespace
    from uacpy import Source
    src = Source(depths=50.0, frequencies=[90.0, 110.0])
    exc = PropagationModel._multi_frequency_refusal(
        SimpleNamespace(model_name='Kraken'), mode, src)
    assert str(exc) == (
        f"Kraken.run(run_mode={mode.name}) takes a single source frequency; "
        f"got 2: [90, 110] Hz. {remedy}")


@pytest.mark.requires_binary  # constructs the engines
@pytest.mark.parametrize('engine, top, altimetry, said', [
    ('Kraken', -0.5, False, True), ('Kraken', 0.0, False, False),
    ('Bellhop', -0.5, False, True), ('Bellhop', -0.5, True, False),
    ('RAM', -0.5, False, False), ('Bounce', -0.5, False, False)])
def test_a_profile_above_0_m_says_where_the_surface_is(engine, top,
                                                       altimetry, said):
    """An engine that puts its flat surface at the profile's first depth
    (spec.traits.surface_at_first_ssp_depth) says so when that depth is
    above 0 m; a profile from 0 m, a surface the altimetry sets, RAM (which
    writes the profile from 0 m, with its own notice) and BOUNCE (whose
    trait is False: it marches no water column, and its environment keeps
    the profile above 0 m) say nothing of it."""
    import uacpy
    from uacpy import Environment, Receiver, Source
    from uacpy.core.exceptions import ValidityWarning
    env = Environment(
        bathymetry=100.0, ssp=[(top, 1500.0), (100.0, 1500.0)],
        altimetry=[(0.0, 0.0), (5000.0, 0.0)] if altimetry else None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        getattr(uacpy, engine)(verbose=False).run_settings(
            env, Source(depths=30.0, frequencies=100.0),
            Receiver(depths=[30.0], ranges=[1000.0]))
    notes = [w for w in caught if w.category is ValidityWarning
             and 'puts its flat sea surface there' in str(w.message)]
    assert len(notes) == int(said), [str(w.message) for w in caught]
    if said:
        assert 'starts at -0.5 m, above 0 m' in str(notes[0].message)
        assert ('Bellhop/ReadEnvironmentBell.f90:88 for Bellhop'
                in str(notes[0].message))


def test_a_refusal_lists_six_frequencies_and_elides_the_middle_of_more():
    from uacpy.models._band import frequencies_text
    assert frequencies_text([100.0, 156.66666, 200.0, 250.0, 300.0, 400.0]) \
        == "[100, 156.7, 200, 250, 300, 400] Hz"
    assert frequencies_text(np.linspace(150.0, 250.0, 7)) == \
        "[150, 166.7, 183.3, …, 216.7, 233.3, 250] Hz"


@pytest.mark.requires_binary
class TestTheBandIsResolvedOnceWithItsNotice:
    """Stage 3 resolves the frequency grid once, as
    :class:`~uacpy.models._band.BandResolution`: the run records its
    frequencies and gives its notice, word for word, on the modes the
    engine announces — never from ``validate_inputs``, and never on a mode
    the engine does not announce (Bellhop's TIME_SERIES labels its trace
    with the grid)."""

    @staticmethod
    def _pulse():
        fs = 4000.0
        t = np.arange(400) / fs
        return np.hanning(t.size) * np.sin(2 * np.pi * 100.0 * t), fs

    def _said(self, call, *args, **kwargs):
        with recorded_warnings() as caught:
            out = call(*args, **kwargs)
        return out, [str(w.message) for w in caught]

    def test_an_announced_band_gives_its_notice_once(self):
        """``output_duration`` unset: the grid is the pulse's, padded to
        the record that holds the 1 km arrivals, and the notice states that
        record (``models._band.arrivals_record_notice``)."""
        from uacpy.models import Scooter
        from uacpy.models._band import (
            arrivals_record, arrivals_record_notice, pad_waveform_to_duration,
            time_series_band)
        pulse, fs = self._pulse()
        model = Scooter(verbose=False)
        env, src, rcv = Environment(bathymetry=100.0, ssp=1500.0), \
            Source(depths=50.0, frequencies=100.0), \
            Receiver(depths=[50.0], ranges=[1000.0])
        settings, said = self._said(
            model.run_settings, env, src, rcv,
            run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
            sample_rate=fs)
        expected_grid = time_series_band(
            pad_waveform_to_duration(pulse, fs, settings.time.output_duration),
            fs, model_name='Scooter', record_chosen=True)
        np.testing.assert_array_equal(settings.frequencies,
                                      expected_grid.frequencies)
        expected = arrivals_record_notice('Scooter', arrivals_record(
            # np.hanning ends on a zero: the pulse lasts 399 samples.
            [1000.0], 399 / fs, 0.0,
            c_max=settings.waveguide.c_max, c_min=settings.waveguide.c_min),
            settings.frequencies)
        assert said.count(expected) == 1, said
        _, quiet = self._said(
            model.validate_inputs, env, src, rcv,
            run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
            sample_rate=fs)
        assert expected not in quiet, quiet

    @pytest.mark.parametrize('grows', [False, True])
    def test_a_record_growing_past_its_passes_is_said(
            self, monkeypatch, grows):
        """The record is sized again on the band it derives at most
        ``_RECORD_SIZING_PASSES`` times; one whose estimate still exceeds
        the last record then says so in the record notice, and a settled
        one does not (here an estimate that doubles with every pass)."""
        import uacpy.models.base as base_module
        from uacpy.models import Scooter
        real = base_module.arrivals_record
        calls = []

        def growing(*args, **kwargs):
            record = real(*args, **kwargs)
            calls.append(record)
            return (record._replace(duration=record.duration
                                    * 2.0 ** len(calls))
                    if grows else record)

        monkeypatch.setattr(base_module, 'arrivals_record', growing)
        pulse, fs = self._pulse()
        _, said = self._said(
            Scooter(verbose=False).run_settings,
            Environment(bathymetry=100.0, ssp=1500.0),
            Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[50.0], ranges=[1000.0]),
            run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
            sample_rate=fs)
        unsettled = [m for m in said if 'grew with its band on each of the '
                     f'{base_module._RECORD_SIZING_PASSES} passes' in m]
        assert bool(unsettled) is grows, said

    def test_a_mode_the_engine_does_not_announce_says_nothing(self):
        pulse, fs = self._pulse()
        env, src, rcv = Environment(bathymetry=100.0, ssp=1500.0), \
            Source(depths=50.0, frequencies=100.0), \
            Receiver(depths=[50.0], ranges=[1000.0])
        _, said = self._said(
            Bellhop(verbose=False).run_settings, env, src, rcv,
            run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
            sample_rate=fs)
        assert not [m for m in said if 'auto-derived' in m], said


# ── the validate_inputs funnel: geometry, frequency, depth and surface guards ──

def _guard_rcv():
    return uacpy.Receiver(depths=[50.0], ranges=[1000.0])


def _field_model_params():
    """Field-computing wrappers, one param each with the markers of the
    installs its registry entry declares (their constructors resolve the
    executable)."""
    from uacpy.models.kraken import Kraken
    from uacpy.models.oases import OAST
    params = []
    for cls in (Bellhop, Kraken, Scooter, RAM, OAST):
        marks = [getattr(pytest.mark, f'requires_{install}')
                 for install in engine_entry(cls.__name__).requires]
        params.append(pytest.param(cls, id=cls.__name__, marks=marks))
    return params


def _model_mode_params(entries):
    """(model class, run mode) pytest params carrying the binary marks.

    Constructing any model resolves (and existence-checks) its binary, so
    every param carries ``requires_binary``; the OASES family adds
    ``requires_oases``.
    """
    from uacpy.models.bellhop import Bellhop
    from uacpy.models.bounce import Bounce
    from uacpy.models.kraken import Kraken
    from uacpy.models.oases import OAST, OASN, OASP, OASR, OASS, OASSP
    from uacpy.models.ram import RAM
    from uacpy.models.scooter import Scooter
    from uacpy.models.sparc import SPARC
    classes = {cls.__name__: cls for cls in (
        Bellhop, Bounce, Kraken, OAST, OASN, OASP, OASR, OASS, OASSP,
        RAM, Scooter, SPARC)}
    params = []
    for name, mode in entries:
        marks = [pytest.mark.requires_binary]
        if name.startswith('OAS'):
            marks.append(pytest.mark.requires_oases)
        ctor = classes[name]
        if name in ('OASS', 'OASSP'):
            # Both require the roughness correlation length at construction;
            # without it the ctor guard fires before the guards under test.
            ctor = functools.partial(ctor, correlation_length=10.0)
        mode_tag = '' if mode is None else f'-{mode.name}'
        params.append(pytest.param(ctor, mode,
                                   id=f'{name}{mode_tag}', marks=marks))
    return params


def _guard_env():
    """Scalar Pekeris env with geoacoustic half-space (RAM's own
    validate_inputs refuses vacuum/rigid/tabulated bottoms)."""
    return make_pekeris(name='guards', density=1.7)


def _guard_env_for(model_cls):
    """:func:`_guard_env`, with a rough seabed for OASS and OASSP: both
    refuse a smooth one in their checking stage, since the mean field would
    write an empty ``.rhs``; and a rigid floor for SPARC, whose checking
    stage refuses a half-space (its deck carries only vacuum and rigid
    bottoms)."""
    # OASS/OASSP arrive as partials carrying their correlation_length.
    name = getattr(model_cls, 'func', model_cls).__name__
    if name == 'SPARC':
        return uacpy.Environment(
            name='guards-rigid', bathymetry=100.0, ssp=1500.0,
            bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
    if name not in ('OASS', 'OASSP'):
        return _guard_env()
    return uacpy.Environment(
        name='guards-rough', bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(acoustic_type='half-space',
                                        sound_speed=1700.0, density=1.7,
                                        attenuation=0.5, roughness=0.5))


@pytest.mark.requires_binary  # constructs a model (resolves its binary)
def test_per_range_receiver_below_shoaling_seafloor():
    bellhop = Bellhop()
    env = Environment(
        bathymetry=[(0.0, 200.0), (10_000.0, 50.0)],
        ssp=1500.0,
    )
    src = uacpy.Source(depths=10.0, frequencies=100.0)
    rcv = uacpy.Receiver(
        depths=np.array([100.0]),
        ranges=np.array([1000.0, 5000.0, 9000.0]),
    )
    with recorded_warnings() as caught:
        bellhop.validate_inputs(env, src, rcv, run_mode=uacpy.RunMode.COHERENT_TL)
    msgs = [str(w.message) for w in caught]
    assert any("below the local seafloor" in m for m in msgs)


@pytest.mark.requires_binary  # constructs a model (resolves its binary)
def test_per_range_receiver_check_passes_when_under_seafloor():
    bellhop = Bellhop()
    env = Environment(
        bathymetry=[(0.0, 200.0), (10_000.0, 50.0)],
        ssp=1500.0,
    )
    src = uacpy.Source(depths=10.0, frequencies=100.0)
    rcv = uacpy.Receiver(
        depths=np.array([30.0]),
        ranges=np.array([1000.0, 5000.0, 9000.0]),
    )
    bellhop.validate_inputs(env, src, rcv, run_mode=uacpy.RunMode.COHERENT_TL)


@pytest.mark.requires_binary  # constructs a model (resolves its binary)
@pytest.mark.parametrize('run_mode', [None, 'coherent_tl'])
def test_validate_inputs_resolves_the_default_and_string_run_mode(run_mode):
    """``validate_inputs`` resolves ``run_mode`` as ``run()`` does: the
    value string checks as ``COHERENT_TL`` and refuses a two-frequency
    Source, which the default ``None`` runs BROADBAND; one frequency passes
    on both."""
    bellhop = Bellhop()
    env = Environment(bathymetry=100.0, ssp=1500.0)
    rcv = uacpy.Receiver(depths=[30.0], ranges=[1000.0])
    two = uacpy.Source(depths=10.0, frequencies=[100.0, 200.0])
    if run_mode is None:
        bellhop.validate_inputs(env, two, rcv)
    else:
        with pytest.raises(ConfigurationError,
                           match='single source frequency'):
            bellhop.validate_inputs(env, two, rcv, run_mode=run_mode)
    bellhop.validate_inputs(
        env, uacpy.Source(depths=10.0, frequencies=100.0), rcv,
        run_mode=run_mode)


@pytest.mark.requires_binary  # constructs a model (resolves its binary)
def test_warn_when_receiver_overruns_bathymetry():
    bellhop = Bellhop()
    env = Environment(
        bathymetry=[(0.0, 100.0), (5_000.0, 200.0)],
        ssp=1500.0,
    )
    src = uacpy.Source(depths=10.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]),
                         ranges=np.array([8_000.0]))
    with recorded_warnings() as caught:
        bellhop.validate_inputs(env, src, rcv, run_mode=uacpy.RunMode.COHERENT_TL)
    msgs = [str(w.message) for w in caught]
    assert any("env.bathymetry" in m and "constant-extrapolated" in m for m in msgs)


@pytest.mark.requires_binary  # constructs a model (resolves its binary)
def test_warn_when_receiver_overruns_ssp_ranges():
    bellhop = Bellhop()
    ssp = SoundSpeedProfile.from_2d(
        depths=np.array([0.0, 100.0]),
        ranges=np.array([0.0, 2_000.0]),
        matrix=np.array([[1500.0, 1495.0], [1480.0, 1475.0]])
    )
    env = Environment(bathymetry=100.0, ssp=ssp)
    src = uacpy.Source(depths=10.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]),
                         ranges=np.array([5_000.0]))
    with recorded_warnings() as caught:
        bellhop.validate_inputs(env, src, rcv, run_mode=uacpy.RunMode.COHERENT_TL)
    msgs = [str(w.message) for w in caught]
    assert any("env.ssp.ranges" in m for m in msgs)


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('Bellhop', uacpy.RunMode.COHERENT_TL),
    ('Kraken', uacpy.RunMode.COHERENT_TL),
    ('Kraken', uacpy.RunMode.MODES),
    ('Scooter', uacpy.RunMode.COHERENT_TL),
    ('RAM', uacpy.RunMode.COHERENT_TL),
    ('OASP', uacpy.RunMode.COHERENT_TL),
]))
def test_single_frequency_mode_refuses_multi_frequency_source(model_cls,
                                                              mode):
    """A multi-frequency Source passed to a mode in
    ``spec.traits.single_frequency_modes`` raises, pointing at BROADBAND/TIME_SERIES.

    Not covered here because the base guard genuinely does not apply:
    SPARC (TIME_SERIES only), Bounce (REFLECTION stays out of the set;
    its own run()-level guard is pinned below) and OASR/OASN/OASS/OASSP,
    whose modes (REFLECTION/COVARIANCE/REPLICA/REVERBERATION/BROADBAND)
    sweep multiple frequencies by design. OAST is refused by the same rule
    but phrases it itself (``_multi_frequency_refusal`` names OASP, since
    it has no BROADBAND mode): ``test_oases.py::TestOastRefusesAFrequencySweep``.
    """
    src = uacpy.Source(depths=10.0, frequencies=[100.0, 200.0])
    with pytest.raises(ConfigurationError, match='single source frequency'):
        model_cls().validate_inputs(_guard_env(), src, _guard_rcv(),
                                    run_mode=mode)


@pytest.mark.requires_binary  # constructs Bounce (resolves its binary)
def test_bounce_run_refuses_multi_frequency_source():
    """``RunMode.REFLECTION`` stays out of the single-frequency modes (OASR
    does sweep), so Bounce guards multi-frequency itself in ``run()`` — with
    its own message, before any deck is written."""
    from uacpy.models.bounce import Bounce
    src = uacpy.Source(depths=10.0, frequencies=[100.0, 200.0])
    with pytest.raises(ConfigurationError,
                       match='reflection coefficient at one'):
        Bounce().run(_guard_env(), src, _guard_rcv())


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('OASN', uacpy.RunMode.COVARIANCE),
    ('OASN', uacpy.RunMode.REPLICA),
    ('OASS', uacpy.RunMode.REVERBERATION), ('OASS', uacpy.RunMode.COVARIANCE),
]))
def test_multi_depth_source_refused_in_a_non_field_mode(model_cls, mode):
    """Reflection tables and array products have no per-source linear sum
    (Kraken's mode set needs none), so a multi-depth Source in one of these
    modes raises
    'single source depth' from ``_validate_geometry`` and names the field
    modes that do stack. Bellhop declares ``multi_source_depth`` and is
    excluded; a REFLECTION run reads no source geometry
    (:func:`test_a_reflection_run_checks_no_geometry`)."""
    src = uacpy.Source(depths=[10.0, 20.0], frequencies=100.0)
    with pytest.raises(ConfigurationError) as excinfo:
        model_cls().validate_inputs(_guard_env(), src, _guard_rcv(),
                                    run_mode=mode)
    assert excinfo.value.code == 'source.multiple_depths'
    assert mode.name in str(excinfo.value)


@pytest.mark.requires_binary  # constructs the reflection engines
@pytest.mark.parametrize('name', ['Bounce', 'OASR'])
def test_a_reflection_run_checks_no_geometry(name):
    """A plane-wave reflection coefficient reads no source or receiver
    geometry (BOUNCE never calls ReadSzRz; OASR reads only the
    frequencies), so both reflection engines take the same Source a field
    engine takes — two depths, a depth below the seafloor, a beam pattern
    — and the run makes one table."""
    import uacpy.models as models
    cls = getattr(models, name)
    pattern = np.array([[-90.0, -30.0], [0.0, 0.0], [90.0, -30.0]])
    for src in (uacpy.Source(depths=[20.0, 50.0], frequencies=100.0),
                uacpy.Source(depths=[200.0], frequencies=100.0),
                uacpy.Source(depths=[20.0], frequencies=100.0,
                             beam_pattern=pattern)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings = cls().run_settings(_guard_env(), src, _guard_rcv(),
                                          run_mode=uacpy.RunMode.REFLECTION)
        assert settings.depth_loop in ('engine', 'single')


def test_a_rectangular_grid_over_a_slope_logs_its_buried_cells(capsys):
    """Seafloor 50 / 100 / 150 m: 80 and 120 m sit below it at 0 m, 120 m
    at 1 km — three points, but every range keeps a receiver in the water,
    so the grid is drawn as asked and the count is an info line."""
    from uacpy.models._checks import check_per_range_receiver_depth
    env = uacpy.Environment(bathymetry=[(0.0, 50.0), (2000.0, 150.0)],
                            bottom='sand')
    receiver = uacpy.Receiver(depths=[40.0, 80.0, 120.0],
                              ranges=[0.0, 1000.0, 2000.0])
    with recorded_warnings() as record:
        check_per_range_receiver_depth('Kraken', env, receiver,
                                       paired=False, verbose='info')
    assert record == []
    assert ('3 receiver point(s) sit below the local seafloor'
            in capsys.readouterr().out)


@pytest.mark.parametrize('shallowest, warns', [(50.0, False), (50.1, True)])
def test_a_range_with_every_receiver_under_the_seafloor_warns(shallowest,
                                                              warns):
    """The 0 m column is buried once its shallowest receiver passes the 50 m
    seafloor there; the deeper columns keep receivers in the water."""
    from uacpy.models._checks import check_per_range_receiver_depth
    env = uacpy.Environment(bathymetry=[(0.0, 50.0), (2000.0, 150.0)],
                            bottom='sand')
    receiver = uacpy.Receiver(depths=[shallowest, 120.0],
                              ranges=[0.0, 1000.0, 2000.0])
    with recorded_warnings() as record:
        check_per_range_receiver_depth('Kraken', env, receiver,
                                       paired=False)
    messages = [str(w.message) for w in record]
    if warns:
        (message,) = messages
        assert ('1 receiver range(s) lie entirely below the local seafloor, '
                'the first at range=0.0 m') in message
    else:
        assert messages == []


@pytest.mark.parametrize('first_depth, warns', [(0.0, False), (0.5, True)])
def test_a_profile_starting_under_the_surface_is_announced(first_depth,
                                                           warns):
    from uacpy.models._checks import warn_on_ssp_start
    env = uacpy.Environment(bathymetry=100.0, bottom='sand',
                            ssp=[(first_depth, 1500.0), (100.0, 1490.0)])
    with recorded_warnings() as record:
        warn_on_ssp_start('Kraken', env)
    messages = [str(w.message) for w in record]
    if warns:
        (message,) = messages
        assert 'starts at 0.5 m, not at the sea surface' in message
        assert '(1500 m/s) is held up to z = 0' in message
    else:
        assert messages == []


@pytest.mark.parametrize('first_range, warns', [(0.0, False), (0.5, True)])
def test_a_range_axis_starting_past_the_source_is_announced(first_range,
                                                            warns):
    from uacpy.models._checks import warn_on_range_coverage
    env = uacpy.Environment(
        bathymetry=[(first_range, 100.0), (5000.0, 200.0)], bottom='sand')
    receiver = uacpy.Receiver(depths=50.0, ranges=[1000.0, 5000.0])
    with recorded_warnings() as record:
        warn_on_range_coverage('Kraken', env, receiver)
    messages = [str(w.message) for w in record if 'past the source' in
                str(w.message)]
    if warns:
        (message,) = messages
        assert 'env.bathymetry starts at 0.5 m' in message
    else:
        assert messages == []


@pytest.mark.requires_binary  # constructs Kraken (resolves its binary)
@pytest.mark.parametrize('run_mode, refusal', [
    ('coherent_tl', None),
    (uacpy.RunMode.COHERENT_TL, None),
    ('COHERENT_TL', "'COHERENT_TL' is the name of RunMode.COHERENT_TL"),
    ('cohernt_tl', "run_mode='cohernt_tl' must be a RunMode member or its "
                   "string value"),
])
def test_a_run_mode_string_is_a_value_or_a_configuration_error(run_mode,
                                                               refusal):
    from uacpy.models import Kraken
    args = (_guard_env(), uacpy.Source(depths=25.0, frequencies=100.0),
            _guard_rcv())
    if refusal is None:
        Kraken().validate_inputs(*args, run_mode=run_mode)
    else:
        with pytest.raises(ConfigurationError, match=re.escape(refusal)):
            Kraken().validate_inputs(*args, run_mode=run_mode)


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('Kraken', None), ('Scooter', None), ('SPARC', None), ('RAM', None),
    ('OAST', None), ('OASP', None), ('OASSP', None),
    ('Kraken', uacpy.RunMode.BROADBAND), ('RAM', uacpy.RunMode.TIME_SERIES),
]))
def test_multi_depth_source_accepted_in_a_field_mode(model_cls, mode):
    """In a field mode ``run()`` splits the depths into one run each
    (``_stacking.run_per_source_depth``), so validation of the
    whole Source passes; the refusal above is the other side of the same
    ``_FIELD_MODES`` test."""
    src = uacpy.Source(depths=[10.0, 20.0], frequencies=100.0)
    kw = {}
    if mode == uacpy.RunMode.TIME_SERIES:
        # validate_inputs refuses a TIME_SERIES call without its pulse, as
        # run() does.
        kw = dict(source_waveform=np.hanning(40), sample_rate=400.0)
    model_cls().validate_inputs(_guard_env_for(model_cls), src, _guard_rcv(),
                                run_mode=mode, **kw)


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('Scooter', None), ('SPARC', None),
]))
def test_quad_interp_refused_before_launch(model_cls, mode):
    """``reject_unsupported_ssp_interp`` fires on the run() path right after
    ``validate_inputs`` — before any deck is written — because the shared AT
    reader (``misc/sspMod.f90:61-89``) has no 'Q' code; it is Bellhop-only.
    Kraken's equivalent guard is pinned in test_kraken.py."""
    src = uacpy.Source(depths=10.0, frequencies=100.0)
    # SPARC refuses a half-space bottom first, so it gets a rigid one.
    env = (_guard_env() if model_cls.__name__ != 'SPARC'
           else uacpy.Environment(
               name='guards-rigid', bathymetry=100.0, ssp=1500.0,
               bottom=uacpy.BoundaryProperties(acoustic_type='rigid')))
    with pytest.raises(UnsupportedFeatureError, match='Bellhop-only'):
        model_cls(interp_ssp='quad').run(env, src, _guard_rcv())


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('Kraken', uacpy.RunMode.COHERENT_TL),
    ('Scooter', uacpy.RunMode.COHERENT_TL),
    ('SPARC', uacpy.RunMode.TIME_SERIES),
    ('RAM', uacpy.RunMode.COHERENT_TL),
    ('OAST', uacpy.RunMode.COHERENT_TL),
    ('OASP', uacpy.RunMode.COHERENT_TL),
    ('OASN', uacpy.RunMode.COVARIANCE),
    ('OASS', uacpy.RunMode.REVERBERATION),
    ('OASSP', uacpy.RunMode.BROADBAND),
]))
def test_surface_source_warns_on_non_bellhop_field_models(model_cls, mode):
    """A source at exactly z=0 sits on the pressure-release surface, where
    the field is ~0: field-producing modes warn (base.py
    ``_validate_geometry``) rather than silently returning a degenerate
    result. Bellhop instead *raises* (its rays terminate on the boundary) —
    pinned in test_surface_source_warns_for_field_runs above."""
    src = uacpy.Source(depths=0.0, frequencies=100.0)
    with pytest.warns(UserWarning, match='pressure-release sea surface'):
        if model_cls is RAM:
            # RAM's validate_inputs resolves its grid too, and a source
            # above the first depth cell is refused there, as run() does.
            with pytest.raises(ConfigurationError,
                               match='shallower than one depth cell'):
                model_cls().validate_inputs(_guard_env(), src, _guard_rcv(),
                                            run_mode=mode)
            return
        # OASS's Block VIII range step divides by NR - 1, so its receiver
        # needs two ranges (refused in stage 2 otherwise).
        model = model_cls()
        rcv = (uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0])
               if type(model).__name__ == 'OASS' else _guard_rcv())
        model.validate_inputs(_guard_env_for(model_cls), src, rcv,
                              run_mode=mode)


@pytest.mark.parametrize('model_cls,mode', _model_mode_params([
    ('Kraken', uacpy.RunMode.MODES),
    ('OASR', uacpy.RunMode.REFLECTION),
    ('Bounce', uacpy.RunMode.REFLECTION),
]))
def test_surface_source_is_silent_for_modes_and_reflection(model_cls, mode):
    """Mode shapes and reflection coefficients propagate no source field, so
    the z=0 surface-source warning is suppressed for
    ``RunMode.MODES``/``RunMode.REFLECTION`` (and Bounce validates no
    geometry at all).

    Scoped to the surface-source phrase rather than erroring on every
    ``UserWarning``. The blanket form also caught the OASES licence notice,
    which ``PropagationModel`` deduplicates per PROCESS
    (``_WARNED_MODEL_PROVENANCE``, ``models/_notices.py``), so the OASR case passed
    only when some earlier test in the same worker had already consumed it —
    green under the full suite, red whenever the selection changed.
    """
    src = uacpy.Source(depths=0.0, frequencies=100.0)
    with recorded_warnings() as rec:
        model_cls().validate_inputs(_guard_env(), src, _guard_rcv(),
                                    run_mode=mode)
    assert [w for w in rec
            if 'pressure-release sea surface' in str(w.message)] == []


@pytest.mark.requires_binary  # constructs Kraken
@pytest.mark.parametrize('surface, warns', [
    ('vacuum', True), ('rigid', False)])
def test_surface_source_warns_only_under_a_pressure_release_surface(
        surface, warns):
    """p = 0 is forced at a pressure-release (vacuum) boundary, so a source
    at z = 0 under one warns; a rigid surface forces no such zero and the
    run says nothing."""
    env = uacpy.Environment(
        name='z0', bathymetry=100.0, ssp=1500.0,
        surface=uacpy.BoundaryProperties(acoustic_type=surface),
        bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                        attenuation=0.5))
    with recorded_warnings() as rec:
        Kraken().validate_inputs(env, uacpy.Source(depths=0.0,
                                                   frequencies=100.0),
                                 _guard_rcv(),
                                 run_mode=uacpy.RunMode.COHERENT_TL)
    said = [w for w in rec if 'pressure-release sea surface' in str(w.message)]
    assert bool(said) is warns


class TestAReceiverWhoseLargestRangeIsZeroIsRefusedBeforeTheDeck:
    """``PropagationModel._validate_geometry`` refuses a receiver whose
    ``range_max`` is 0 m on every field-computing wrapper with the same
    ``ConfigurationError``: a point source's field is singular on its own
    axis, so no engine can fill such a grid (RAM's grid chooser divided by
    the zero range step). The check sits in ``validate_inputs``, which every
    ``run`` calls before its work directory exists, so no deck is written.
    A mixed grid keeps one positive range and passes; the modes that read
    no receiver range (``MODES``, ``RAYS``, ``REFLECTION``, the OASN array
    products) accept an all-zero grid."""

    @staticmethod
    def _triple():
        env = uacpy.Environment(name='r0', bathymetry=100.0, ssp=1500.0)
        src = uacpy.Source(depths=50.0, frequencies=100.0)
        return env, src

    @pytest.mark.parametrize('model_cls', _field_model_params())
    def test_a_single_zero_range_raises_before_any_work_directory(
            self, model_cls, monkeypatch):
        env, src = self._triple()
        model = model_cls(verbose=False)

        def _no_deck(*a, **k):
            raise AssertionError("a work directory was created before the "
                                 "receiver-range check")
        monkeypatch.setattr(model, '_setup_file_manager', _no_deck)
        with recorded_warnings() as record:
            with pytest.raises(ConfigurationError,
                               match=r"largest range is 0 m"):
                model.run(env, src,
                          uacpy.Receiver(depths=[50.0], ranges=[0.0]))
        # The refusal is the whole answer: no NaN-column warning ahead of it.
        assert [str(w.message) for w in record] == []

    @pytest.mark.parametrize('model_cls', _field_model_params())
    def test_a_mixed_grid_with_one_positive_range_passes_validation(
            self, model_cls):
        env, src = self._triple()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model_cls(verbose=False).validate_inputs(
                env, src, uacpy.Receiver(depths=[50.0], ranges=[0.0, 1000.0]))

    @pytest.mark.requires_binary  # constructs Kraken (resolves its binary)
    def test_modes_accepts_an_all_zero_range_grid(self):
        from uacpy.models.kraken import Kraken
        from uacpy.core.run_settings import RunMode
        env, src = self._triple()
        Kraken(verbose=False).validate_inputs(
            env, src, uacpy.Receiver(depths=[50.0], ranges=[0.0]),
            run_mode=RunMode.MODES)


class TestAGridInsideOneWavelengthIsNamed:
    """Every field model warns when every receiver range lies within one
    wavelength of the source (the highest frequency of the run's band, the
    slowest water), where no far-field sum holds, and names metres as the
    unit: ranges typed in km land there at low frequency. A grid reaching
    past one wavelength is a real short-range run and is not flagged: 100 Hz
    in 1500 m/s water is 15 m, so 14.9 m warns and 15.1 m does not."""

    @staticmethod
    def _messages(model_cls, ranges, frequency=100.0, ssp=1500.0, **run):
        env = uacpy.Environment(name='near', bathymetry=100.0, ssp=ssp)
        src = uacpy.Source(depths=50.0, frequencies=frequency)
        with recorded_warnings() as record:
            try:
                model_cls(verbose=False).validate_inputs(
                    env, src, uacpy.Receiver(depths=[50.0], ranges=ranges),
                    **run)
            except ConfigurationError:
                # Scooter refuses a grid this short on its own (one
                # wavenumber sample); the warning has been given by then.
                pass
        return [str(w.message) for w in record
                if 'within one wavelength' in str(w.message)]

    @pytest.mark.parametrize('model_cls', _field_model_params())
    @pytest.mark.parametrize('farthest, warns', [(14.9, True), (15.1, False)])
    def test_the_boundary_is_one_wavelength(self, model_cls, farthest,
                                            warns):
        said = self._messages(model_cls, np.linspace(1.0, farthest, 5))
        assert bool(said) is warns, said
        if warns:
            assert 'Ranges are in metres' in said[0]

    @pytest.mark.requires_binary
    def test_ranges_typed_in_km_at_low_frequency_are_named(self):
        said = self._messages(Bellhop, np.linspace(0.5, 5.0, 10))
        assert len(said) == 1 and 'the farthest at 5 m' in said[0]

    @pytest.mark.requires_binary
    def test_a_frequency_typed_in_khz_is_named(self):
        # 0.2 Hz meant as 200 Hz: a 7.5 km wavelength past a 5 km grid.
        said = self._messages(Bellhop, np.linspace(100.0, 5000.0, 10),
                              frequency=0.2)
        assert len(said) == 1 and 'frequencies are in Hz' in said[0]

    @pytest.mark.requires_binary
    def test_the_highest_frequency_sets_the_wavelength(self):
        # A band to 400 Hz has a 3.75 m wavelength: 5 m is past it.
        from uacpy.core.run_settings import RunMode
        assert self._messages(Bellhop, np.linspace(1.0, 5.0, 5),
                              frequency=[100.0, 400.0],
                              run_mode=RunMode.BROADBAND) == []
        assert self._messages(Bellhop, np.linspace(1.0, 5.0, 5),
                              frequency=[100.0, 200.0],
                              run_mode=RunMode.BROADBAND)

    @pytest.mark.parametrize('farthest, warns', [(14.4, True), (14.6, False)])
    @pytest.mark.requires_binary
    def test_the_slowest_water_sets_the_wavelength(self, farthest, warns):
        # 1450-1550 m/s at 100 Hz: 14.5 m in the slowest water, 15.0 m in the
        # mean and 15.5 m in the fastest.
        said = self._messages(Bellhop, np.linspace(1.0, farthest, 5),
                              ssp=[(0.0, 1450.0), (100.0, 1550.0)])
        assert bool(said) is warns, said
        if warns:
            assert 'every receiver range lies within' in said[0]
            assert 'at 100 Hz in 1450 m/s water' in said[0]
