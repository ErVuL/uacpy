"""Model-source provenance must survive every derived-result operation.

``model_source`` drives the "Model: … " credit footnote every result plot
draws (:func:`_draw_result_credit`). Any helper that *derives* a new result
from an existing one — filtering rays/arrivals, IFFT-ing a spectrum,
synthesizing a time series, subsetting modes — has to carry it across, or the
derived result silently plots without attribution.
"""

import numpy as np
import pytest

from uacpy.core.exceptions import ConfigurationError

import uacpy
from uacpy.core.results import (Arrivals, Field, Modes, PhaseReference, Rays,
                                 SoundSpeeds)
from uacpy.models.provenance import MODEL_PROVENANCE, model_provenance

_SRC = model_provenance('acoustics_toolbox')
_FREQS = np.linspace(100.0, 300.0, 32)


def _broadband():
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((1, 1, _FREQS.size))
            + 1j * rng.standard_normal((1, 1, _FREQS.size)))
    return Field(
        data=data,
        coords={'depth': np.array([25.0]), 'range': np.array([1000.0]),
                'frequency': _FREQS},
        model='Synthetic', source_depths=np.array([5.0]), frequencies=_FREQS,
        phase_reference=PhaseReference.TRAVELLING_WAVE,
        model_source=_SRC, run_mode='broadband',
        speeds=SoundSpeeds(surface=1500.0),
    )


def _rays():
    return Rays(
        rays=[{'r': np.linspace(0, 2000, 50),
               'z': 50 + 10 * np.sin(np.linspace(0, 5, 50)),
               'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0},
              {'r': np.linspace(0, 2000, 50),
               'z': 50 + 20 * np.cos(np.linspace(0, 6, 50)),
               'launch_angle_deg': 3.0, 'n_top_bounces': 1, 'n_bot_bounces': 1}],
        receiver_depths=np.array([50.0]), receiver_ranges=np.array([2000.0]),
        source_depths=np.array([10.0]), model='Bellhop', model_source=_SRC,
    )


def _arrivals():
    mk = lambda d, a, tb, bb: {                                  # noqa: E731
        'delay': d, 'amplitude': a, 'phase': 0.0,
        'n_top_bounces': tb, 'n_bot_bounces': bb, 'source_angle_deg': 0,
        'receiver_angle_deg': 0, 'kind': 'direct' if not (tb or bb) else 'both',
        'src_idx': 0, 'depth_idx': 0, 'range_idx': 0}
    return Arrivals(
        arrivals=[mk(0.5, 1.0, 0, 0), mk(0.7, 0.4, 1, 1)],
        receiver_depths=np.array([50.0]), receiver_ranges=np.array([2000.0]),
        source_depths=np.array([10.0]), model='Bellhop', model_source=_SRC,
    )


def _modes():
    depths = np.linspace(0, 100, 25)
    phi = np.stack([np.sin((m + 1) * np.pi * depths / 100.0)
                    for m in range(4)], axis=1)
    k = np.array([np.sqrt((2 * np.pi * 100 / 1500) ** 2
                          - ((m + 1) * np.pi / 100.0) ** 2 + 0j)
                  for m in range(4)])
    return Modes(k=k, phi=phi, depths=depths, model='Kraken',
                 frequencies=100.0, model_source=_SRC)


# ── derived results keep the model source ───────────────────────────────────

def test_rays_filter_keeps_model_source():
    r = _rays()
    assert r.filter_by_bounces(kind='direct').model_source is _SRC
    assert r.top_n_by_miss(1).model_source is _SRC
    assert r.truncate_at_receiver().model_source is _SRC


def test_arrivals_filter_keeps_model_source():
    a = _arrivals()
    assert a.filter_by_bounces(kind='direct').model_source is _SRC
    assert a.top_n_by_amplitude(1).model_source is _SRC


def test_ifft_trace_keeps_model_source():
    assert _broadband().to_time_trace(
        sample_rate=4000.0).model_source is _SRC


def test_synthesized_time_series_keeps_model_source():
    wf = np.zeros(64); wf[:8] = 1.0
    ts = _broadband().synthesize_time_series(source_waveform=wf,
                                             sample_rate=4000.0)
    assert ts.model_source is _SRC


def test_modes_derivations_keep_model_source():
    m = _modes()
    assert m.first_n(2).model_source is _SRC
    assert m.with_attenuation(0.1, sound_speed_z=1500.0).model_source is _SRC
    field = m.modal_pressure_field(
        source_depth=25.0, receiver_depths=np.linspace(5, 95, 6),
        ranges=np.linspace(100, 2000, 8))
    assert field.model_source is _SRC


# ── the derived result still renders its credit ─────────────────────────────

def _credits(fig):
    return [t.get_text() for t in fig.texts if 'Model' in t.get_text()]


def test_filtered_rays_plot_shows_credit():
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
    fig, _ = _rays().top_n_by_miss(1).plot(env=env)
    assert _credits(fig)


def test_filtered_arrivals_plot_shows_credit():
    fig, _ = _arrivals().top_n_by_amplitude(1).plot()
    assert _credits(fig)


# ── plotters that take a single result still draw the credit ────────────────

def _se_field(kind='signal_excess'):
    d = np.linspace(5, 95, 8)
    r = np.linspace(100, 5000, 12)
    return Field(
        data=np.tile(np.linspace(20.0, -20.0, 12), (8, 1)),
        coords={'depth': d, 'range': r},
        model='Synthetic', frequencies=100.0, model_source=_SRC,
        kind=kind,
    )


def test_plot_signal_excess_shows_credit():
    fig, _ = uacpy.plot.plot_signal_excess(_se_field())
    assert _credits(fig)


def test_plot_detection_probability_shows_credit():
    pd = _se_field(kind='probability_of_detection')
    pd.data = np.clip(pd.data / 40.0 + 0.5, 0.0, 1.0)
    fig, _ = uacpy.plot.plot_detection_probability(pd)
    assert _credits(fig)


# ── the identity surface itself ──────────────────────────────────────────────

_ID_FIELDS = ('model', 'backend', 'source_depths', 'frequencies',
              'phase_reference', 'model_source', 'model_source_id',
              'run_mode', 'source_level_dB', 'source_weights', 'metadata',
              'run_settings')


def test_id_kwargs_lives_on_result_and_covers_every_identity_field():
    """``id_kwargs`` is defined once on ``Result``, so a field added to
    ``Result.__init__`` reaches every derived-result spawn path at once."""
    from uacpy.core.results import Result
    assert 'id_kwargs' in vars(Result)
    for cls in (Field, Modes, Rays, Arrivals):
        assert 'id_kwargs' not in vars(cls), f"{cls.__name__} re-declares it"
    assert set(_broadband().id_kwargs()) == set(_ID_FIELDS)


@pytest.mark.parametrize('spawn', [
    lambda: _rays().filter(lambda r: True),
    lambda: _arrivals().filter(lambda a: True),
    lambda: _broadband().at(depth=25.0),
    lambda: _modes().first_n(1),
])
def test_every_spawn_path_carries_the_whole_identity_surface(spawn):
    derived = spawn()
    assert derived.model_source is _SRC
    assert derived.phase_reference is not None or derived.model
    assert set(derived.id_kwargs()) == set(_ID_FIELDS)


def test_derived_fields_keep_the_run_mode_of_their_run():
    from uacpy.core.run_settings import RunMode
    H = _broadband()
    wf = np.zeros(64)
    wf[0] = 1.0
    for derived in (H.at(depth=25.0), H.to_time_trace(sample_rate=4000.0),
                    H.synthesize_time_series(source_waveform=wf,
                                             sample_rate=4000.0)):
        assert derived.run_mode == RunMode.BROADBAND


def test_run_mode_survives_savez_and_xarray_round_trips(tmp_path):
    from uacpy.core.run_settings import RunMode
    H = _broadband()
    path = tmp_path / 'h.npz'
    np.savez(path, **H.to_dict())
    back = Field.from_dict(dict(np.load(path, allow_pickle=True)))
    assert back.run_mode == RunMode.BROADBAND
    xr = pytest.importorskip('xarray')
    assert isinstance(H.to_xarray(), xr.DataArray)
    assert Field.from_xarray(H.to_xarray()).run_mode == RunMode.BROADBAND


def test_a_run_mode_that_is_not_a_string_is_refused():
    with pytest.raises(ConfigurationError, match='run_mode'):
        Field(data=np.ones((1, 1)), coords={'depth': np.array([1.0]),
                                            'range': np.array([1.0])},
              run_mode=3)


def test_a_synthesised_trace_carries_its_models_identity_once():
    """``to_time_trace`` and ``synthesize_time_series`` produce p(t) from an
    H(f): the trace's identity ``model`` is the H(f)'s, and no metadata key
    repeats it."""
    H = _broadband()
    wf = np.zeros(64)
    wf[0] = 1.0
    ts = H.synthesize_time_series(source_waveform=wf, sample_rate=4000.0)
    trace = H.to_time_trace(sample_rate=4000.0)
    for synthesised in (ts, trace):
        assert synthesised.model == H.model
        assert 'source_model' not in synthesised.metadata


class TestModelProvenanceLookup:
    """``model_source`` maps an id to its catalogue entry, keeps the
    None-if-unset convention, and refuses an unknown id with a
    :class:`ConfigurationError` that names it and the catalogued ids."""

    def test_none_returns_none(self):
        assert model_provenance(None) is None

    def test_each_catalogued_id_returns_its_entry(self):
        for source_id, entry in MODEL_PROVENANCE.items():
            assert model_provenance(source_id) is entry

    def test_an_unknown_id_is_a_configuration_error_naming_the_ids(self):
        with pytest.raises(ConfigurationError,
                           match='Unknown model source id') as excinfo:
            model_provenance('not_a_catalogued_engine')
        message = str(excinfo.value)
        assert 'not_a_catalogued_engine' in message
        for source_id in MODEL_PROVENANCE:
            assert source_id in message


class TestBellhopCreditsTheBinaryThatRan:
    """``Bellhop`` auto-selects CUDA > C++ > Fortran, and the C++/CUDA ports
    are a separate codebase under a separate copyright holder (UC Regents /
    Scripps MPL, ``third_party/bellhopcuda/README.md``) from the Acoustics
    Toolbox Fortran. The credit follows the engine that resolved, so
    ``result.backend`` and ``result.model_source`` never disagree about which
    binary produced the numbers.
    """

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('version,expected_id', [
        ('fortran', 'acoustics_toolbox'),
        ('cxx', 'bellhopcxx'),
        ('cuda', 'bellhopcxx'),
    ])
    def test_each_engine_is_credited_to_its_own_catalogue_entry(
            self, version, expected_id):
        model = uacpy.Bellhop(verbose=False, backend=version)
        if model._resolved_backend != version:
            pytest.skip(f"the {version} binary is not built on this machine")
        assert model.model_source.id == expected_id

    @pytest.mark.parametrize('model,backend,credit', [
        ('Bellhop', 'cuda', 'Bellhop (cuda) — '),
        ('Bellhop', 'fortran', 'Bellhop (fortran) — '),
        ('Kraken', 'krakenc', 'Kraken (krakenc) — '),
        ('Kraken', 'kraken', 'Kraken — '),
    ])
    def test_the_figure_credit_names_the_backend_that_ran(
            self, model, backend, credit):
        """``result.backend`` joins the model's name in the footnote unless
        it is that name."""
        import matplotlib.pyplot as plt
        field = Field(data=np.ones((4, 5), complex),
                      coords={'depth': np.linspace(10.0, 40.0, 4),
                              'range': np.linspace(100.0, 500.0, 5)},
                      kind='pressure', unit='Pa', model=model,
                      backend=backend, frequencies=200.0,
                      model_source=model_provenance('acoustics_toolbox'))
        fig, _ = field.plot()
        try:
            assert [t for t in _credits(fig) if credit in t]
        finally:
            plt.close(fig)

    def test_the_ported_engines_do_not_carry_porters_authorship(self):
        """The two entries name different people, so crediting the wrong one
        is visible rather than cosmetic."""
        toolbox = model_provenance('acoustics_toolbox')
        port = model_provenance('bellhopcxx')
        assert 'Porter' in toolbox.authors
        assert 'Porter' not in port.authors
        assert 'Scripps' in port.authors
        # The port is GPL like the Fortran, so nothing about the licence
        # obligation changes with the credit — only the attribution.
        assert port.license == toolbox.license


class TestTheQuantityIsAttributesNotMetadata:
    """``kind`` and ``unit`` are the Field's own attributes, whatever model
    produced it: they are not metadata, so ``list_metadata()`` does not list
    them, and the OASS sign convention is stated on the quantity registry.
    """

    @staticmethod
    def _field(model, kind, unit):
        return Field(
            data=np.ones((1, 1)),
            coords={'depth': np.array([25.0]), 'range': np.array([1000.0])},
            model=model, frequencies=100.0,
            kind=kind, unit=unit,
        )

    @pytest.mark.parametrize('model,kind,unit', [
        ('RAM', 'pressure', 'dB'),
        ('Bellhop', 'probability_of_detection', '1'),
        ('OASS', 'reverberation', 'dB'),
    ])
    def test_both_are_attributes_and_neither_is_metadata(self, model, kind,
                                                         unit):
        field = self._field(model, kind, unit)
        assert (field.kind, field.unit) == (kind, unit)
        described = field.list_metadata()
        assert not set(described) & {'kind', 'unit', 'coherent'}

    def test_the_oass_sign_convention_is_on_the_quantity_registry(self):
        from uacpy.core.results import quantities
        assert 'oassun26.f:853-858' in quantities.__doc__


@pytest.mark.requires_binary
class TestEveryRunStampsItsRunMode:
    """``PropagationModel.run`` records the mode it ran on every result it
    returns, every slab of a stack included, whatever the storage."""

    @staticmethod
    def _case(depths=50.0):
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
        src = uacpy.Source(depths=depths, frequencies=100.0)
        rcv = uacpy.Receiver(depths=np.array([20.0, 50.0]),
                             ranges=np.array([1000.0, 2000.0]))
        return env, src, rcv

    @pytest.mark.parametrize('run_mode', ['coherent_tl', 'incoherent_tl',
                                          'modes'])
    def test_kraken(self, run_mode):
        from uacpy.core.run_settings import RunMode
        r = uacpy.Kraken(verbose=False).run(*self._case(), run_mode=run_mode)
        assert r.run_mode is RunMode(run_mode)

    def test_default_mode_and_a_field_over_source_depths(self):
        from uacpy.core.run_settings import RunMode
        field = uacpy.Scooter(verbose=False).run(*self._case([30.0, 60.0]))
        assert list(field.coords)[0] == 'source_depth'
        assert field.run_mode is RunMode.COHERENT_TL
        assert field.isel(source_depth=1).run_mode is RunMode.COHERENT_TL


class TestTheEngineIdTravelsThroughAFile:
    """``result.model_source_id`` is the engine id — the attached record's,
    else the one read from a file — and a tuple of ids for a result derived
    from several models. A NetCDF save writes it, a reload reads it back as
    the attribute (not metadata), a second save keeps it, and the reloaded
    result's figure credits the engine by it."""

    @staticmethod
    def _tl(model, source_id, level):
        return Field(data=np.full((2, 3), level),
                     coords={'depth': np.array([10.0, 20.0]),
                             'range': np.array([100.0, 200.0, 300.0])},
                     unit='dB', model=model, frequencies=100.0,
                     model_source=model_provenance(source_id))

    @staticmethod
    def _through_a_file(result, tmp_path, name):
        path = tmp_path / f'{name}.nc'
        result.to_netcdf(path)
        return type(result).from_netcdf(path)

    def test_a_field_keeps_its_engine_and_credit_through_two_saves(
            self, tmp_path):
        pytest.importorskip('xarray')
        kraken = self._tl('Kraken', 'acoustics_toolbox', 60.0)
        assert kraken.model_source_id == 'acoustics_toolbox'
        back = self._through_a_file(kraken, tmp_path, 'one')
        assert back.model_source is None
        assert back.model_source_id == 'acoustics_toolbox'
        assert 'model_source_id' not in back.metadata
        twice = self._through_a_file(back, tmp_path, 'two')
        assert twice.model_source_id == 'acoustics_toolbox'
        # Derived results and the dict export keep the id too.
        assert back.at(depth=10.0).model_source_id == 'acoustics_toolbox'
        np.savez(tmp_path / 'b.npz', **back.to_dict())
        with np.load(tmp_path / 'b.npz', allow_pickle=True) as saved:
            assert (Field.from_dict(dict(saved)).model_source_id
                    == 'acoustics_toolbox')
        fig, _ = back.plot()
        try:
            assert 'Kraken — Michael B. Porter' in ' '.join(_credits(fig))
        finally:
            import matplotlib.pyplot as plt
            plt.close(fig)

    def test_modes_keep_their_engine_through_a_file(self, tmp_path):
        pytest.importorskip('xarray')
        back = self._through_a_file(_modes(), tmp_path, 'modes')
        assert back.model_source is None
        assert back.model_source_id == 'acoustics_toolbox'

    def test_a_difference_keeps_both_engines_through_a_file(self, tmp_path):
        pytest.importorskip('xarray')
        d = uacpy.metrics.tl_difference(self._tl('Kraken', 'acoustics_toolbox',
                                                 60.0),
                                        self._tl('RAM', 'collins_ram', 63.0))
        assert d.model_source_id == ('acoustics_toolbox', 'collins_ram')
        back = self._through_a_file(d, tmp_path, 'diff')
        assert back.model_source_id == ('acoustics_toolbox', 'collins_ram')
        fig, _ = back.plot()
        try:
            credit = ' '.join(_credits(fig))
            for source_id in ('acoustics_toolbox', 'collins_ram'):
                record = model_provenance(source_id)
                assert f"{record.name} — {record.attribution}" in credit
        finally:
            import matplotlib.pyplot as plt
            plt.close(fig)

    def test_a_figure_credits_an_uncatalogued_id_by_itself(self):
        """core.results cannot read the catalogue, so any id is kept; the
        credit resolves a catalogued one to its record and names any other
        by the id itself, never raising."""
        import matplotlib.pyplot as plt

        def credit(source_id):
            field = Field(data=np.full((2, 3), 60.0),
                          coords={'depth': np.array([10.0, 20.0]),
                                  'range': np.array([100.0, 200.0, 300.0])},
                          unit='dB', model='Kraken', model_source_id=source_id)
            fig, _ = field.plot()
            try:
                return ' '.join(_credits(fig))
            finally:
                plt.close(fig)

        assert 'Kraken — Michael B. Porter' in credit('acoustics_toolbox')
        assert 'Model: my_engine' in credit('my_engine')
        both = credit(('acoustics_toolbox', 'my_engine'))
        assert 'Acoustics Toolbox — Michael B. Porter' in both
        assert 'my_engine' in both

    def test_the_id_is_read_only_and_must_agree_with_the_record(self):
        kraken = self._tl('Kraken', 'acoustics_toolbox', 60.0)
        with pytest.raises(AttributeError, match="model_source_id"):
            kraken.model_source_id = 'collins_ram'
        with pytest.raises(ConfigurationError,
                           match="model_source_id='collins_ram' contradicts "
                                 "the model_source"):
            Field(data=np.zeros((1, 1)),
                  coords={'depth': np.array([1.0]),
                          'range': np.array([1.0])},
                  unit='dB', model_source=_SRC, model_source_id='collins_ram')
        with pytest.raises(ConfigurationError, match="must be an engine id"):
            Field(data=np.zeros((1, 1)),
                  coords={'depth': np.array([1.0]),
                          'range': np.array([1.0])},
                  unit='dB', model_source_id=3)
