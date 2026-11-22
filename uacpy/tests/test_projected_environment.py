"""``PropagationModel.projected_environment``: the environment an engine
runs on, after stage 1 collapses what it cannot read. It runs the stage-1/2
code ``run()`` runs, so it equals what ``run()`` hands stage 4, gives the
same warnings, refuses the same calls, and a field plotted over it draws the
seafloor the engine used.
"""

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   UnsupportedFeatureError)
from uacpy.core.run_settings import RunMode
from uacpy.models.base import PropagationModel
from uacpy.tests.conftest import (StageReached, build_engine, engine_entry,
                                  engine_params, recorded_warnings)

#: The sloping seafloor of every guide below: 100 m at the source, 120 m at
#: 500 m and beyond.
_SLOPE = [(0.0, 100.0), (500.0, 120.0)]


def _plain(d):
    """A ``to_dict`` as comparable plain values: arrays as (dtype, list)."""
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_plain(v) for v in d]
    if isinstance(d, np.ndarray):
        return (d.dtype.str, d.tolist())
    return d


def _sloping_layered_env(name):
    """A sloping, range-dependent guide over a layered seabed that the
    engine ``name`` runs: two seabed columns, each one sediment layer over
    the engine's registry example seabed (the Pekeris half-space when it
    names none), under a two-profile SSP. The layer's top, the seafloor,
    takes that seabed's roughness: OASS and OASSP scatter from one rough
    seafloor."""
    halfspace = dict(engine_entry(name).example_bottom) or dict(
        acoustic_type='half-space', sound_speed=1700.0, density=1.8,
        attenuation=0.5)
    roughness = halfspace.pop('roughness', 0.0)

    def column(speed):
        return uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(
                thickness=10.0, sound_speed=speed, density=1.6,
                attenuation=0.4, roughness=roughness)],
            halfspace=uacpy.BoundaryProperties(**halfspace))

    return uacpy.Environment(
        bathymetry=_SLOPE,
        ssp=uacpy.SoundSpeedProfile(
            depths=[0.0, 120.0],
            sound_speed=[[1500.0, 1500.0], [1505.0, 1510.0]],
            ranges=[0.0, 500.0]),
        bottom=uacpy.Bottom(columns=[column(1600.0), column(1620.0)],
                            ranges=[0.0, 500.0]))


def _sloping_pekeris():
    """The sloping seafloor over the Pekeris half-space, isovelocity."""
    return uacpy.Environment(
        bathymetry=_SLOPE, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(
            acoustic_type='half-space', sound_speed=1700.0, density=1.8,
            attenuation=0.5))


def _source():
    return uacpy.Source(depths=50.0, frequencies=100.0)


def _receiver(**kw):
    return uacpy.Receiver(**{'depths': [20.0, 50.0],
                             'ranges': [200.0, 400.0], **kw})


def _fallbacks(record):
    """The ``FallbackWarning`` messages of a warnings record, in order."""
    return [str(w.message) for w in record
            if issubclass(w.category, FallbackWarning)]


def _handed_to_stage_4(model, stage_spy, stop_at, env, source, receiver,
                       run_mode=None):
    """The environment ``model.run(env, source, receiver, run_mode)`` hands
    stage 4: that of the checked call its stage 3 resolves, on a run
    stopped as stage 4 writes its deck. The run's own stage 3 comes first;
    a producer the engine resolves inside it (Bellhop's BOUNCE table, the
    OASES mean field) is recorded after it."""
    seen = stage_spy(PropagationModel, 'settings')
    stop_at(type(model), 'write')
    with pytest.raises(StageReached):
        model.run(env, source, receiver, run_mode)
    return seen[0]['call'].env


@pytest.mark.parametrize('name', engine_params('name'))
def test_it_equals_the_environment_run_hands_the_engine(name, stage_spy,
                                                        stop_at):
    """On a sloping, layered, range-dependent guide, every engine's
    projected environment is the one its ``run()`` hands stage 4."""
    model = build_engine(name)
    env = _sloping_layered_env(name)
    source, receiver = _source(), _receiver()
    with recorded_warnings():
        projected = model.projected_environment(env, source, receiver)
        handed = _handed_to_stage_4(model, stage_spy, stop_at, env, source,
                                    receiver)
    assert _plain(projected.to_dict()) == _plain(handed.to_dict())


@pytest.mark.requires_binary
def test_it_follows_the_run_mode_of_the_call(stage_spy, stop_at):
    """Kraken's field modes keep the range dependence and its MODES reduces
    it to one profile, so the projection depends on the call's run mode;
    for MODES too it is the environment ``run()`` hands stage 4."""
    model = build_engine('Kraken')
    env = _sloping_layered_env('Kraken')
    source, receiver = _source(), _receiver()
    with recorded_warnings():
        field_env = model.projected_environment(env, source, receiver)
        modes_env = model.projected_environment(env, source, receiver,
                                                RunMode.MODES)
        handed = _handed_to_stage_4(model, stage_spy, stop_at, env, source,
                                    receiver, RunMode.MODES)
    assert field_env.bathymetry.varies_with_range
    assert not modes_env.bathymetry.varies_with_range
    assert _plain(modes_env.to_dict()) == _plain(handed.to_dict())


@pytest.mark.requires_binary
def test_it_warns_the_same_fallback_warnings_as_run(stop_at):
    """Scooter reads no range dependence: on a sloping guide with a
    range-dependent SSP and seabed the method says what ``run()`` says
    before its settings, one warning per feature collapsed, in the same
    order."""
    from uacpy.models import Scooter
    model = Scooter()
    env = _sloping_layered_env('Scooter')
    source, receiver = _source(), _receiver()
    with pytest.warns(FallbackWarning,
                      match='range-dependent bathymetry') as given:
        model.projected_environment(env, source, receiver)
    stop_at(Scooter, 'settings')
    with pytest.warns(FallbackWarning) as ran:
        with pytest.raises(StageReached):
            model.run(env, source, receiver)
    assert len(_fallbacks(given)) > 1
    assert _fallbacks(given) == _fallbacks(ran)


@pytest.mark.requires_binary
@pytest.mark.parametrize('run_kw, receiver_kw, error, code', [
    pytest.param(dict(run_mode=RunMode.RAYS), {}, UnsupportedFeatureError,
                 'feature.unsupported', id='a mode the engine does not run'),
    pytest.param(dict(run_mode=RunMode.TIME_SERIES), {}, ConfigurationError,
                 'time_series.signal_missing', id='a pulse missing'),
    pytest.param({}, dict(ranges=[0.0]), ConfigurationError,
                 'receiver.no_positive_range',
                 id='no positive receiver range'),
])
def test_it_refuses_what_run_refuses(run_kw, receiver_kw, error, code,
                                     stop_at):
    """A call ``run()`` refuses in stage 1 or 2 is refused here with the
    same code; the run is stopped at stage 3, so it launches nothing."""
    from uacpy.models import Scooter
    model = Scooter()
    stop_at(Scooter, 'settings')
    env, source = _sloping_pekeris(), _source()
    receiver = _receiver(**receiver_kw)
    with recorded_warnings():
        with pytest.raises(error) as excinfo:
            model.projected_environment(env, source, receiver, **run_kw)
        assert excinfo.value.code == code
        with pytest.raises(error) as excinfo:
            model.run(env, source, receiver, **run_kw)
        assert excinfo.value.code == code


@pytest.mark.requires_binary
def test_a_whole_environment_comes_back_as_a_copy_of_its_content():
    """Nothing to collapse: no ``FallbackWarning``, and a copy with the
    same content, so what a caller does to it never reaches their
    environment."""
    from uacpy.models import Scooter
    env = uacpy.Environment(
        bathymetry=100.0, ssp=1500.0,
        bottom=uacpy.BoundaryProperties(
            acoustic_type='half-space', sound_speed=1700.0, density=1.8,
            attenuation=0.5))
    with recorded_warnings() as rec:
        projected = Scooter().projected_environment(env, _source(),
                                                    _receiver())
    assert not _fallbacks(rec)
    assert projected is not env
    assert _plain(projected.to_dict()) == _plain(env.to_dict())


@pytest.mark.requires_binary
def test_a_field_plotted_over_it_draws_the_collapsed_seafloor():
    """Scooter flattens the 100-120 m slope to its deepest point: the TL
    map plotted over the projected environment draws the flat 120 m
    seafloor the engine ran on, where the given environment draws the
    slope."""
    import matplotlib.pyplot as plt
    from uacpy.models import Scooter
    from uacpy.visualization.plots._overlays import ZORDER_SEDIMENT

    def seafloor(ax):
        """The depths of each seafloor line on ``ax``: the seafloor
        overlay draws its line at ``ZORDER_SEDIMENT + 6``."""
        return [np.asarray(line.get_ydata(), dtype=float)
                for line in ax.lines
                if line.get_zorder() == ZORDER_SEDIMENT + 6]

    model = Scooter()
    env, source = _sloping_pekeris(), _source()
    receiver = uacpy.Receiver(depths=np.linspace(5.0, 95.0, 10),
                              ranges=np.linspace(100.0, 1000.0, 10))
    with pytest.warns(FallbackWarning, match='range-dependent bathymetry'):
        env_run = model.projected_environment(env, source, receiver)
    with recorded_warnings():
        tl = model.run(env, source, receiver)
    assert not env_run.bathymetry.varies_with_range
    assert env_run.depth == 120.0
    fig, ax = tl.plot(env=env_run)
    (flat,) = seafloor(ax)
    plt.close(fig)
    np.testing.assert_allclose(flat, 120.0)
    fig, ax = tl.plot(env=env)
    (slope,) = seafloor(ax)
    plt.close(fig)
    assert np.min(slope) == 100.0
