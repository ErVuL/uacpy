"""The warning a field run gives when its ``c_low`` cuts modes or
wavenumbers that propagate at its source and its receivers.

A phase speed below the sound speed at a depth is evanescent there: the
WKB vertical wavenumber turns imaginary past the turning point (Jensen et
al., *Computational Ocean Acoustics*, §2.5.2). A mode's term in the field
scales with its amplitude at the source and, by reciprocity, at the receiver
(§2.4.4.3). So a floor up to ``c_ref``, the least over the source-receiver
pairs of the faster of the two speeds, cuts only what is evanescent at one
end of every pair, and a floor above it cuts what carries energy from a
source to a receiver. Every engine with a ``c_low`` knob warns on a field
run above ``c_ref`` and is silent at or below it; a MODES run, which asks
for a phase-speed band, is silent. A range-dependent run is read on every
profile, since a modal engine cuts its window on each and a mode's phase
speed changes along range; the OASES programs' automatic sampling is held
to its own edge, past ``c_low`` under a taper.
"""

import inspect

import numpy as np
import pytest

from uacpy.core import BoundaryProperties, Environment, Receiver, Source
from uacpy.core.environment import SeabedColumn, SedimentLayer
from uacpy.core.exceptions import ValidityWarning
from uacpy.core.run_settings import RunMode
from uacpy.core.ssp import SoundSpeedProfile
from uacpy.models._registry import ENGINES
from uacpy.models._window import c_low_floor_notice, propagation_floor
from uacpy.tests.conftest import (
    build_engine, engine_entry, make_pekeris, recorded_warnings,
)


#: The fragment every floor warning carries, and no other warning does.
_NEEDLE = 'propagate at both'

#: Knobs an engine needs for its example run to carry a source: OASN's
#: covariance sums a noise field, and a deck with none has no source depth.
_EXTRA_KNOBS = {'OASN': dict(surface_noise_level_dB=60.0)}

#: Knobs that put an engine's integral edge at ``c_low`` itself: a pinned
#: count, where the OASES programs' automatic sampling would run past it
#: under a taper (and OASN's automatic replica edge is not known).
_PINNED_EDGE = {name: dict(n_wavenumbers=1024)
                for name in ('OAST', 'OASP', 'OASSP', 'OASN')}


def _c_low_field_runs():
    """``(class name, mode)`` for every registered engine with a ``c_low``
    knob and every mode of it that sums a field (all but MODES and
    REFLECTION), with the engine's install markers."""
    params = []
    for entry in ENGINES.values():
        cls = entry.load()
        if 'c_low' not in inspect.signature(cls).parameters:
            continue
        marks = [getattr(pytest.mark, f'requires_{install}')
                 for install in entry.requires]
        for mode in cls.spec.modes:
            if mode in (RunMode.MODES, RunMode.REFLECTION):
                continue
            params.append(pytest.param(
                entry.class_name, mode, marks=marks,
                id=f'{entry.class_name}-{mode.name}'))
    return params


def _carriers(name):
    """The 100 m guide of 1500 m/s water the engine ``name`` runs, over the
    Pekeris half-space or the seabed its registry entry names; a source at
    50 m, receivers at 20 and 50 m."""
    bottom = dict(engine_entry(name).example_bottom) or dict(
        acoustic_type='half-space', sound_speed=1700.0, density=1.8,
        attenuation=0.5)
    env = Environment(bathymetry=100.0, ssp=1500.0,
                      bottom=BoundaryProperties(**bottom))
    return (env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[20.0, 50.0], ranges=[200.0, 400.0]))


def _mode_kwargs(mode, model):
    """A TIME_SERIES run's pulse and a 1 s record, unless the engine's own
    knob fixes the record."""
    if mode != RunMode.TIME_SERIES:
        return {}
    n = np.arange(64)
    record = ({} if model._record_knob() is not None
              else dict(output_duration=1.0))
    return dict(source_waveform=np.hanning(64)
                * np.sin(2 * np.pi * 100.0 * n / 800.0),
                sample_rate=800.0, **record)


def _floor_warnings(call, *args, **kwargs):
    """``(category, message)`` of each floor warning ``call`` gives."""
    with recorded_warnings() as rec:
        call(*args, **kwargs)
    return [(w.category, str(w.message)) for w in rec
            if _NEEDLE in str(w.message)]


def _example_floor_warnings(name, mode, **knobs):
    model = build_engine(name, **{**_EXTRA_KNOBS.get(name, {}), **knobs})
    env, src, rcv = _carriers(name)
    return _floor_warnings(model.run_settings, env, src, rcv, mode,
                           **_mode_kwargs(mode, model))


def _munk():
    """The canonical Munk channel, its axis at 1300 m and 1500 m/s, over a
    5 km deep 1600 m/s half-space."""
    return Environment(
        bathymetry=5000.0, ssp=SoundSpeedProfile.from_munk(5000.0),
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1600.0, density=1.8,
                                  attenuation=0.3))


def _speed(env, depth):
    return float(env.ssp.sound_speed_at(depth)[0])


# ── the rule, on the environment alone ─────────────────────────────────────

def test_the_engines_checked_are_every_one_with_a_c_low_knob():
    names = {p.values[0] for p in _c_low_field_runs()}
    assert names == {'Kraken', 'Scooter', 'SPARC', 'OAST', 'OASN', 'OASP',
                     'OASSP', 'OASS'}


def test_the_floor_is_the_faster_end_of_the_slowest_pair():
    """A surface source at about 1546 m/s and receivers on the axis at
    1500 m/s: every pair holds the source, so a mode needs the source's
    speed to propagate at both ends, not the axis speed."""
    env = _munk()
    floor = propagation_floor(env, [10.0], [1250.0, 1300.0, 1350.0])
    assert floor.speed == pytest.approx(_speed(env, 10.0))
    assert (floor.source_depth, floor.receiver_depth) == (10.0, 1300.0)
    assert floor.receiver_speed == pytest.approx(_speed(env, 1300.0))
    assert floor.source_medium == floor.receiver_medium == 'water'


def test_a_depth_in_a_fluid_sediment_reads_that_medium():
    env = make_pekeris(bottom=SeabedColumn(
        layers=[SedimentLayer(thickness=20.0, sound_speed=1600.0,
                              density=1.7)],
        halfspace=BoundaryProperties(acoustic_type='half-space',
                                     sound_speed=1800.0, density=2.0)))
    floor = propagation_floor(env, [50.0], [100.0, 110.0, 115.0])
    assert floor.receiver_speed == 1500.0, "the seafloor is water"
    floor = propagation_floor(env, [50.0], [110.0, 115.0])
    assert floor.speed == floor.receiver_speed == 1600.0
    assert floor.receiver_medium == 'sediment layer 1'


def _range_dependent(near, far):
    """A 100 m Pekeris guide whose water speeds (m/s at 0 and 100 m) are
    ``near`` at range 0 and ``far`` at 10 km."""
    return make_pekeris(ssp=SoundSpeedProfile(
        depths=np.array([0.0, 100.0]),
        sound_speed=np.array([[near[0], far[0]], [near[1], far[1]]]),
        ranges=np.array([0.0, 10000.0])))


def test_a_range_dependent_floor_is_the_least_over_every_profile():
    """A modal engine cuts its window on every profile, and a mode's phase
    speed changes along range, so the floor is the least one-profile floor
    over range 0, the receiver ranges and the deck's profiles, the source
    and receiver depths both read on each. 1490 m/s water at the source
    warming to 1520 m/s at 10 km: receivers at 10 km do not lift the floor
    off the 1490 m/s at range 0."""
    env = _range_dependent((1490.0, 1490.0), (1520.0, 1520.0))
    floor = propagation_floor(env, [50.0], [20.0, 80.0],
                              receiver_ranges=[10000.0])
    assert (floor.speed, floor.range) == (pytest.approx(1490.0), 0.0)
    env = _range_dependent((1520.0, 1520.0), (1490.0, 1490.0))
    floor = propagation_floor(env, [50.0], [20.0, 80.0],
                              receiver_ranges=[9000.0, 10000.0])
    assert (floor.speed, floor.range) == (pytest.approx(1490.0), 10000.0)


def test_each_profile_pairs_its_own_source_and_receiver_speeds():
    """At range 0 the source (50 m) reads 1490 m/s and the receiver (20 m)
    1510 m/s; at 10 km 1520 and 1495 m/s. The floor is the 1510 m/s of
    range 0, not 1495 m/s, the larger of the two slowest speeds taken over
    different ranges."""
    env = _range_dependent((1510.0 + 20.0 * 2.0 / 3.0,
                            1510.0 - 80.0 * 2.0 / 3.0),
                           (1495.0 - 20.0 * 5.0 / 6.0,
                            1495.0 + 80.0 * 5.0 / 6.0))
    near = env.ssp.sound_speed_at([20.0, 50.0], range=0.0)
    far = env.ssp.sound_speed_at([20.0, 50.0], range=10000.0)
    assert near == pytest.approx([1510.0, 1490.0])
    assert far == pytest.approx([1495.0, 1520.0])
    floor = propagation_floor(env, [50.0], [20.0],
                              receiver_ranges=[10000.0])
    assert (floor.speed, floor.range) == (pytest.approx(1510.0), 0.0)


def test_the_deck_profiles_up_to_the_farthest_receiver_count():
    """A slow profile at 5 km counts for receivers at 1 km, the field there
    being formed from the profiles either side (the first past the farthest
    receiver included); one farther out does not."""
    ssp = SoundSpeedProfile(
        depths=np.array([0.0, 100.0]),
        sound_speed=np.array([[1520.0, 1490.0, 1520.0, 1460.0]] * 2),
        ranges=np.array([0.0, 5000.0, 10000.0, 20000.0]))
    env = make_pekeris(ssp=ssp)
    floor = propagation_floor(env, [50.0], [20.0], receiver_ranges=[1000.0],
                              profile_ranges=[0.0, 5000.0, 10000.0, 20000.0])
    assert (floor.speed, floor.range) == (pytest.approx(1490.0), 5000.0)


def _notice(c_low, run_mode=RunMode.COHERENT_TL, env=None):
    env = env or make_pekeris()
    return c_low_floor_notice(
        env, Source(depths=50.0, frequencies=100.0),
        Receiver(depths=[20.0, 50.0], ranges=[1000.0]), c_low,
        run_mode=run_mode, model_name='Engine', spectrum='modes',
        edge_text='the floor of its search')


def test_the_notice_names_the_pair_the_floor_and_the_remedy():
    notice = _notice(1550.0)
    assert notice.category is ValidityWarning
    assert notice.message.startswith(
        'Engine: c_low = 1550.0 m/s, the floor of its search, cuts the '
        'modes with a phase speed between 1500.0 and 1550.0 m/s'), \
        notice.message
    assert ('propagate at both the source at 50 m (1500.0 m/s, water) and '
            'the receiver at 20 m (1500.0 m/s, water)') in notice.message
    assert 'Lower c_low to 1500.0 m/s or below' in notice.message
    assert '§2.5.2' in notice.message and '§2.4.4.3' in notice.message


@pytest.mark.parametrize('c_low', [0.0, 1400.0, 1500.0])
def test_no_notice_at_or_below_the_floor(c_low):
    assert _notice(c_low) is None


def test_no_notice_on_a_modes_run():
    assert _notice(1550.0, run_mode=RunMode.MODES) is None


# ── every engine with the knob ────────────────────────────────────────────

@pytest.mark.parametrize('name, mode', _c_low_field_runs())
def test_a_floor_above_the_water_at_every_depth_warns(name, mode):
    said = _example_floor_warnings(name, mode, c_low=1550.0,
                                   **_PINNED_EDGE.get(name, {}))
    assert len(said) == 1, said
    category, message = said[0]
    assert category is ValidityWarning
    assert 'c_low = 1550.0 m/s' in message
    assert 'between 1500.0 and 1550.0 m/s' in message


@pytest.mark.parametrize('c_low', [None, 1500.0, 1400.0])
@pytest.mark.parametrize('name, mode', _c_low_field_runs())
def test_a_floor_at_or_below_the_slowest_pair_is_silent(name, mode, c_low):
    assert _example_floor_warnings(name, mode, c_low=c_low) == []


@pytest.mark.requires_binary
def test_krakens_derived_floor_over_shear_is_silent():
    """Over shear Kraken derives the slowest compressional speed, here the
    1500 m/s water, as its floor (``_window.c_low_for``)."""
    from uacpy.models import Kraken
    env = make_pekeris(shear_speed=400.0, shear_attenuation=0.8)
    with recorded_warnings():
        settings = Kraken().run_settings(
            env, Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[20.0, 50.0], ranges=[1000.0]))
    assert settings.engine.launches[0].c_low == 1500.0
    assert not [n for n in settings.engine.notices if _NEEDLE in n.message]


@pytest.mark.requires_binary
@pytest.mark.parametrize('name', ['Kraken', 'Scooter'])
def test_a_floor_over_the_axis_under_the_near_surface_speeds_is_silent(name):
    """The deep-water efficiency use: near-surface source and receivers,
    a floor just under the slowest speed there and far above the 1500 m/s
    axis skips only the axis-trapped modes, evanescent at both ends."""
    env = _munk()
    src = Source(depths=100.0, frequencies=25.0)
    rcv = Receiver(depths=[50.0, 100.0, 150.0, 200.0],
                   ranges=[5000.0, 10000.0])
    c_ref = max(_speed(env, 100.0), min(_speed(env, z) for z in rcv.depths))
    assert c_ref - 1.0 > float(env.ssp.sound_speed.min()) + 25.0
    model = build_engine(name, c_low=c_ref - 1.0)
    assert _floor_warnings(model.run_settings, env, src, rcv) == []
    said = _floor_warnings(build_engine(name, c_low=c_ref + 1.0)
                           .run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert f'between {c_ref:.1f} and {c_ref + 1.0:.1f} m/s' in said[0][1]
    assert 'the source at 100 m' in said[0][1]


@pytest.mark.requires_binary
def test_a_surface_source_lets_the_floor_rise_past_the_axis_receivers():
    """Receivers on the 1500 m/s axis and a source near the surface, at
    about 1546 m/s: a 1520 m/s floor cuts modes trapped round the axis,
    which are evanescent at the source, and is silent; the overall slowest
    speed, 1500 m/s, would call it a loss."""
    from uacpy.models import Kraken
    env = _munk()
    src = Source(depths=10.0, frequencies=25.0)
    rcv = Receiver(depths=[1250.0, 1300.0, 1350.0], ranges=[20000.0])
    c_source = _speed(env, 10.0)
    assert 1520.0 < c_source
    assert _floor_warnings(Kraken(c_low=1520.0).run_settings,
                           env, src, rcv) == []
    said = _floor_warnings(Kraken(c_low=c_source + 1.0).run_settings,
                           env, src, rcv)
    assert len(said) == 1, said
    assert 'the source at 10 m' in said[0][1]
    assert 'the receiver at 1300 m (1500.0 m/s, water)' in said[0][1]


@pytest.mark.requires_binary
def test_receivers_in_a_fluid_sediment_read_its_speed():
    """Receivers in a 1600 m/s layer under 1500 m/s water: a 1550 m/s floor
    cuts modes evanescent in the layer and is silent; 1650 m/s warns,
    naming the layer."""
    from uacpy.models import Kraken
    env = make_pekeris(bottom=SeabedColumn(
        layers=[SedimentLayer(thickness=20.0, sound_speed=1600.0,
                              density=1.7)],
        halfspace=BoundaryProperties(acoustic_type='half-space',
                                     sound_speed=1800.0, density=2.0)))
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=[110.0, 115.0], ranges=[1000.0])
    assert _floor_warnings(Kraken(c_low=1550.0).run_settings,
                           env, src, rcv) == []
    said = _floor_warnings(Kraken(c_low=1650.0).run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert ('the receiver at 110 m (1600.0 m/s, sediment layer 1)'
            in said[0][1])


@pytest.mark.requires_binary
def test_a_modes_run_is_silent():
    """A MODES run asks for the modes of a phase-speed band, and gets
    them."""
    from uacpy.models import Kraken
    env, src, rcv = _carriers('Kraken')
    assert _floor_warnings(Kraken(c_low=1550.0).run_settings, env, src,
                           rcv, RunMode.MODES) == []


@pytest.mark.requires_binary
@pytest.mark.parametrize('name', ['Kraken', 'Scooter'])
def test_run_warns_as_run_settings_does(name):
    """Stage 3 decides the notice, so ``run()`` and ``run_settings()`` give
    it once each, alike; ``validate_inputs()`` states only refusals."""
    model = build_engine(name, c_low=1550.0)
    env, src, rcv = _carriers(name)
    from_run = _floor_warnings(model.run, env, src, rcv)
    assert len(from_run) == 1, from_run
    assert _floor_warnings(model.run_settings, env, src, rcv) == from_run
    assert _floor_warnings(model.validate_inputs, env, src, rcv) == []


@pytest.mark.requires_binary
@pytest.mark.requires_oases
def test_a_mean_field_floor_is_said_once_by_the_model_that_pinned_it():
    """OASS inherits the CMIN of the OAST mean field it is given; that
    model pinned it, and says it, once."""
    from uacpy.models.oases import OASS, OAST
    model = OASS(correlation_length=10.0, mean_field=OAST(
        options='K J T s', c_low=1550.0, n_wavenumbers=1024))
    env, src, rcv = _carriers('OASS')
    said = _floor_warnings(model.run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert said[0][1].startswith('OAST: c_low = 1550.0 m/s')


# ── a range-dependent Kraken run reads every profile ───────────────────────

@pytest.mark.requires_binary
@pytest.mark.parametrize('near, far, said_at', [
    (1490.0, 1520.0, 'at 0 m range'), (1520.0, 1490.0, 'at 10000 m range')])
def test_a_range_dependent_kraken_run_warns_on_the_profile_that_cuts(
        near, far, said_at):
    """Water warming (cooling) from ``near`` to ``far`` m/s over 10 km,
    receivers 9-10 km out: read at the source and receivers' own ranges the
    floor was 1517 (1520) m/s and ``c_low=1515`` passed silently while it
    moved the TL by 8.3 (13.7) dB. Read on every profile it warns, naming
    the range; 1485 m/s stays silent and leaves the TL as it is."""
    from uacpy.models import Kraken
    env = _range_dependent((near, near), (far, far))
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=[20.0, 50.0], ranges=[9000.0, 10000.0])
    with recorded_warnings():
        unset = np.asarray(Kraken().run(env, src, rcv).tl)
    said = _floor_warnings(Kraken(c_low=1515.0).run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert said_at in said[0][1]
    with recorded_warnings():
        cut = np.asarray(Kraken(c_low=1515.0).run(env, src, rcv).tl)
    assert np.nanmax(np.abs(cut - unset)) > 5.0
    assert _floor_warnings(Kraken(c_low=1485.0).run_settings,
                           env, src, rcv) == []
    with recorded_warnings():
        kept = np.asarray(Kraken(c_low=1485.0).run(env, src, rcv).tl)
    assert np.nanmax(np.abs(kept - unset)) < 0.01


# ── the OASES programs' automatic sampling runs past c_low ────────────────

def _pekeris_line():
    """The Pekeris guide, a source at 50 m and receivers at 20 and 50 m on
    a 0.5-5 km uniform range axis, at 100 Hz."""
    return (make_pekeris(), Source(depths=50.0, frequencies=100.0),
            Receiver(depths=[20.0, 50.0],
                     ranges=np.linspace(500.0, 5000.0, 46)))


@pytest.mark.requires_binary
@pytest.mark.requires_oases
@pytest.mark.parametrize('name', ['OAST', 'OASP'])
def test_automatic_sampling_past_the_floor_is_silent_and_a_pinned_count_warns(
        name):
    """Under automatic sampling the integral runs past ``2πf/c_low`` under
    a taper to zero, so ``c_low=1550`` over 1500 m/s water leaves the TL
    within a tenth of a dB (OAST 0.06, OASP 0.03 dB measured) and says
    nothing; a pinned count stops at ``c_low`` itself, and 1505 m/s moves
    OAST's TL by 28 dB, which the run says."""
    from uacpy.models import oases
    model = getattr(oases, name)
    env, src, rcv = _pekeris_line()
    with recorded_warnings():
        unset = np.asarray(model().run(env, src, rcv).tl)
    assert _floor_warnings(model(c_low=1550.0).run_settings,
                           env, src, rcv) == []
    with recorded_warnings():
        auto = np.asarray(model(c_low=1550.0).run(env, src, rcv).tl)
    assert np.nanmax(np.abs(auto - unset)) < 0.2
    said = _floor_warnings(model(c_low=1505.0, n_wavenumbers=4096)
                           .run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert 'under a pinned n_wavenumbers' in said[0][1]


@pytest.mark.requires_binary
@pytest.mark.requires_oases
def test_an_automatic_sampling_edge_above_the_floor_warns_on_that_edge():
    """A ``c_low`` far enough above the floor that even the sampling's
    extended edge lies above it warns, naming that edge: at 1000 Hz on
    the 0-5 km axis, ``c_low=2500`` puts AUTSAM's CMIN at 1831 m/s, past
    the 1500 m/s floor, so the floor's wavenumber has no weight."""
    from uacpy.models.oases import OAST
    env, _src, rcv = _pekeris_line()
    src = Source(depths=50.0, frequencies=1000.0)
    said = _floor_warnings(OAST(c_low=2500.0).run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert "AUTSAM's CMIN" in said[0][1]
    assert 'starts a taper that falls to zero at 1831.2 m/s' in said[0][1]
    assert ('leaves out the wavenumbers with a phase speed between 1500.0 '
            'and 1831.2 m/s and weakens those up to 2500.0 m/s') in said[0][1]


def test_the_taper_weight_is_calin3s_hann_window():
    """Full weight at ``c_low``, none at the edge, 0.5 halfway in
    slowness."""
    from uacpy.models._window import taper_weight
    start, end = 1600.0, 800.0
    middle = 1.0 / (0.5 / start + 0.5 / end)
    assert taper_weight(1700.0, taper_start=start, taper_end=end) == 1.0
    assert taper_weight(start, taper_start=start, taper_end=end) == 1.0
    assert taper_weight(middle, taper_start=start,
                        taper_end=end) == pytest.approx(0.5)
    assert taper_weight(end, taper_start=start, taper_end=end) == 0.0
    assert taper_weight(700.0, taper_start=start, taper_end=end) == 0.0


@pytest.mark.requires_binary
@pytest.mark.requires_oases
@pytest.mark.parametrize('c_low', [1620.0, 1700.0, 2000.0, 3000.0])
def test_oast_automatic_sampling_that_tapers_the_floor_away_warns(c_low):
    """At 100 Hz on the 0-5 km axis AUTSAM's edge stays at 1465.6 m/s from
    ``c_low`` 1620 m/s up, so the 1500 m/s floor sits deep in the taper and
    keeps a weight under 0.9: measured 21-56 dB on the TL, which the run
    once passed silently."""
    from uacpy.models.oases import OAST
    env, src, rcv = _pekeris_line()
    said = _floor_warnings(OAST(c_low=c_low).run_settings, env, src, rcv)
    assert len(said) == 1, said
    assert 'starts a taper that falls to zero at 1465.6 m/s' in said[0][1]
    weight = float(said[0][1].split('to a weight of ')[1].split()[0])
    assert weight < 0.9


@pytest.mark.requires_binary
@pytest.mark.requires_oases
def test_oasts_taper_weight_tracks_the_field_error():
    """``c_low=1600`` keeps the floor at weight 0.99 (TL within 0.2 dB,
    0.15 dB measured) and is silent; 1700 weighs it 0.07 (29 dB measured)
    and warns."""
    from uacpy.models.oases import OAST
    env, src, rcv = _pekeris_line()
    with recorded_warnings():
        unset = np.asarray(OAST().run(env, src, rcv).tl)
        kept = np.asarray(OAST(c_low=1600.0).run(env, src, rcv).tl)
        lost = np.asarray(OAST(c_low=1700.0).run(env, src, rcv).tl)
    assert _floor_warnings(OAST(c_low=1600.0).run_settings,
                           env, src, rcv) == []
    assert np.nanmax(np.abs(kept - unset)) < 0.2
    assert len(_floor_warnings(OAST(c_low=1700.0).run_settings,
                               env, src, rcv)) == 1
    assert np.nanmax(np.abs(lost - unset)) > 10.0


@pytest.mark.requires_binary
@pytest.mark.requires_oases
@pytest.mark.parametrize('c_low, warns', [
    (1580.0, False), (1650.0, True), (2000.0, True)])
def test_oasp_automatic_sampling_is_held_to_its_taper_weight(c_low, warns):
    """Receivers at 10 and 90 m under a 50 m source: AUTSAM's taper
    weakens the 1500 m/s floor's wavenumber past 0.9 from about 1600 m/s
    (measured 0.89 dB at 1580, 4.5 dB at 1650, 22.5 dB at 2000)."""
    from uacpy.models.oases import OASP
    env, src, _rcv = _pekeris_line()
    rcv = Receiver(depths=[10.0, 90.0], ranges=np.linspace(500.0, 5000.0, 46))
    said = _floor_warnings(OASP(c_low=c_low).run_settings, env, src, rcv,
                           RunMode.COHERENT_TL)
    assert len(said) == int(warns), said


@pytest.mark.requires_binary
@pytest.mark.requires_oases
def test_oasn_discrete_sources_are_held_to_their_automatic_edge():
    """OASN's discrete-source sampling (AUTSMN) runs past ``2πf/c_low``
    under a taper as OAST's does: a ``c_low`` a little above the floor is
    silent there (1550 and 1600 m/s: 0.18 and 0.66 dB measured on the
    diagonal), one that tapers the floor's wavenumber under 0.9 warns (1800
    and 2500 m/s: 3.0 and 8.75 dB), and a pinned count warns."""
    from uacpy.models.oases import OASN
    env, src, rcv = _carriers('OASN')
    sources = [dict(depth=50.0, x=2000.0, level_dB=120.0)]
    for c_low, warns in ((1550.0, 0), (1600.0, 0), (1800.0, 1),
                         (2500.0, 1)):
        said = _floor_warnings(
            OASN(c_low=c_low, discrete_sources=sources).run_settings,
            env, src, rcv, RunMode.COVARIANCE)
        assert len(said) == warns, (c_low, said)
    said = _floor_warnings(
        OASN(c_low=1550.0, discrete_sources=sources,
             n_wavenumbers=1024).run_settings,
        env, src, rcv, RunMode.COVARIANCE)
    assert len(said) == 1, said
    assert 'a discrete source at 50 m' in said[0][1]


@pytest.mark.requires_binary
@pytest.mark.requires_oases
@pytest.mark.parametrize('c_low, warns', [
    (1700.0, False), (1750.0, False), (1800.0, False), (2000.0, True)])
def test_oasp_option_a_starts_its_taper_past_c_low(c_low, warns):
    """Under option ``'A'`` AUTSAM's ``WN2`` is ``2π(FREQ + 0.2·FREQM)/C1``
    (``unoasp22.f:1114-1115``), 1.2 times ``2π·FREQM/c_low`` at the band
    top, so the taper starts at ``c_low/1.2``: on ``'K J A'``, receivers at
    10 and 90 m, ``c_low`` 1700-1800 m/s leave the TL as it is (0.00 dB
    measured) and say nothing; 2000 m/s, a taper from 1666.7 m/s weighing
    the 1500 m/s floor 0.749, moved it 5.9 dB and warns."""
    from uacpy.models.oases import OASP
    env, src, _rcv = _pekeris_line()
    rcv = Receiver(depths=[10.0, 90.0], ranges=np.linspace(500.0, 5000.0, 46))
    said = _floor_warnings(OASP(c_low=c_low, options='K J A').run_settings,
                           env, src, rcv, RunMode.COHERENT_TL)
    assert len(said) == int(warns), said
    if warns:
        assert (f'starts a taper at {c_low / 1.2:.1f} m/s'
                in said[0][1]), said


# ── an adiabatic track pairs its modes by index ───────────────────────────

def _warming_axis():
    """A 200 m channel over the 1700 m/s half-space whose axis (120 m)
    warms from 1480 to 1505 m/s over 10 km; a source at 10 m and receivers
    at 10 and 20 m from 6 to 10 km out, 150 Hz. The propagation floor of the
    source and receivers is 1517.5 m/s."""
    z = np.array([0.0, 40.0, 120.0, 200.0])
    near = np.array([1520.0, 1510.0, 1480.0, 1500.0])
    far = np.array([1520.0, 1515.0, 1505.0, 1510.0])
    env = Environment(
        bathymetry=200.0,
        ssp=SoundSpeedProfile(depths=z, sound_speed=np.stack([near, far],
                                                             axis=1),
                              ranges=np.array([0.0, 10000.0])),
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1700.0, density=1.8,
                                  attenuation=0.5))
    return (env, Source(depths=10.0, frequencies=150.0),
            Receiver(depths=[10.0, 20.0],
                     ranges=np.linspace(6000.0, 10000.0, 5)))


_ADIABATIC = 'An adiabatic run'


@pytest.mark.requires_binary
def test_an_adiabatic_track_warns_of_a_floor_over_a_profiles_slowest_speed():
    """field.exe's adiabatic sum pairs the modes of neighbouring profiles
    by index (EvaluateADMod.f90:78, :106), so a floor that drops modes on
    the 1480 m/s axis at range 0 but not farther out joins modes that do
    not correspond: ``c_low=1500`` sits under the 1517.5 m/s propagation
    floor, yet moved the adiabatic TL by 22.9 dB and the coupled one by
    0.02 dB. The adiabatic run warns; the coupled one does not, and a floor
    under every profile's slowest speed leaves the adiabatic field as it
    is."""
    from uacpy.models import Kraken
    env, src, rcv = _warming_axis()
    runs = {}
    for coupling in ('adiabatic', 'coupled'):
        for c_low in (None, 1475.0, 1500.0):
            model = Kraken(mode_coupling=coupling, c_low=c_low)
            with recorded_warnings() as rec:
                field = model.run(env, src, rcv)
            runs[coupling, c_low] = (
                np.asarray(field.tl),
                [str(w.message) for w in rec if _ADIABATIC in str(w.message)],
                [str(w.message) for w in rec if _NEEDLE in str(w.message)])
    tl, said, floor = runs['adiabatic', 1500.0]
    assert len(said) == 1 and not floor, (said, floor)
    assert ('is above 1480.0 m/s, the slowest speed of the water column '
            '(0-200 m) on the profile at 0 m') in said[0]
    assert "mode_coupling='coupled'" in said[0]
    assert np.nanmax(np.abs(tl - runs['adiabatic', None][0])) > 5.0
    tl, said, floor = runs['coupled', 1500.0]
    assert not said and not floor, (said, floor)
    assert np.nanmax(np.abs(tl - runs['coupled', None][0])) < 0.1
    tl, said, floor = runs['adiabatic', 1475.0]
    assert not said and not floor, (said, floor)
    assert np.nanmax(np.abs(tl - runs['adiabatic', None][0])) < 0.01
