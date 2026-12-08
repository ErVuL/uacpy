"""Tests for the uniform file-path-in-metadata convention.

Every model writes its primary output paths (and ``prt_file``) into
``result.metadata`` only when the work dir survives the run, i.e. when
``cleanup=False``. With ``cleanup=True`` the work dir is wiped after
the wrapper returns and the ``*_file`` keys are absent from metadata
— the absence is the documented signal (``Result.list_metadata``) that
nothing is on disk to read.

These tests use representative models that don't require multi-second
binary runs at slow scale.
"""

import os
import re
from pathlib import Path

import numpy as np
import pytest

import uacpy
from uacpy.models import Bellhop, Bounce, Kraken, RAM, SPARC
from uacpy.io.ramsurf_reader import read_tl_line
from uacpy.core import BoundaryProperties
from uacpy.tests.conftest import make_pekeris


def _basic_setup():
    # These tests assert metadata keys / output file paths, not numerics or
    # shapes, so a small grid + modest frequency keeps the slow models
    # (OASP spectral ~RMax) cheap without affecting coverage; SPARC, at
    # about f**3 * r**2, takes a lighter source and ranges
    # (_sparc_source, _sparc_ranges).
    env = uacpy.Environment(name='t', bathymetry=100.0, ssp=1500.0)
    src = uacpy.Source(depths=50.0, frequencies=50.0)
    rcv = uacpy.Receiver(
        depths=np.linspace(10, 90, 3),
        ranges=np.linspace(500, 2500, 4),
    )
    return env, src, rcv


def _rough_setup():
    """The geometry OASSP scatters in: a rough seabed, and a source whose
    frequency sits inside the ``freq_min``/``freq_max`` band the realization
    is synthesised over."""
    from uacpy.tests.conftest import make_pekeris
    env = make_pekeris(
        bathymetry=128.0,
        ssp=uacpy.SoundSpeedProfile(depths=[0, 128], sound_speed=[1500, 1500]),
        sound_speed=2300.0, density=2.65, roughness=0.5)
    src = uacpy.Source(depths=100.0, frequencies=500.0)
    rcv = uacpy.Receiver(depths=np.linspace(60.0, 127.0, 2),
                         ranges=np.array([500.0, 1000.0]))
    return env, src, rcv


def _elastic_env():
    return make_pekeris(name='elastic', sound_speed=1600.0, attenuation=0.2,
                        shear_speed=400.0, shear_attenuation=0.5)


# ----------------------------------------------------------------------
# Bellhop
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_bellhop_paths_present_when_cleanup_false(tmp_path):
    env, src, rcv = _basic_setup()
    bh = Bellhop(verbose=False, work_dir=tmp_path)   # cleanup defaults False
    field = bh.run(env, src, rcv)
    assert 'shd_file' in field.metadata
    assert 'prt_file' in field.metadata
    assert os.path.exists(field.metadata['shd_file'])
    assert os.path.exists(field.metadata['prt_file'])
    # run_parallel names a kept RAM-backed dir from this key.
    assert field.metadata['work_dir'] == str(tmp_path)
    assert Path(field.metadata['shd_file']).parent == tmp_path


@pytest.mark.requires_binary
def test_bellhop_paths_absent_when_cleanup_true():
    env, src, rcv = _basic_setup()
    bh = Bellhop(verbose=False)                       # default cleanup=True
    field = bh.run(env, src, rcv)
    assert 'shd_file' not in field.metadata
    assert 'prt_file' not in field.metadata
    assert 'work_dir' not in field.metadata


# ----------------------------------------------------------------------
# Kraken — the ``.mod`` the mode solver writes.
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_kraken_paths_present_when_cleanup_false(tmp_path):
    env, src, rcv = _basic_setup()
    kr = Kraken(verbose=False, work_dir=tmp_path)
    field = kr.run(env, src, rcv)
    assert 'mod_file' in field.metadata
    assert os.path.exists(field.metadata['mod_file'])


@pytest.mark.requires_binary
def test_kraken_paths_absent_when_cleanup_true():
    env, src, rcv = _basic_setup()
    kr = Kraken(verbose=False)
    field = kr.run(env, src, rcv)
    assert 'mod_file' not in field.metadata


# ----------------------------------------------------------------------
# Bounce (publishes a .brc rather than a field)
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_bounce_paths_present_when_work_dir_pinned(tmp_path):
    env = _elastic_env()
    src = uacpy.Source(depths=50.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
    bn = Bounce(verbose=False, c_low=1400.0, c_high=10000.0, rmax=10000.0,
                work_dir=tmp_path)
    res = bn.run(env, src, rcv)
    assert 'brc_file' in res.metadata
    assert os.path.exists(res.metadata['brc_file'])


@pytest.mark.requires_binary
def test_bounce_paths_absent_when_no_work_dir():
    env = _elastic_env()
    src = uacpy.Source(depths=50.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
    bn = Bounce(verbose=False, c_low=1400.0, c_high=10000.0, rmax=10000.0)
    res = bn.run(env, src, rcv)
    assert res.angles_deg is not None and len(res.angles_deg) > 0
    assert 'brc_file' not in res.metadata


# ----------------------------------------------------------------------
# Kraken — the ``.shd`` field.exe writes. ``run()`` is the whole
# modes-then-field pipeline, so it is the same call as above and one run
# publishes both paths.
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_kraken_shd_paths_present_when_cleanup_false(tmp_path):
    env, src, rcv = _basic_setup()
    kf = Kraken(verbose=False, work_dir=tmp_path)
    field = kf.run(env, src, rcv)
    assert 'shd_file' in field.metadata
    assert os.path.exists(field.metadata['shd_file'])


@pytest.mark.requires_binary
def test_kraken_shd_paths_absent_when_cleanup_true():
    env, src, rcv = _basic_setup()
    kf = Kraken(verbose=False)
    field = kf.run(env, src, rcv)
    assert 'shd_file' not in field.metadata


# ----------------------------------------------------------------------
# SPARC (time-domain FFP). Its march costs about f**3 * r**2: the source
# frequency sets the band, the mesh and the time step, and the farthest
# range sets the record length and the wavenumber count (sparc.f90 prints
# the product as "Estimated fl. pt. ops"). These tests read metadata keys
# and file paths, so a 25 Hz source and ranges to 600 m are enough. SPARC
# refuses a half-space bottom, so these runs take a rigid one.
# ----------------------------------------------------------------------

def _sparc_env():
    return uacpy.Environment(
        name='sparc-t', bathymetry=100.0, ssp=1500.0,
        bottom=BoundaryProperties(acoustic_type='rigid'),
    )


def _sparc_source():
    return uacpy.Source(depths=50.0, frequencies=25.0)


def _sparc_ranges():
    return np.linspace(200.0, 600.0, 3)


@pytest.mark.slow
@pytest.mark.requires_binary
def test_sparc_paths_present_when_cleanup_false(tmp_path):
    env = _sparc_env()
    src = _sparc_source()
    rcv = uacpy.Receiver(depths=np.array([50.0]), ranges=_sparc_ranges())
    sp = SPARC(verbose=False, work_dir=tmp_path)
    field = sp.run(env, src, rcv)
    # output_mode='R' (the default) writes the received time series to the
    # first run's ``.rts``; that is SPARC's primary output and must be the
    # published path — an any-of-three OR here was satisfiable by a run
    # that only attached the .prt diagnostics.
    assert 'rts_file' in field.metadata, (
        f"Expected the SPARC .rts path in metadata; "
        f"got keys: {list(field.metadata)}"
    )
    assert os.path.exists(field.metadata['rts_file'])


@pytest.mark.slow
@pytest.mark.requires_binary
def test_sparc_paths_absent_when_cleanup_true():
    env = _sparc_env()
    src = _sparc_source()
    rcv = uacpy.Receiver(depths=np.array([50.0]), ranges=_sparc_ranges())
    sp = SPARC(verbose=False)
    field = sp.run(env, src, rcv)
    for key in ('rts_file', 'grn_file', 'prt_file'):
        assert key not in field.metadata


# ----------------------------------------------------------------------
# RAM (mpiramS backend) — Collins backends use per-call tempdirs and
# never expose persistent paths, so we only test the mpiramS path here.
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_ram_mpirams_paths_present_when_cleanup_false(tmp_path):
    env, src, rcv = _basic_setup()
    ram = RAM(verbose=False, dr=20.0, dz=2.0, work_dir=tmp_path)
    assert ram.select_backend(env) == 'mpirams'
    field = ram.run(env, src, rcv)
    assert 'psif_file' in field.metadata, (
        f"Expected RAM mpiramS psif_file; got keys: {list(field.metadata)}"
    )
    assert os.path.exists(field.metadata['psif_file'])


@pytest.mark.requires_binary
def test_ram_mpirams_paths_absent_when_cleanup_true():
    env, src, rcv = _basic_setup()
    ram = RAM(verbose=False, dr=20.0, dz=2.0)
    field = ram.run(env, src, rcv)
    assert 'psif_file' not in field.metadata


@pytest.mark.requires_binary
def test_ram_collins_exposes_the_tl_line_path(tmp_path):
    """``tl.line`` — the Collins backends' single-depth TL trace — is an
    output like any other, so its path is on the result and a caller does not
    have to know the filename to reach it."""
    env, src, rcv = _basic_setup()
    ram = RAM(verbose=False, backend='ramgeo', dr=20.0, dz=2.0,
              work_dir=tmp_path)
    field = ram.run(env, src, rcv)
    assert 'tl_line_file' in field.metadata, (
        f"Expected RAM ramgeo tl_line_file; got keys: {list(field.metadata)}"
    )
    path = field.metadata['tl_line_file']
    assert os.path.basename(path) == 'tl.line'
    assert os.path.exists(path)


@pytest.mark.requires_binary
def test_tl_line_is_written_every_march_step_not_every_output_step(tmp_path):
    """``tl.line`` and ``tl.grid`` are NOT on one range axis. The Fortran
    writes the line trace above the ``if(mdr.eq.ndr)`` block that gates the
    grid record (``ramgeo1.5.f:420-425``), so the line has ``ndr`` rows per
    grid range. With ``ndr`` forced above 1 the two counts must differ."""
    env = uacpy.Environment(name='t', bathymetry=100.0, ssp=1500.0)
    src = uacpy.Source(depths=25.0, frequencies=200.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]),
                         ranges=np.linspace(500.0, 5000.0, 10))
    dr = 2.0
    ram = RAM(verbose=False, backend='ramgeo', dr=dr, work_dir=tmp_path)
    field = ram.run(env, src, rcv)

    # Row 3 of the deck is ``rmax dr ndr`` — the stride the binary ran with,
    # read back rather than re-derived.
    deck = Path(field.metadata['in_file']).read_text().splitlines()
    _rmax, dr_deck, ndr = deck[2].split()
    ndr = int(ndr)
    assert float(dr_deck) == pytest.approx(dr)
    assert ndr > 1, "this case is only discriminating while ndr > 1"

    ranges = read_tl_line(field.metadata['tl_line_file']).ranges
    assert ranges.size > 1
    step = float(ranges[1] - ranges[0])
    assert step == pytest.approx(dr), (
        f"tl.line rows are {step} m apart; the march step is {dr} m and the "
        f"tl.grid output spacing is dr·ndr = {dr * ndr} m")


# ----------------------------------------------------------------------
# Cleanup-on-disk: when ``cleanup=True``, the work_dir is actually wiped
# (not just unreferenced from metadata).
# ----------------------------------------------------------------------

@pytest.mark.requires_binary
def test_bellhop_pinned_work_dir_with_cleanup_true_is_wiped(tmp_path):
    """``work_dir`` pinned + ``cleanup=True`` ⇒ directory is removed
    after run(); metadata carries no ``*_file`` keys."""
    env, src, rcv = _basic_setup()
    work = tmp_path / 'bellhop_pinned'
    bh = Bellhop(verbose=False, work_dir=work, cleanup=True)
    field = bh.run(env, src, rcv)
    assert 'shd_file' not in field.metadata
    assert not work.exists(), (
        f"cleanup=True should remove the work_dir; {work} still exists"
    )


@pytest.mark.requires_binary
def test_bounce_pinned_work_dir_with_cleanup_true_is_wiped(tmp_path):
    """Bounce: work_dir pinned + cleanup=True ⇒ both .brc/.irc and the
    directory are gone after run()."""
    env = _elastic_env()
    src = uacpy.Source(depths=50.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
    work = tmp_path / 'bounce_pinned'
    bn = Bounce(verbose=False, c_low=1400.0, c_high=10000.0, rmax=10000.0,
                work_dir=work, cleanup=True)
    res = bn.run(env, src, rcv)
    assert res.angles_deg is not None and len(res.angles_deg) > 0
    assert 'brc_file' not in res.metadata
    assert not work.exists()


@pytest.mark.requires_binary
def test_bellhop_second_run_does_not_inherit_first_output(tmp_path):
    """Bellhop writes exactly one of .shd/.arr/.ray per run under a fixed
    base name, so a second run into the same pinned work_dir must neither
    advertise nor keep the first run's primary output."""
    env, src, rcv = _basic_setup()
    work = tmp_path / 'mode_switch'
    bh = Bellhop(verbose=False, work_dir=work, cleanup=False)

    field = bh.run(env, src, rcv)
    assert 'shd_file' in field.metadata
    shd_path = field.metadata['shd_file']

    arrivals = bh.run(env, src, rcv, run_mode=uacpy.RunMode.ARRIVALS)
    assert 'arr_file' in arrivals.metadata
    assert 'shd_file' not in arrivals.metadata, (
        "ARRIVALS result inherited the previous run's pressure-field path"
    )
    assert 'ray_file' not in arrivals.metadata
    assert not os.path.exists(shd_path), (
        "the previous run's .shd survived into this run's work_dir"
    )


@pytest.mark.requires_binary
def test_bellhop_broadband_records_its_scratch(tmp_path):
    """The broadband paths build the result from an inner ARRIVALS run; with
    the scratch surviving (cleanup=False) that directory must stay reachable
    from the returned Field, not leak unreferenced."""
    env, src, rcv = _basic_setup()
    bh = Bellhop(verbose=False, cleanup=False)
    hf = bh.run(env, src, rcv, run_mode=uacpy.RunMode.BROADBAND)
    assert 'arr_file' in hf.metadata
    assert os.path.exists(hf.metadata['arr_file'])

    ts = bh.run(
        env, src, rcv, run_mode=uacpy.RunMode.TIME_SERIES,
        source_waveform=np.sin(2 * np.pi * 50 * np.arange(256) / 1000.0),
        sample_rate=1000.0,
    )
    assert 'arr_file' in ts.metadata
    assert os.path.exists(ts.metadata['arr_file'])


@pytest.mark.requires_binary
def test_pinned_work_dir_cleanup_false_dir_persists(tmp_path):
    """Negative control: work_dir pinned + cleanup=False (default for
    pinned dir) ⇒ directory survives the call. Sanity-check the dual."""
    env, src, rcv = _basic_setup()
    work = tmp_path / 'persist'
    bh = Bellhop(verbose=False, work_dir=work)   # cleanup defaults False
    bh.run(env, src, rcv)
    assert work.exists() and any(work.iterdir())


# ─────────────────────────────────────────────────────────────────────────────
# Documentation-drift detection
# ─────────────────────────────────────────────────────────────────────────────


def _registered_keys_for(model_name: str) -> set:
    """Return the set of metadata keys ``_DOCUMENTED_METADATA`` declares
    for ``model_name``, unioned with the universal keys."""
    from uacpy.core.results._base import (_DOCUMENTED_METADATA,
                                          _UNIVERSAL_METADATA)
    documented = {k for (m, k) in _DOCUMENTED_METADATA if m == model_name}
    return documented | set(_UNIVERSAL_METADATA)


# (model_cls, run_kwargs) — keep small fast runs; covers the path that
# actually attaches metadata keys. ``work_dir`` is pinned so the
# ``attach_output_paths`` branch fires (cleanup=True suppresses it).
def _drift_cases():
    from uacpy.tests.conftest import engine_entry
    from uacpy.models import (
        Bellhop, Bounce, Kraken, RAM, Scooter, SPARC,
        OAST, OASN, OASR, OASP, OASSP,
    )
    raw = [
        ('Bellhop', Bellhop, {}, {}),
        ('Bounce',  Bounce,  dict(c_low=1400.0, c_high=10000.0, rmax=10000.0), {}),
        ('Kraken',  Kraken,  {}, dict(run_mode=uacpy.RunMode.MODES)),
        ('Kraken', Kraken, {}, {}),
        ('RAM',     RAM,     {}, {}),
        ('Scooter', Scooter, {}, {}),
        ('SPARC',   SPARC,   dict(n_time_samples=256), {}),
        ('OAST',    OAST,    {}, {}),
        ('OASN',    OASN,    dict(surface_noise_level_dB=70.0),
         dict(run_mode=uacpy.RunMode.COVARIANCE)),
        ('OASR',    OASR,    {}, dict(run_mode=uacpy.RunMode.REFLECTION)),
        ('OASP',    OASP,    {}, dict(run_mode=uacpy.RunMode.BROADBAND)),
        ('OASSP',   OASSP,   dict(correlation_length=5.0,
                                  spectral_exponent=2.5,
                                  n_time_samples=256,
                                  freq_min=400.0, freq_max=600.0),
         dict(run_mode=uacpy.RunMode.BROADBAND)),
    ]
    # Each case carries the markers of the installs its registry entry
    # declares, so ``pytest -m 'not requires_oases'`` deselects the OASES
    # ones at collection.
    return [
        pytest.param(
            name, cls, ce, re, id=name,
            marks=[getattr(pytest.mark, f'requires_{install}')
                   for install in engine_entry(name).requires],
        )
        for name, cls, ce, re in raw
    ]


#: The one wrapper whose drift gate lives elsewhere. OASS runs a two-binary
#: chain (an OAST producer, then OASS), so its case is built from the OASS
#: fixtures in ``test_oass.py`` (``test_every_metadata_key_is_documented``)
#: rather than from ``_basic_setup``.
_DRIFT_GATED_ELSEWHERE = {'OASS'}


def test_every_wrapper_has_a_metadata_drift_gate():
    """``_DOCUMENTED_METADATA`` is hand-maintained, so a wrapper with no case
    here can attach any key it likes and nothing says so.

    The model set is read from the engine registry rather than listed again,
    because a list is exactly what a thirteenth wrapper walks past. This
    runs without a binary: it compares names, not results."""
    from uacpy.tests.conftest import engine_names

    gated = {case.values[0] for case in _drift_cases()} | _DRIFT_GATED_ELSEWHERE
    missing = sorted(engine_names() - gated)
    assert not missing, (
        f"wrapper(s) {missing} attach result.metadata with no drift gate; add "
        f"a case to _drift_cases() (or to _DRIFT_GATED_ELSEWHERE with the "
        f"test that covers it)")
    stale = sorted(gated - engine_names())
    assert not stale, f"gate names a model uacpy.models no longer exports: {stale}"


@pytest.mark.requires_binary
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "name,model_cls,ctor_extras,run_extras",
    _drift_cases(),
)
def test_metadata_keys_are_all_documented(
    name, model_cls, ctor_extras, run_extras, tmp_path,
):
    """Every key written into ``result.metadata`` by a concrete model
    must appear in ``_DOCUMENTED_METADATA`` (or ``_UNIVERSAL_METADATA``).

    Catches drift: a wrapper adding a new ``result.metadata[k] = v`` line
    without registering ``(model_name, k)`` lets ``Result.list_metadata()``
    silently report the new key as undocumented. This parametrized check
    fails loudly instead.
    """
    env, src, rcv = _basic_setup()
    if name == 'OASR':
        # OASR needs an elastic bottom for a meaningful reflection result.
        env = _elastic_env()
    if name == 'SPARC':
        # SPARC refuses a half-space bottom; its deck takes vacuum / rigid.
        # Its run is sized like the path tests' (_sparc_source,
        # _sparc_ranges), on the same three receiver depths.
        env, src = _sparc_env(), _sparc_source()
        rcv = uacpy.Receiver(depths=rcv.depths, ranges=_sparc_ranges())
    if name == 'OASSP':
        # OASSP scatters off a rough interface; a smooth seabed leaves it
        # nothing to scatter from, and the source has to sit in the
        # realization's own frequency band.
        env, src, rcv = _rough_setup()
    work = tmp_path / f'{name.lower()}_drift'
    model = model_cls(work_dir=work, cleanup=False, verbose=False, **ctor_extras)
    result = model.run(env, src, rcv, **run_extras)

    attached = set(result.metadata.keys())
    documented = _registered_keys_for(result.model)
    undocumented = attached - documented
    assert not undocumented, (
        f"{result.model}: result.metadata has key(s) {sorted(undocumented)} "
        f"that are not registered in _DOCUMENTED_METADATA. "
        f"Add an entry per (model, key) in uacpy/core/results/_base.py or fix the "
        f"wrapper to drop the unregistered key."
    )


#: Facts of a run the result's own record states — the Field's time axis
#: (``dt``, ``sample_rate``, ``n_times``, ``times``) and ``run_settings`` —
#: which ``result.metadata`` does not copy. The drift gate above cannot see a
#: copy coming back with its registry row, so these runs pin the absence.
#: Bellhop's ray-trace ``fc`` is not one of them and stays.
_RUN_FACTS_NOT_IN_METADATA = (
    'dt', 'fs', 'nt', 't_start', 'n_frequencies',
    'source_waveform_sample_rate', 'n_modes_requested', 'leaky_modes',
    'mode_coupling', 'n_profiles', 'native_broadband', 'broadband_assembly',
)


@pytest.mark.requires_binary
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize('case', ['Bellhop TIME_SERIES', 'Kraken BROADBAND',
                                  'Kraken MODES'])
def test_run_facts_are_read_from_the_record_not_metadata(case, tmp_path):
    from uacpy.acoustic_signal import lfm_chirp
    env = make_pekeris(sound_speed=1600.0, density=1.5)
    src = uacpy.Source(depths=36.0, frequencies=100.0)
    rcv = uacpy.Receiver(depths=[50.0], ranges=[5000.0])
    if case == 'Bellhop TIME_SERIES':
        fs = 2000.0
        _, chirp = lfm_chirp(50.0, 150.0, 0.1, sample_rate=fs)
        result = Bellhop(work_dir=tmp_path, verbose=False).run(
            env, src, rcv, run_mode=uacpy.RunMode.TIME_SERIES,
            source_waveform=chirp, sample_rate=fs)
        assert result.dt == pytest.approx(1.0 / fs, rel=1e-9)
        assert 'fc' in result.metadata
    elif case == 'Kraken BROADBAND':
        result = Kraken(work_dir=tmp_path, verbose=False).run(
            env, uacpy.Source(depths=36.0,
                              frequencies=np.arange(90.0, 110.5, 1.0)),
            rcv, run_mode=uacpy.RunMode.BROADBAND)
        assert result.run_settings.engine.route == 'band'
        assert result.n_frequencies == 21
    else:
        result = Kraken(work_dir=tmp_path, verbose=False).compute_modes(
            env, src)
        assert result.run_settings.engine.n_modes is None
    copied = sorted(set(result.metadata) & set(_RUN_FACTS_NOT_IN_METADATA))
    assert not copied, (
        f"{case}: result.metadata copies {copied}, which the result's "
        f"time axis / run_settings state")


def test_documented_metadata_has_no_dead_rows():
    """Reverse direction: every registered ``(model, key)`` must be written
    somewhere in the source tree.

    ``test_metadata_keys_are_all_documented`` only checks emitted → registered,
    so a row for a key no wrapper writes any more is invisible to it. This
    static scan closes that gap without needing a binary: it greps the emitters
    (``uacpy/models``, ``uacpy/io``, ``uacpy/core``, ``uacpy/sonar``) for the
    two forms a key is written in — ``key=value`` (most keys reach metadata as
    keyword arguments to ``result_kwargs``) and a quoted ``'key'`` (dict
    literals, ``metadata['key'] = …``, ``primary_files``).
    """
    from uacpy.core.results._base import (_DOCUMENTED_METADATA,
                                          _UNIVERSAL_METADATA)

    import ast

    root = Path(uacpy.__file__).parent
    registry = root / 'core' / 'results' / '_base.py'
    sources = [
        p for sub in ('models', 'io', 'core', 'sonar')
        for p in (root / sub).rglob('*.py')
        if p != registry
    ]
    blob = '\n'.join(p.read_text(encoding='utf-8') for p in sources)
    # The registry module also holds code that writes keys (the export of a
    # result's identity); only the two registry tables are left out, so a
    # row does not count as its own writer.
    text = registry.read_text(encoding='utf-8')
    lines = text.splitlines()
    for node in ast.parse(text).body:
        targets = [t.id for t in getattr(node, 'targets', [])
                   if isinstance(t, ast.Name)]
        target = getattr(node, 'target', None)
        if isinstance(target, ast.Name):
            targets.append(target.id)
        if {'_DOCUMENTED_METADATA', '_UNIVERSAL_METADATA'} & set(targets):
            for i in range(node.lineno - 1, node.end_lineno):
                lines[i] = ''
    blob += '\n' + '\n'.join(lines)

    def _written(key: str) -> bool:
        k = re.escape(key)
        return bool(re.search(rf'\b{k}\s*=', blob)
                    or re.search(rf'''['"]{k}['"]''', blob))

    keys = {k for (_m, k) in _DOCUMENTED_METADATA} | set(_UNIVERSAL_METADATA)
    dead = sorted(k for k in keys if not _written(k))
    assert not dead, (
        f"_DOCUMENTED_METADATA registers key(s) {dead} that nothing in "
        f"uacpy/{{models,io,core,sonar}} writes. Delete the stale row(s), or "
        f"fix the emitter that was supposed to attach them."
    )


def test_a_trf_read_by_hand_describes_its_metadata(monkeypatch):
    """``uacpy.io.read_oasp_trf`` builds its Field with no model, so the
    registry rows of a file read by hand describe its keys."""
    import uacpy.io.oases_reader as oases_reader
    from uacpy.io import read_oasp_trf
    raw = {'title': 't', 'option': 'K', 'freq': np.array([100.0, 110.0]),
           'ranges': np.array([500.0]), 'depths': np.array([10.0]),
           'transfer_function': np.ones((2, 1, 1), np.complex64),
           'source_depth': 25.0, 'fc': 105.0, 'omegim': 0.0}
    monkeypatch.setattr(oases_reader, 'parse_oasp_trf',
                        lambda path, depths: raw)
    described = read_oasp_trf('x.trf', [10.0]).list_metadata()
    assert sorted(described) == ['fc', 'title']
    assert all(entry['description'] for entry in described.values())


@pytest.mark.parametrize('model', ['Scooter', 'SPARC'])
@pytest.mark.parametrize('key,words', [
    ('source_type', ('point', 'line', 'scaled')),
    ('spectrum', ('positive', 'negative', 'both')),
])
def test_the_hankel_rows_describe_the_words_hankel_transform_accepts(
        model, key, words):
    """``GreensFunction.to_field`` stamps the ``source_type`` / ``spectrum``
    it handed :func:`hankel_transform`, which accepts exactly these words and
    refuses the Acoustics-Toolbox letters; the registry row
    ``list_metadata()`` returns quotes each word."""
    from uacpy.core.acoustics import hankel_transform
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.core.results._base import _DOCUMENTED_METADATA

    G = np.ones((1, 4), dtype=complex)
    k = np.linspace(0.1, 0.4, 4)
    r = np.array([50.0])
    for word in words:
        hankel_transform(G, k, r, contour_attenuation=0.0, **{key: word})
    with pytest.raises(ConfigurationError, match=f'{key} must be'):
        hankel_transform(G, k, r, contour_attenuation=0.0, **{key: words[0][0].upper()})
    description = _DOCUMENTED_METADATA[(model, key)][1]
    for word in words:
        assert f"'{word}'" in description, (model, key, description)
