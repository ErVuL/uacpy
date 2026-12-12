"""Independent, hand-written tests for the model-agnostic MFP replica adapter
:func:`replica_bank_from_field`.

The contract tests are binary-free: they build :class:`Field` objects (one
over a ``source_depth`` axis, as a multi-depth run returns) from known complex
arrays and check the adapter reshapes them into the
exact :class:`Replicas` bank (one frequency, the candidate grid, the element axis
last) that :func:`mfp_bartlett` / :func:`mfp_mvdr` consume.
A single ``requires_binary`` test closes the physical loop: a KRAKEN ``field.exe``
pressure run, routed through the adapter, must localize a planted source — and
must agree with the modal-sum bank from :func:`replica_bank`.
"""

import numpy as np
import pytest

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results.field import Field
from uacpy.core.results import stack_fields
from uacpy.core.results.array_products import Covariance, Replicas
from uacpy.sonar.matched_field import (
    replica_bank,
    replica_bank_from_field,
    csdm,
    mfp_bartlett,
    mfp_mvdr,
)


# ── helpers ──────────────────────────────────────────────────────────────

def _pressure_field(data, *, depth, range):
    """Build a coherent {depth, range} pressure Field from a (N, R) array."""
    return Field(data=np.asarray(data), coords={"depth": depth, "range": range})


def _random_bank(n_arr, n_cz, n_cr, seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((n_arr, n_cz, n_cr))
        + 1j * rng.standard_normal((n_arr, n_cz, n_cr))
    )


def _over_source_depths(slabs, depths, coordinate_name="source_depth"):
    """The ``{depth, range}`` fields of several candidate source depths as
    one Field over ``source_depth``, as a multi-depth run returns them."""
    return stack_fields(slabs, depths, coordinate_name=coordinate_name)


# ── the field of several source depths ───────────────────────────────────

def test_a_field_over_source_depths_reproduces_the_bank_exactly():
    z_arr = np.linspace(5, 95, 8)
    cand_z = np.linspace(10, 90, 6)
    cand_r = np.linspace(500, 4000, 12)
    P = _random_bank(z_arr.size, cand_z.size, cand_r.size)

    slabs = [
        _pressure_field(P[:, i, :], depth=z_arr, range=cand_r)
        for i in range(cand_z.size)
    ]
    stack = _over_source_depths(slabs, cand_z)

    bank = replica_bank_from_field(stack, array_depths=z_arr)
    assert isinstance(bank, Replicas)
    assert bank.replicas.shape == (1, cand_z.size, cand_r.size, z_arr.size)
    assert np.array_equal(bank.replicas[0], np.moveaxis(P, 0, -1))
    assert list(bank.candidates) == ['depth', 'range']
    assert np.array_equal(bank.candidates['depth'], cand_z)
    assert np.array_equal(bank.candidates['range'], cand_r)
    assert np.array_equal(bank.receiver_positions[:, 2], z_arr)


def test_fields_on_different_range_axes_do_not_join_into_one_bank_field():
    # Same length, different range vectors across depths → silent-wrong bank;
    # one Field cannot hold them.
    z_arr = np.linspace(5, 95, 4)
    cand_z = np.array([20.0, 40.0])
    slabs = [
        _pressure_field(_random_bank(4, 1, 6, seed=0)[:, 0, :],
                        depth=z_arr, range=np.linspace(500, 4000, 6)),
        _pressure_field(_random_bank(4, 1, 6, seed=1)[:, 0, :],
                        depth=z_arr, range=np.linspace(400, 3000, 6)),  # differs
    ]
    with pytest.raises(ConfigurationError, match="different grid"):
        _over_source_depths(slabs, cand_z)


def test_fields_on_different_array_depths_do_not_join_into_one_bank_field():
    # Different array geometry across depths.
    cand_z = np.array([20.0, 40.0])
    cand_r = np.linspace(500, 4000, 6)
    slabs = [
        _pressure_field(_random_bank(4, 1, 6, seed=0)[:, 0, :],
                        depth=np.linspace(5, 95, 4), range=cand_r),
        _pressure_field(_random_bank(4, 1, 6, seed=1)[:, 0, :],
                        depth=np.linspace(10, 90, 4), range=cand_r),  # differs
    ]
    with pytest.raises(ConfigurationError, match="different grid"):
        _over_source_depths(slabs, cand_z)


def test_a_source_depth_axis_of_one_is_one_candidate_depth():
    z_arr = np.linspace(5, 95, 5)
    cand_r = np.linspace(500, 4000, 7)
    data = _random_bank(5, 1, 7)[:, 0, :]
    stack = _over_source_depths(
        [_pressure_field(data, depth=z_arr, range=cand_r)], np.array([30.0]))
    bank = replica_bank_from_field(stack, array_depths=z_arr)
    assert bank.replicas.shape == (1, 1, 7, 5)
    assert np.array_equal(bank.replicas[0, 0], data.T)


def test_bank_is_writeable_and_independent_of_field():
    # field.p is a read-only view; the returned bank must be an owned, writeable
    # copy — mutating it must not corrupt the source Field.
    z_arr = np.linspace(5, 95, 4)
    cand_r = np.linspace(500, 4000, 5)
    data = _random_bank(4, 1, 5)[:, 0, :]
    field = _pressure_field(data, depth=z_arr, range=cand_r)
    bank = replica_bank_from_field(field, array_depths=z_arr)
    assert bank.replicas.flags.writeable
    bank.replicas[0, 0, 0] = 12345.0 + 0j
    assert np.array_equal(field.p, data)          # source untouched


def test_noncanonical_axis_order_depth_last():
    # A {source_depth, range, depth} field (depth last) must still produce the
    # canonical (1, n_cand_depth, n_cand_range, N) bank.
    z_arr = np.linspace(5, 95, 6)
    cand_z = np.linspace(10, 90, 4)
    cand_r = np.linspace(500, 4000, 7)
    # data laid out as (source_depth, range, depth)
    data = _random_bank(cand_z.size, cand_r.size, z_arr.size)  # (sd, r, N)
    field = Field(data=data,
                  coords={"source_depth": cand_z, "range": cand_r, "depth": z_arr})
    bank = replica_bank_from_field(field, array_depths=z_arr)
    assert bank.replicas.shape == (1, cand_z.size, cand_r.size, z_arr.size)
    # bank[0, i, j, n] must equal data[i, j, n]
    assert np.array_equal(bank.replicas[0], data)
    assert list(bank.candidates) == ['depth', 'range']


def test_a_field_over_frequency_is_not_a_candidate_grid():
    z_arr = np.linspace(5, 95, 4)
    cand_r = np.linspace(500, 4000, 5)
    slabs = [
        _pressure_field(_random_bank(4, 1, 5, seed=k)[:, 0, :], depth=z_arr, range=cand_r)
        for k in range(3)
    ]
    stack = _over_source_depths(slabs, np.array([100.0, 200.0, 300.0]),
                                coordinate_name="frequency")
    with pytest.raises(ConfigurationError, match="'frequency'"):
        replica_bank_from_field(stack)


# ── single-Field paths ───────────────────────────────────────────────────

def test_single_multisource_field_moves_depth_to_the_element_axis():
    z_arr = np.linspace(5, 95, 7)
    cand_z = np.linspace(10, 90, 5)
    cand_r = np.linspace(500, 4000, 9)
    # canonical {source_depth, depth, range} layout: data (n_cz, N, n_cr)
    data = _random_bank(cand_z.size, z_arr.size, cand_r.size)  # (cz, N, cr)
    field = Field(
        data=data,
        coords={"source_depth": cand_z, "depth": z_arr, "range": cand_r},
    )
    bank = replica_bank_from_field(field, array_depths=z_arr)
    # depth axis (was position 1) → the element axis, last
    assert bank.replicas.shape == (1, cand_z.size, cand_r.size, z_arr.size)
    assert np.array_equal(bank.replicas[0], np.moveaxis(data, 1, -1))
    # The field's source_depth is the candidate depth.
    assert np.array_equal(bank.candidates['depth'], cand_z)


def test_single_depth_range_field_is_range_only_bank():
    z_arr = np.linspace(5, 95, 6)
    cand_r = np.linspace(500, 4000, 10)
    data = _random_bank(z_arr.size, 1, cand_r.size)[:, 0, :]  # (N, R)
    field = _pressure_field(data, depth=z_arr, range=cand_r)
    bank = replica_bank_from_field(field, array_depths=z_arr)
    assert bank.replicas.shape == (1, cand_r.size, z_arr.size)
    assert np.array_equal(bank.replicas[0], data.T)
    assert list(bank.candidates) == ['range']


# ── feeds the processors and localizes ───────────────────────────────────

@pytest.mark.parametrize("processor", ["bartlett", "mvdr"])
def test_adapter_bank_localizes_planted_source(processor):
    z_arr = np.linspace(5, 95, 12)
    cand_z = np.linspace(10, 90, 14)
    cand_r = np.linspace(500, 4000, 20)
    P = _random_bank(z_arr.size, cand_z.size, cand_r.size, seed=3)

    slabs = [
        _pressure_field(P[:, i, :], depth=z_arr, range=cand_r)
        for i in range(cand_z.size)
    ]
    stack = _over_source_depths(slabs, cand_z)
    bank = replica_bank_from_field(stack, array_depths=z_arr)

    iz, ir = 9, 13
    d = bank.replicas[0, iz, ir]              # noise-free data = that replica
    K = csdm(d[:, None])
    surf = (mfp_bartlett(K, bank) if processor == "bartlett"
            else mfp_mvdr(K, bank, diagonal_loading=1e-2))
    assert surf.shape == (cand_z.size, cand_r.size)
    assert np.unravel_index(np.nanargmax(surf.data), surf.shape) == (iz, ir)


@pytest.mark.parametrize("processor", ["bartlett", "mvdr"])
def test_the_surface_carries_the_engine_of_its_replicas(processor):
    """A bank built from a model's field keeps the model's identity and the
    processors hand it to their surface, so the surface's figure credits the
    engine, as the OASN covariance surfaces do."""
    from uacpy.models.provenance import model_provenance
    engine = model_provenance('acoustics_toolbox')
    z_arr = np.linspace(5, 95, 6)
    cand_z = np.linspace(10, 90, 4)
    cand_r = np.linspace(500, 4000, 5)
    P = _random_bank(z_arr.size, cand_z.size, cand_r.size, seed=1)
    stack = _over_source_depths(
        [_pressure_field(P[:, i, :], depth=z_arr, range=cand_r)
         for i in range(cand_z.size)], cand_z).replace(
        model='Kraken', backend='krakenc', model_source=engine)
    bank = replica_bank_from_field(stack, array_depths=z_arr)
    assert (bank.model, bank.backend, bank.model_source) == (
        'Kraken', 'krakenc', engine)
    K = csdm(bank.replicas[0, 1, 2][:, None])
    surf = (mfp_bartlett(K, bank) if processor == "bartlett"
            else mfp_mvdr(K, bank))
    assert (surf.model, surf.backend, surf.model_source) == (
        'Kraken', 'krakenc', engine)
    import matplotlib.pyplot as plt
    fig, _ = surf.plot()
    try:
        assert fig.get_supxlabel() == (
            'Model: Kraken (krakenc) — Michael B. Porter')
    finally:
        plt.close(fig)


def test_a_modal_bank_carries_the_engine_of_its_modes():
    from uacpy.core.results import Modes
    from uacpy.models.provenance import model_provenance
    engine = model_provenance('acoustics_toolbox')
    modes = Modes(k=np.array([0.40 + 1e-5j, 0.39 + 2e-5j]),
                  phi=np.arange(6.0).reshape(3, 2),
                  depths=np.array([1.0, 2.0, 3.0]), frequencies=100.0,
                  model='Kraken', backend='krakenc', model_source=engine)
    bank = replica_bank(modes, array_depths=np.array([1.5, 2.5]),
                        candidate_depths=np.array([1.2, 2.8]),
                        candidate_ranges=np.array([500.0, 900.0]))
    assert (bank.model, bank.backend, bank.model_source) == (
        'Kraken', 'krakenc', engine)


# ── error contracts ──────────────────────────────────────────────────────

def _modes():
    from uacpy.core.results import Modes
    return Modes(k=np.array([0.40 + 1e-5j, 0.39 + 2e-5j]),
                 phi=np.arange(6.0).reshape(3, 2),
                 depths=np.array([1.0, 2.0, 3.0]),
                 group_speeds=np.array([1490.0, 1480.0]),
                 frequencies=100.0, model='Kraken')


@pytest.mark.parametrize('not_a_field', [
    lambda: __import__('uacpy').core.results.ResultStack(
        [_modes(), _modes()], [10.0, 20.0]),
    lambda: [_pressure_field(np.ones((2, 3), complex), depth=np.array([1.0, 2.0]),
                             range=np.array([1.0, 2.0, 3.0]))],
])
def test_anything_but_a_field_is_refused_naming_what_it_takes(not_a_field):
    with pytest.raises(ConfigurationError,
                       match=r"^replica_bank_from_field: takes a coherent "
                             r"pressure Field; got a (ResultStack|list)") as info:
        replica_bank_from_field(not_a_field())
    assert 'source_depth axis' in str(info.value)


def test_rejects_real_tl_field():
    z_arr = np.linspace(5, 95, 5)
    cand_r = np.linspace(500, 4000, 7)
    tl = Field(data=np.abs(_random_bank(5, 1, 7)[:, 0, :]),  # real → kind 'tl'
               coords={"depth": z_arr, "range": cand_r})
    with pytest.raises(ConfigurationError, match="kind='pressure'|pressure"):
        replica_bank_from_field(tl)


def test_rejects_frequency_axis():
    z_arr = np.linspace(5, 95, 4)
    cand_r = np.linspace(500, 4000, 6)
    freqs = np.array([100.0, 150.0, 200.0])
    data = (np.random.default_rng(0).standard_normal((4, 6, 3))
            + 1j * np.random.default_rng(1).standard_normal((4, 6, 3)))
    tf = Field(data=data, coords={"depth": z_arr, "range": cand_r, "frequency": freqs})
    with pytest.raises(ConfigurationError,
                       match=r"unsupported axes \['frequency'\]"):
        replica_bank_from_field(tf)


def test_rejects_array_depths_mismatch():
    z_arr = np.linspace(5, 95, 6)
    cand_r = np.linspace(500, 4000, 8)
    field = _pressure_field(_random_bank(6, 1, 8)[:, 0, :], depth=z_arr, range=cand_r)
    with pytest.raises(ConfigurationError, match="array_depths"):
        replica_bank_from_field(field, array_depths=np.linspace(5, 95, 7))


def test_rejects_field_without_depth_axis():
    cand_z = np.linspace(10, 90, 5)
    cand_r = np.linspace(500, 4000, 8)
    data = _random_bank(cand_z.size, 1, cand_r.size)[:, 0, :]
    field = Field(data=data, coords={"source_depth": cand_z, "range": cand_r})
    with pytest.raises(ConfigurationError, match="depth"):
        replica_bank_from_field(field)


# ── cross-check vs the in-tree OASN processor (toolbox-grade reference) ──
#
# OASN (OASES) is uacpy's established, toolbox-grade MFP: it computes the
# replica Green's functions itself (`Replicas`) and processes them with its own
# Bartlett/MVDR (`Covariance.bartlett/mvdr`). The strongest validation of the
# model-agnostic adapter is therefore a *processor-equivalence* check: feed
# OASN's OWN replica vectors through `replica_bank_from_field` + our processors
# and require the SAME ambiguity surface. This isolates our code from any
# cross-model physics mismatch — given identical Green's functions, the two MFP
# pipelines must agree. Conventions differ by exactly one scalar: OASN Bartlett
# is wᴴCw, ours divides by tr(K); OASN MVDR is unnormalised, ours scales max→1.
# Both return the surface in dB re its peak, and ``reference`` recovers the
# linear surface from each.


def _linear(field):
    """The linear surface an ambiguity Field is relative to its peak of."""
    return field.reference * 10 ** (np.asarray(field.data) / 10)

def _replicas_to_field(rep, *, freq_idx=0):
    """Repackage an OASN ``Replicas`` (n_f, nz, nx, ny=1, N), candidates
    ``{'depth', 'x', 'y'}``, as one Field of ``{depth, range}`` pressure over
    ``source_depth`` — the adapter input.
    Depth-range MFP only (requires the horizontal ``y`` axis to be a singleton).
    """
    R = np.asarray(rep.replicas)
    if R.shape[3] != 1:
        raise ConfigurationError("cross-check is depth-range only (n_yr == 1)")
    z_arr = (rep.receiver_positions[:, 2] if rep.receiver_positions is not None
             else np.arange(R.shape[4], dtype=float))
    cand_r = rep.candidates['x']
    slabs = [
        Field(data=R[freq_idx, iz, :, 0, :].T,            # (N, nx)
              coords={"depth": z_arr, "range": cand_r},
              frequencies=rep.frequencies)
        for iz in range(R.shape[1])
    ]
    return _over_source_depths(slabs, rep.candidates['depth'])


def _assert_adapter_matches_oasn_processor(rep, *, rtol=1e-9, atol=1e-12):
    """Adapter + our mfp_bartlett/mfp_mvdr reproduce OASN's processor on
    identical replicas: same bank, same peak, same surface up to the known
    scalar.

    ``rtol``/``atol`` bound the surface-value match. The decisive checks (exact
    bank reproduction, identical argmax) are tolerance-independent; the value
    comparison is loosened for real OASN output, whose ``.rpo`` replicas carry
    single-precision (~1e-7) Fortran round-off.
    """
    R = np.asarray(rep.replicas)
    N = R.shape[4]

    # 1. reshaping fidelity: our bank IS the OASN replica tensor, y dropped.
    our_bank = replica_bank_from_field(_replicas_to_field(rep))
    oasn_bank = R[0, :, :, 0, :]                               # (nz, nx, N)
    assert our_bank.replicas.shape == (1, R.shape[1], R.shape[2], N)
    assert np.array_equal(our_bank.replicas[0], oasn_bank)

    # 2. plant a rank-1 + white-noise CSDM from one OASN replica.
    iz0, ix0 = R.shape[1] // 3, R.shape[2] // 2
    w = oasn_bank[iz0, ix0]
    sig = np.outer(w, w.conj())
    # A bare rank-1 outer product is singular, so MVDR would depend entirely on
    # its diagonal loading. The 5 %-of-mean-eigenvalue white floor makes K
    # invertible on its own, leaving `loading` to act identically on both
    # processors rather than being the only thing keeping the inverse finite.
    K = sig + 0.05 * (np.trace(sig).real / N) * np.eye(N)
    cov = Covariance(covariance=K[None])

    # 3. Bartlett: peaks coincide; ref == ours · tr(K).
    ref_b = _linear(cov.bartlett(rep))[0, :, :, 0]
    our_b = _linear(mfp_bartlett(K, our_bank))
    assert np.unravel_index(np.argmax(our_b), our_b.shape) == (iz0, ix0)
    assert np.unravel_index(np.argmax(ref_b), ref_b.shape) == (iz0, ix0)
    np.testing.assert_allclose(our_b * np.trace(K).real, ref_b, rtol=rtol, atol=atol)

    # 4. MVDR (same loading): peaks coincide; ours == ref normalised to max 1.
    L = 1e-2
    ref_m = _linear(cov.mvdr(rep, diagonal_loading=L))[0, :, :, 0]
    our_m = _linear(mfp_mvdr(K, our_bank, diagonal_loading=L))
    assert np.unravel_index(np.argmax(our_m), our_m.shape) == (iz0, ix0)
    np.testing.assert_allclose(
        our_m, ref_m / np.nanmax(ref_m), rtol=max(rtol, 1e-6), atol=max(atol, 1e-9))


def test_adapter_equivalent_to_oasn_processor_synthetic():
    # Binary-free: a synthetic OASN-style replica tensor drives the full
    # cross-check without needing the OASES binaries.
    rng = np.random.default_rng(7)
    N, nz, nx = 10, 12, 18
    R = (rng.standard_normal((1, nz, nx, 1, N))
         + 1j * rng.standard_normal((1, nz, nx, 1, N)))
    rcv_pos = np.zeros((N, 3))
    rcv_pos[:, 2] = np.linspace(5, 95, N)
    rep = Replicas(
        replicas=R,
        candidates={'depth': np.linspace(10, 90, nz),
                    'x': np.linspace(200, 4000, nx), 'y': np.array([0.0])},
        receiver_positions=rcv_pos,
        frequencies=[150.0],
    )
    _assert_adapter_matches_oasn_processor(rep)


@pytest.mark.requires_oases
def test_adapter_equivalent_to_oasn_processor_real():
    # Same cross-check on a real OASN replica field (requires OASES binaries).
    import uacpy
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy import Bottom
    from uacpy.models import OASN

    env = uacpy.Environment(
        name="Pekeris",
        bathymetry=100.0,
        ssp=SoundSpeedProfile.from_pairs(np.array([[0, 1500.0], [100, 1500.0]])),
        bottom=Bottom.from_halfspaces(
            np.array([0.0]),
            sound_speed=np.array([1800.0]),
            density=np.array([1.8]),
            attenuation=np.array([0.2]),
            acoustic_type="half-space",
        ),
    )
    src = uacpy.Source(depths=20.0, frequencies=150.0)
    rcv = uacpy.Receiver(depths=np.linspace(10, 90, 16), ranges=0.0)
    oasn = OASN(
        replica_zmin=10.0, replica_zmax=90.0, replica_nz=12,
        replica_xmin=200.0, replica_xmax=4000.0, replica_nx=18, replica_ny=1,   # metres, as the constructor takes
        verbose=False,
    )
    rep = oasn.compute_replicas(env, src, rcv)
    assert rep.replicas.shape[3] == 1            # depth-range grid
    # OASN .rpo replicas are single-precision Fortran output: loosen the
    # surface-value tolerance accordingly (peak/bank checks stay exact).
    _assert_adapter_matches_oasn_processor(rep, rtol=1e-5, atol=1e-9)


# ── physical loop: field.exe pressure → adapter (requires binaries) ──────

@pytest.mark.requires_binary
def test_adapter_matches_modal_bank_and_localizes():
    import uacpy
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy import Bottom
    from uacpy.models import Kraken

    env = uacpy.Environment(
        name="Pekeris",
        bathymetry=100.0,
        ssp=SoundSpeedProfile.from_pairs(np.array([[0, 1500.0], [100, 1500.0]])),
        bottom=Bottom.from_halfspaces(
            np.array([0.0]),
            sound_speed=np.array([1800.0]),
            density=np.array([1.8]),
            attenuation=np.array([0.2]),
            acoustic_type="half-space",
        ),
    )
    z_arr = np.linspace(5, 95, 16)
    cand_z = np.linspace(10, 90, 8)
    cand_r = np.linspace(500, 5000, 40)

    kraken = Kraken(verbose=False)
    modes = kraken.compute_modes(env, uacpy.Source(depths=cand_z[0], frequencies=150.0))

    # Build the bank the generic way: one run over every candidate depth,
    # receivers AT the array elements over the candidate ranges — COHERENT_TL
    # → one {source_depth, depth, range} pressure Field.
    stack = kraken.run(env, uacpy.Source(depths=cand_z, frequencies=150.0),
                       uacpy.Receiver(depths=z_arr, ranges=cand_r))

    bank_field = replica_bank_from_field(stack, array_depths=z_arr)
    bank_modal = replica_bank(modes, array_depths=z_arr, candidate_depths=cand_z,
                              candidate_ranges=cand_r)
    assert bank_field.replicas.shape == bank_modal.replicas.shape

    # Per-replica agreement up to the single global complex scalar both share:
    # unit-normalised columns must be collinear (|<a,b>| ≈ 1).
    Ef = bank_field.replicas[0].reshape(-1, z_arr.size).T
    Em = bank_modal.replicas[0].reshape(-1, z_arr.size).T
    Ef /= np.linalg.norm(Ef, axis=0, keepdims=True)
    Em /= np.linalg.norm(Em, axis=0, keepdims=True)
    coll = np.abs(np.sum(Ef.conj() * Em, axis=0))
    assert coll.min() > 0.999, f"min column collinearity = {coll.min()}"

    # And the field.exe bank localizes a planted source.
    iz, ir = 5, 22
    d = bank_field.replicas[0, iz, ir]
    surf = mfp_bartlett(csdm(d[:, None]), bank_field)
    assert np.unravel_index(np.nanargmax(surf.data), surf.shape) == (iz, ir)
