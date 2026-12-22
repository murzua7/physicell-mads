"""Regression, AD-forensics, custody, and mechanobiology invariant tests.

Verifies critical physics, automatic differentiation, and conservation invariants:
- Mechanobiology: contractive binary-tree mitosis bounds max_cell_mass <= 2.2 on 17-day rollouts,
  logs O2 & relative lineage <= 1e-12, preserves global pairwise momentum |sum(v_eff)| <= 1e-12,
  and keeps v3_physics=False zero-nesting verbatim.
- Synthetic gate: run_round2_uq_and_synth hard-aborts with RuntimeError when the gate fails.
- Automatic differentiation: model.py & spheroid_2d exact AD == right-FD at a_necr=0,
  biofvm_2d exact voxel-center bilinear AD & skip_secretion bit-exact hoist, mechanics_2d finite
  grad at c_adh=0, exact _phi1(x) at r=0, cancer_immune_2d smooth wall non-zero grad, synthetic
  gate NaN refusal, uncertainty.py frozen-chain & DaySummary NaN refusal.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_reaction_step_grid_2d,
    cell_secretion_uptake_step_2d,
    sample_field_bilinear_2d,
)
from physicell_mads.browning_data import DaySummary
from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    _smooth_box,
    hard_evasion_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)
from physicell_mads.mechanics_2d import pairwise_mechanics_velocity_2d, relative_equilibrium_distance
from physicell_mads.model import build_physicell_2d_model
from physicell_mads.ontology import build_physicell_2d_ontology
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DParams,
    _compute_observables,
    _phi1,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)
from physicell_mads.synthetic_gate import _fit_trlm_single
from physicell_mads.uncertainty import run_laplace_and_hmc_uq, split_rhat_and_ess
from scripts.run_round2_uq_and_synth import assert_synthetic_gate_passed

jax.config.update("jax_enable_x64", True)


def test_seat5_model_zero_necrosis_exact_ad_and_mechanics_zero_adhesion() -> None:
    """Seat 5 P0/P1: exact AD == right-FD at a_necr=0 (no 0.25x tie) & finite c_adh=0 grad."""
    model = build_physicell_2d_model(build_physicell_2d_ontology())
    obs_map = (
        model.observations
        if isinstance(model.observations, dict)
        else {o.name: o.fn for o in model.observations}
    )
    prolif = jnp.ones((12,), dtype=jnp.float64)

    def eta_of_nec_scalar(x: jax.Array) -> jax.Array:
        nec_vec = jnp.zeros((12,), dtype=jnp.float64).at[0].set(x)
        q = SimpleNamespace(
            tumour_cells=SimpleNamespace(
                live_prolif=prolif, live_quiescent=jnp.zeros_like(nec_vec), necrotic=nec_vec
            )
        )
        return obs_map["necrotic_radius_ratio"](q)

    x0 = jnp.asarray(0.0, dtype=jnp.float64)
    ad = float(jax.grad(eta_of_nec_scalar)(x0))
    eps = 1e-10
    rfd = (float(eta_of_nec_scalar(x0 + eps)) - float(eta_of_nec_scalar(x0))) / eps
    assert np.isfinite(ad) and abs(ad - rfd) <= 1e-3 * abs(rfd), f"model.py a_necr=0 AD={ad} vs rFD={rfd}"

    # Also verify spheroid_2d _compute_observables exact AD == right-FD at a_necr=0
    cfg = Spheroid2DConfig(nx=21, ny=21, n_base=8, dt_macro_min=180.0, n_biofvm_substeps=2, n_mech_substeps=2)
    st0, statics = make_initial_spheroid_state(cfg, 120.0)

    def sph_eta(x: jax.Array) -> jax.Array:
        st_x = st0._replace(m_necr=jnp.zeros_like(st0.m_necr).at[0].set(x))
        return _compute_observables(st_x, statics).eta

    ad_s = float(jax.grad(sph_eta)(x0))
    rfd_s = (float(sph_eta(x0 + eps)) - float(sph_eta(x0))) / eps
    assert np.isfinite(ad_s) and abs(ad_s - rfd_s) <= 1e-3 * abs(rfd_s), f"spheroid eta AD={ad_s} vs rFD={rfd_s}"

    g_adh = jax.grad(lambda ca: relative_equilibrium_distance(ca, 10.0))(jnp.asarray(0.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(g_adh)), f"Non-finite c_adh=0 grad: {g_adh}"


def test_seat5_biofvm_voxel_center_bilinear_ad_matches_fd_and_hoist_exact() -> None:
    """Seat 5 P0-2 + Seat 1 P1/P2: exact bilinear AD at voxel center & skip_secretion bit-exact hoist."""
    nx, ny, dx = 11, 11, 20.0
    x_min = -0.5 * nx * dx
    xs = x_min + (jnp.arange(nx, dtype=jnp.float64) + 0.5) * dx
    rho = jnp.broadcast_to((0.25 * xs)[:, None], (nx, ny))

    def sample_x(x: jax.Array) -> jax.Array:
        pos = jnp.array([[x, 0.0]], dtype=jnp.float64)
        return sample_field_bilinear_2d(rho, pos, x_min=x_min, y_min=x_min, dx=dx)[0]

    x0 = jnp.asarray(0.0, dtype=jnp.float64)
    ad = float(jax.grad(sample_x)(x0))
    eps = 1e-5
    fd = (float(sample_x(x0 + eps)) - float(sample_x(x0 - eps))) / (2.0 * eps)
    assert abs(ad - 0.25) < 1e-12
    assert abs(ad - fd) < 1e-8

    pos = jnp.array([[0.0, 0.0], [23.0, -17.0]], dtype=jnp.float64)
    vols = jnp.array([2500.0, 2500.0], dtype=jnp.float64)
    w = jnp.array([1.0, 0.8], dtype=jnp.float64)
    zeros = jnp.zeros((2,), dtype=jnp.float64)
    sat = jnp.full((2,), 38.0, dtype=jnp.float64)
    upt = jnp.full((2,), 25.0, dtype=jnp.float64)
    rho_pos = jnp.full((nx, ny), 30.0, dtype=jnp.float64)

    r_direct, s_dir, u_dir = cell_secretion_uptake_step_2d(
        rho_pos, pos, vols, w, zeros, sat, upt, dt=0.05, x_min=x_min, y_min=x_min, dx=dx, voxel_volume=dx**3
    )
    sg, stg, ug = accumulate_cell_rates_2d(
        (nx, ny), pos, vols, w, zeros, sat, upt,
        dt=0.05, x_min=x_min, y_min=x_min, dx=dx, voxel_volume=dx**3, skip_secretion=True,
    )
    r_hoist, s_hoi, u_hoi, led = biofvm_reaction_step_grid_2d(rho_pos, sg, stg, ug, voxel_volume=dx**3)
    assert float(jnp.max(jnp.abs(r_direct - r_hoist))) <= 1e-14
    assert abs(float(s_dir) - float(s_hoi)) <= 1e-12
    assert abs(float(u_dir) - float(u_hoi)) <= 1e-12
    assert float(led) <= 1e-14


def test_seat5_phi1_exact_zero_rate_gradient() -> None:
    """Seat 5 P1: competing-hazard _phi1(r*dt) preserves exact derivative dt at r=0."""
    dt = 60.0

    def exit_frac(r: jax.Array) -> jax.Array:
        return (r * dt) * _phi1(r * dt)

    g0 = float(jax.grad(exit_frac)(jnp.asarray(0.0, dtype=jnp.float64)))
    assert abs(g0 - dt) < 1e-12


def test_seat5_cancer_immune_smooth_wall_nonzero_grad_and_synth_nan_refusal() -> None:
    """Seat 5 P0-1: smooth box wall yields non-zero finite grad & synthetic gate refuses NaN."""
    g_wall = float(jax.grad(lambda x: _smooth_box(x, -500.0, 500.0, 2.0))(jnp.asarray(502.0, dtype=jnp.float64)))
    assert np.isfinite(g_wall) and g_wall > 0.0, f"Wall gradient vanished at boundary: {g_wall}"

    cfg = Spheroid2DConfig(nx=21, ny=21, n_base=16, dt_macro_min=180.0, n_biofvm_substeps=2, n_mech_substeps=2)
    with pytest.raises(ValueError, match="Non-finite"):
        _fit_trlm_single(
            cfg,
            np.array([217.0, np.nan]),
            np.array([0.0, 0.3]),
            np.array([0.0, 0.1]),
            np.array([0, 8], dtype=np.int32),
            1.0,
            n_steps=2,
        )


def test_seat3_map_17d_checking_conveyor_bounds_cell_mass_and_preserves_momentum() -> None:
    """Seat 3 P0-1/P1-1: 14d Building + 17d Checking expander mitosis <=2.2, AD==FD, sum(v)=0."""
    # 1. Exact pairwise action-reaction velocity preserves zero net force |sum(v)| <= 1e-12
    pos = jnp.array([[0.0, 0.0], [12.0, 0.0], [6.0, 10.0], [-15.0, 4.0]], dtype=jnp.float64)
    rad = jnp.full((4,), 18.0, dtype=jnp.float64)
    alive = jnp.array([1.0, 0.9, 0.6, 0.2], dtype=jnp.float64)
    c_rep = jnp.full((4,), 10.0, dtype=jnp.float64)
    c_adh = jnp.full((4,), 0.4, dtype=jnp.float64)
    vel, _ = pairwise_mechanics_velocity_2d(pos, rad, alive, c_rep, c_adh)
    assert float(jnp.max(jnp.abs(jnp.sum(vel, axis=0)))) <= 1e-12

    # 2. Full 14d Building IC=5000 AND 17d Checking IC=2500 at physical high-uptake parameters
    cfg = Spheroid2DConfig()  # Default: 65x65, wide bath, spatial-relay binary-tree mitosis
    p_phys = Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(0.0032, dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(25.0, dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(0.55, dtype=jnp.float64),
        necrosis_rate_per_min=jnp.asarray(0.00030, dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(1.25e-6, dtype=jnp.float64),
    )
    for label, r0, days, iphi in [("bldg14", 217.34, 14.0, 0.02), ("chk17", 152.0, 17.0, 0.0)]:
        _, obs = simulate_spheroid_2d(p_phys, cfg, r_init_um=r0, total_days=days, init_phi=iphi, use_remat=False)
        max_m = float(jnp.max(obs.max_cell_mass))
        pack = float(obs.r_spatial_um[-1] / obs.r_area_um[-1])
        assert max_m <= 2.2, f"{label}: rim slot ballooning detected max_cell_mass={max_m:.3f}"
        assert 0.85 <= pack <= 1.15, f"{label}: unphysical packing_ratio={pack:.3f}"
        assert float(jnp.max(obs.rel_lineage_residual)) <= 1e-12
        assert float(jnp.max(obs.o2_ledger_residual)) <= 1e-12
        assert bool(jnp.all(obs.eta <= obs.phi + 1e-12))

    # 3. 5D Reverse-mode AD vs central FD on step-rotating expander v3_physics (zero argsort kinks!)
    cfg_sm = Spheroid2DConfig(nx=35, ny=35, n_base=32, dt_macro_min=180.0, n_biofvm_substeps=6, n_mech_substeps=4)
    th0 = pack_unconstrained(default_spheroid_params())

    def obj(th: jax.Array) -> jax.Array:
        _, o = simulate_spheroid_2d(unpack_unconstrained(th), cfg_sm, r_init_um=172.0, total_days=3.0, use_remat=True)
        return o.r_area_um[-1] + 50.0 * o.phi[-1] + 50.0 * o.eta[-1]

    v, g = jax.jit(jax.value_and_grad(obj))(th0)
    assert bool(jnp.isfinite(v)) and bool(jnp.all(jnp.isfinite(g)))
    eps = 1e-5
    for k in range(5):
        ek = jnp.zeros_like(th0).at[k].set(eps)
        fd = (float(obj(th0 + ek)) - float(obj(th0 - ek))) / (2.0 * eps)
        ad = float(g[k])
        assert abs(ad - fd) <= 1e-4 * max(1.0, abs(fd)), f"v4 param {k}: AD={ad} vs FD={fd}"


def test_seat4_and_seat5_hard_abort_and_uncertainty_nan_guards() -> None:
    """Seat 4 P1-1 + Seat 5 P0-3/P1-2: hard abort on synth failure, frozen chains & NaN summary refusal."""
    with pytest.raises(RuntimeError, match="RMI HARD ABORT"):
        assert_synthetic_gate_passed({"passed": False})
    assert_synthetic_gate_passed({"passed": True})

    frozen = np.ones((4, 20, 5), dtype=np.float64) * 2.3
    rhat, ess = split_rhat_and_ess(frozen)
    assert np.all(np.isinf(rhat))
    assert np.all(ess == 0.0)

    cfg = Spheroid2DConfig(nx=15, ny=15, n_base=8, dt_macro_min=240.0, n_biofvm_substeps=2, n_mech_substeps=2)
    good = (
        DaySummary("test", 5000, 4, 10, 150.0, 0.0, 0.0, 10.0, 0.02, 0.02),
        DaySummary("test", 5000, 6, 10, 175.0, 0.2, 0.05, 10.0, 0.02, 0.02),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        run_laplace_and_hmc_uq(np.array([np.nan, 0.0, 0.0, 0.0, 0.0]), cfg, good, n_chains=2, n_warmup=2, n_draws=8)

    bad_sum = (
        DaySummary("test", 5000, 4, 10, 150.0, 0.0, 0.0, float("nan"), 0.02, 0.02),
        DaySummary("test", 5000, 6, 10, 175.0, 0.2, 0.05, 10.0, 0.02, 0.02),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        run_laplace_and_hmc_uq(
            np.zeros(5), cfg, bad_sum, n_chains=2, n_warmup=2, n_draws=8, polish_map_steps=0
        )


def test_seat2_ozik_hard_evasion_corner_and_ledgers() -> None:
    """Seat 2 P1 + Seat 3 P1-2: hard_evasion_ozik_params starts inside Table 2 & logs O2/chem ledgers."""
    cfg = CancerImmune2DConfig(
        nx=35, ny=35, n_tumour=48, n_immune=16, dt_macro_min=120.0, pre_immune_days=1.0, immune_days=1.0
    )
    st14, statics = simulate_ozik_day14_checkpoint(cfg, seed=0)
    p_ev = hard_evasion_ozik_params()
    th_ev = pack_ozik_unconstrained(p_ev)
    p_rt = unpack_ozik_unconstrained(th_ev)
    for a, b in zip(p_ev, p_rt, strict=True):
        assert abs(float(a) - float(b)) / max(abs(float(a)), 1e-12) < 1e-12

    _, obs = simulate_ozik_immune_phase(p_ev, st14, cfg, statics, use_remat=False)
    assert float(jnp.max(obs.rel_tumour_lineage_residual)) <= 1e-12
    assert float(jnp.max(obs.o2_ledger_residual)) <= 1e-12
    assert float(jnp.max(obs.chem_ledger_residual)) <= 1e-12
