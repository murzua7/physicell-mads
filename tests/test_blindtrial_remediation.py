"""Regression and mandatory JAX invariant tests for the 15-bug BlindTrial remediation."""

from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import mads_jax
import numpy as np
import pytest
from mads_jax.audit import audit
from mads_jax.simulate import simulate

from physicell_mads.ablations.confinement import run_exp_c3_neural_tier3
from physicell_mads.ablations.control_and_stress import project_mean_budget_sigmoid
from physicell_mads.ablations.speed_and_baselines import (
    _init_gru_weights,
    _init_neural_ode_weights,
    _SingleCMAES,
    simulate_gru_trajectory,
    simulate_neural_ode_trajectory,
)
from physicell_mads.biofvm_2d import (
    biofvm_diffusion_decay_step_2d,
    biofvm_diffusion_decay_step_fast_2d,
    precompute_lod_inv_2d,
)
from physicell_mads.browning_data import DaySummary
from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    cancer_immune_step,
    default_ozik_params,
    make_ozik_initial_state,
)
from physicell_mads.constants import PHYSICELL_BIOPHYSICS
from physicell_mads.model import (
    build_physicell_2d_model,
    make_2d_dates,
    make_2d_inputs,
    make_2d_opening,
)
from physicell_mads.ontology import build_physicell_2d_ontology
from physicell_mads.parity import verify_cpp_parity
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    spheroid_macro_step,
)
from physicell_mads.uncertainty import split_rhat_and_ess

mads_jax.enable_float64()
jax.config.update("jax_enable_x64", True)


def test_biofvm_precompute_lod_inv_1voxel_axis_exact_mass() -> None:
    """P1-7: static-float precompute_lod_inv_2d matches Thomas and conserves Neumann mass for n=1."""
    nx, ny, dx = 16, 1, 20.0
    rho0 = jnp.asarray(np.linspace(1.0, 5.0, nx)[:, None], dtype=jnp.float64)
    ax_py, ay_py = precompute_lod_inv_2d(nx, ny, dt=0.25, diffusion=100000.0, decay=0.0, dx=dx)
    rho_fast = biofvm_diffusion_decay_step_fast_2d(rho0, ax_py, ay_py, dirichlet_enabled=False)
    rho_ref = biofvm_diffusion_decay_step_2d(
        rho0, dt=0.25, diffusion=100000.0, decay=0.0, dx=dx, dirichlet_enabled=False
    )
    assert float(jnp.max(jnp.abs(rho_fast - rho_ref))) <= 1e-13
    assert abs(float(jnp.sum(rho_fast)) - float(jnp.sum(rho0))) / float(jnp.sum(rho0)) <= 1e-14


def test_rectangular_grid_y_bounds_and_v2_momentum_conservation() -> None:
    """P1-8 & P2-12: rectangular grids use y_min/y_max (ny) and v3_physics=False conserves momentum."""
    cfg_sp = Spheroid2DConfig(
        nx=31, ny=19, dx_um=32.0, n_base=8, n_biofvm_substeps=4, dt_biofvm_min=0.06, n_mech_substeps=2
    )
    assert cfg_sp.y_min == -0.5 * cfg_sp.ny * cfg_sp.dx_um
    assert cfg_sp.y_max == 0.5 * cfg_sp.ny * cfg_sp.dx_um
    st0, stat = make_initial_spheroid_state(cfg_sp, r_init_um=110.0)
    st1, _ = spheroid_macro_step(st0, default_spheroid_params(), cfg_sp, stat)
    assert int(jnp.argmin(st1.o2_grid[cfg_sp.nx // 2, :])) == cfg_sp.ny // 2

    cfg_ci = CancerImmune2DConfig(
        nx=41, ny=25, dx_um=20.0, n_tumour=32, n_immune=8, n_biofvm_substeps=4, n_mech_substeps=1
    )
    assert cfg_ci.y_min == -0.5 * cfg_ci.ny * cfg_ci.dx_um
    assert cfg_ci.y_max == 0.5 * cfg_ci.ny * cfg_ci.dx_um
    ci0, ci_stat = make_ozik_initial_state(cfg_ci, seed=0)
    ci1, _ = cancer_immune_step(ci0, default_ozik_params(), cfg_ci, ci_stat, immune_active=False)
    o2_asym = float(jnp.max(jnp.abs(ci1.o2_grid - ci1.o2_grid[:, ::-1])))
    assert o2_asym < 0.5

    # v3_physics=False exact Newton 3rd law away from walls
    cfg_v2 = Spheroid2DConfig(
        nx=33, ny=33, dx_um=32.0, n_base=8, n_biofvm_substeps=4, n_mech_substeps=2, dt_mech_min=0.5, v3_physics=False
    )
    st_v2, _ = simulate_spheroid_2d(
        default_spheroid_params(), cfg_v2, r_init_um=120.0, total_days=1.5, init_phi=0.5, init_eta=0.25, use_remat=False
    )
    assert float(jnp.linalg.norm(jnp.sum(st_v2.prev_vel, axis=0))) <= 1e-12


def _copy_state(st: dict) -> dict:
    return {
        k: {hk: dict(hv) if isinstance(hv, dict) else hv for hk, hv in v.items()} if isinstance(v, dict) else v
        for k, v in st.items()
    }


def test_model_oxygen_scaling_mitosis_nonneg_grad_chem_and_large_dt_stability() -> None:
    """P0-2, P1-9, P1-10, P1-11, P0-15: all five model.py physics, AD, and audit invariants."""
    nx, ny, n_tum, n_imm = 9, 9, 16, 4
    onto = build_physicell_2d_ontology(nx=nx, ny=ny, n_tumour=n_tum, n_immune=n_imm)
    model = build_physicell_2d_model(onto, dt_min=6.0)
    base_st, base_stat = make_2d_opening(model, nx=nx, ny=ny, domain_half_um=300.0, seed=0)
    raw0 = model.init_params()
    key = jax.random.PRNGKey(0)

    # Full MADS audit still holds all 6 solid marks
    _, traj_aud = simulate(
        model, raw0, base_st, base_stat, steps=2, key=key, inputs=make_2d_inputs(onto, 2), dates=make_2d_dates(2)
    )
    rep = audit(model, trajectory=traj_aud)
    assert rep.verdict == "MADS"
    for c_key in ("C0", "C1", "C2", "C3", "C4", "C5"):
        assert rep.row[c_key][0] == "●"

    # P1-9: exhausted birth_pool stays >= 0 and eradicated tumour stays identically 0
    st_zero_pool = _copy_state(base_st)
    st_zero_pool["agents"]["tumour_cells"]["birth_pool"] = jnp.zeros((n_tum,), dtype=jnp.float64)
    fin_zp, _ = simulate(
        model, raw0, st_zero_pool, base_stat, steps=5, key=key, inputs=make_2d_inputs(onto, 5), dates=make_2d_dates(5)
    )
    assert float(jnp.min(fin_zp["agents"]["tumour_cells"]["birth_pool"])) >= 0.0

    st_dead = _copy_state(base_st)
    st_dead["agents"]["tumour_cells"]["live_prolif"] = jnp.zeros((n_tum,), dtype=jnp.float64)
    st_dead["agents"]["tumour_cells"]["cleared"] = jnp.ones((n_tum,), dtype=jnp.float64)
    _, tr_dead = simulate(
        model, raw0, st_dead, base_stat, steps=5, key=key, inputs=make_2d_inputs(onto, 5), dates=make_2d_dates(5)
    )
    assert float(tr_dead.observations["live_tumour_total"][-1]) == 0.0

    # P1-10: exact linear chemokine gradient at both interior and boundary voxels for arbitrary dx
    xc = np.asarray(base_stat["agents"]["voxels"]["x_center"], dtype=np.float64)
    yc = np.asarray(base_stat["agents"]["voxels"]["y_center"], dtype=np.float64)
    st_grad = _copy_state(base_st)
    st_grad["agents"]["voxels"]["chem_mass"] = jnp.asarray(
        (1e-3 * (xc - xc.min()) + 2e-3 * (yc - yc.min())) * float(PHYSICELL_BIOPHYSICS.voxel_volume_um3),
        dtype=jnp.float64,
    )
    _, tr_grad = simulate(
        model,
        raw0,
        st_grad,
        base_stat,
        steps=1,
        key=key,
        inputs=make_2d_inputs(onto, 1),
        dates=make_2d_dates(1),
        save=("voxels.chem_grad_x", "voxels.chem_grad_y"),
    )
    gx = np.asarray(tr_grad.saved["voxels.chem_grad_x"][0]).reshape(nx, ny)
    gy = np.asarray(tr_grad.saved["voxels.chem_grad_y"][0]).reshape(nx, ny)
    assert np.allclose(gx, 1e-3, rtol=1e-12, atol=1e-15)
    assert np.allclose(gy, 2e-3, rtol=1e-12, atol=1e-15)

    # P1-11: reverse-mode jax.grad at zero demand (alive_docked == 0) matches right-FD (non-zero & finite)
    st_z = _copy_state(base_st)
    st_z["agents"]["immune_cells"]["alive_free"] = jnp.zeros((n_imm,), dtype=jnp.float64)
    st_z["agents"]["immune_cells"]["alive_docked"] = jnp.zeros((n_imm,), dtype=jnp.float64)

    def live_from_docked(docked: jax.Array) -> jax.Array:
        st_in = _copy_state(st_z)
        st_in["agents"]["immune_cells"]["alive_docked"] = docked
        _, tr = simulate(
            model, raw0, st_in, base_stat, steps=1, key=key, inputs=make_2d_inputs(onto, 1), dates=make_2d_dates(1)
        )
        return tr.observations["live_tumour_total"][-1]

    z_imm = jnp.zeros((n_imm,), dtype=jnp.float64)
    g_dock = jax.jit(jax.grad(live_from_docked))(z_imm)
    assert bool(jnp.all(jnp.isfinite(g_dock)))
    fd_dock = float((live_from_docked(1e-7 * jnp.ones_like(z_imm)) - live_from_docked(z_imm)) / 1e-7)
    assert abs(float(jnp.sum(g_dock)) - fd_dock) <= 1e-4 * abs(fd_dock)

    # P0-15: large dt (60 min) with strong diffusion keeps o2_mass >= 0 and strictly finite
    model_60 = build_physicell_2d_model(onto, dt_min=60.0)
    raw_hi = dict(model_60.init_params(), o2_diffusion_scale=jnp.asarray(2.0, dtype=jnp.float64))
    _, tr_60 = simulate(
        model_60,
        raw_hi,
        base_st,
        base_stat,
        steps=8,
        key=key,
        inputs=make_2d_inputs(onto, 8),
        dates=make_2d_dates(8),
        save=("voxels.o2_mass", "voxels.chem_mass"),
    )
    assert bool(jnp.all(jnp.isfinite(tr_60.saved["voxels.o2_mass"])))
    assert float(jnp.min(tr_60.saved["voxels.o2_mass"])) >= 0.0
    assert float(jnp.min(tr_60.saved["voxels.chem_mass"])) >= 0.0


def test_parity_velocity_gate_rejects_velocity_corruption() -> None:
    """P2-13: verify_cpp_parity gates passed on final_prev_vel error."""
    from physicell_mads.biofvm_2d import cell_secretion_uptake_step_2d, compute_gradients_2d
    from physicell_mads.mechanics_2d import adams_bashforth_position_step_2d, pairwise_mechanics_velocity_2d

    nx, ny, dx, dt_d, vvol = 9, 9, 20.0, 0.01, 8000.0
    x_min = y_min = -90.0
    pos = jnp.array([[-40.0, -20.0], [0.0, 0.0], [40.0, 20.0], [-20.0, 60.0], [60.0, -40.0]], dtype=jnp.float64)
    vols, alive = jnp.full((5,), 2494.0), jnp.ones((5,))
    o2, _, _ = cell_secretion_uptake_step_2d(
        jnp.full((nx, ny), 38.0),
        pos,
        vols,
        alive,
        jnp.zeros((5,)),
        jnp.full((5,), 38.0),
        jnp.array([10.0, 10.0, 1.0, 10.0, 1.0]),
        dt=dt_d,
        x_min=x_min,
        y_min=y_min,
        dx=dx,
        voxel_volume=vvol,
        bilinear=False,
    )
    o2 = biofvm_diffusion_decay_step_2d(
        o2, dt=dt_d, diffusion=100000.0, decay=0.1, dx=dx, dirichlet_value=38.0, dirichlet_enabled=True
    )
    ch, _, _ = cell_secretion_uptake_step_2d(
        jnp.zeros((nx, ny)),
        pos,
        vols,
        alive,
        jnp.array([10.0, 10.0, 0.0, 10.0, 0.0]),
        jnp.ones((5,)),
        jnp.zeros((5,)),
        dt=dt_d,
        x_min=x_min,
        y_min=y_min,
        dx=dx,
        voxel_volume=vvol,
        bilinear=False,
    )
    ch = biofvm_diffusion_decay_step_2d(
        ch, dt=dt_d, diffusion=1000.0, decay=0.016, dx=dx, dirichlet_value=0.0, dirichlet_enabled=False
    )
    go2x, go2y = compute_gradients_2d(o2, dx=dx)
    gchx, gchy = compute_gradients_2d(ch, dx=dx)

    p0 = jnp.array([[-10.0, 0.0], [5.0, 0.0]], dtype=jnp.float64)
    rad, cr, ca = jnp.full((2,), 8.4), jnp.full((2,), 10.0), jnp.full((2,), 0.4)
    vel, pr = pairwise_mechanics_velocity_2d(p0, rad, jnp.ones((2,)), cr, ca, rel_max_adh_dist=1.25, eps_dist=1e-5)
    pf, vpf = adams_bashforth_position_step_2d(p0, vel, jnp.zeros_like(p0), dt=0.1)

    payload = {
        "physicell_version": "test",
        "biofvm_version": "test",
        "biofvm_2d": {
            "nx": nx, "ny": ny, "dx": dx, "x_min": x_min, "y_min": y_min, "dt": dt_d, "steps": 1, "voxel_volume": vvol,
            "oxygen": np.asarray(o2).tolist(), "chemokine": np.asarray(ch).tolist(),
            "grad_oxygen_x": np.asarray(go2x).tolist(), "grad_oxygen_y": np.asarray(go2y).tolist(),
            "grad_chemokine_x": np.asarray(gchx).tolist(), "grad_chemokine_y": np.asarray(gchy).tolist(),
        },
        "mechanics_2d": {
            "dt": 0.1, "steps": 1, "init_pos": np.asarray(p0).tolist(), "init_radii": np.asarray(rad).tolist(),
            "init_c_rep": np.asarray(cr).tolist(), "init_c_adh": np.asarray(ca).tolist(),
            "final_pos": np.asarray(pf).tolist(), "final_prev_vel": (np.asarray(vpf) + 1e3).tolist(),
            "final_pressure": np.asarray(pr).tolist(),
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "vel_bad.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(AssertionError, match="parity failed"):
            verify_cpp_parity(p)


def test_vehtari_rhat_frozen_scale_and_uncapped_ess() -> None:
    """P0-1 & P1-4: partially frozen chains fail closed, scale mismatch flagged, ESS uncapped."""
    rng = np.random.default_rng(1234)
    frozen = np.zeros((8, 400, 1), dtype=np.float64)
    frozen[6:, :, 0] = rng.normal(0.0, 1.0, size=(2, 400))
    rhat_f, ess_f = split_rhat_and_ess(frozen)
    assert np.isinf(rhat_f[0]) and ess_f[0] == 0.0

    scale = np.empty((8, 400, 1), dtype=np.float64)
    scale[:4, :, 0] = rng.normal(0.0, 0.01, size=(4, 400))
    scale[4:, :, 0] = rng.normal(0.0, 10.0, size=(4, 400))
    rhat_s, _ = split_rhat_and_ess(scale)
    assert rhat_s[0] > 1.5

    bimodal = np.empty((4, 4000, 1), dtype=np.float64)
    bimodal[:2, :, 0] = rng.normal(-10.0, 1.0, size=(2, 4000))
    bimodal[2:, :, 0] = rng.normal(+10.0, 1.0, size=(2, 4000))
    _, ess_b = split_rhat_and_ess(bimodal)
    assert ess_b[0] < 20.0


def test_budget_projection_exact_constraint_vmap_jvp_grad_and_boundary_safety() -> None:
    """P1-6: exact mean budget, zero grad(mean), zero dead-bin leak, vmap/jit/jvp/grad finite."""
    z_a = jnp.asarray([30.0] + [-30.0] * 13, dtype=jnp.float64)
    u_a = jax.jit(lambda z: project_mean_budget_sigmoid(z, 0.05))(z_a)
    assert abs(float(jnp.mean(u_a)) - 0.05) <= 1e-13

    z_c = jnp.asarray([40.0] * 6 + [-40.0] * 8, dtype=jnp.float64)
    u_c = project_mean_budget_sigmoid(z_c, 0.40)
    assert abs(float(jnp.mean(u_c)) - 0.40) <= 1e-13

    grad_mean = jax.jit(jax.grad(lambda z: jnp.mean(project_mean_budget_sigmoid(z, 0.40))))(z_c)
    assert float(jnp.max(jnp.abs(grad_mean))) <= 1e-14

    grad_u0 = jax.jit(jax.grad(lambda z: project_mean_budget_sigmoid(z, 0.40)[0]))(z_c)
    assert float(jnp.max(jnp.abs(grad_u0[6:]))) <= 1e-14

    # vmap + forward-mode jvp + extreme saturated boundary (sum(w)==0 -> finite zero grad, no NaN!)
    z_batch = jnp.stack([z_c, jnp.zeros_like(z_c), jnp.asarray([1000.0] * 6 + [-1000.0] * 8)], axis=0)
    u_batch = jax.jit(jax.vmap(lambda z: project_mean_budget_sigmoid(z, 0.40)))(z_batch)
    assert bool(jnp.all(jnp.isfinite(u_batch)))
    g_sat = jax.jit(jax.grad(lambda z: project_mean_budget_sigmoid(z, 0.40)[0]))(z_batch[2])
    assert bool(jnp.all(jnp.isfinite(g_sat)))
    _, jvp_out = jax.jvp(lambda z: project_mean_budget_sigmoid(z, 0.40), (z_c,), (jnp.ones_like(z_c),))
    assert float(jnp.max(jnp.abs(jvp_out))) <= 1e-14

    # NaN propagation & invalid target_mean refusal
    with pytest.raises(ValueError, match="strictly in"):
        project_mean_budget_sigmoid(z_c, 1.0)
    assert bool(jnp.all(jnp.isnan(project_mean_budget_sigmoid(z_c.at[0].set(jnp.nan), 0.40))))


def test_blackbox_time_grid_interpolation_validation_and_cmaes_nan() -> None:
    """P2-14: single-day zero warnings, sub-grid interpolation, past-day ValueError, all-NaN CMA-ES."""
    w_ode = _init_neural_ode_weights(seed=1, hidden=8)
    w_gru = _init_gru_weights(seed=1, hidden=8)
    w_ode["b3"] = w_ode["b3"] + 0.5
    w_gru["bo"] = w_gru["bo"] + 0.5

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        r1, _, _ = simulate_neural_ode_trajectory(w_ode, 200.0, 0.2, 0.1, 21.0, np.array([21.0]))
        r2, _, _ = simulate_gru_trajectory(w_gru, 200.0, 0.2, 0.1, 21.0, np.array([21.0]))
    assert len(rec) == 0 and float(r1[0]) == 200.0 and float(r2[0]) == 200.0

    r_g, _, _ = simulate_gru_trajectory(w_gru, 200.0, 0.2, 0.1, 4.0, np.array([4.0, 4.25, 5.25]))
    assert float(abs(r_g[1] - r_g[0])) > 1.0
    r_o, _, _ = simulate_neural_ode_trajectory(w_ode, 200.0, 0.2, 0.1, 4.0, np.array([4.0, 4.1, 4.6]))
    assert float(abs(r_o[1] - r_o[0])) > 1.0

    with pytest.raises(ValueError, match="earlier than"):
        simulate_neural_ode_trajectory(w_ode, 200.0, 0.2, 0.1, 4.0, np.array([3.0, 4.0, 5.0]))
    with pytest.raises(ValueError, match="earlier than"):
        simulate_gru_trajectory(w_gru, 200.0, 0.2, 0.1, 4.0, np.array([3.0, 4.0, 5.0]))

    cma = _SingleCMAES(np.zeros((4,)), sigma0=0.5, popsize=8, seed=0)
    cma.tell(cma.ask(), np.full((8,), np.nan))
    assert not np.isfinite(cma.best_val)


def test_exp_c3_oos_preserves_nonzero_init_shells() -> None:
    """P1-3: evaluating run_exp_c3_neural_tier3 on identical train/oos non-zero shells matches exactly."""
    cfg = Spheroid2DConfig(
        nx=15, ny=15, dx_um=64.0, n_base=4, dt_macro_min=720.0, n_biofvm_substeps=2, n_mech_substeps=1
    )
    p0 = default_spheroid_params()
    _, obs = simulate_spheroid_2d(
        p0, cfg, r_init_um=217.0, total_days=1.0, init_phi=0.60, init_eta=0.25, use_remat=False
    )
    summ = tuple(
        DaySummary("s", 5000, d, 10, float(obs.r_area_um[i]), float(obs.phi[i]), float(obs.eta[i]), 5.0, 0.02, 0.02)
        for d, i in ((4, 0), (5, 2))
    )
    res = run_exp_c3_neural_tier3(
        cfg, summ, pack_unconstrained(p0), synth_train_summary=summ, synth_oos_summary=summ, n_steps=1
    )
    tr_nrmse = float(res["synthetic_outside_menu"]["train"]["metrics"]["composite_nrmse"])
    oos_nrmse = float(res["synthetic_outside_menu"]["oos_metrics"]["composite_nrmse"])
    assert abs(oos_nrmse - tr_nrmse) <= 1e-12
