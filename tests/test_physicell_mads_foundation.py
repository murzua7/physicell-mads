"""Foundation verification suite for physicell-mads (ontology, audit, physics, AD, Browning data)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import mads_jax
import numpy as np
import pytest
from mads_jax.audit import audit
from mads_jax.ontology.io import from_toml, to_toml
from mads_jax.simulate import simulate

from physicell_mads.biofvm_2d import (
    audit_neumann_mass_balance_2d,
    biofvm_diffusion_decay_step_2d,
    biofvm_diffusion_decay_step_fast_2d,
    cell_secretion_uptake_step_2d,
    compute_gradients_2d,
    precompute_lod_inv_2d,
    sample_field_bilinear_2d,
    thomas_solve_1d,
)
from physicell_mads.browning_data import (
    DEFAULT_BROWNING_CSV,
    file_sha256,
    invert_greenspan_steady_state,
    load_all_browning_records,
    load_rmi_split,
    score_spheroid_rmse,
    summarize_by_day,
)
from physicell_mads.constants import BROWNING_TABLE1_WM983B, PHYSICELL_BIOPHYSICS
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    audit_action_reaction_2d,
    elastic_docking_velocity_2d,
    pairwise_mechanics_velocity_2d,
    relative_equilibrium_distance,
    smooth_virtual_wall_velocity_2d,
)
from physicell_mads.model import (
    build_physicell_2d_model,
    make_2d_dates,
    make_2d_inputs,
    make_2d_opening,
)
from physicell_mads.ontology import DEFAULT_TOML_PATH, build_physicell_2d_ontology

mads_jax.enable_float64()


# ---------------------------------------------------------------------------
# 1. Ontology & MADS 6-mark audit
# ---------------------------------------------------------------------------
def test_ontology_check_and_toml_roundtrip() -> None:
    onto = build_physicell_2d_ontology(nx=9, ny=9, n_tumour=16, n_immune=4)
    warnings = onto.check()
    assert warnings == []
    text = to_toml(onto)
    reloaded = from_toml(text)
    assert reloaded.check() == []
    assert to_toml(reloaded) == text
    assert DEFAULT_TOML_PATH.is_file()
    disk_onto = from_toml(DEFAULT_TOML_PATH.read_text(encoding="utf-8"))
    assert disk_onto.check() == []


def test_full_mads_audit_all_six_marks_and_conservation() -> None:
    onto = build_physicell_2d_ontology(nx=9, ny=9, n_tumour=16, n_immune=4)
    onto.check()
    model = build_physicell_2d_model(onto)
    assert model.report.warnings == []

    state, statics = make_2d_opening(model, nx=9, ny=9)
    inputs = make_2d_inputs(onto, steps=4)
    dates = make_2d_dates(steps=4)
    final, traj = simulate(
        model,
        model.init_params(),
        state,
        statics,
        steps=4,
        inputs=inputs,
        dates=dates,
        key=jax.random.PRNGKey(0),
    )

    rep = audit(model, trajectory=traj)
    assert rep.verdict == "MADS"
    for key in ("C0", "C1", "C2", "C3", "C4", "C5"):
        assert rep.row[key][0] == "●", f"{key} failed: {rep.row[key]}"
    assert rep.departures["unused reads"] == []
    assert rep.departures["unnamed discrete operations"] == []
    assert rep.departures["unconserved stocks"] == []

    # Verify all four Tier-0 conserved ledgers hold to machine precision
    o2_0 = float(
        jnp.sum(state["agents"]["voxels"]["o2_mass"])
        + jnp.sum(state["agents"]["voxels"]["o2_reservoir"])
        + jnp.sum(state["agents"]["tumour_cells"]["o2_taken"])
        + jnp.sum(state["agents"]["immune_cells"]["o2_taken"])
    )
    o2_f = float(
        jnp.sum(final["agents"]["voxels"]["o2_mass"])
        + jnp.sum(final["agents"]["voxels"]["o2_reservoir"])
        + jnp.sum(final["agents"]["tumour_cells"]["o2_taken"])
        + jnp.sum(final["agents"]["immune_cells"]["o2_taken"])
    )
    assert abs(o2_f - o2_0) <= 1e-8 * max(1.0, abs(o2_0))

    chem_0 = float(
        jnp.sum(state["agents"]["voxels"]["chem_mass"])
        + jnp.sum(state["agents"]["voxels"]["chem_reservoir"])
    )
    chem_f = float(
        jnp.sum(final["agents"]["voxels"]["chem_mass"])
        + jnp.sum(final["agents"]["voxels"]["chem_reservoir"])
    )
    assert abs(chem_f - chem_0) <= 1e-9

    def tum_total(st):
        a = st["agents"]["tumour_cells"]
        return float(
            jnp.sum(
                a["live_prolif"]
                + a["live_quiescent"]
                + a["apoptotic"]
                + a["necrotic"]
                + a["cleared"]
                + a["birth_pool"]
            )
        )

    def imm_total(st):
        a = st["agents"]["immune_cells"]
        return float(jnp.sum(a["alive_free"] + a["alive_docked"] + a["apoptotic"] + a["cleared"]))

    assert abs(tum_total(final) - tum_total(state)) <= 1e-12
    assert abs(imm_total(final) - imm_total(state)) <= 1e-12

    # Non-negative densities & Browning radial ordering 0 <= eta <= phi < 1
    assert float(jnp.min(final["agents"]["voxels"]["o2_mass"])) >= 0.0
    assert float(jnp.min(final["agents"]["voxels"]["chem_mass"])) >= 0.0
    phi = float(traj.observations["inhibited_radius_ratio"][-1])
    eta = float(traj.observations["necrotic_radius_ratio"][-1])
    assert 0.0 <= eta <= phi < 1.0


def test_model_reverse_mode_grad_matches_finite_differences_and_jit_vmap() -> None:
    onto = build_physicell_2d_ontology(nx=7, ny=7, n_tumour=8, n_immune=3)
    model = build_physicell_2d_model(onto)
    state, statics = make_2d_opening(model, nx=7, ny=7)
    inputs = make_2d_inputs(onto, steps=3)
    dates = make_2d_dates(steps=3)
    base_params = model.init_params()

    def loss_fn(kill_rate: jax.Array, prolif_rate: jax.Array) -> jax.Array:
        p = dict(base_params)
        p["immune_kill_rate"] = kill_rate
        p["prolif_rate"] = prolif_rate
        _, tr = simulate(model, p, state, statics, steps=3, inputs=inputs, dates=dates, key=jax.random.PRNGKey(1))
        return tr.observations["live_tumour_total"][-1]

    k0 = jnp.asarray(base_params["immune_kill_rate"], dtype=jnp.float64)
    r0 = jnp.asarray(base_params["prolif_rate"], dtype=jnp.float64)

    # Reverse-mode grad under jax.jit
    g_k, g_r = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(k0, r0)
    assert jnp.isfinite(g_k) and jnp.isfinite(g_r)
    # Biological sign checks: higher kill rate lowers tumour; higher prolif rate raises tumour
    assert float(g_k) < 0.0
    assert float(g_r) > 0.0

    # Central finite-difference agreement (6-digit accuracy)
    eps = 1e-6
    fd_k = (float(loss_fn(k0 + eps, r0)) - float(loss_fn(k0 - eps, r0))) / (2.0 * eps)
    fd_r = (float(loss_fn(k0, r0 + eps)) - float(loss_fn(k0, r0 - eps))) / (2.0 * eps)
    assert abs(float(g_k) - fd_k) / max(abs(fd_k), 1e-12) < 1e-5
    assert abs(float(g_r) - fd_r) / max(abs(fd_r), 1e-12) < 1e-5

    # jax.vmap batching trace test over 3 kill rates
    ks = jnp.array([0.02, 0.06667, 0.2], dtype=jnp.float64)
    batch_out = jax.jit(jax.vmap(lambda k: loss_fn(k, r0)))(ks)
    assert batch_out.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(batch_out)))
    assert float(batch_out[0]) > float(batch_out[1]) > float(batch_out[2])


# ---------------------------------------------------------------------------
# 2. BioFVM 2D exact conservation, non-negativity, AD, and NaN rejection
# ---------------------------------------------------------------------------
def test_biofvm_2d_neumann_mass_balance_and_gradients() -> None:
    rng = np.random.default_rng(42)

    # Exact Thomas solver agreement vs dense linear solve in float64
    n = 17
    sub = jnp.full((n - 1,), -0.25, dtype=jnp.float64)
    sup = jnp.full((n - 1,), -0.25, dtype=jnp.float64)
    main = jnp.full((n,), 1.5008, dtype=jnp.float64).at[0].set(1.2508).at[-1].set(1.2508)
    rhs = jnp.asarray(rng.uniform(0.1, 3.0, size=(n,)), dtype=jnp.float64)
    dense_a = jnp.diag(main) + jnp.diag(sub, k=-1) + jnp.diag(sup, k=1)
    x_thomas = thomas_solve_1d(sub, main, sup, rhs)
    x_dense = jnp.linalg.solve(dense_a, rhs)
    assert float(jnp.max(jnp.abs(x_thomas - x_dense))) <= 1e-14

    rho0 = jnp.asarray(rng.uniform(0.1, 2.0, size=(15, 15)), dtype=jnp.float64)
    resid = audit_neumann_mass_balance_2d(
        rho0, dt=0.01, diffusion=1000.0, decay=0.016, dx=20.0, voxel_volume=8000.0
    )
    assert resid <= 1e-14

    # Fast precomputed LOD inverse matches Thomas sweep to machine epsilon (Dirichlet & Neumann)
    for d_val, decay_val, use_dir in ((100000.0, 0.1, True), (1000.0, 0.016, False)):
        ax_inv, ay_inv = precompute_lod_inv_2d(
            15, 15, dt=0.01, diffusion=d_val, decay=decay_val, dx=20.0
        )
        r_ref = biofvm_diffusion_decay_step_2d(
            rho0,
            dt=0.01,
            diffusion=d_val,
            decay=decay_val,
            dx=20.0,
            dirichlet_value=38.0,
            dirichlet_enabled=use_dir,
        )
        r_fast = biofvm_diffusion_decay_step_fast_2d(
            rho0, ax_inv, ay_inv, dirichlet_value=38.0, dirichlet_enabled=use_dir
        )
        assert float(jnp.max(jnp.abs(r_fast - r_ref))) <= 1e-13

    # Pure diffusion (decay=0) conserves mass identically to machine epsilon
    resid_pure = audit_neumann_mass_balance_2d(
        rho0, dt=0.01, diffusion=100000.0, decay=0.0, dx=20.0, voxel_volume=8000.0
    )
    assert resid_pure <= 1e-14

    # Backward-Euler cell uptake/secretion exact mass accounting (both bilinear & nearest-voxel)
    pos_mass = jnp.array([[-40.0, 20.0], [0.0, 0.0], [160.0, -160.0]], dtype=jnp.float64)
    vols_mass = jnp.full((3,), 2494.0, dtype=jnp.float64)
    alive_mass = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float64)
    for use_bilinear in (True, False):
        rho_u, sec_m, upt_m = cell_secretion_uptake_step_2d(
            rho0,
            pos_mass,
            vols_mass,
            alive_mass,
            secretion_rates=jnp.array([10.0, 5.0, 10.0]),
            saturation_densities=jnp.array([1.0, 1.0, 1.0]),
            uptake_rates=jnp.array([0.0, 10.0, 2.0]),
            dt=0.01,
            x_min=-150.0,
            y_min=-150.0,
            dx=20.0,
            voxel_volume=8000.0,
            bilinear=use_bilinear,
        )
        m0 = float(jnp.sum(rho0) * 8000.0)
        m1 = float(jnp.sum(rho_u) * 8000.0)
        assert abs((m1 - m0) - float(sec_m - upt_m)) / max(1.0, m0) <= 1e-14

    # Loud NaN rejection
    bad = rho0.at[3, 3].set(jnp.nan)
    with pytest.raises(ValueError, match="non-finite"):
        audit_neumann_mass_balance_2d(
            bad, dt=0.01, diffusion=1000.0, decay=0.016, dx=20.0, voxel_volume=8000.0
        )

    # Reverse-mode grad through implicit Thomas solver + bilinear cell uptake/secretion
    pos = jnp.array([[-40.0, 20.0], [0.0, 0.0], [60.0, -30.0]], dtype=jnp.float64)
    vols = jnp.full((3,), 2494.0, dtype=jnp.float64)
    alive = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float64)  # includes zero-weight masked slot!

    def step_loss(d_coeff: jax.Array, pos_in: jax.Array) -> jax.Array:
        rho1 = biofvm_diffusion_decay_step_2d(
            rho0,
            dt=0.01,
            diffusion=d_coeff,
            decay=0.1,
            dx=20.0,
            dirichlet_value=38.0,
            dirichlet_enabled=True,
        )
        rho2, sec, upt = cell_secretion_uptake_step_2d(
            rho1,
            pos_in,
            vols,
            alive,
            secretion_rates=jnp.zeros((3,)),
            saturation_densities=jnp.full((3,), 38.0),
            uptake_rates=jnp.full((3,), 10.0),
            dt=0.01,
            x_min=-150.0,
            y_min=-150.0,
            dx=20.0,
            voxel_volume=8000.0,
            bilinear=True,
        )
        sampled = sample_field_bilinear_2d(rho2, pos_in, x_min=-150.0, y_min=-150.0, dx=20.0)
        gx, gy = compute_gradients_2d(rho2, dx=20.0)
        return jnp.sum(sampled) + upt - sec + 1e-4 * (jnp.sum(gx**2) + jnp.sum(gy**2))

    gd, gp = jax.jit(jax.grad(step_loss, argnums=(0, 1)))(jnp.asarray(100000.0), pos)
    assert bool(jnp.isfinite(gd)) and bool(jnp.all(jnp.isfinite(gp)))


# ---------------------------------------------------------------------------
# 3. Mechanics 2D exact equilibrium, momentum symmetry, zero-distance AD, NaN rejection
# ---------------------------------------------------------------------------
def test_mechanics_2d_equilibrium_symmetry_and_zero_distance_grad() -> None:
    bp = PHYSICELL_BIOPHYSICS
    s_rel = float(
        relative_equilibrium_distance(
            bp.cell_cell_adhesion_strength_um_per_min,
            bp.cell_cell_repulsion_strength_um_per_min,
            bp.relative_maximum_adhesion_distance,
        )
    )
    # PhysiCell_standard_models.cpp:1023 -> 1.6 / 0.84 = 1.9047619047619047
    assert math.isclose(s_rel, 1.6 / 0.84, rel_tol=1e-12)

    # Two identical cells placed exactly at s_rel * R_0 must have near-zero net force
    r0 = bp.cell_radius_um
    pos_eq = jnp.array([[0.0, 0.0], [s_rel * r0, 0.0]], dtype=jnp.float64)
    rads = jnp.full((2,), r0, dtype=jnp.float64)
    alive = jnp.ones((2,), dtype=jnp.float64)
    c_rep = jnp.full((2,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    c_adh = jnp.full((2,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)
    vel_eq, _ = pairwise_mechanics_velocity_2d(pos_eq, rads, alive, c_rep, c_adh, eps_dist=1e-8)
    assert float(jnp.max(jnp.abs(vel_eq))) < 1e-6

    # Action-reaction symmetry across overlapping + coinciding (d=0!) + masked (alive=0) cells
    pos_deg = jnp.array(
        [[0.0, 0.0], [0.0, 0.0], [10.0, 5.0], [-4.0, 12.0]], dtype=jnp.float64
    )
    rads4 = jnp.full((4,), r0, dtype=jnp.float64)
    alive4 = jnp.array([1.0, 1.0, 1.0, 0.0], dtype=jnp.float64)
    c_rep4 = jnp.full((4,), 10.0, dtype=jnp.float64)
    c_adh4 = jnp.full((4,), 0.4, dtype=jnp.float64)
    mom_resid = audit_action_reaction_2d(pos_deg, rads4, alive4, c_rep4, c_adh4)
    assert mom_resid <= 1e-13

    # Mandatory JAX guardrail: reverse-mode grad strictly finite even at exact zero distance (d=0)
    def mech_obj(p_in: jax.Array, a_in: jax.Array) -> jax.Array:
        v, pr = pairwise_mechanics_velocity_2d(p_in, rads4, a_in, c_rep4, c_adh4)
        w = smooth_virtual_wall_velocity_2d(p_in, rads4, x_min=-50.0, x_max=50.0, y_min=-50.0, y_max=50.0)
        p_next, _ = adams_bashforth_position_step_2d(p_in, v + w, jnp.zeros_like(v), dt=0.1)
        return jnp.sum(p_next**2) + jnp.sum(pr)

    gp, ga = jax.jit(jax.grad(mech_obj, argnums=(0, 1)))(pos_deg, alive4)
    assert bool(jnp.all(jnp.isfinite(gp))) and bool(jnp.all(jnp.isfinite(ga)))

    # Symmetric elastic docking action-reaction
    vt, vi = elastic_docking_velocity_2d(
        tumour_pos=pos_deg[:3],
        immune_pos=jnp.array([[15.0, 2.0], [-2.0, 14.0]], dtype=jnp.float64),
        attachment_weights=jnp.array([[0.8, 0.0, 0.2], [0.0, 0.5, 0.5]], dtype=jnp.float64),
    )
    assert float(jnp.linalg.norm(jnp.sum(vt, axis=0) + jnp.sum(vi, axis=0))) <= 1e-14

    # Loud NaN rejection
    with pytest.raises(ValueError, match="non-finite"):
        audit_action_reaction_2d(pos_deg.at[0, 0].set(jnp.nan), rads4, alive4, c_rep4, c_adh4)


# ---------------------------------------------------------------------------
# 4. Browning (2021) CSV, Greenspan Table 1 cross-check, & Locked custody gate
# ---------------------------------------------------------------------------
def test_browning_2021_data_greenspan_crosscheck_and_locked_custody() -> None:
    assert DEFAULT_BROWNING_CSV.is_file()
    digest = file_sha256()
    assert len(digest) == 64

    all_rows = load_all_browning_records()
    assert len(all_rows) == 994

    # Cross-check Greenspan inversion against all 3 rows of Browning (2021) Table 1
    for ic, ref in BROWNING_TABLE1_WM983B.items():
        q, rc, gamma = invert_greenspan_steady_state(ref["R_um"], ref["phi"], ref["eta"])
        assert abs(q - ref["Q"]) < 0.003, f"IC={ic} Q mismatch: {q} vs {ref['Q']}"
        assert abs(rc - ref["R_c_um"]) < 0.5, f"IC={ic} R_c mismatch: {rc} vs {ref['R_c_um']}"
        assert abs(gamma - ref["gamma"]) < 0.005, f"IC={ic} gamma mismatch: {gamma} vs {ref['gamma']}"

    # Strict leak-free split counts & locked-data refusal
    building = load_rmi_split("building")
    checking = load_rmi_split("checking")
    p4_diag = load_rmi_split("checking_phase4_diag")
    assert len(building) == 119
    assert len(checking) == 145
    assert len(p4_diag) == 31

    with pytest.raises(PermissionError, match="Refusing to open locked split"):
        load_rmi_split("locked_wm983b_10k")
    with pytest.raises(PermissionError, match="Refusing to open locked split"):
        load_rmi_split("locked_wm793b")

    # Scorer works on finite ordered predictions and loudly rejects NaNs / ordering violations
    b_sum = summarize_by_day(building)
    obs_r = np.array([s.mean_r_um for s in b_sum])
    obs_phi = np.array([s.mean_phi for s in b_sum])
    obs_eta = np.array([s.mean_eta for s in b_sum])
    perfect = score_spheroid_rmse(obs_r, obs_phi, obs_eta, b_sum)
    assert perfect["composite_nrmse"] == 0.0

    bad_r = obs_r.copy()
    bad_r[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        score_spheroid_rmse(bad_r, obs_phi, obs_eta, b_sum)

    bad_eta = np.minimum(obs_phi + 0.05, 0.99)
    with pytest.raises(ValueError, match="constitutive ordering"):
        score_spheroid_rmse(obs_r, obs_phi, bad_eta, b_sum)
