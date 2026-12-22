"""RMI Synthetic Outside-Menu Recovery Gate for physicell-mads (Round 4 upgraded).

Per ``recursive-model-improvement.md``, every empirical calibration must be gated by a synthetic
biology test whose data-generating truth sits OUTSIDE the model menu:
- **In-menu check:** verifies our 5-parameter Projected TR-LM estimator recovers noiseless
  ``spheroid_2d`` trajectories cleanly (``composite_nrmse < 0.03``) with exact conservation.
- **Outside-menu multi-seed check (3 seeds):** generates synthetic 21-day high-uptake necrotic
  spheroids from a 2-species truth (oxygen + diffusing metabolic waste inhibitor, strictly
  outside our 1-species O2 model menu), adds Browning-scale noise across 3 independent seeds,
  fits BOTH ``spheroid_2d`` (fast Projected TR-LM) and Greenspan (1972) on ``R_init = 217 um``,
  and tests zero-refit downward extrapolation to ``R_init = 165 um``.
"""

from __future__ import annotations

import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_diffusion_decay_step_fast_2d,
    biofvm_reaction_step_grid_2d,
    precompute_lod_inv_2d,
    sample_field_bilinear_2d,
)
from physicell_mads.browning_data import DaySummary, score_spheroid_rmse
from physicell_mads.constants import PHYSICELL_BIOPHYSICS
from physicell_mads.greenspan_baseline import fit_greenspan_building, simulate_greenspan_trajectory
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    pairwise_mechanics_velocity_2d,
    smooth_virtual_wall_velocity_2d,
)
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DParams,
    _phi1,
    _v3_bidirectional_tree_mitosis,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def _hw_info() -> dict[str, Any]:
    info: dict[str, Any] = {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()]}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        info["nvidia_smi_mib"] = out.splitlines()
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        info["nvidia_smi_mib"] = []
        info["nvidia_smi_note"] = f"unavailable: {type(exc).__name__}"
    dev = jax.devices()[0]
    if hasattr(dev, "memory_stats"):
        st = dev.memory_stats()
        if st:
            info["jax_allocator_peak_mib"] = round(float(st.get("peak_bytes_in_use", 0)) / (1024**2), 2)
            info["jax_allocator_live_mib"] = round(float(st.get("bytes_in_use", 0)) / (1024**2), 2)
    return info


def simulate_outside_menu_two_species_truth(
    cfg: Spheroid2DConfig,
    r_init_um: float,
    total_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic 2D spheroid truth with BOTH oxygen AND a diffusing metabolic inhibitor."""
    bp = PHYSICELL_BIOPHYSICS
    state, statics = make_initial_spheroid_state(cfg, r_init_um)
    r_parcel = float(statics["r_parcel_um"])
    v_parcel = float(statics["v_parcel_um3"])
    packing_eta = float(statics["packing_eta"])
    unit_area = (np.pi * r_parcel * r_parcel) / packing_eta
    bud_dirs = statics["bud_dirs"]
    bud_schedule = statics["bud_schedule"]
    ax_o2 = statics["a_x_inv"]
    ay_o2 = statics["a_y_inv"]
    assert isinstance(bud_dirs, jax.Array)
    assert isinstance(ax_o2, jax.Array) and isinstance(ay_o2, jax.Array)

    # Secondary metabolic waste inhibitor (strictly outside 1-species O2 model menu!)
    ax_w, ay_w = precompute_lod_inv_2d(
        cfg.nx, cfg.ny, dt=cfg.dt_biofvm_min, diffusion=4000.0, decay=0.15, dx=cfg.dx_um
    )
    waste_grid = jnp.zeros((cfg.nx, cfg.ny), dtype=jnp.float64)

    n_steps = round(total_days * 24.0 * 60.0 / cfg.dt_macro_min)
    vols = jnp.full((cfg.n_max,), v_parcel, dtype=jnp.float64)
    zeros = jnp.zeros((cfg.n_max,), dtype=jnp.float64)
    sat_o2 = jnp.full((cfg.n_max,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    upt_o2 = jnp.full((cfg.n_max,), 32.0, dtype=jnp.float64)
    sec_w = jnp.full((cfg.n_max,), 0.02, dtype=jnp.float64)
    sat_w = jnp.ones((cfg.n_max,), dtype=jnp.float64)
    c_rep = jnp.full((cfg.n_max,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    c_adh = jnp.full((cfg.n_max,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)

    def step_fn(carry, step_id: jax.Array):
        st, w_grid = carry
        eff_o2 = st.m_prolif + st.m_arrest + bp.o2_dead_relative_uptake * st.m_necr
        eff_live = st.m_prolif + st.m_arrest

        # Hoist both species' bilinear cell-to-grid scatter-adds ONCE outside BioFVM substeps!
        s_o2, st_o2, u_o2 = accumulate_cell_rates_2d(
            (cfg.nx, cfg.ny), st.pos, vols, eff_o2, zeros, sat_o2, upt_o2,
            dt=cfg.dt_biofvm_min, x_min=cfg.x_min, y_min=cfg.x_min,
            dx=cfg.dx_um, voxel_volume=cfg.voxel_volume_um3, bilinear=True, skip_secretion=True,
        )
        s_w, st_w, u_w = accumulate_cell_rates_2d(
            (cfg.nx, cfg.ny), st.pos, vols, eff_live, sec_w, sat_w, zeros,
            dt=cfg.dt_biofvm_min, x_min=cfg.x_min, y_min=cfg.x_min,
            dx=cfg.dx_um, voxel_volume=cfg.voxel_volume_um3, bilinear=True, skip_uptake=True,
        )

        def bio_sub(c2, _u: None):
            o2_c, w_c = c2
            o2_c, _, _, _ = biofvm_reaction_step_grid_2d(o2_c, s_o2, st_o2, u_o2, voxel_volume=cfg.voxel_volume_um3)
            o2_c = biofvm_diffusion_decay_step_fast_2d(
                o2_c, ax_o2, ay_o2, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            w_c, _, _, _ = biofvm_reaction_step_grid_2d(w_c, s_w, st_w, u_w, voxel_volume=cfg.voxel_volume_um3)
            w_c = biofvm_diffusion_decay_step_fast_2d(
                w_c, ax_w, ay_w, dirichlet_value=0.0, dirichlet_enabled=True
            )
            return (o2_c, w_c), None

        (o2_n, w_n), _ = jax.lax.scan(bio_sub, (st.o2_grid, w_grid), None, length=cfg.n_biofvm_substeps)
        po2 = sample_field_bilinear_2d(o2_n, st.pos, x_min=cfg.x_min, y_min=cfg.x_min, dx=cfg.dx_um)
        w_val = sample_field_bilinear_2d(w_n, st.pos, x_min=cfg.x_min, y_min=cfg.x_min, dx=cfg.dx_um)

        # Outside-menu growth law: proliferation inhibited by BOTH low O2 AND high metabolic waste!
        m_o2 = jnp.clip((po2 - 6.0) / 32.0, 0.0, 1.0)
        w_inh = jax.nn.sigmoid((0.058 - w_val) / 0.012)
        m_p = m_o2 * w_inh
        is_arr = jnp.maximum(jax.nn.sigmoid((w_val - 0.058) / 0.012), jax.nn.sigmoid((6.0 - po2) / 0.5))
        m_n = jnp.clip((5.0 - po2) / 2.5, 0.0, 1.0)

        dt = cfg.dt_macro_min
        m_tot_cur = st.m_prolif + st.m_arrest + st.m_necr
        act_p = jax.nn.sigmoid((m_tot_cur - 0.25) / 0.03) * (m_tot_cur / (m_tot_cur + 0.05))
        dm_birth = st.m_prolif * jnp.expm1(0.0030 * m_p * act_p * dt)
        mp_g = st.m_prolif + dm_birth
        r_arr = cfg.r_cycle_relax_per_min * is_arr
        r_re = cfg.r_cycle_relax_per_min * (1.0 - is_arr)
        r_nec = 0.003 * m_n

        phi_p = _phi1((r_arr + r_nec) * dt)
        p_to_a = mp_g * (r_arr * dt) * phi_p
        p_to_n = mp_g * (r_nec * dt) * phi_p
        phi_a = _phi1((r_re + r_nec) * dt)
        a_to_p = st.m_arrest * (r_re * dt) * phi_a
        a_to_n = st.m_arrest * (r_nec * dt) * phi_a
        nec_clr = st.m_necr * (-jnp.expm1(-3.0e-5 * dt))

        mp = mp_g * jnp.exp(-(r_arr + r_nec) * dt) + a_to_p
        ma = st.m_arrest * jnp.exp(-(r_re + r_nec) * dt) + p_to_a
        mn = st.m_necr * jnp.exp(-3.0e-5 * dt) + p_to_n + a_to_n
        mc = st.m_cleared + nec_clr
        cb = st.cum_birth + jnp.sum(dm_birth)

        mp, ma, mn, pos = _v3_bidirectional_tree_mitosis(
            mp,
            ma,
            mn,
            st.pos,
            r_parcel=r_parcel,
            bud_schedule=bud_schedule,
            bud_dirs=bud_dirs,
        )

        m_tot = mp + ma + mn
        radii = r_parcel * jnp.sqrt(jnp.maximum(m_tot, cfg.min_necrotic_radius_ratio**2))
        alive_m = jax.nn.sigmoid((m_tot - 0.15) / 0.03) * (m_tot / (m_tot + 0.05))

        def mech_sub(c3, _u: None):
            pc, vpc = c3
            v, _ = pairwise_mechanics_velocity_2d(pc, radii, alive_m, c_rep, c_adh, eps_dist=0.5)
            wv = smooth_virtual_wall_velocity_2d(
                pc, radii,
                x_min=cfg.x_min + cfg.dx_um, x_max=cfg.x_max - cfg.dx_um,
                y_min=cfg.x_min + cfg.dx_um, y_max=cfg.x_max - cfg.dx_um,
            )
            if cfg.v3_physics:
                v_tot = v + alive_m[:, None] * wv
                v_norm2 = jnp.sum(v_tot * v_tot, axis=-1)
                v_max = 0.50 * r_parcel / max(cfg.dt_mech_min, 0.1)
                r2 = v_norm2 / (v_max * v_max)
                peak_r2 = jnp.sum(r2 * jax.nn.softmax(8.0 * jnp.minimum(r2, 50.0)))
                v_eff = v_tot / jnp.sqrt(1.0 + peak_r2)
                pn = pc + cfg.dt_mech_min * v_eff
                vpn = v_eff
            else:
                v_tot = alive_m[:, None] * (v + wv)
                pn, vpn = adams_bashforth_position_step_2d(pc, v_tot, vpc, dt=cfg.dt_mech_min)
            return (pn, vpn), None

        (pos_n, vp_n), _ = jax.lax.scan(mech_sub, (pos, st.prev_vel), None, length=cfg.n_mech_substeps)
        st_n = st._replace(
            o2_grid=o2_n, pos=pos_n, prev_vel=vp_n,
            m_prolif=mp, m_arrest=ma, m_necr=mn, m_cleared=mc, cum_birth=cb,
        )
        a_tot = jnp.maximum(jnp.sum(unit_area * (mp + ma + mn)), 1e-12)
        r_a = jnp.sqrt(a_tot / np.pi)
        eta = jnp.sqrt(jnp.sum(unit_area * mn) / a_tot + 1e-8) - 1e-4
        phi = jnp.sqrt(jnp.sum(unit_area * (ma + mn)) / a_tot + 1e-8) - 1e-4
        return (st_n, w_n), (r_a, phi, eta)

    _, (r_tr, phi_tr, eta_tr) = jax.jit(
        lambda s0, w0: jax.lax.scan(step_fn, (s0, w0), jnp.arange(n_steps, dtype=jnp.int32))
    )(state, waste_grid)

    r_full = np.concatenate([[r_init_um], np.asarray(r_tr, dtype=np.float64)])
    phi_full = np.concatenate([[0.0], np.asarray(phi_tr, dtype=np.float64)])
    eta_full = np.concatenate([[0.0], np.asarray(eta_tr, dtype=np.float64)])
    return r_full, phi_full, eta_full


def _build_shared_trlm_kernels(
    cfg: Spheroid2DConfig,
    r_init: float,
    step_idx: np.ndarray,
    total_days: float,
):
    """Compile ONE shared residual + JVP kernel reused across in-menu + all noise seeds."""
    idx_j = jnp.asarray(step_idx, dtype=jnp.int32)
    inv_sc = 1.0 / np.sqrt(3.0 * len(step_idx))
    eye5 = jnp.eye(5, dtype=jnp.float64)

    def _sim_at_days(theta: jax.Array):
        _, obs = simulate_spheroid_2d(
            unpack_unconstrained(theta), cfg, r_init_um=r_init, total_days=total_days, use_remat=False
        )
        return obs.r_area_um[idx_j], obs.phi[idx_j], obs.eta[idx_j]

    def _res_fn(
        theta: jax.Array, obs_r_j: jax.Array, obs_phi_j: jax.Array, obs_eta_j: jax.Array
    ) -> jax.Array:
        r_h, p_h, e_h = _sim_at_days(theta)
        return jnp.concatenate(
            [
                inv_sc * (r_h - obs_r_j) / 350.0,
                inv_sc * (p_h - obs_phi_j),
                inv_sc * (e_h - obs_eta_j),
            ]
        )

    @jax.jit
    def rj_fn(
        theta: jax.Array, obs_r_j: jax.Array, obs_phi_j: jax.Array, obs_eta_j: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def _f(th: jax.Array) -> jax.Array:
            return _res_fn(th, obs_r_j, obs_phi_j, obs_eta_j)

        primals, tangents = jax.vmap(lambda e: jax.jvp(_f, (theta,), (e,)))(eye5)
        return primals[0], tangents.T

    res_jit = jax.jit(_res_fn)
    return res_jit, rj_fn


def _fit_trlm_single(
    cfg: Spheroid2DConfig,
    obs_r: np.ndarray,
    obs_phi: np.ndarray,
    obs_eta: np.ndarray,
    step_idx: np.ndarray,
    total_days: float,
    *,
    n_steps: int = 35,
    kernels: tuple[Any, Any] | None = None,
) -> tuple[Spheroid2DParams, float]:
    """Fast single-pass JVP Projected TR-LM fit with strict NaN refusal."""
    if not (np.all(np.isfinite(obs_r)) and np.all(np.isfinite(obs_phi)) and np.all(np.isfinite(obs_eta))):
        raise ValueError("Non-finite observations passed to synthetic gate fit")

    obs_r_j = jnp.asarray(obs_r, dtype=jnp.float64)
    obs_phi_j = jnp.asarray(obs_phi, dtype=jnp.float64)
    obs_eta_j = jnp.asarray(obs_eta, dtype=jnp.float64)
    r_init = float(obs_r[0])

    if kernels is None:
        res_jit, rj_fn = _build_shared_trlm_kernels(cfg, r_init, step_idx, total_days)
    else:
        res_jit, rj_fn = kernels

    th_np = np.array(pack_unconstrained(default_spheroid_params()), dtype=np.float64, copy=True)
    r_j, j_j = rj_fn(jnp.asarray(th_np, dtype=jnp.float64), obs_r_j, obs_phi_j, obs_eta_j)
    r_cur = np.array(r_j, dtype=np.float64, copy=True)
    j_cur = np.array(j_j, dtype=np.float64, copy=True)
    if not (np.all(np.isfinite(r_cur)) and np.all(np.isfinite(j_cur))):
        raise ValueError("Non-finite initial residual or Jacobian in synthetic gate TR-LM")

    cur_loss = float(np.sqrt(np.sum(r_cur * r_cur) + 1e-18))
    best_loss, best_th = cur_loss, th_np.copy()
    lam = 1e-2
    for step_i in range(n_steps):
        g_s = j_cur.T @ r_cur
        active = ~(((th_np <= -6.95) & (g_s > 0.0)) | ((th_np >= 6.95) & (g_s < 0.0)))
        j_a = j_cur * active[None, :]
        jtj = j_a.T @ j_a
        g_a = g_s * active
        damp = lam * np.diag(np.maximum(np.diag(jtj), 1e-3)) + 1e-4 * np.eye(5)
        try:
            delta = -np.linalg.solve(jtj + damp, g_a)
        except np.linalg.LinAlgError:
            delta = -0.05 * g_a / max(float(np.linalg.norm(g_a)), 1e-6)
        cand_th = np.clip(th_np + np.clip(delta * active, -0.8, 0.8), -7.0, 7.0)
        r_cand = np.asarray(
            res_jit(jnp.asarray(cand_th, dtype=jnp.float64), obs_r_j, obs_phi_j, obs_eta_j),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(r_cand)):
            raise ValueError(f"Non-finite candidate residual at synthetic gate step {step_i}")
        cand_loss = float(np.sqrt(np.sum(r_cand * r_cand) + 1e-18))
        if cand_loss < cur_loss:
            th_np, cur_loss = cand_th, cand_loss
            lam = max(lam / 3.0, 1e-6)
            if cand_loss < best_loss:
                best_loss, best_th = cand_loss, cand_th.copy()
            if step_i < n_steps - 1:
                r_j, j_j = rj_fn(jnp.asarray(th_np, dtype=jnp.float64), obs_r_j, obs_phi_j, obs_eta_j)
                r_cur = np.asarray(r_j, dtype=np.float64)
                j_cur = np.asarray(j_j, dtype=np.float64)
        else:
            lam = min(lam * 3.0, 1e4)
            if lam >= 1e3:
                break
    return unpack_unconstrained(jnp.asarray(best_th, dtype=jnp.float64)), best_loss


def run_synthetic_outside_menu_gate(
    *,
    n_base: int = 72,
    dt_macro_min: float = 180.0,
    n_opt_steps: int = 35,
    seeds: tuple[int, ...] = (123, 456, 789),
    nx: int = 65,
) -> dict[str, Any]:
    """Run in-menu + 3-seed 21-day high-uptake necrotic outside-menu synthetic recovery gate."""
    t0 = time.perf_counter()
    cfg = Spheroid2DConfig(nx=nx, ny=nx, dx_um=32.0, n_base=n_base, dt_macro_min=dt_macro_min)
    days = np.array([4.0, 5.0, 7.0, 10.0, 12.0, 14.0, 16.0, 18.0, 21.0], dtype=np.float64)
    total_days = float(days[-1] - days[0])
    step_idx = np.rint((days - days[0]) * 24.0 * 60.0 / cfg.dt_macro_min).astype(np.int32)

    # Hoist ONE compiled TR-LM kernel + TWO compiled forward simulators across ALL fits & seeds!
    shared_kernels = _build_shared_trlm_kernels(cfg, 217.0, step_idx, total_days)
    sim_217_jit = jax.jit(
        lambda p: simulate_spheroid_2d(p, cfg, r_init_um=217.0, total_days=total_days, use_remat=False)[1]
    )
    sim_165_jit = jax.jit(
        lambda p: simulate_spheroid_2d(p, cfg, r_init_um=165.0, total_days=total_days, use_remat=False)[1]
    )

    # 1. In-menu noiseless recovery check (verifies TR-LM recovers exact 1-species spheroid_2d)
    p_true = Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(0.0028, dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(28.0, dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(1.2, dtype=jnp.float64),
        necrosis_rate_per_min=jnp.asarray(0.0006, dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(4e-5, dtype=jnp.float64),
    )
    obs_in_true = sim_217_jit(p_true)
    r_in = np.asarray(obs_in_true.r_area_um[step_idx], dtype=np.float64)
    p_in = np.asarray(obs_in_true.phi[step_idx], dtype=np.float64)
    e_in = np.asarray(obs_in_true.eta[step_idx], dtype=np.float64)
    in_fit_p, _ = _fit_trlm_single(
        cfg, r_in, p_in, e_in, step_idx, total_days, n_steps=n_opt_steps, kernels=shared_kernels
    )
    obs_in_hat = sim_217_jit(in_fit_p)
    in_sum = tuple(
        DaySummary(
            cell_line="synth_inmenu",
            initial_cells_3d=5000,
            day=int(d),
            n=12,
            mean_r_um=float(r),
            mean_phi=float(p),
            mean_eta=float(e),
            std_r_um=10.0,
            std_phi=0.03,
            std_eta=0.03,
        )
        for d, r, p, e in zip(days, r_in, p_in, e_in, strict=True)
    )
    in_metrics = score_spheroid_rmse(
        np.asarray(obs_in_hat.r_area_um[step_idx]),
        np.asarray(obs_in_hat.phi[step_idx]),
        np.asarray(obs_in_hat.eta[step_idx]),
        in_sum,
    )

    # 2. Outside-menu 2-species necrotic truth at R0=217 um (train) and R0=165 um (zero-refit OOS)
    r_tr_all, phi_tr_all, eta_tr_all = simulate_outside_menu_two_species_truth(cfg, 217.0, total_days)
    r_oos_all, phi_oos_all, eta_oos_all = simulate_outside_menu_two_species_truth(cfg, 165.0, total_days)
    truth_oos_eta = float(eta_oos_all[step_idx[-1]])
    oos_summaries = tuple(
        DaySummary(
            cell_line="synth_2sp", initial_cells_3d=2500, day=int(d), n=12,
            mean_r_um=float(r_oos_all[idx]), std_r_um=10.0,
            mean_phi=float(phi_oos_all[idx]), std_phi=0.03,
            mean_eta=float(eta_oos_all[idx]), std_eta=0.03,
        )
        for d, idx in zip(days, step_idx, strict=True)
    )

    seed_results: list[dict[str, Any]] = []
    worst_rel_lin = 0.0
    worst_abs_lin = 0.0
    worst_o2_led = 0.0
    worst_max_m = 0.0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        obs_r = r_tr_all[step_idx] + rng.normal(0.0, 3.0, size=len(days))
        obs_r[0] = r_tr_all[0]
        obs_eta = np.clip(eta_tr_all[step_idx] + rng.normal(0.0, 0.01, size=len(days)), 0.0, 0.95)
        obs_phi = np.clip(
            np.maximum(phi_tr_all[step_idx] + rng.normal(0.0, 0.01, size=len(days)), obs_eta), 0.0, 0.98
        )
        obs_phi[0], obs_eta[0] = 0.0, 0.0
        train_summaries = tuple(
            DaySummary(
                cell_line="synth_2sp", initial_cells_3d=5000, day=int(d), n=12,
                mean_r_um=float(r), std_r_um=10.0,
                mean_phi=float(p), std_phi=0.03, mean_eta=float(e), std_eta=0.03,
            )
            for d, r, p, e in zip(days, obs_r, obs_phi, obs_eta, strict=True)
        )
        fit_p, _ = _fit_trlm_single(
            cfg, obs_r, obs_phi, obs_eta, step_idx, total_days, n_steps=n_opt_steps, kernels=shared_kernels
        )
        obs_tr_hat = sim_217_jit(fit_p)
        obs_oos_hat = sim_165_jit(fit_p)
        m_tr = score_spheroid_rmse(
            np.asarray(obs_tr_hat.r_area_um[step_idx]),
            np.asarray(obs_tr_hat.phi[step_idx]),
            np.asarray(obs_tr_hat.eta[step_idx]),
            train_summaries,
        )
        m_oos = score_spheroid_rmse(
            np.asarray(obs_oos_hat.r_area_um[step_idx]),
            np.asarray(obs_oos_hat.phi[step_idx]),
            np.asarray(obs_oos_hat.eta[step_idx]),
            oos_summaries,
        )
        g_p, g_rep = fit_greenspan_building(train_summaries)
        gr_r, gr_phi, gr_eta = simulate_greenspan_trajectory(g_p, 165.0, float(days[0]), days)
        g_oos = score_spheroid_rmse(gr_r, gr_phi, gr_eta, oos_summaries)

        rel_lin = float(jnp.max(obs_oos_hat.rel_lineage_residual))
        abs_lin = float(jnp.max(obs_oos_hat.lineage_residual))
        o2_led = float(jnp.max(obs_oos_hat.o2_ledger_residual))
        max_m = max(float(jnp.max(obs_tr_hat.max_cell_mass)), float(jnp.max(obs_oos_hat.max_cell_mass)))
        worst_rel_lin = max(worst_rel_lin, rel_lin)
        worst_abs_lin = max(worst_abs_lin, abs_lin)
        worst_o2_led = max(worst_o2_led, o2_led)
        worst_max_m = max(worst_max_m, max_m)
        seed_passed = (
            m_tr["composite_nrmse"] < 0.08
            and m_oos["composite_nrmse"] < 0.10
            and m_oos["composite_nrmse"] < g_oos["composite_nrmse"]
            and rel_lin <= 1e-12
            and max_m <= 2.2
        )
        seed_results.append(
            {
                "seed": seed,
                "passed": seed_passed,
                "physicell_mads_train": m_tr,
                "physicell_mads_zero_refit_oos": m_oos,
                "greenspan_1972_train": g_rep["building_metrics"],
                "greenspan_1972_zero_refit_oos": g_oos,
                "max_cell_mass": max_m,
            }
        )

    mean_p_tr = {
        k: float(np.mean([sr["physicell_mads_train"][k] for sr in seed_results]))
        for k in ("rmse_r_um", "rmse_phi", "rmse_eta", "composite_nrmse")
    }
    mean_p_oos = {
        k: float(np.mean([sr["physicell_mads_zero_refit_oos"][k] for sr in seed_results]))
        for k in ("rmse_r_um", "rmse_phi", "rmse_eta", "composite_nrmse")
    }
    mean_g_tr = {
        k: float(np.mean([sr["greenspan_1972_train"][k] for sr in seed_results]))
        for k in ("rmse_r_um", "rmse_phi", "rmse_eta", "composite_nrmse")
    }
    mean_g_oos = {
        k: float(np.mean([sr["greenspan_1972_zero_refit_oos"][k] for sr in seed_results]))
        for k in ("rmse_r_um", "rmse_phi", "rmse_eta", "composite_nrmse")
    }
    in_menu_passed = in_metrics["composite_nrmse"] < 0.03
    passed = in_menu_passed and truth_oos_eta >= 0.15 and all(sr["passed"] for sr in seed_results)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "gate": "outside_menu_two_species_synthetic_recovery_21d_multiseed",
        "passed": passed,
        "n_seeds": len(seeds),
        "in_menu_recovery": {"passed": in_menu_passed, "metrics": in_metrics},
        "truth_oos_day21_eta": truth_oos_eta,
        "physicell_mads_train": mean_p_tr,
        "physicell_mads_zero_refit_oos": mean_p_oos,
        "greenspan_1972_train": mean_g_tr,
        "greenspan_1972_zero_refit_oos": mean_g_oos,
        "per_seed": seed_results,
        "max_lineage_residual": worst_abs_lin,
        "max_rel_lineage_residual": worst_rel_lin,
        "max_o2_ledger_residual": worst_o2_led,
        "max_cell_mass": worst_max_m,
        "elapsed_s": elapsed_s,
        "profiling": {"elapsed_s": elapsed_s, "optimizer": "projected_tr_lm", "hardware": _hw_info()},
    }
